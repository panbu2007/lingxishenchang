"""Single-worker, OpenAI-compatible transcription for the SynapBox WSL service."""
import asyncio
import io
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from unicodedata import normalize

import av
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from safetensors import SafetensorError, safe_open

MODEL_ID = os.getenv("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-0.6B")
MODEL_DIR = Path.home() / ".cache" / "huggingface" / "synapbox" / MODEL_ID
SAMPLE_RATE = 16000
GPU_LOCK = asyncio.Lock()
LOG = logging.getLogger("uvicorn.error")
LANGUAGES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese",
    "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "fa": "Persian", "el": "Greek", "hu": "Hungarian",
    "mk": "Macedonian", "ro": "Romanian",
}


def verify_snapshot() -> None:
    for name in ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer_config.json",
                 "chat_template.json", "vocab.json"):
        json.loads((MODEL_DIR / name).read_bytes())
    if not (MODEL_DIR / "merges.txt").stat().st_size:
        raise ValueError("Empty tokenizer merges")
    index = MODEL_DIR / "model.safetensors.index.json"
    weights = set(json.loads(index.read_bytes())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not weights:
        raise ValueError("Empty weight index")
    for name in weights:
        with safe_open(str(MODEL_DIR / name), framework="pt") as shard:
            if not shard.keys():
                raise ValueError(f"Empty weights in {name}")


def prepare_model() -> None:
    try:
        verify_snapshot()
        return
    except (OSError, ValueError, KeyError, SafetensorError):
        pass
    default_source = "huggingface" if os.getenv("HF_ENDPOINT") else "modelscope"
    source = os.getenv("QWEN_ASR_SOURCE", default_source)
    print(f"Downloading {MODEL_ID} from {source} to {MODEL_DIR}", flush=True)
    if source == "modelscope":
        os.environ.setdefault("MODELSCOPE_DOWNLOAD_PARALLEL_WORKERS", "8")
        os.environ.setdefault("MODELSCOPE_DOWNLOAD_PART_SIZE_MB", "16")
        from modelscope import snapshot_download
        snapshot_download(MODEL_ID, local_dir=str(MODEL_DIR))
    elif source == "huggingface":
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_ID, local_dir=MODEL_DIR,
                          endpoint=os.getenv("HF_ENDPOINT", "https://hf-mirror.com"))
    else:
        raise ValueError("QWEN_ASR_SOURCE must be modelscope or huggingface")
    verify_snapshot()


def load_model():
    prepare_model()
    from qwen_asr import Qwen3ASRModel

    device, dtype = "cpu", torch.float32
    if torch.cuda.is_available():
        device = "cuda:0"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    model = Qwen3ASRModel.from_pretrained(
        str(MODEL_DIR), dtype=dtype, device_map=device, max_inference_batch_size=4, max_new_tokens=128,
    )
    if device.startswith("cuda"):
        started = time.perf_counter()
        warmup_pcm = np.full(SAMPLE_RATE // 4, 1e-4, dtype=np.float32)
        token_limit = model.max_new_tokens
        try:
            model.max_new_tokens = 4
            recognize(model, warmup_pcm, "", "Chinese")
            # Typical commands span multiple encoder chunks and include a longer hotword prompt.
            recognize(model, np.tile(warmup_pcm, 10), "音乐 " * 80, "Chinese")
        finally:
            model.max_new_tokens = token_limit
        torch.cuda.synchronize(device)
        LOG.info("CUDA warmup complete elapsed_ms=%.0f", (time.perf_counter() - started) * 1000)
    return model, device, dtype


@asynccontextmanager
async def lifespan(app: FastAPI):
    started = time.perf_counter()
    # CUDA library handles are thread-local. Keep real requests on the same worker as warmup.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-inference") as worker:
        app.state.worker = worker
        app.state.asr, app.state.device, app.state.dtype = await asyncio.get_running_loop().run_in_executor(worker, load_model)
        app.state.load_ms = round((time.perf_counter() - started) * 1000)
        LOG.info("ASR ready model=%s device=%s dtype=%s load_ms=%d",
                 MODEL_ID, app.state.device, app.state.dtype, app.state.load_ms)
        try:
            yield
        finally:
            del app.state.asr


app = FastAPI(title="SynapBox local ASR", lifespan=lifespan)


@app.get("/health")
async def health():
    cuda = torch.cuda.is_available()
    return {"status": "ok", "model": MODEL_ID, "device": app.state.device, "cuda_available": cuda,
            "dtype": str(app.state.dtype), "load_ms": app.state.load_ms,
            "vram_allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1) if cuda else 0,
            "vram_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else 0}


def decode_audio(data: bytes) -> np.ndarray:
    frames = []
    with av.open(io.BytesIO(data), options={"protocol_whitelist": "pipe"}) as container:
        if not container.streams.audio:
            raise ValueError("No audio stream")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(container.streams.audio[0]):
            frames.extend(part.to_ndarray().ravel() for part in resampler.resample(frame))
        frames.extend(part.to_ndarray().ravel() for part in resampler.resample(None))
    pcm = np.concatenate(frames) if frames else np.empty(0, dtype=np.float32)
    np.nan_to_num(pcm, copy=False)
    return pcm.clip(-1.0, 1.0, out=pcm)


def language_name(language: str) -> str | None:
    tag = language.strip().casefold().replace("_", "-").split("-")[0]
    if tag in ("", "auto"):
        return None
    name = LANGUAGES.get(tag, tag.capitalize())
    if name not in LANGUAGES.values():
        raise HTTPException(422, f"Unsupported language: {language}")
    return name


_OUTRO_PARTICLES = r"[了啦哦噢呀吧呢哈嘛]*"
SILENT_OUTRO = re.compile(
    rf"(?:"
    rf"谢谢大家{_OUTRO_PARTICLES}|"
    rf"(?:欢迎|感谢|谢谢|多谢)(?:大家的?|您的?|你的?|各位(?:朋友)?的?)?"
    rf"(?:收听|观看|收看|支持|陪伴)(?:本期(?:节目|视频|内容))?{_OUTRO_PARTICLES}|"
    rf"(?:(?:本期|这期)(?:视频|节目|内容)?|今天(?:的)?(?:视频|节目|内容))"
    rf"(?:就|先)*(?:跟大家|和大家|为大家|给大家)?(?:分享|介绍|聊|讲|更新)?到这里{_OUTRO_PARTICLES}|"
    rf"(?:请不吝|欢迎|记得|请|别忘了|麻烦|喜欢(?:的话|我的视频|本期视频|这期视频)?(?:记得|欢迎|请|别忘了)?)?"
    rf"(?:大家|各位)?(?:帮忙|给我|点个|一键)?"
    rf"(?:点赞|点个赞|订阅|关注|转发|收藏|投币|三连|打赏|开启小铃铛)"
    rf"(?:[及和与跟]|点赞|订阅|关注|转发|分享|收藏|投币|三连|打赏|支持|开启小铃铛|"
    rf"我的|我们的|本|频道|账号|栏目|视频|节目|明镜与点点)*{_OUTRO_PARTICLES}|"
    rf"(?:那|那么)?(?:我们|咱们)?下(?:一)?[期次集](?:视频|节目)?(?:再)?见{_OUTRO_PARTICLES}|"
    rf"拜拜{_OUTRO_PARTICLES}"
    rf")+"
)
SILENT_PREFIXES = (
    "字幕由", "字幕制作", "优优独播剧场", "未经作者授权", "amaraorg", "yoyotelevision", "明镜与点点",
)
TRANSCRIPT_VARIANTS = str.maketrans(
    "謝觀區讚贊訂閱轉發賞鏡與欄視頻裡裏見記個幣連評論場劇獨優蘭婭體號載權製聽請這節歡會點聲關開繼續愛讓來適鬆",
    "谢观区赞赞订阅转发赏镜与栏视频里里见记个币连评论场剧独优兰娅体号载权制听请这节欢会点声关开继续爱让来适松",
)


def _norm_spoken(text: str) -> str:
    return "".join(c for c in normalize("NFKC", text) if c.isalnum()).casefold().translate(TRANSCRIPT_VARIANTS)


def _is_context_echo(spoken: str, context: str) -> bool:
    if not spoken or not context:
        return False
    norm_ctx = _norm_spoken(context + context)
    items = [_norm_spoken(part) for part in re.split(r"[、。，：]", context) if _norm_spoken(part)]
    pairs = [a + b for a, b in zip(items, items[1:]) if (a, b) != ("来一首", "适合夜晚的歌")]
    if spoken in norm_ctx and (len(spoken) >= 10 or any(pair in spoken for pair in pairs)):
        return True
    return sum(pair in spoken for pair in pairs) >= 2


def clean_transcript(raw: str, context: str = "") -> str:
    text = raw.strip()
    if not text:
        return ""
    spoken = _norm_spoken(text)
    if _is_context_echo(spoken, context):
        return ""
    if "《" in text:
        return text
    if (spoken in ("", "none") or SILENT_OUTRO.fullmatch(spoken) is not None
            or spoken.startswith(SILENT_PREFIXES) or spoken.endswith("社区提供字幕")):
        return ""
    return text


def recognize(asr, pcm: np.ndarray, context: str, language: str | None) -> str:
    with torch.inference_mode():
        result = asr.transcribe(audio=(pcm, SAMPLE_RATE), context=context, language=language)
    return clean_transcript(result[0].text, context)


@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request, file: UploadFile, model: str = Form(""),
                         language: str = Form("zh"), prompt: str = Form("")):
    started = time.perf_counter()
    # OpenAI clients can omit language to request language detection.
    lang = language_name(language) if "language" in await request.form() else None
    data = await file.read()
    try:
        pcm = await asyncio.to_thread(decode_audio, data) if data else np.empty(0, dtype=np.float32)
    except (av.FFmpegError, ValueError) as exc:
        raise HTTPException(400, "Invalid audio upload") from exc
    decoded = time.perf_counter()
    text = ""
    if pcm.size >= SAMPLE_RATE // 20 and pcm.any():
        async with GPU_LOCK:
            state = request.app.state
            job = asyncio.get_running_loop().run_in_executor(state.worker, recognize, state.asr, pcm, prompt, lang)
            try:
                text = await asyncio.shield(job)
            except asyncio.CancelledError:
                # A cancelled HTTP request cannot stop the CUDA worker thread.
                await job
                raise
    LOG.info("ASR audio_ms=%.0f decode_ms=%.0f elapsed_ms=%.0f text=%r",
             pcm.size * 1000 / SAMPLE_RATE, (decoded - started) * 1000, (time.perf_counter() - started) * 1000, text)
    return {"text": text}


if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare"]:
        prepare_model()
        print(f"Verified {MODEL_ID} in {MODEL_DIR}", flush=True)
    else:
        uvicorn.run(app, host=os.getenv("QWEN_ASR_HOST", "127.0.0.1"),
                    port=int(os.getenv("QWEN_ASR_PORT", "8001")), workers=1)
