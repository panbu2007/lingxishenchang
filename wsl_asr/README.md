# SynapBox 本地语音转写

日常开发在项目根目录打开 Windows PowerShell，运行以下命令。

```powershell
.\start_dev.ps1
```

当模型链包含本地节点、`LOCAL_ASR_BASE` 指向本机时，脚本会并行启动 WSL 转写、Windows 后端和前端，日志显示在同一个窗口。启动时会复用已健康的本地 ASR。按 Ctrl+C 会回收本次启动的服务，单独启动的 ASR 可继续使用。如果本地服务启动失败，主站可继续使用配置的云端回退链。

在 CUDA 模式下，服务会用合成波形预热短音频及带热词的多段音频，看到 `ASR ready` 即可说第一句。控制台在慢脑开始解析时显示转写文本，指令处理完成后显示最终识别结果。

如需单独运行 ASR，可执行 `.\start_wsl_asr.ps1`。可在另一窗口检查服务或上传录音。

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
curl.exe -sS http://127.0.0.1:8001/v1/audio/transcriptions -F "file=@speech.webm" -F "model=Qwen/Qwen3-ASR-0.6B" -F "language=zh"
```

在这台机器上，`/health` 的 `device` 应为 `cuda:0`，`dtype` 应为 `torch.bfloat16`。`vram_allocated_mb` 和 `vram_peak_allocated_mb` 分别报告 PyTorch 当前与峰值分配量，单位为 MiB。接口接受 WAV、WebM/Opus、MP3、Ogg 和 M4A。可选的 `prompt` 作为热词上下文，省略 `language` 或传 `auto` 时由模型判断语言。空文件、短于 50 ms 的录音或数字静音返回 `{"text": ""}`。

## 单独准备环境

```powershell
wsl.exe -d Ubuntu-22.04 -- bash wsl_asr/setup_wsl.sh
```

脚本使用 `/home/pb/.local/bin/uv` 和 Python 3.11。虚拟环境位于 `/home/pb/.cache/synapbox-qwen3-asr/.venv`，权重位于 `/home/pb/.cache/huggingface/synapbox/Qwen/Qwen3-ASR-0.6B`。默认从 ModelScope 下载。设置 `HF_ENDPOINT=https://hf-mirror.com` 可选择 Hugging Face 镜像，也可用 `QWEN_ASR_SOURCE` 显式选择 `modelscope` 或 `huggingface`。完整的本地快照可直接复用。音频由 PyAV 在内存中解码和重采样。

已有环境会先导入所需依赖。导入成功且权重已缓存时可离线启动。需要重新同步依赖时，可运行 `wsl.exe -d Ubuntu-22.04 -- bash wsl_asr/setup_wsl.sh --sync`。

两个 PowerShell 启动脚本均支持 `HF_ENDPOINT`、`QWEN_ASR_SOURCE`、`QWEN_ASR_MODEL`。一键启动取 `LOCAL_ASR_BASE` 的本机端口，默认监听 `127.0.0.1:8001`。单独启动时可用 `QWEN_ASR_HOST`、`QWEN_ASR_PORT` 指定监听地址，并同步更新 Windows 后端的 `LOCAL_ASR_BASE`。

## 后端配置

项目根目录的 `.env` 使用以下配置。后端重启时加载新值。

```dotenv
ASR_MODEL=local
ASR_FALLBACK_MODELS=qwen3-omni-flash,whisper-1,gemini-2.5-flash
LOCAL_ASR_BASE=http://127.0.0.1:8001/v1
LOCAL_ASR_MODEL=Qwen/Qwen3-ASR-0.6B
LOCAL_ASR_TIMEOUT_S=120
```

SynapBox 会将录音和热词发送给本地服务。连接限时 0.8 秒，本地转写请求默认最多等待 120 秒，可用 `LOCAL_ASR_TIMEOUT_S` 调整。发生错误时，后端按配置顺序尝试有凭据的云端候选。留空 `LLM_API_KEY` 可用本地转写和离线规则播控。静音会结束本次请求。

Apple 芯片的 Mac 通过 MPS 使用 GPU 转写，`/health` 会显示 `device=mps` 和 `dtype=torch.float16`。首次推理需要准备 GPU 运算，通常比后续请求慢。
