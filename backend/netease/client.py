import asyncio
import base64
import json
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import time
from typing import Literal
from urllib.parse import urlsplit

import pyncm
import qrcode
from pydantic import Field, TypeAdapter
from pyncm.apis import cloudsearch, login, playlist, track
from qrcode.image.svg import SvgPathFillImage
from requests.exceptions import RequestException

from ..config import Settings
from ..profile_migration import LEGACY_PROFILE_IDS
from ..schemas import Track
from .catalog import RECOMMENDATIONS, Group, prefer_full, relevant_songs


class Unavailable(Exception):
    """An upstream failure, safe to surface without account data or signed URLs."""


class Offline(Unavailable):
    pass


class CachedTrack(Track):
    url: str = Field(pattern=r"^/api/netease/stream/[1-9][0-9]*$")


catalog_type = TypeAdapter(dict[Group, list[CachedTrack]])
_sdk_lock = Lock()


def _session(saved: str | None = None):
    session = pyncm.LoadSessionFromString(saved) if saved else pyncm.CreateNewSession()
    session.trust_env = False
    session.request = partial(session.request, timeout=(3, 6))
    return session


def _invoke(session, function, args, kwargs):
    # WriteLoginInfo in 1.8.1 writes the process-wide current session even for guest login.
    # Keep each complete SDK call on its own account, including after cancellation.
    with _sdk_lock:
        previous = pyncm.GetCurrentSession()
        try:
            pyncm.SetCurrentSession(session)
            return function(*args, **kwargs)
        finally:
            pyncm.SetCurrentSession(previous)


async def _call(session, function, *args, **kwargs):
    try:
        return await asyncio.to_thread(_invoke, session, function, args, kwargs)
    except (RequestException, TimeoutError, ConnectionError) as exc:
        raise Offline("暂时无法连接网易云") from exc
    except Exception as exc:
        raise Unavailable("网易云服务暂不可用") from exc


def _ok(payload) -> dict:
    if not isinstance(payload, dict) or payload.get("code") != 200:
        raise Unavailable("网易云未返回有效结果")
    return payload


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".netease-", suffix=".tmp", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        temp_path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


@dataclass(frozen=True)
class AudioLink:
    url: str
    preview: bool
    format: str
    requested_bitrate: int


class NeteaseClient:
    def __init__(self, settings: Settings, data_dir: Path, *, enabled: bool = True):
        self.settings, self.enabled = settings, enabled
        self.session_path = data_dir / "netease_session.json"
        self.cache_path = data_dir / "netease_cache.json"
        self.catalog: dict[Group, list[Track]] = {}
        if enabled and self.cache_path.is_file():
            try:
                cached = json.loads(self.cache_path.read_bytes())
                legacy = {new: cached.pop(old) for old, new in LEGACY_PROFILE_IDS.items()
                          if isinstance(cached, dict) and old in cached}
                older = catalog_type.validate_python(legacy)
                self.catalog = catalog_type.validate_python(cached)
                for group, tracks in older.items():
                    current = self.catalog.setdefault(group, [])
                    urls = {t.url for t in current}
                    current.extend(t for t in tracks if t.url not in urls)
                if older:
                    _write_json(self.cache_path, catalog_type.dump_python(self.catalog, mode="json"))
            except (ValueError, OSError):
                pass
        self.session: pyncm.Session | None = None
        self.mode: Literal["anonymous", "offline", "vip_or_user"] = "offline"
        self.nickname: str | None = None
        self.vip = False
        self.auth_lock = asyncio.Lock()
        self.use_configured_cookie = True
        self.pending: tuple[str, pyncm.Session] | None = None
        self.completed_key: str | None = None
        self.sync_task: asyncio.Task | None = None
        self.on_update: Callable[[], None] = lambda: None
        self.on_synced: Callable[[], Awaitable[None]] | None = None
        self.excluded_urls: Collection[str] = ()
        self.last_error: str | None = None

    def status(self) -> dict:
        synced = sum(1 for tracks in self.catalog.values() for t in tracks if t.url not in self.excluded_urls)
        return {"mode": self.mode, "nickname": self.nickname, "vip": self.vip,
                "synced_tracks": synced,
                "syncing": bool(self.sync_task and not self.sync_task.done()), "last_error": self.last_error}

    def _authenticate(self, session, profile: dict | None):
        self.session = session
        self.mode = "vip_or_user" if profile is not None else "anonymous"
        self.nickname = (profile or {}).get("nickname") or None
        self.vip = bool((profile or {}).get("vipType"))
        self.last_error = None

    async def connect(self):
        async with self.auth_lock:
            if self.session is not None or not self.enabled:
                return
            cookie = self.settings.NETEASE_MUSIC_U.get_secret_value().strip() if self.use_configured_cookie else ""
            session = _session()
            restore = False
            if cookie:
                session.cookies.set("MUSIC_U", cookie, domain=".music.163.com", path="/")
            elif self.session_path.is_file():
                try:
                    session = _session(json.loads(self.session_path.read_text(encoding="utf-8"))["session"])
                    restore = True
                except Exception:  # pyncm accepts several historical serialization formats.
                    pass
            if cookie or restore:
                account = await _call(session, login.GetCurrentLoginStatus)
                profile = account.get("profile") if isinstance(account, dict) else None
                if isinstance(profile, dict) and profile.get("userId"):
                    self._authenticate(session, profile)
                    return
                session = _session()
            await self._guest(session)

    async def _guest(self, session):
        result = await _call(session, login.LoginViaAnonymousAccount)
        if not isinstance(result, dict) or not (result.get("success") or result.get("code") == 200):
            raise Unavailable("网易云匿名登录暂不可用")
        self._authenticate(session, None)

    async def start_qr(self) -> dict:
        if not self.enabled:
            raise Unavailable("网易云连接已关闭")
        async with self.auth_lock:
            session = _session()
            key = _ok(await _call(session, login.LoginQrcodeUnikey, 1)).get("unikey")
            if not isinstance(key, str) or not key:
                raise Unavailable("网易云未返回二维码")
            url = (await _call(session, login.GetLoginQRCodeUrl, key)).replace("http://", "https://", 1)
            qr = qrcode.make(url, image_factory=SvgPathFillImage)
            self.pending, self.completed_key = (key, session), None
            return {"unikey": key, "url": url, "qr_data_url":
                    "data:image/svg+xml;base64," + base64.b64encode(qr.to_string()).decode("ascii")}

    async def poll_qr(self, key: str) -> int:
        async with self.auth_lock:
            if key == self.completed_key:
                return 803
            if not self.pending or key != self.pending[0]:
                return 800
            session = self.pending[1]
            result = await _call(session, login.LoginQrcodeCheck, key)
            code = result.get("code") if isinstance(result, dict) else None
            if code == 803:
                session.csrf_token = session.cookies.get("__csrf") or ""
                profile = {}
                try:
                    account = _ok(await _call(session, login.GetCurrentLoginStatus))
                    profile = account.get("profile") or {}
                    session.login_info = {"tick": time(), "content": account, "success": True}
                except Unavailable:
                    pass  # The authorized cookies can be restored even if the nickname lookup failed.
                try:
                    _write_json(self.session_path, {"session": pyncm.DumpSessionAsString(session)})
                except OSError:
                    raise Unavailable("本机扫码会话保存失败") from None
                self._authenticate(session, profile)
                self.use_configured_cookie = False
                self.pending, self.completed_key = None, key
                self.schedule_sync(restart=True)
            elif code == 800:
                self.pending = None
            elif code not in (801, 802):
                raise Unavailable("扫码状态暂不可用")
            return code

    async def logout(self):
        async with self.auth_lock:
            self.session_path.unlink(missing_ok=True)
            self.pending = self.completed_key = None
            self.use_configured_cookie = False
            self.session, self.mode, self.nickname, self.vip = None, "offline", None, False
            if self.sync_task:
                self.sync_task.cancel()
            if self.enabled:
                try:
                    await self._guest(_session())
                except Unavailable as exc:
                    self.last_error = str(exc)
                    return
                self.schedule_sync(restart=True)

    async def audio_links(self, ids: list[int], *, bitrates=(320000, 128000)) -> dict[int, AudioLink]:
        session = self.session
        if session is None:
            raise Unavailable("网易云当前离线")
        found: dict[int, AudioLink] = {}
        for bitrate in bitrates:
            needed = [i for i in ids if i not in found or found[i].preview]
            if not needed:
                break
            try:
                response = _ok(await _call(session, track.GetTrackAudio, needed, bitrate=bitrate))
            except Unavailable:
                if bitrate == bitrates[-1] and not found:
                    raise
                continue
            for row in response.get("data") or []:
                url = row.get("url")
                if not url or urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).hostname:
                    continue
                song_id = row.get("id")
                preview = row.get("freeTrialInfo") is not None
                if song_id in needed and (song_id not in found or not preview):
                    found[song_id] = AudioLink(url, preview, row.get("type") or "mp3", bitrate)
        if session is not self.session:
            raise Unavailable("网易云会话已切换")
        return found

    async def _playable(self, songs: list[dict], limit: int) -> list[Track]:
        titles = {}
        for song in songs:
            song_id, name = song.get("id"), song.get("name")
            if not isinstance(song_id, int) or song_id <= 0 or not name:
                continue
            artists = " / ".join(a["name"] for a in song.get("ar") or song.get("artists") or [] if a.get("name"))
            titles[song_id] = f"{artists} - {name}" if artists else name
        links = await self.audio_links(list(titles)) if titles else {}
        return prefer_full([CachedTrack(title=title, url=f"/api/netease/stream/{i}", preview=links[i].preview)
                            for i, title in titles.items() if i in links])[:limit]

    async def search(self, query: str, limit: int = 5, *, group: Group | None = None) -> list[Track]:
        if self.session is None:
            return []
        page_size = max(12, limit * 8)
        response = _ok(await _call(self.session, cloudsearch.GetSearchResult, query, limit=page_size))
        songs = (response.get("result") or {}).get("songs") or []
        hits = await self._playable(relevant_songs(query, songs, group), limit)
        if limit > 1 and len(songs) == page_size and sum(not t.preview for t in hits) < min(3, limit):
            more = _ok(await _call(self.session, cloudsearch.GetSearchResult, query, limit=page_size, offset=page_size))
            songs = (more.get("result") or {}).get("songs") or []
            hits = prefer_full(hits + await self._playable(relevant_songs(query, songs, group), limit))[:limit]
        return hits

    async def _group(self, group: Group) -> list[Track]:
        if playlist_id := self.settings.netease_playlists.get(group):
            result = _ok(await _call(self.session, playlist.GetPlaylistInfo, playlist_id, limit=30))
            return await self._playable((result.get("playlist") or {}).get("tracks", [])[:30], 5)
        tracks = []
        for query in RECOMMENDATIONS[group]:
            tracks.extend(await self.search(query, 1, group=group))
        return prefer_full(tracks)

    def schedule_sync(self, *, restart: bool = False):
        if not self.enabled:
            return
        if self.sync_task and not self.sync_task.done():
            if not restart:
                return
            self.sync_task.cancel()
        self.sync_task = asyncio.create_task(self._sync())

    async def _sync(self):
        try:
            await self.connect()
            missed = []
            for group in RECOMMENDATIONS:
                try:
                    tracks = await self._group(group)
                except Offline:
                    raise
                except Unavailable:
                    missed.append(group)
                    continue
                if self.catalog.get(group) == tracks:
                    continue
                updated = {**self.catalog, group: tracks}
                _write_json(self.cache_path, catalog_type.dump_python(updated, mode="json"))
                self.catalog = updated
                self.on_update()
            if self.on_synced:
                await self.on_synced()
            self.last_error = f"部分声场待同步 · {', '.join(missed)}" if missed else None
        except Offline as exc:
            self.session, self.mode, self.nickname, self.vip = None, "offline", None, False
            self.last_error = str(exc)
        except Unavailable as exc:
            self.last_error = str(exc)
        except OSError:
            self.last_error = "曲库缓存写入失败"

    async def close(self):
        if self.sync_task:
            self.sync_task.cancel()
            await asyncio.gather(self.sync_task, return_exceptions=True)
