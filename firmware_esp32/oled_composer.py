"""Taffy animation and playback dashboard for the 128x64 SSD1309 OLED."""
import sys
import time

import framebuf
from machine import I2C, SPI, Pin
import pin_config as cfg

for _vendor in ("/vendor", "vendor"):
    if _vendor not in sys.path:
        sys.path.append(_vendor)
from ssd1309 import Display

STANDBY_OFFSET_X = -35
PANEL_X = 66
PANEL_W = 60


def panel_label(state):
    title, toast = state.get("title"), state.get("toast")
    return ((title if state.get("playing") else toast) or title or toast or "灵犀声场")[:96]

_CUE_FACES = {
    "IDLE_BREATH": "standby",
    "WAKE_GAZE": "surprise",
    "THINKING": "idle",
    "TUNE_HAPPY": "smile",
    "AMBIENT_RAIN": "idle",
    "SYNAPSE_WINK": "wink",
    "SHUSH_LOCK": "shush",
    "FOCUS_TIMER": "salute",
    "BOUNDARY_CONFUSED": "dizzy",
}


def create_display(mode=cfg.OLED_DRIVER_MODE):
    if mode == cfg.SPI_7PIN:
        spi = SPI(1, baudrate=8_000_000, polarity=0, phase=0, sck=Pin(cfg.SCK), mosi=Pin(cfg.MOSI))
        return Display(spi=spi, cs=Pin(cfg.CS), dc=Pin(cfg.DC), rst=Pin(cfg.RES), flip=True)
    if mode == cfg.I2C_4PIN:
        bus = I2C(0, scl=Pin(cfg.SCL), sda=Pin(cfg.SDA), freq=400000)
        return Display(i2c=bus, address=cfg.I2C_ADDR, flip=True)
    raise ValueError("Unknown OLED_DRIVER_MODE")


class TitleStrip:
    """Cache 16px Unifont glyphs on text changes. uFont needs width/height and a blit target."""
    height = 16

    def __init__(self, font, text):
        self.width = max(1, sum(8 if ord(c) < 128 else 16 for c in text))
        self.fb = framebuf.FrameBuffer(bytearray(self.width * 2), self.width, 16, framebuf.MONO_VLSB)
        self.blit = self.fb.blit
        font.text(self, text, 0, 0, color=1, color_type=0, show=False)


class OledComposer:
    def __init__(self, display):
        self.display, self.fb = display, display.monoFB
        self.label_area = framebuf.FrameBuffer(bytearray(PANEL_W * 2), PANEL_W, 16, framebuf.MONO_VLSB)
        self.state = {
            "oled_cue": "IDLE_BREATH",
            "taffy": "standby",
            "playing": False,
            "rain_overlay": False,
            "spectrum": [0] * 6,
            "vol": 70,
            "title": "灵犀声场",
            "toast": "",
            "focus_progress": None,
        }
        self.dark = None
        self._taffy = None
        self._font = None
        self.strip = None
        self.label = None
        self.label_since = 0
        self._scrolling = False
        self._presented_mode = None
        self._presented_index = -1
        self._last_panel_key = None
        self._last_present = time.ticks_ms()
        self.update()

    def _ensure_taffy(self):
        if self._taffy is False:
            return None
        if self._taffy is None:
            try:
                from taffy_face import TaffyFace
                self._taffy = TaffyFace()
            except (OSError, ImportError):
                self._taffy = False
                return None
        return self._taffy

    def _ensure_font(self):
        if self._font is False:
            return None
        if self._font is None:
            try:
                from ufont import BMFont
                for path in ("/vendor/unifont-14-12917-16.v3.bmf", "vendor/unifont-14-12917-16.v3.bmf"):
                    try:
                        self._font = BMFont(path)
                        return self._font
                    except OSError:
                        pass
                self._font = False
                return None
            except ImportError:
                self._font = False
                return None
        return self._font

    def apply(self, payload):
        prev_cue = self.state.get("oled_cue")
        self.state.update(payload)
        face = self._ensure_taffy()
        expr = None
        if "taffy" in payload:
            expr = payload.get("taffy") or "standby"
            if expr == "none":
                expr = "standby"
        elif "oled_cue" in payload and payload.get("oled_cue") != prev_cue:
            expr = _CUE_FACES.get(payload.get("oled_cue"), "standby")
        if expr is not None:
            if face:
                if expr != face.name and not face.set(expr):
                    expr = "standby"
                    face.set(expr)
                if isinstance(payload.get("taffy_elapsed_ms"), int):
                    face.sync(payload["taffy_elapsed_ms"])
            self.state["taffy"] = expr

    def set_dark(self, dark):
        if dark != self.dark:
            self.display.write_cmd(self.display.CONTRAST_CONTROL)
            self.display.write_cmd(0x48 if dark else 0xAF)
            self.dark = dark

    def _panel_key(self):
        s = self.state
        return (
            bool(s.get("playing")),
            s.get("oled_cue"),
            s.get("vol", 70),
            s.get("focus_progress"),
            bool(s.get("rain_overlay")),
            panel_label(s),
            tuple(s.get("spectrum") or ()),
        )

    def _draw_panel(self, now):
        fb, s = self.fb, self.state
        fb.fill_rect(64, 0, 64, 64, 0)

        # 1) Top status icon + progress/volume bar (y = 5..11)
        progress = s.get("focus_progress")
        if progress is not None or s.get("oled_cue") == "FOCUS_TIMER":
            fb.rect(PANEL_X, 5, 7, 7, 1)
            fb.vline(PANEL_X + 3, 6, 3, 1)
            fb.hline(PANEL_X + 3, 8, 3, 1)
        elif s.get("playing"):
            fb.vline(PANEL_X + 1, 5, 7, 1)
            fb.vline(PANEL_X + 2, 6, 5, 1)
            fb.vline(PANEL_X + 3, 7, 3, 1)
            fb.pixel(PANEL_X + 4, 8, 1)
        else:
            fb.fill_rect(PANEL_X + 1, 5, 2, 7, 1)
            fb.fill_rect(PANEL_X + 5, 5, 2, 7, 1)

        rain = bool(s.get("rain_overlay"))
        bar_w = 42 if rain else 50
        fb.hline(PANEL_X + 10, 8, bar_w, 1)
        ratio = progress if progress is not None else s.get("vol", 70) / 100
        ratio = max(0.0, min(1.0, ratio))
        fill_w = int(bar_w * ratio + 0.5)
        if fill_w > 0:
            fb.fill_rect(PANEL_X + 10, 7, fill_w, 3, 1)
        if rain:
            step = now // 90
            for i in range(3):
                fb.vline(120 + i * 2, 5 + (step + i * 2) % 6, 2, 1)

        # Scrolling 16px song title, or a status message when paused.
        text = panel_label(s)
        font = self._ensure_font()
        scrolling = False
        if font:
            if self.label != text or self.strip is None:
                self.strip, self.label, self.label_since = TitleStrip(font, text), text, now
            offset = 0
            if self.strip.width > PANEL_W:
                scrolling = True
                travel = self.strip.width - PANEL_W
                phase = time.ticks_diff(now, self.label_since) // 78 % (travel + 22)
                offset = min(travel, max(0, phase - 11))
            self.label_area.fill(0)
            self.label_area.blit(self.strip.fb, -offset, 0)
            fb.blit(self.label_area, PANEL_X, 19)
        elif hasattr(fb, "text"):
            fb.text(text[:8], PANEL_X, 23, 1)

        # Six spectrum bands below the title.
        for i, value in enumerate((s.get("spectrum") or [0] * 6)[:6]):
            h = 1 + int(value) * 17 // 100
            fb.fill_rect(PANEL_X + i * 10, 61 - h, 7, h, 1)
        return scrolling

    def update(self):
        face = self._ensure_taffy()
        expr = self.state.get("taffy") or "standby"
        if expr == "none":
            expr = "standby"
        now = time.ticks_ms()

        if face:
            if face.name != expr and not face.set(expr):
                expr = "standby"
                face.set("standby")
            face._advance()
            next_idx = face.start + face.frame
        else:
            next_idx = -2
        compact = expr != "standby"
        mode = "compact" if compact else "standby"
        key = self._panel_key()
        animated = self._scrolling or bool(self.state.get("rain_overlay"))
        due = animated and time.ticks_diff(now, self._last_present) >= 40
        if (self._presented_mode != mode or next_idx != self._presented_index
                or key != self._last_panel_key or due):
            self.fb.fill(0)
            if face:
                face.blit(self.fb, 0 if compact else STANDBY_OFFSET_X, 0, compact=compact)
            self._scrolling = self._draw_panel(now)
            self.display.present()
            self._presented_mode = mode
            self._presented_index = face._index if face else -2
            self._last_panel_key = key
            self._last_present = now
