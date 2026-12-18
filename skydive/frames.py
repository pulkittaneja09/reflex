"""Perception: capture the screen at a high rate and keep only the newest changed frame.

Back pressure is handled by never queueing frames. The capture thread overwrites a
single slot, and whoever reads it gets the newest frame. Frames that nobody read are
simply dropped. Cheap change detection runs on a small grey thumbnail, and the
expensive JPEG encoding happens only for the frame inference actually sends.
"""
from __future__ import annotations

import asyncio
import io
import threading
import time
from dataclasses import dataclass, field

import mss
import mss.exception
import numpy as np
from PIL import Image

from .clock import now

THUMB_FACTOR = 12  # 1920x1080 -> 160x90


@dataclass
class Frame:
    id: int
    t: float  # when the grab finished
    bgra: np.ndarray  # H x W x 4, as mss returns it
    thumb: np.ndarray  # small grey image used for change and staleness checks
    left: int
    top: int
    _jpeg: dict = field(default_factory=dict, repr=False)

    @property
    def width(self) -> int:
        return self.bgra.shape[1]

    @property
    def height(self) -> int:
        return self.bgra.shape[0]

    def jpeg(self, max_width: int = 1024, quality: int = 70) -> bytes:
        """The frame as a JPEG no wider than max_width, encoded once and cached."""
        key = (max_width, quality)
        if key not in self._jpeg:
            img = Image.fromarray(self.bgra[:, :, 2::-1])
            if img.width > max_width:
                img = img.resize((max_width, img.height * max_width // img.width), Image.BILINEAR)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=quality)
            self._jpeg[key] = buf.getvalue()
        return self._jpeg[key]

    def png(self) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(self.bgra[:, :, 2::-1]).save(buf, "PNG")
        return buf.getvalue()


def make_thumb(bgra: np.ndarray) -> np.ndarray:
    h, w = bgra.shape[0] // THUMB_FACTOR, bgra.shape[1] // THUMB_FACTOR
    grey = bgra[: h * THUMB_FACTOR, : w * THUMB_FACTOR, 1].astype(np.float32)
    return grey.reshape(h, THUMB_FACTOR, w, THUMB_FACTOR).mean(axis=(1, 3))


def frame_change(a: np.ndarray, b: np.ndarray) -> float:
    """Largest change of any 4x4 block of the thumbnail, in grey levels (0-255)."""
    d = np.abs(a - b)
    h, w = d.shape[0] // 4 * 4, d.shape[1] // 4 * 4
    return float(d[:h, :w].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3)).max())


def changed_area(a: np.ndarray, b: np.ndarray, level: float = 15.0) -> float:
    """Fraction of the screen that changed noticeably (a ticking clock is ~0.1%, a dialog >1%)."""
    return float((np.abs(a - b) > level).mean())


def patch_change(a: np.ndarray, b: np.ndarray, x: float, y: float, radius: int = 3) -> float:
    """Mean change of the thumbnail around a point given as fractions of the screen."""
    cx, cy = int(x * a.shape[1]), int(y * a.shape[0])
    sl = (slice(max(cy - radius, 0), cy + radius + 1), slice(max(cx - radius, 0), cx + radius + 1))
    return float(np.abs(a[sl] - b[sl]).mean())


def patch_still_matches(sct, frame: "Frame", x: float, y: float, half: int = 36, threshold: float = 18.0) -> tuple[bool, float]:
    """Grab only the pixels around a target right now and compare them with `frame`.

    A 72x72 grab takes about a millisecond, so this closes the gap between the
    newest captured frame and the click itself.
    """
    cx, cy = int(x * (frame.width - 1)), int(y * (frame.height - 1))
    x0, y0 = max(cx - half, 0), max(cy - half, 0)
    x1, y1 = min(cx + half, frame.width), min(cy + half, frame.height)
    shot = sct.grab({"left": frame.left + x0, "top": frame.top + y0, "width": x1 - x0, "height": y1 - y0})
    now_px = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)[:, :, :3].astype(np.int16)
    then_px = frame.bgra[y0:y1, x0:x1, :3].astype(np.int16)
    diff = float(np.abs(now_px - then_px).mean())
    return diff <= threshold, diff


def grab(sct, monitor: dict, frame_id: int) -> Frame:
    shot = sct.grab(monitor)
    bgra = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)
    return Frame(frame_id, now(), bgra, make_thumb(bgra), monitor["left"], monitor["top"])


class LatestFrame:
    """A one-frame mailbox written by the capture thread and read by asyncio tasks."""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop
        self._frame: Frame | None = None
        self._listeners: list = []
        self.stats = {"captured": 0, "published": 0}
        # When the screen was last looked at. The published frame is still accurate
        # up to this time, even if nothing has changed since it was taken.
        self.checked_t = 0.0

    @property
    def frame(self) -> Frame | None:
        return self._frame

    def publish(self, frame: Frame) -> None:
        # Called from the capture thread; the swap itself is atomic.
        self._frame = frame
        self.stats["published"] += 1
        self._loop.call_soon_threadsafe(self._notify, frame)

    def subscribe(self, callback) -> None:
        """Call `callback(frame)` on the event loop whenever a changed frame arrives."""
        self._listeners.append(callback)

    def _notify(self, frame: Frame) -> None:
        for cb in self._listeners:
            cb(frame)


class ScreenObserver:
    """Captures the primary monitor at `fps` in a thread and publishes changed frames."""

    def __init__(self, latest: LatestFrame, fps: float = 30.0, threshold: float = 2.0):
        self.latest = latest
        self.fps = fps
        self.threshold = threshold
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="observe", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        # The screen can become uncapturable (lock screen, display off, UAC
        # prompt): BitBlt then fails. Keep the last good frame, back off and
        # reopen the capture instead of letting the thread die.
        period = 1.0 / self.fps
        last_thumb = None
        frame_id = 0
        while not self._stop.is_set():
            try:
                with mss.mss() as sct:
                    monitor = sct.monitors[1]
                    while not self._stop.is_set():
                        started = time.perf_counter()
                        frame_id += 1
                        frame = grab(sct, monitor, frame_id)
                        self.latest.stats["captured"] += 1
                        if last_thumb is None or frame_change(frame.thumb, last_thumb) > self.threshold:
                            last_thumb = frame.thumb
                            self.latest.publish(frame)
                        self.latest.checked_t = frame.t
                        self._stop.wait(max(0.0, period - (time.perf_counter() - started)))
            except mss.exception.ScreenShotError:
                self.latest.stats["capture_errors"] = self.latest.stats.get("capture_errors", 0) + 1
                self._stop.wait(0.25)
