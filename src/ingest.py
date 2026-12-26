"""Threaded video, camera, and image-sequence frame reader for AeroEdge.

ZERO-PYTORCH GUARANTEE:
Depends strictly on stdlib, NumPy, and OpenCV.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


@dataclass(frozen=True)
class FramePacket:
    """Single decoded frame accompanied by sequence metadata."""

    frame_id: int
    timestamp: float
    bgr: np.ndarray
    source_name: str


class FrameReader:
    """Unified reader supporting video files, single images, or image folders."""

    def __init__(
        self,
        source: str | Path,
        loop: bool = True,
        max_images: int = 0,
    ) -> None:
        self.source_path = Path(source)
        self.loop = bool(loop)
        self.max_images = int(max_images)

        self._cap: cv2.VideoCapture | None = None
        self._image_paths: list[Path] = []
        self._img_idx = 0
        self._frame_id = 0
        self._mode = "unknown"

        if self.source_path.is_dir():
            paths = sorted(
                p
                for p in self.source_path.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if not paths:
                raise ValueError(f"No image files found in directory: {self.source_path}")
            if self.max_images > 0:
                paths = paths[: self.max_images]
            self._image_paths = paths
            self._mode = "image_seq"
        elif self.source_path.is_file():
            ext = self.source_path.suffix.lower()
            if ext in IMAGE_EXTS:
                self._image_paths = [self.source_path]
                self._mode = "single_image"
            elif ext in VIDEO_EXTS:
                cap = cv2.VideoCapture(str(self.source_path))
                if not cap.isOpened():
                    raise RuntimeError(f"Failed to open video source: {self.source_path}")
                self._cap = cap
                self._mode = "video"
            else:
                raise ValueError(f"Unsupported media extension: {ext}")
        else:
            raise FileNotFoundError(f"Media source not found: {self.source_path}")

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def fps(self) -> float:
        if self._cap is not None:
            v = float(self._cap.get(cv2.CAP_PROP_FPS))
            return v if v > 1.0 else 25.0
        return 10.0 if self._mode == "image_seq" else 1.0

    @property
    def frame_count(self) -> int:
        if self._cap is not None:
            return max(0, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        return len(self._image_paths)

    def read(self) -> FramePacket | None:
        """Read the next frame packet, looping if ``loop=True``."""
        if self._mode == "video":
            assert self._cap is not None
            ok, frame = self._cap.read()
            if not ok or frame is None:
                if not self.loop:
                    return None
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    return None
            self._frame_id += 1
            return FramePacket(
                frame_id=self._frame_id,
                timestamp=time.time(),
                bgr=frame,
                source_name=self.source_path.name,
            )

        if self._img_idx >= len(self._image_paths):
            if not self.loop:
                return None
            self._img_idx = 0

        path = self._image_paths[self._img_idx]
        self._img_idx += 1
        frame = cv2.imread(str(path))
        if frame is None:
            return None
        self._frame_id += 1
        return FramePacket(
            frame_id=self._frame_id,
            timestamp=time.time(),
            bgr=frame,
            source_name=path.name,
        )

    def __iter__(self) -> Iterator[FramePacket]:
        while True:
            pkt = self.read()
            if pkt is None:
                break
            yield pkt

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "FrameReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


class ThreadedFrameIngestor:
    """Background daemon thread continuously buffering the latest frame."""

    def __init__(
        self,
        source: str | Path,
        loop: bool = True,
        target_fps: float | None = None,
        max_images: int = 0,
    ) -> None:
        self.reader = FrameReader(source=source, loop=loop, max_images=max_images)
        self.target_fps = float(target_fps) if target_fps else self.reader.fps
        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "ThreadedFrameIngestor":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        period = 1.0 / max(self.target_fps, 0.5)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            pkt = self.reader.read()
            if pkt is None:
                break
            with self._lock:
                self._latest = pkt
            elapsed = time.perf_counter() - t0
            sleep_for = period - elapsed
            if sleep_for > 0.0:
                self._stop_event.wait(sleep_for)

    def get_latest(self) -> FramePacket | None:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.reader.release()
