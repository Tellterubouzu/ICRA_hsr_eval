from __future__ import annotations

import logging
from pathlib import Path

import numpy as np


class IndexedVideoReader:
    """Frame-index-based video reader.

    Sequential access is efficient; non-monotonic access reopens the stream.
    Uses PyAV when available and falls back to OpenCV.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._backend = None
        self._frame_iter = None
        self._container = None
        self._stream = None
        self._cap = None
        self._next_index = 0
        self._open()

    def _open(self) -> None:
        try:
            import av  # type: ignore

            self._backend = "pyav"
            self._container = av.open(str(self.path))
            self._stream = self._container.streams.video[0]
            self._frame_iter = self._container.decode(self._stream)
            self._next_index = 0
        except Exception:
            import cv2  # type: ignore

            self._backend = "opencv"
            self._cap = cv2.VideoCapture(str(self.path))
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open video: {self.path}")
            self._next_index = 0

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
        if self._cap is not None:
            self._cap.release()
        self._container = None
        self._cap = None
        self._frame_iter = None
        self._stream = None

    def _reopen(self) -> None:
        self.close()
        self._open()

    def read(self, frame_index: int) -> np.ndarray:
        if frame_index < 0:
            raise IndexError(f"Negative frame index is not allowed: {frame_index}")
        if frame_index < self._next_index:
            self._reopen()

        if self._backend == "pyav":
            assert self._frame_iter is not None
            for frame in self._frame_iter:
                if self._next_index == frame_index:
                    arr = frame.to_ndarray(format="rgb24")
                    self._next_index += 1
                    return arr
                self._next_index += 1
            raise IndexError(f"Frame index {frame_index} out of range for {self.path}")

        import cv2  # type: ignore

        assert self._cap is not None
        if frame_index != self._next_index:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            self._next_index = frame_index
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise IndexError(f"Frame index {frame_index} out of range for {self.path}")
        self._next_index += 1
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def __enter__(self) -> "IndexedVideoReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def log_reader_backend(path: str | Path, backend: str) -> None:
    logging.info("Opening video reader: path=%s backend=%s", path, backend)
