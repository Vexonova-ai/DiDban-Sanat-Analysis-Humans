"""Explicitly managed OpenCV video decoding."""

import math
from pathlib import Path
from typing import Self

from src.core.exceptions import InvalidFrameError
from src.core.schemas import FrameData

from .preprocessor import FramePreprocessor


class VideoReader:
    """Read constant-rate video, or explicitly request backend timestamps for VFR."""

    def __init__(self, path: str | Path, *, variable_frame_rate: bool = False) -> None:
        import cv2

        if not Path(path).is_file():
            raise InvalidFrameError("Video file does not exist.")
        self._capture = cv2.VideoCapture(str(path))
        self._closed = False
        self._index = 0
        self._previous = -1.0
        self._vfr = variable_frame_rate
        self._fps = self._capture.get(cv2.CAP_PROP_FPS)
        if not self._capture.isOpened() or (
            not variable_frame_rate and (not math.isfinite(self._fps) or self._fps <= 0)
        ):
            self.close()
            raise InvalidFrameError("Cannot open video or determine a valid constant frame rate.")

    def read(self) -> FrameData | None:
        """Return the next original frame; EOF closes the capture and returns None."""
        import cv2

        if self._closed:
            return None
        try:
            ok, image = self._capture.read()
            if not ok:
                self.close()
                return None
            timestamp = (
                self._capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if self._vfr
                else self._index / self._fps
            )
            frame = FramePreprocessor().process(FrameData(self._index, timestamp, image))
            if timestamp <= self._previous:
                raise InvalidFrameError("Video timestamps must increase monotonically.")
            self._previous = timestamp
            self._index += 1
            return frame
        except Exception as error:
            self.close()
            if isinstance(error, InvalidFrameError):
                raise
            raise InvalidFrameError("Video decoding failed.") from error

    def close(self) -> None:
        """Release resources exactly once."""
        if not self._closed:
            self._capture.release()
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
