"""Spawn-safe OpenCV test double for live capture lifecycle tests."""

from time import sleep

import cv2
import numpy as np

from src.detection.live_video_reader import _capture_worker


def mock_opencv_worker(pipe, buffer, target, open_timeout, read_timeout):
    """Install the OpenCV double in the spawned process, then run real capture code."""

    class Capture:
        def __init__(self, value, *args):
            assert value == target
            if isinstance(target, str):
                assert args[0] == cv2.CAP_FFMPEG
                assert args[1] == [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    round(open_timeout * 1000),
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    round(read_timeout * 1000),
                ]
            else:
                assert not args
            self.index = 0

        def isOpened(self):
            if target == 4:
                sleep(30)
            return target != 3

        def get(self, prop):
            assert prop == cv2.CAP_PROP_FPS
            return 0 if target == 0 else 25

        def read(self):
            self.index += 1
            if target == 2:
                sleep(30)
            if target == 1 and self.index > 1:
                return False, None
            return True, np.full((32, 32, 3), self.index % 256, dtype=np.uint8)

        def release(self):
            pass

    cv2.VideoCapture = Capture
    _capture_worker(pipe, buffer, target, open_timeout, read_timeout)
