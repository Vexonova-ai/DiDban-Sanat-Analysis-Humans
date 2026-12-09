"""Single-frame detection composition; no worker or queue implementation."""

from src.core.interfaces import IPersonDetector
from src.core.schemas import DetectionPacket, FrameData

from .preprocessor import FramePreprocessor


class DetectionStage:
    """Compose injected validation and detection components."""

    def __init__(self, detector: IPersonDetector, preprocessor: FramePreprocessor) -> None:
        self.detector, self.preprocessor = detector, preprocessor

    def process(self, frame: FrameData) -> DetectionPacket:
        """Preserve every frame, including frames without detections."""
        prepared = self.preprocessor.process(frame)
        return DetectionPacket(prepared, self.detector.detect(prepared))
