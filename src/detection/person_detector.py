"""YOLO adapter with explicit local checkpoint loading and injectable inference."""

import math
from pathlib import Path
from typing import Any

from src.core.exceptions import ConfigurationError, ModelLoadError
from src.core.interfaces import IPersonDetector
from src.core.schemas import Detection, FrameData

from .person_cropper import PersonCropper
from .preprocessor import FramePreprocessor


class PersonDetector(IPersonDetector):
    """Load a local YOLO checkpoint once; never implicitly download weights."""

    def __init__(
        self,
        weights: str | Path = "weights/yolov8n.pt",
        conf: float = 0.1,
        *,
        image_size: int = 640,
        device: str = "auto",
        model: Any = None,
    ) -> None:
        if not math.isfinite(conf) or not 0 <= conf <= 1 or image_size <= 0:
            raise ConfigurationError("Invalid detector confidence or image size.")
        self.conf, self.image_size, self.device = conf, image_size, device
        self.cropper = PersonCropper()
        if model is None:
            if not Path(weights).is_file():
                raise ModelLoadError("Provide an existing authorized local YOLO checkpoint.")
            try:
                from ultralytics import YOLO

                model = YOLO(str(weights))
            except Exception as error:
                raise ModelLoadError("Cannot load the local YOLO checkpoint.") from error
        self.model = model

    def detect(self, frame: FrameData) -> list[Detection]:
        """Return clipped person detections with independent BGR crops."""
        FramePreprocessor().process(frame)
        result = self.model.predict(
            source=frame.image.copy(),
            imgsz=self.image_size,
            classes=[0],
            conf=self.conf,
            verbose=False,
            device=None if self.device == "auto" else self.device,
        )[0]
        output = []
        h, w = frame.image.shape[:2]
        boxes = result.boxes
        # Ultralytics Boxes owns a single tensor; transfer it once before scalar access.
        transfer = getattr(boxes, "cpu", None)
        if callable(transfer):
            boxes = transfer()
        for box in boxes:
            confidence = float(box.conf.item())
            coords = box.xyxy[0].cpu().tolist()
            if not all(math.isfinite(v) for v in [*coords, confidence]):
                continue
            if int(box.cls.item()) != 0 or not self.conf <= confidence <= 1:
                continue
            x1, y1, x2, y2 = coords
            bbox = (
                max(0, math.floor(x1)),
                max(0, math.floor(y1)),
                min(w, math.ceil(x2)),
                min(h, math.ceil(y2)),
            )
            if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                output.append(Detection(bbox, confidence, self.cropper.crop(frame.image, bbox)))
        return output
