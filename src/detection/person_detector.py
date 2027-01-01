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
        self._owns_model = model is None
        self._weights = weights
        self.half = False
        self._predictor_options: dict[str, Any] = {}
        self._half_options: dict[str, int | bool] = {}
        self.cropper = PersonCropper()
        if model is None:
            if not Path(weights).is_file():
                raise ModelLoadError("Provide an existing authorized local YOLO checkpoint.")
            try:
                from ultralytics import YOLO
                from ultralytics.cfg import DEFAULT_CFG_DICT

                model = YOLO(str(weights))
                self._half_options = (
                    {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
                )
            except Exception as error:
                raise ModelLoadError("Cannot load the local YOLO checkpoint.") from error
        self.model = model

    def warmup(self, size: tuple[int, int]) -> None:
        """Prepare the predictor on an artificial BGR frame at the source geometry."""
        import numpy as np

        if (
            self._owns_model
            and self.device == "cuda"
            and not self.half
            and Path(self._weights).name == "yolov8n.pt"
        ):
            from .replay_predictor import ReplayPredictor

            self._predictor_options["predictor"] = ReplayPredictor
        width, height = size
        self.detect(FrameData(0, 0.0, np.zeros((height, width, 3), dtype=np.uint8)))
        if self._predictor_options:
            self.model.predictor.first_packet = True

    def runtime_info(self) -> dict:
        """Return the actual local network parameter device and dtype."""
        if not self._owns_model:
            return {"device": None, "dtype": None}
        checkpoint = next(self.model.model.parameters(), None)
        # Ultralytics may retain a CPU checkpoint and create a separate fused
        # inference network in the predictor. Only the latter performs inference.
        backend = getattr(self.model.predictor, "model", None)
        network = getattr(backend, "model", None)
        parameters = getattr(network, "parameters", None)
        parameter = next(parameters(), None) if callable(parameters) else None
        return {
            **(
                {"cuda_graph": getattr(self.model.predictor, "replay", None) is not None}
                if self._predictor_options
                else {}
            ),
            "device": str(parameter.device) if parameter is not None else None,
            "dtype": str(parameter.dtype) if parameter is not None else None,
            "checkpoint_device": str(checkpoint.device) if checkpoint is not None else None,
        }

    def release_session(self) -> None:
        """Release the predictor's last source image and result tensors between videos."""
        if self._owns_model:
            predictor = self.model.predictor
            if predictor is not None:
                if self._predictor_options:
                    predictor.first_packet = True
                    if predictor.replay is not None:
                        predictor.replay.clear()
                # The next predict() initializes its own source, batch and results.
                for name in ("dataset", "batch", "results", "plotted_img"):
                    if hasattr(predictor, name):
                        setattr(predictor, name, None)

    def detect(self, frame: FrameData) -> list[Detection]:
        """Return clipped person detections with independent BGR crops."""
        FramePreprocessor().process(frame)
        try:
            result = self._predict(frame)
        except RuntimeError:
            if not self.half or not self._owns_model:
                raise
            # A failed half-precision backend can retain fused FP16 weights.
            # Reload from the same local checkpoint and retry this frame once.
            from ultralytics import YOLO

            self.model = YOLO(str(self._weights))
            self.half = False
            result = self._predict(frame)
        return self._detections(frame, result)

    def _predict(self, frame: FrameData) -> Any:
        """Apply precision only to the owned detector backend."""
        return self.model.predict(
            **self._predictor_options,
            **(self._half_options if self.half else {}),
            # The native predictor reads the frame. Isolate injected adapters.
            source=frame.image if self._owns_model else frame.image.copy(),
            imgsz=self.image_size,
            classes=[0],
            conf=self.conf,
            verbose=False,
            device=None if self.device == "auto" else self.device,
        )[0]

    def _detections(self, frame: FrameData, result: Any) -> list[Detection]:
        """Convert one result to clipped, independent crops."""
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
