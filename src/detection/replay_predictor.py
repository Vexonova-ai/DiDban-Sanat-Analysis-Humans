"""Keep Ultralytics preprocessing and NMS around an optional fixed-shape forward."""

from typing import Any

import torch
from ultralytics.models.yolo.detect import DetectionPredictor

from src.cuda_replay import CudaReplay


class ReplayPredictor(DetectionPredictor):
    """Capture only at session start, before publishing any downstream packets."""

    replay: CudaReplay | None = None
    first_packet = True

    def _predictions(self, image: torch.Tensor) -> torch.Tensor:
        """Return the detection tensor consumed by Ultralytics NMS."""
        output = super().inference(image)
        return output[0] if isinstance(output, (tuple, list)) else output

    def inference(self, im: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        """Keep at most one graph. Fall back on changes to shape or forward options."""
        first = self.first_packet
        self.first_packet = False
        if args or kwargs:
            self.replay = None
            return super().inference(im, *args, **kwargs)
        if self.replay is not None and not self.replay.matches(im):
            self.replay = None
        if first and self.replay is None:
            self.replay = CudaReplay.prepare(im, self._predictions)
        if self.replay is not None:
            try:
                return self.replay(im)
            except RuntimeError:
                self.replay = None
        return super().inference(im)
