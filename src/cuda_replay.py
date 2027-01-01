"""Optional fixed-shape FP32 graph replay for single-owner inference adapters."""

from __future__ import annotations

import os
from collections.abc import Callable
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class CudaReplay:
    """Reuse a single CUDA graph. The caller must consume each output before the next call."""

    def __init__(self, sample: torch.Tensor, forward: Callable) -> None:
        import torch

        self.input = sample.clone()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=sample.device)
        stream.wait_stream(torch.cuda.current_stream(sample.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward(self.input)
        stream.synchronize()
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
            self.output = forward(self.input)

    @classmethod
    def prepare(cls, sample: torch.Tensor, forward: Callable) -> CudaReplay | None:
        """Check memory headroom, exact output agreement and local speed before opting in."""
        if not sample.is_cuda or os.getenv("DIDBAN_CUDA_GRAPHS", "auto") == "off":
            return None
        import torch

        if sample.dtype != torch.float32 or torch.version.hip:
            return None
        try:
            with torch.cuda.device(sample.device), torch.inference_mode():
                free, total = torch.cuda.mem_get_info()
                if free < 2 * 1024**3 or total < 4 * 1024**3:
                    return None
                candidate = cls(sample, forward)
                eager, replay = [], []
                for probe in (sample, torch.zeros_like(sample), torch.ones_like(sample)):
                    start = perf_counter()
                    expected = forward(probe)
                    torch.cuda.current_stream().synchronize()
                    eager.append(perf_counter() - start)
                    start = perf_counter()
                    actual = candidate(probe)
                    torch.cuda.current_stream().synchronize()
                    replay.append(perf_counter() - start)
                    if not torch.equal(expected, actual):
                        return None
                return candidate if median(replay) < 0.9 * median(eager) else None
        except (RuntimeError, AttributeError, NotImplementedError):
            # Graph support varies by driver and operation. Keep the eager model intact.
            return None

    def matches(self, value: torch.Tensor) -> bool:
        """A different layout, device or shape must use eager inference."""
        return (
            value.shape == self.input.shape
            and value.dtype == self.input.dtype
            and value.device == self.input.device
            and value.stride() == self.input.stride()
        )

    def __call__(self, value: torch.Tensor) -> torch.Tensor:
        """Replay into graph-owned storage on the caller's current stream."""
        self.input.copy_(value)
        self.graph.replay()
        return self.output

    def clear(self) -> None:
        """Replace session data in graph buffers with results for an empty input."""
        import torch

        with torch.inference_mode():
            self.input.zero_()
            self.graph.replay()
