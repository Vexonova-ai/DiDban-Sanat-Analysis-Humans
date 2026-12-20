"""Best-effort sampled process/system and physical-GPU metrics for benchmark trials."""

import csv
import math
import shutil
import subprocess
from threading import Event, Thread
from time import perf_counter

from src.pipeline.profiling import distribution

RESOURCE_FIELDS = (
    "process_cpu_percent_one_core",
    "system_cpu_percent",
    "process_rss_bytes",
    "system_ram_used_bytes",
    "system_ram_available_bytes",
    "system_ram_total_bytes",
    "torch_allocated_bytes",
    "torch_reserved_bytes",
)


def _number(value: str) -> float | None:
    try:
        result = float(value.strip())
    except ValueError:
        return None
    return result if math.isfinite(result) and result >= 0 else None


def parse_gpu_sample(output: str) -> list[dict]:
    """Parse physical GPU inventory; unsupported driver fields remain null."""
    devices = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != 5:
            continue
        index, name, utilization, used, total = row
        used_mib, total_mib = _number(used), _number(total)
        utilization_percent = _number(utilization)
        devices.append(
            {
                "index": index.strip(),
                "name": name.strip(),
                "utilization_percent": utilization_percent
                if utilization_percent is not None and utilization_percent <= 100
                else None,
                "vram_used_bytes": int(used_mib * 1024**2) if used_mib is not None else None,
                "vram_total_bytes": int(total_mib * 1024**2) if total_mib is not None else None,
            }
        )
    return devices


def _sample_summary(values: list[float]) -> dict:
    return {
        "count": len(values),
        "mean": sum(values) / len(values) if values else None,
        "peak": max(values) if values else None,
    }


class ResourceSampler:
    """Sample at a requested interval and preserve unavailable values as empty summaries."""

    def __init__(self, device: str, interval: float = 1.0, *, wait_for_first: bool = True) -> None:
        if type(interval) not in (int, float) or not math.isfinite(interval) or interval <= 0:
            raise ValueError("Resource sample interval must be positive and finite")
        self.device, self.interval = device, interval
        self.wait_for_first = wait_for_first
        self._latest: dict = {}
        self._stop, self._ready = Event(), Event()
        self._thread = Thread(target=self._sample_loop, name="didban-resource-sampler")
        self._metrics: dict[str, list[float]] = {field: [] for field in RESOURCE_FIELDS}
        self._gpus: dict[str, dict] = {}
        self._timestamps: list[float] = []
        self._sample_durations: list[float] = []
        self._warnings: list[str] = []
        self._smi = shutil.which("nvidia-smi")
        self._torch = None
        self._cuda_index: int | None = None
        self._peak_allocated: int | None = None
        self._peak_reserved: int | None = None
        self._psutil_available = False
        self._peak_reset = False

    def __enter__(self) -> "ResourceSampler":
        if self.device == "cuda":
            try:
                import torch

                if torch.cuda.is_initialized():
                    self._torch = torch
                    self._cuda_index = torch.cuda.current_device()
                    torch.cuda.reset_peak_memory_stats(self._cuda_index)
                    self._peak_reset = True
            except Exception as error:
                self._warnings.append(f"CUDA allocator metrics unavailable: {type(error).__name__}")
                self._torch = None
        self._thread.start()
        if self.wait_for_first:
            self._ready.wait()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()
        if self._torch is not None and self._peak_reset:
            try:
                self._peak_allocated = self._torch.cuda.max_memory_allocated(self._cuda_index)
                self._peak_reserved = self._torch.cuda.max_memory_reserved(self._cuda_index)
            except Exception as error:
                self._warnings.append(f"CUDA peak metrics unavailable: {type(error).__name__}")

    def _sample_gpu(self) -> list[dict]:
        if self._smi is None:
            return []
        try:
            result = subprocess.run(
                [
                    self._smi,
                    "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError) as error:
            self._warnings.append(f"Physical GPU sampling unavailable: {type(error).__name__}")
            self._smi = None
            return []
        samples = parse_gpu_sample(result.stdout)
        for sample in samples:
            sample = sample.copy()
            index = sample.pop("index")
            name = sample.pop("name")
            entry = self._gpus.setdefault(index, {"name": name, "samples": {}})
            for key, value in sample.items():
                values = entry["samples"].setdefault(key, [])
                if value is not None:
                    values.append(value)
        return samples

    def _sample_loop(self) -> None:
        process = psutil = None
        try:
            try:
                import psutil
            except ImportError as error:
                self._warnings.append(f"CPU/RAM sampler unavailable: {type(error).__name__}")
            else:
                try:
                    process = psutil.Process()
                    process.cpu_percent(None)
                    psutil.cpu_percent(None)
                    self._psutil_available = True
                except (psutil.Error, OSError) as error:
                    self._warnings.append(f"CPU/RAM sampler unavailable: {type(error).__name__}")
                    process = None

            def sample(*, cpu: bool) -> None:
                previous = {key: len(values) for key, values in self._metrics.items()}
                self._timestamps.append(perf_counter())
                if process is not None:
                    try:
                        if cpu:
                            self._metrics["process_cpu_percent_one_core"].append(
                                process.cpu_percent(None)
                            )
                            self._metrics["system_cpu_percent"].append(psutil.cpu_percent(None))
                        self._metrics["process_rss_bytes"].append(process.memory_info().rss)
                        ram = psutil.virtual_memory()
                        self._metrics["system_ram_used_bytes"].append(ram.total - ram.available)
                        self._metrics["system_ram_available_bytes"].append(ram.available)
                        self._metrics["system_ram_total_bytes"].append(ram.total)
                    except (psutil.Error, OSError) as error:
                        self._warnings.append(f"CPU/RAM sample unavailable: {type(error).__name__}")
                if self._torch is not None:
                    try:
                        self._metrics["torch_allocated_bytes"].append(
                            self._torch.cuda.memory_allocated(self._cuda_index)
                        )
                        self._metrics["torch_reserved_bytes"].append(
                            self._torch.cuda.memory_reserved(self._cuda_index)
                        )
                    except Exception as error:
                        self._warnings.append(f"CUDA sample unavailable: {type(error).__name__}")
                gpus = self._sample_gpu()
                self._latest = {
                    "sample_count": len(self._timestamps),
                    "metrics": {
                        key: values[-1] if len(values) > previous[key] else None
                        for key, values in self._metrics.items()
                    },
                    "physical_gpus": gpus,
                }
                self._sample_durations.append(perf_counter() - self._timestamps[-1])

            sample(cpu=False)
            # Prime CPU deltas again after the initial GPU query, before the trial starts.
            if process is not None:
                process.cpu_percent(None)
                psutil.cpu_percent(None)
            self._ready.set()
            while not self._stop.wait(self.interval):
                sample(cpu=True)
            if self.wait_for_first:
                sample(cpu=True)
        except Exception as error:
            self._warnings.append(f"Resource sampler stopped: {type(error).__name__}")
        finally:
            self._ready.set()

    def latest(self) -> dict:
        """Return the immutable-by-convention latest complete resource sample."""
        return self._latest

    def report(self) -> dict:
        """Summarize sampled averages/peaks and exact CUDA allocator peaks when supported."""
        gaps = [b - a for a, b in zip(self._timestamps, self._timestamps[1:], strict=False)]
        return {
            "requested_interval_seconds": self.interval,
            "sample_count": len(self._timestamps),
            "sample_gap_seconds": distribution(gaps),
            "sample_service_seconds": distribution(self._sample_durations),
            "psutil_available": self._psutil_available,
            "physical_gpu_source": "nvidia-smi" if self._gpus else None,
            "metrics": {key: _sample_summary(values) for key, values in self._metrics.items()},
            "physical_gpus": {
                index: {
                    "name": entry["name"],
                    "metrics": {
                        key: _sample_summary(values) for key, values in entry["samples"].items()
                    },
                }
                for index, entry in self._gpus.items()
            },
            "torch_cuda_allocator": {
                "device_index": self._cuda_index,
                "peak_allocated_bytes": self._peak_allocated,
                "peak_reserved_bytes": self._peak_reserved,
            },
            "warnings": list(dict.fromkeys(self._warnings)),
        }
