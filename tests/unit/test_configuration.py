"""Check published defaults and validated runtime configuration."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from src.pipeline.configuration import RunOptions, resolve_device, runtime_hardware


def test_configuration_defaults() -> None:
    path = Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config == {
        "detection": {
            "model": "yolov8n.pt",
            "image_size": 640,
            "confidence": 0.1,
            "device": "auto",
        },
        "tracking": {
            "algorithm": "bytetrack",
            "reid_model": "osnet_x1_0",
            "use_reid": True,
            "reid_refresh_frames": 15,
        },
        "buffer": {
            "confirmation_frames": 15,
            "ttl_seconds": 30.0,
            "max_pending": 256,
            "min_crop_pixels": 64,
            "min_sharpness": 0.0,
        },
        "fashion": {"model": "mattmdjaga/segformer_b2_clothes", "device": "auto", "enabled": True},
        "pipeline": {
            "workers": 3,
            "queue_size": 8,
            "execution_mode": "threaded",
            "preview_max_side": 960,
            "preview_fps": 2.0,
            "resource_sample_interval": 2.0,
            "warmup_models": True,
            "draw_boxes": True,
            "draw_masks": True,
            "mask_opacity": 0.55,
        },
        "storage": {
            "output_dir": "outputs/",
            "save_masks": True,
            "save_json": True,
            "save_crops": True,
            "save_overlays": True,
            "save_preview": True,
            "save_video": True,
            "video_format": "webm",
            "video_encoder": "auto",
            "ffmpeg_path": None,
            "retain_uploads": True,
        },
        "live": {
            "open_timeout": 8.0,
            "read_timeout": 5.0,
            "reconnect_attempts": 2,
            "fallback_fps": 30.0,
        },
    }
    assert RunOptions.from_yaml(path) == RunOptions()


def test_yaml_overrides_runtime_settings(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "detection": {
                    "image_size": 320,
                    "confidence": 0.3,
                    "device": "cpu",
                    "precision": "fp16",
                },
                "live": {"queue_size": 2},
                "tracking": {"use_reid": False, "reid_refresh_frames": 7},
                "buffer": {
                    "confirmation_frames": 4,
                    "ttl_seconds": 7,
                    "max_pending": 5,
                    "min_crop_pixels": 16,
                    "min_sharpness": 2.5,
                },
                "fashion": {"enabled": False},
                "pipeline": {
                    "queue_size": 2,
                    "execution_mode": "sequential",
                    "preview_max_side": 480,
                    "preview_fps": 1.5,
                    "resource_sample_interval": 3.0,
                    "warmup_models": False,
                },
                "storage": {
                    "save_masks": False,
                    "save_crops": False,
                    "save_overlays": False,
                    "save_preview": False,
                    "save_video": False,
                    "video_format": "mp4",
                    "video_encoder": "software",
                    "ffmpeg_path": "ffmpeg.exe",
                    "retain_uploads": False,
                },
            }
        ),
        encoding="utf-8",
    )
    assert RunOptions.from_yaml(path) == RunOptions(
        device="cpu",
        detector_image_size=320,
        detector_confidence=0.3,
        detector_precision="fp16",
        live_queue_size=2,
        use_reid=False,
        reid_refresh_frames=7,
        confirmation_frames=4,
        buffer_ttl_seconds=7,
        buffer_max_pending=5,
        min_crop_pixels=16,
        min_sharpness=2.5,
        fashion_enabled=False,
        queue_size=2,
        execution_mode="sequential",
        save_masks=False,
        save_crops=False,
        save_overlays=False,
        save_preview=False,
        export_video=False,
        video_format="mp4",
        video_encoder="software",
        ffmpeg_path="ffmpeg.exe",
        retain_uploads=False,
        preview_max_side=480,
        preview_fps=1.5,
        resource_sample_interval=3.0,
        warmup_models=False,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"queue_size": 0},
        {"queue_size": True},
        {"confirmation_frames": 1.5},
        {"detector_image_size": -1},
        {"detector_confidence": float("nan")},
        {"detector_confidence": 2},
        {"buffer_ttl_seconds": 0},
        {"min_sharpness": -1},
        {"buffer_max_pending": 0},
        {"min_crop_pixels": 0},
        {"reid_refresh_frames": 0},
        {"use_reid": "false"},
        {"fashion_enabled": 0},
        {"execution_mode": "invalid"},
        {"preview_max_side": 0},
        {"preview_fps": -1},
        {"preview_fps": 31},
        {"live_queue_size": 0},
        {"detector_precision": "int8"},
        {"draw_boxes": 1},
        {"draw_masks": "false"},
        {"mask_opacity": 1.1},
        {"mask_opacity": float("nan")},
        {"preview_fps": float("nan")},
        {"resource_sample_interval": 0},
        {"warmup_models": "true"},
        {"video_format": "mkv"},
        {"video_encoder": "invalid"},
        {"video_encoder": "nvenc", "video_format": "webm"},
        {"ffmpeg_path": ""},
        {"live_open_timeout": 0},
        {"live_read_timeout": float("inf")},
        {"live_reconnect_attempts": True},
        {"live_reconnect_attempts": 11},
        {"live_fallback_fps": float("nan")},
    ],
)
def test_invalid_runtime_options(options):
    with pytest.raises(ValueError):
        RunOptions(**options)


@pytest.mark.parametrize(
    "contents",
    [
        "pipeline: [",
        "pipeline: []",
        "pipeline: {workers: 2}",
        "detection: {device: cpu}\nfashion: {device: cuda}",
        "tracking: {algorithm: invalid}",
    ],
)
def test_invalid_yaml_configuration(tmp_path, contents):
    path = tmp_path / "pipeline.yaml"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        RunOptions.from_yaml(path)


@pytest.mark.parametrize("available", [False, True])
def test_resolve_device_reports_actual_cuda_availability(monkeypatch, available):
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: available),
        float32=object(),
        ones=lambda *_, **__: SimpleNamespace(add_=lambda _: SimpleNamespace(item=lambda: 2)),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") == ("cuda" if available else "cpu")
    if available:
        assert resolve_device("cuda") == "cuda"
    else:
        with pytest.raises(ValueError, match="CUDA was requested"):
            resolve_device("cuda")


def test_unusable_cuda_falls_back_and_hardware_inventory_keeps_device_details(monkeypatch):
    def fail(*_, **__):
        raise RuntimeError("CUDA driver error")

    gpu = SimpleNamespace(name="Test GPU", total_memory=6 * 1024**3, major=8, minor=9)
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda _: gpu,
        ),
        float32=object(),
        ones=fail,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert resolve_device("auto") == "cpu"
    hardware = runtime_hardware()
    assert hardware["precision"] == "fp32"
    assert hardware["cuda_devices"] == [
        {"index": 0, "name": gpu.name, "memory_bytes": gpu.total_memory, "capability": [8, 9]}
    ]
