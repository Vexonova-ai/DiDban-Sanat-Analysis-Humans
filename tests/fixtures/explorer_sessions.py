"""Synthetic dashboard sessions for testing legacy and indexed artifact formats."""

import json
from pathlib import Path

import cv2
import numpy as np

MODERN = "a" * 32
LEGACY = "b" * 32
OBSERVATION = "records/7/4"


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _image(path: Path, pixels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, pixels)
    assert ok
    path.write_bytes(encoded.tobytes())


def seed_sessions(root: Path) -> None:
    """Write realistic manifests and small generated images without model inputs."""
    crop = np.full((540, 360, 3), (35, 40, 45), dtype=np.uint8)
    crop[20:125, 125:235] = (120, 155, 190)
    crop[125:300, 65:295] = (75, 135, 85)
    crop[300:515, 105:260] = (130, 85, 55)
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    mask[125:300, 65:295] = 255
    old = root / LEGACY
    _image(old / "person-2-source.jpg", crop)
    _image(old / "records/2/0/legacy_mask.png", mask)
    write_json(
        old / "report.json",
        {
            "results": [
                {
                    "person_id": 2,
                    "frame_id": 0,
                    "source_image": "person-2-source.jpg",
                    "paths": {"pants": "records/2/0/legacy_mask.png"},
                    "labels": ["pants"],
                },
            ]
        },
    )

    modern = root / MODERN
    for name in ("person.jpg", "person-overlay.jpg", "parts/upper_clothes.png"):
        _image(modern / OBSERVATION / name, crop)
    _image(modern / OBSERVATION / "masks/upper_clothes.png", mask)
    _image(modern / OBSERVATION / "parsing.png", mask // 255)
    paths = {
        "metadata": f"{OBSERVATION}/person.json",
        "source_image": f"{OBSERVATION}/person.jpg",
        "overlay_image": f"{OBSERVATION}/person-overlay.jpg",
        "parsing_mask": f"{OBSERVATION}/parsing.png",
        "parsing_labels": {"1": "Upper-clothes"},
        "class_masks": {
            "Upper-clothes": f"{OBSERVATION}/masks/upper_clothes.png",
            "Hair": f"{OBSERVATION}/masks/hair.png",
        },
        "parts": {"Upper-clothes": f"{OBSERVATION}/parts/upper_clothes.png"},
    }
    source = {
        "frame_id": 4,
        "timestamp": 0.16,
        "bbox": [0, 0, 360, 540],
        "confirmation_frame_id": 19,
    }
    fashion = {
        **source,
        "person_id": 7,
        "session_id": "saved-session",
        "labels": ["Upper-clothes", "Hair"],
        "attributes": {"Upper-clothes_color": "green"},
        "categories": [{"label": "Upper-clothes", "garment": True, "coverage": 0.2}],
        "artifacts": paths,
    }
    write_json(modern / paths["metadata"], fashion)
    write_json(
        modern / "persons.json",
        {
            "schema_version": 1,
            "session_id": "saved-session",
            "state": "completed",
            "persons": [
                {"person_id": 7, "confirmation": source, "fashion": fashion, "artifacts": paths},
                {"person_id": 8, "first_frame": 0, "confirmation": None, "fashion": None},
            ],
            "artifact_index": {"7": {"4": paths["metadata"]}},
        },
    )
