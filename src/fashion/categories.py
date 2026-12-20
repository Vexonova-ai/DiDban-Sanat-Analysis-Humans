"""Clothing subset and stable visualization colors for human-parsing labels."""

from zlib import crc32

import numpy as np

# ATR garment/accessory labels, plus common garment labels accepted by injected models.
GARMENT_LABELS = frozenset(
    {
        "hat",
        "sunglasses",
        "upper-clothes",
        "skirt",
        "pants",
        "dress",
        "belt",
        "left-shoe",
        "right-shoe",
        "bag",
        "scarf",
        "shirt",
        "shoes",
    }
)


def is_garment(label: str) -> bool:
    """Classify supported clothing/accessory names without relabeling model masks."""
    return label.strip().casefold().replace("_", "-").replace(" ", "-") in GARMENT_LABELS


def mask_color(label: str) -> tuple[int, int, int]:
    """Return the same deterministic BGR category color in each view and session."""
    seed = crc32(label.encode("utf-8"))
    return tuple(60 + ((seed >> shift) & 255) % 160 for shift in (0, 8, 16))


def paint_masks(image: np.ndarray, masks: dict[str, np.ndarray]) -> None:
    """Blend category masks into an owned crop or aligned frame region in place."""
    for label, mask in masks.items():
        image[mask] = (image[mask] * 0.6 + np.asarray(mask_color(label)) * 0.4).astype(np.uint8)
