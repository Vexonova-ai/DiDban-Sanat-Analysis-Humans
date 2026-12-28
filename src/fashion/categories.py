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

# Fixed RGB colors for the pinned human-parsing labels, shared by live frames
# and gallery legends. Unknown labels retain the deterministic fallback.
CLASS_COLORS = {
    "hat": (255, 197, 85),
    "hair": (170, 127, 235),
    "sunglasses": (86, 211, 240),
    "upper-clothes": (65, 217, 153),
    "skirt": (245, 116, 186),
    "pants": (82, 133, 255),
    "dress": (245, 104, 100),
    "belt": (240, 166, 61),
    "left-shoe": (110, 231, 244),
    "right-shoe": (52, 174, 193),
    "face": (249, 191, 157),
    "left-leg": (192, 235, 119),
    "right-leg": (132, 192, 81),
    "left-arm": (233, 185, 241),
    "right-arm": (200, 125, 213),
    "bag": (250, 149, 73),
    "scarf": (248, 226, 100),
}


def is_garment(label: str) -> bool:
    """Classify supported clothing/accessory names without relabeling model masks."""
    return label.strip().casefold().replace("_", "-").replace(" ", "-") in GARMENT_LABELS


def mask_color(label: str) -> tuple[int, int, int]:
    """Return the same deterministic BGR category color in each view and session."""
    normalized = label.strip().casefold().replace("_", "-").replace(" ", "-")
    if normalized in CLASS_COLORS:
        red, green, blue = CLASS_COLORS[normalized]
        return blue, green, red
    seed = crc32(label.encode("utf-8"))
    return tuple(60 + ((seed >> shift) & 255) % 160 for shift in (0, 8, 16))


def paint_masks(image: np.ndarray, masks: dict[str, np.ndarray], opacity: float = 0.4) -> None:
    """Blend category masks into an owned crop or aligned frame region in place."""
    if opacity == 0:
        return
    for label, mask in masks.items():
        image[mask] = (
            image[mask] * (1 - opacity) + np.asarray(mask_color(label)) * opacity
        ).astype(np.uint8)
