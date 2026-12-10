
"""Unit tests for the fashion mask extractor."""

import numpy as np
import pytest

from src.fashion.mask_extractor import MaskExtractor


def test_extract_returns_only_present_categories() -> None:
    """Test extraction of present categories without background."""
    label_map = np.array(
        [
            [0, 1, 1, 0],
            [0, 1, 1, 0],
            [2, 2, 0, 0],
            [2, 2, 0, 0],
        ],
        dtype=np.int64,
    )

    id2label = {
        0: "Background",
        1: "Upper-clothes",
        2: "Pants",
        3: "Shoes",
    }

    masks = MaskExtractor().extract(label_map, id2label)

    assert set(masks) == {"Upper-clothes", "Pants"}

    for mask in masks.values():
        assert mask.shape == label_map.shape
        assert mask.dtype == np.bool_

    assert masks["Upper-clothes"].sum() == 4
    assert masks["Pants"].sum() == 4


def test_extract_returns_empty_dict_for_background_only() -> None:
    """Test extraction when no foreground category is present."""
    label_map = np.zeros((4, 4), dtype=np.int64)

    masks = MaskExtractor().extract(
        label_map,
        {0: "Background", 1: "Upper-clothes"},
    )

    assert masks == {}


def test_extract_rejects_non_2d_label_map() -> None:
    """Test rejection of an invalid segmentation map."""
    label_map = np.zeros((4, 4, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="2D NumPy array"):
        MaskExtractor().extract(label_map, {0: "Background"})


def test_extract_rejects_empty_label_map() -> None:
    """Test rejection of an empty segmentation map."""
    label_map = np.empty((0, 4), dtype=np.int64)

    with pytest.raises(ValueError, match="cannot be empty"):
        MaskExtractor().extract(label_map, {0: "Background"})


def test_extract_rejects_empty_id2label() -> None:
    """Test rejection of an empty label mapping."""
    label_map = np.zeros((4, 4), dtype=np.int64)

    with pytest.raises(ValueError, match="non-empty dictionary"):
        MaskExtractor().extract(label_map, {})


def test_extract_rejects_invalid_class_id() -> None:
    """Test rejection of non-integer class IDs."""
    label_map = np.zeros((4, 4), dtype=np.int64)

    with pytest.raises(ValueError, match="class ID"):
        MaskExtractor().extract(label_map, {"0": "Background"})


def test_extract_rejects_invalid_label() -> None:
    """Test rejection of empty category names."""
    label_map = np.zeros((4, 4), dtype=np.int64)

    with pytest.raises(ValueError, match="category label"):
        MaskExtractor().extract(label_map, {0: ""})
