
"""Tests for the MaskExtractor class."""

import numpy as np
import pytest

from src.fashion.mask_extractor import MaskExtractor


@pytest.fixture
def extractor():
    return MaskExtractor()


def test_extract_returns_all_foreground_categories(extractor):
    label_map = np.array([[0, 1, 1], [2, 0, 2]])
    id2label = {0: "background", 1: "upper-clothes", 2: "pants"}

    masks = extractor.extract(label_map, id2label)

    assert set(masks) == {"upper-clothes", "pants"}
    np.testing.assert_array_equal(
        masks["upper-clothes"],
        np.array([[False, True, True], [False, False, False]]),
    )
    np.testing.assert_array_equal(
        masks["pants"],
        np.array([[False, False, False], [True, False, True]]),
    )


def test_extract_keeps_absent_foreground_category(extractor):
    label_map = np.zeros((2, 2), dtype=np.int64)
    masks = extractor.extract(
        label_map,
        {0: "background", 1: "upper-clothes"},
    )

    assert "upper-clothes" in masks
    assert not masks["upper-clothes"].any()


def test_extract_rejects_invalid_label_map(extractor):
    with pytest.raises(ValueError, match="2D"):
        extractor.extract(np.zeros((2, 2, 3)), {0: "background"})


def test_extract_rejects_empty_label_map(extractor):
    with pytest.raises(ValueError, match="empty"):
        extractor.extract(np.empty((0, 2), dtype=np.int64), {0: "background"})


def test_extract_rejects_non_integer_label_map(extractor):
    with pytest.raises(ValueError, match="integer"):
        extractor.extract(np.array([[0.0, 1.0]]), {0: "background", 1: "shirt"})


def test_extract_rejects_invalid_id2label(extractor):
    with pytest.raises(ValueError, match="non-empty"):
        extractor.extract(np.array([[0]]), {})


def test_extract_rejects_invalid_class_id(extractor):
    with pytest.raises(ValueError, match="class ID"):
        extractor.extract(np.array([[0]]), {"0": "background"})


def test_extract_rejects_invalid_category_label(extractor):
    with pytest.raises(ValueError, match="category label"):
        extractor.extract(np.array([[0]]), {0: ""})


def test_extract_rejects_unknown_class_ids(extractor):
    with pytest.raises(ValueError, match="unknown class IDs"):
        extractor.extract(np.array([[0, 2]]), {0: "background", 1: "shirt"})


def test_extract_rejects_duplicate_labels(extractor):
    with pytest.raises(ValueError, match="unique"):
        extractor.extract(
            np.array([[0, 1]]),
            {0: "background", 1: "shirt", 2: "shirt"},
        )
