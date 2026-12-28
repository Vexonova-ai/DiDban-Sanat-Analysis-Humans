"""Additional acceptance tests for the supplied fashion guide."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.fashion.attribute_extractor import AttributeExtractor
from src.fashion.mask_extractor import MaskExtractor


def test_present_masks_are_disjoint_and_omit_absent_labels() -> None:
    labels = np.array([[0, 1, 1], [2, 0, 2]], dtype=np.int64)
    masks = MaskExtractor().extract(labels, {0: "Background", 1: "Shirt", 2: "Pants", 3: "Hat"})
    assert set(masks) == {"Shirt", "Pants"}
    assert not (masks["Shirt"] & masks["Pants"]).any()
    assert all(mask.dtype == np.bool_ and mask.shape == labels.shape for mask in masks.values())


@pytest.mark.parametrize(
    ("bgr", "name"),
    [
        ((0, 0, 255), "red"),
        ((255, 0, 0), "blue"),
        ((0, 255, 0), "green"),
        ((0, 0, 0), "black"),
        ((255, 255, 255), "white"),
        ((100, 100, 100), "gray"),
        ((0, 128, 255), "orange"),
        ((0, 100, 130), "brown"),
        ((255, 0, 255), "pink"),
    ],
)
def test_color_uses_only_masked_bgr_pixels(bgr: tuple, name: str) -> None:
    image = np.full((20, 20, 3), 255, dtype=np.uint8)
    image[:5, :5] = bgr
    mask = np.zeros((20, 20), dtype=bool)
    mask[:5, :5] = True
    attrs = AttributeExtractor(colors=True).extract(image, {"Shirt": mask})
    assert attrs["Shirt_color"] == name
    assert attrs["Shirt_coverage"] == 25 / 400


def test_small_color_region_is_unknown() -> None:
    attrs = AttributeExtractor(colors=True).extract(
        np.zeros((2, 2, 3), dtype=np.uint8), {"Shirt": np.ones((2, 2), dtype=bool)}
    )
    assert attrs["Shirt_color"] == "unknown"


def test_color_votes_use_dominant_garment_pixels_and_exclude_body_regions():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[:6] = (255, 0, 0)
    image[6:8] = (0, 0, 255)
    image[8:] = (0, 255, 255)
    shirt = np.zeros((10, 10), dtype=bool)
    shirt[:8] = True
    result = AttributeExtractor(colors=True).extract(image, {"Shirt": shirt, "Face": ~shirt})
    assert result["Shirt_color"] == "blue" and result["Shirt_coverage"] == 0.8
    assert result["Face_coverage"] == 0.2 and "Face_color" not in result


@pytest.mark.parametrize("count", [0, -1, True, 2.5])
def test_minimum_color_pixel_validation(count: object) -> None:
    with pytest.raises(ValueError, match="min_pixels"):
        AttributeExtractor(min_pixels=count)


def test_absent_categories_survive_storage_boundary(tmp_path: Path) -> None:
    from src.core.schemas import FashionResult
    from src.storage.mask_storage import MaskStorage
    from src.storage.repository import DataStorage

    masks = MaskExtractor().extract(np.zeros((4, 4), dtype=int), {0: "Background", 1: "Shirt"})
    attrs = AttributeExtractor().extract(np.zeros((4, 4, 3), dtype=np.uint8), masks)
    store = DataStorage(tmp_path, MaskStorage(tmp_path))
    store.save(FashionResult(1, 14, masks, attrs))
    record = json.loads(store.path.read_text())
    assert record["paths"] == {} and record["attributes"] == {}
    assert record["person_id"] == 1 and record["frame_id"] == 14


def test_negative_model_label_id_rejected() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        MaskExtractor().extract(np.array([[-1]]), {-1: "invalid"})
