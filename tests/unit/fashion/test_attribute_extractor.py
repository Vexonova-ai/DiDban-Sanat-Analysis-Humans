"""Tests for the AttributeExtractor class."""

import numpy as np
import pytest

from src.core.exceptions import InvalidFrameError
from src.fashion.attribute_extractor import AttributeExtractor


def create_image() -> np.ndarray:
    """Create a sample BGR image."""
    return np.zeros((4, 4, 3), dtype=np.uint8)


def test_extract_calculates_presence_and_coverage() -> None:
    """Test presence and coverage calculation."""
    image = create_image()
    masks = {
        "pants": np.array(
            [
                [True, True, False, False],
                [True, True, False, False],
                [False, False, False, False],
                [False, False, False, False],
            ],
            dtype=bool,
        )
    }

    attributes = AttributeExtractor().extract(image, masks)

    assert attributes["pants_present"] is True
    assert attributes["pants_coverage"] == 0.25


def test_extract_detects_absent_category() -> None:
    """Test a mask without positive pixels."""
    image = create_image()
    masks = {"hat": np.zeros((4, 4), dtype=bool)}

    attributes = AttributeExtractor().extract(image, masks)

    assert attributes["hat_present"] is False
    assert attributes["hat_coverage"] == 0.0


def test_zero_threshold_does_not_mark_empty_mask_as_present() -> None:
    """Test that an empty mask stays absent when the threshold is zero."""
    image = create_image()
    masks = {"hat": np.zeros((4, 4), dtype=bool)}

    attributes = AttributeExtractor(presence_threshold=0.0).extract(
        image,
        masks,
    )

    assert attributes["hat_present"] is False
    assert attributes["hat_coverage"] == 0.0


def test_extract_uses_custom_threshold() -> None:
    """Test custom presence threshold."""
    image = create_image()
    masks = {"shirt": np.array([[True, False], [False, False]])}

    image = np.zeros((2, 2, 3), dtype=np.uint8)
    attributes = AttributeExtractor(presence_threshold=0.5).extract(image, masks)

    assert attributes["shirt_present"] is False
    assert attributes["shirt_coverage"] == 0.25


def test_extract_accepts_empty_masks() -> None:
    """Test an image with no detected foreground categories."""
    attributes = AttributeExtractor().extract(create_image(), {})

    assert attributes == {}


@pytest.mark.parametrize("threshold", [-0.1, 1.1, True, "0.5"])
def test_rejects_invalid_threshold(threshold: object) -> None:
    """Test invalid presence thresholds."""
    with pytest.raises(ValueError):
        AttributeExtractor(presence_threshold=threshold)


def test_rejects_invalid_image() -> None:
    """Test rejection of invalid images."""
    with pytest.raises(InvalidFrameError):
        AttributeExtractor().extract(None, {})


def test_rejects_non_three_channel_image() -> None:
    """Test rejection of images without three channels."""
    image = np.zeros((4, 4), dtype=np.uint8)

    with pytest.raises(InvalidFrameError):
        AttributeExtractor().extract(image, {})


def test_rejects_non_uint8_image() -> None:
    """Test rejection of images with an unsupported data type."""
    image = np.zeros((4, 4, 3), dtype=np.float32)

    with pytest.raises(InvalidFrameError):
        AttributeExtractor().extract(image, {})


def test_rejects_non_dictionary_masks() -> None:
    """Test rejection of invalid mask containers."""
    with pytest.raises(InvalidFrameError):
        AttributeExtractor().extract(create_image(), None)


def test_rejects_non_numpy_mask() -> None:
    """Test rejection of masks that are not NumPy arrays."""
    with pytest.raises(InvalidFrameError):
        AttributeExtractor().extract(create_image(), {"pants": [[True, False]]})


def test_rejects_non_boolean_mask() -> None:
    """Test rejection of masks with non-Boolean data types."""
    mask = np.array([[0, 1]], dtype=np.uint8)
    image = np.zeros((1, 2, 3), dtype=np.uint8)

    with pytest.raises(InvalidFrameError):
        AttributeExtractor().extract(image, {"pants": mask})


def test_rejects_invalid_mask_dimensions() -> None:
    """Test rejection of masks that are not two-dimensional."""
    mask = np.zeros((2, 2, 2), dtype=bool)

    with pytest.raises(InvalidFrameError):
        AttributeExtractor().extract(create_image(), {"pants": mask})


def test_rejects_empty_mask_array() -> None:
    """Test rejection of masks without pixels."""
    mask = np.zeros((0, 2), dtype=bool)

    with pytest.raises(InvalidFrameError, match="Mask.*non-empty"):
        AttributeExtractor().extract(
            create_image(),
            {"pants": mask},
        )


def test_rejects_mask_with_wrong_image_size() -> None:
    """Test rejection of masks that do not match the image dimensions."""
    image = create_image()
    mask = np.zeros((2, 2), dtype=bool)

    with pytest.raises(InvalidFrameError, match="dimensions must match"):
        AttributeExtractor().extract(image, {"pants": mask})


def test_rejects_invalid_label() -> None:
    """Test rejection of empty mask labels."""
    with pytest.raises(InvalidFrameError):
        AttributeExtractor().extract(
            create_image(),
            {"": np.zeros((4, 4), dtype=bool)},
        )
