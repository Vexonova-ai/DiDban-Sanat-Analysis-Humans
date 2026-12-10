
"""Unit tests for the FashionModel class."""

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from src.core.exceptions import InvalidFrameError, ModelLoadError, PipelineError
from src.core.schemas import ConfirmedPerson
from src.fashion.fashion_model import FashionModel


def create_person(image: np.ndarray | None = None) -> ConfirmedPerson:
    """Create a sample confirmed person for testing."""
    if image is None:
        image = np.zeros((4, 4, 3), dtype=np.uint8)

    return ConfirmedPerson(
        person_id=10,
        frame_id=25,
        timestamp=1.5,
        confirmed_frames=5,
        bbox=(0, 0, 4, 4),
        image=image,
    )


def create_logits(class_map: np.ndarray) -> np.ndarray:
    """Create fake segmentation logits from a class map."""
    logits = np.zeros(
        (1, 3, class_map.shape[0], class_map.shape[1]),
        dtype=np.float32,
    )

    for class_id in range(3):
        logits[0, class_id] = (class_map == class_id).astype(np.float32)

    return logits


class FakeModel:
    """Provide a lightweight model for testing."""

    def __init__(self, logits: np.ndarray) -> None:
        self.logits = logits
        self.eval_called = False
        self.call_count = 0
        self.device = None
        self.config = SimpleNamespace(
            id2label={
                0: "Background",
                1: "Upper-clothes",
                2: "Pants",
            }
        )

    def to(self, device: str) -> "FakeModel":
        self.device = device
        return self

    def eval(self) -> None:
        self.eval_called = True

    def __call__(self, **inputs: object) -> object:
        self.call_count += 1
        return SimpleNamespace(logits=self.logits)


class FakeProcessor:
    """Provide a lightweight processor for testing."""

    def __init__(self) -> None:
        self.received_image = None

    def __call__(
        self,
        images: np.ndarray,
        return_tensors: str,
    ) -> dict[str, object]:
        self.received_image = images
        assert return_tensors == "pt"
        return {"pixel_values": object()}


def install_fake_torch(
    monkeypatch: pytest.MonkeyPatch,
    wrong_size: bool = False,
) -> None:
    """Install fake PyTorch modules for inference tests."""
    torch = ModuleType("torch")
    torch.__path__ = []
    torch.inference_mode = nullcontext
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.argmax = lambda values, dim: np.argmax(values, axis=dim)

    nn = ModuleType("torch.nn")
    nn.__path__ = []

    functional = ModuleType("torch.nn.functional")

    def interpolate(
        values: np.ndarray,
        size: tuple[int, int],
        mode: str,
        align_corners: bool,
    ) -> np.ndarray:
        assert mode == "bilinear"
        assert align_corners is False

        if wrong_size:
            return values[:, :, :2, :2]

        assert values.shape[-2:] == size
        return values

    functional.interpolate = interpolate
    nn.functional = functional
    torch.nn = nn

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional)


def create_model() -> tuple[FashionModel, FakeModel, FakeProcessor]:
    """Create a FashionModel with fake dependencies."""
    class_map = np.array(
        [
            [0, 1, 1, 0],
            [0, 1, 1, 0],
            [2, 2, 0, 0],
            [2, 2, 0, 0],
        ],
        dtype=np.int64,
    )

    fake_model = FakeModel(create_logits(class_map))
    fake_processor = FakeProcessor()

    fashion_model = FashionModel(
        model=fake_model,
        processor=fake_processor,
    )

    return fashion_model, fake_model, fake_processor


def test_fashion_model_initialization() -> None:
    """Test initialization without loading model dependencies."""
    fashion_model = FashionModel()

    assert fashion_model.model is None
    assert fashion_model.processor is None
    assert fashion_model.id2label == {}
    assert fashion_model.device is None
    assert isinstance(fashion_model.mask_extractor, object)
    assert isinstance(fashion_model.attribute_extractor, object)


def test_fashion_model_rejects_partial_dependencies() -> None:
    """Test that model and processor must be provided together."""
    with pytest.raises(ValueError, match="provided together"):
        FashionModel(model=FakeModel(np.zeros((1, 3, 4, 4))))


def test_predict_generates_masks_and_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test inference and extraction of masks and attributes."""
    install_fake_torch(monkeypatch)
    fashion_model, fake_model, fake_processor = create_model()

    person = create_person()
    result = fashion_model.predict(person)

    assert result.person_id == person.person_id
    assert result.frame_id == person.frame_id

    assert set(result.masks) == {"Upper-clothes", "Pants"}

    assert result.masks["Upper-clothes"].dtype == np.bool_
    assert result.masks["Pants"].dtype == np.bool_

    assert result.masks["Upper-clothes"].sum() == 4
    assert result.masks["Pants"].sum() == 4

    assert result.attributes["Upper-clothes_present"] is True
    assert result.attributes["Upper-clothes_coverage"] == 0.25
    assert result.attributes["Pants_present"] is True
    assert result.attributes["Pants_coverage"] == 0.25

    assert fake_model.eval_called
    assert fake_model.call_count == 1
    assert fake_model.device == "cpu"
    assert fashion_model.device == "cpu"

    assert np.array_equal(
        fake_processor.received_image,
        person.image[:, :, ::-1],
    )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((4, 4), dtype=np.uint8),
        np.zeros((4, 4, 4), dtype=np.uint8),
        np.zeros((4, 4, 3), dtype=np.float32),
        np.empty((0, 4, 3), dtype=np.uint8),
    ],
)
def test_predict_rejects_invalid_images(image: np.ndarray) -> None:
    """Test rejection of invalid person crops."""
    fashion_model = FashionModel()

    with pytest.raises(InvalidFrameError):
        fashion_model.predict(create_person(image))


def test_predict_raises_error_without_model_dependencies() -> None:
    """Test prediction when PyTorch is unavailable."""
    fashion_model = FashionModel()

    with pytest.raises(ModelLoadError):
        fashion_model.predict(create_person())


def test_predict_rejects_wrong_segmentation_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test rejection of an incorrectly sized segmentation map."""
    install_fake_torch(monkeypatch, wrong_size=True)
    fashion_model, _, _ = create_model()

    with pytest.raises(PipelineError):
        fashion_model.predict(create_person())


def test_predict_rejects_missing_label_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test rejection when model configuration has no label mapping."""
    install_fake_torch(monkeypatch)

    fashion_model, fake_model, _ = create_model()
    fake_model.config.id2label = {}

    with pytest.raises(ModelLoadError):
        fashion_model.predict(create_person())
