"""Unit tests for the FashionModel class."""

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.core.exceptions import InvalidFrameError, ModelLoadError, PipelineError
from src.core.schemas import ConfirmedPerson
from src.fashion.fashion_model import FashionModel


def create_person(
    image: np.ndarray | None = None,
) -> ConfirmedPerson:
    """Create a sample confirmed person for testing."""
    if image is None:
        image = np.zeros((4, 4, 3), dtype=np.uint8)

    height, width = image.shape[:2]

    return ConfirmedPerson(
        person_id=10,
        frame_id=25,
        timestamp=1.5,
        confirmed_frames=5,
        bbox=(0, 0, width, height),
        image=image,
    )


class FakeModel:
    """Provide a lightweight model for testing."""

    def __init__(
        self,
        logits: np.ndarray | None = None,
        fail_transfer: bool = False,
    ) -> None:
        self.logits = logits if logits is not None else np.zeros((1, 3, 2, 2), dtype=np.float32)
        self.config = SimpleNamespace(
            id2label={
                0: "Background",
                1: "Upper-clothes",
                2: "Pants",
            }
        )
        self.to_count = 0
        self.eval_count = 0
        self.call_count = 0
        self.device: str | None = None
        self.fail_transfer = fail_transfer

    def to(self, device: str) -> "FakeModel":
        self.to_count += 1
        if self.fail_transfer:
            raise RuntimeError("Device transfer failed")
        self.device = device
        return self

    def eval(self) -> "FakeModel":
        self.eval_count += 1
        return self

    def __call__(self, **inputs: Any) -> Any:
        self.call_count += 1
        return SimpleNamespace(logits=self.logits)


class FakeProcessor:
    """Provide a lightweight image processor for testing."""

    def __init__(self, fail: bool = False) -> None:
        self.received_image: np.ndarray | None = None
        self.call_count = 0
        self.fail = fail

    def __call__(
        self,
        images: np.ndarray,
        return_tensors: str,
    ) -> dict[str, object]:
        self.call_count += 1
        self.received_image = images

        if self.fail:
            raise RuntimeError("Processor failed")

        return {"pixel_values": object()}


def install_fake_torch(
    monkeypatch: pytest.MonkeyPatch,
    cuda_available: bool = False,
) -> None:
    """Install lightweight fake PyTorch modules."""
    torch = ModuleType("torch")
    torch.__path__ = []
    torch.inference_mode = nullcontext
    torch.cuda = SimpleNamespace(is_available=lambda: cuda_available)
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
        return values

    functional.interpolate = interpolate
    nn.functional = functional
    torch.nn = nn

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", nn)
    monkeypatch.setitem(
        sys.modules,
        "torch.nn.functional",
        functional,
    )


def create_logits() -> np.ndarray:
    """Create fake segmentation logits from a class map."""
    class_map = np.array(
        [
            [0, 1, 1, 0],
            [0, 1, 1, 0],
            [2, 2, 0, 0],
            [2, 2, 0, 0],
        ],
        dtype=np.int64,
    )

    logits = np.zeros((1, 3, 4, 4), dtype=np.float32)

    for class_id in range(3):
        logits[0, class_id] = class_map == class_id

    return logits


def create_model(
    device: str = "auto",
) -> tuple[FashionModel, FakeModel, FakeProcessor]:
    """Create a FashionModel with fake dependencies."""
    fake_model = FakeModel(create_logits())
    fake_processor = FakeProcessor()

    fashion_model = FashionModel(
        model=fake_model,
        processor=fake_processor,
        device=device,
    )

    return fashion_model, fake_model, fake_processor


def test_initialization_is_lazy() -> None:
    """Test that model dependencies are loaded lazily."""
    fashion_model = FashionModel()

    assert fashion_model.model is None
    assert fashion_model.processor is None
    assert fashion_model._prepared is False
    assert fashion_model.model_id == FashionModel.MODEL_ID


def test_initialization_rejects_partial_dependencies() -> None:
    """Test that model and processor must be provided together."""
    with pytest.raises(ValueError, match="provided together"):
        FashionModel(model=FakeModel())


def test_initialization_rejects_invalid_model_id() -> None:
    with pytest.raises(ValueError, match="model_id"):
        FashionModel(model_id=" ")


def test_initialization_accepts_custom_model_id() -> None:
    fashion_model = FashionModel(model_id="organization/custom-model")

    assert fashion_model.model_id == "organization/custom-model"


@pytest.mark.parametrize("device", ["auto", "cpu", "cuda"])
def test_initialization_accepts_supported_devices(
    device: str,
) -> None:
    assert FashionModel(device=device)._device_request == device


def test_initialization_rejects_invalid_device() -> None:
    with pytest.raises(ValueError, match="device"):
        FashionModel(device="tpu")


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

    assert set(result.masks) == {
        "Upper-clothes",
        "Pants",
    }

    assert result.masks["Upper-clothes"].dtype == np.bool_

    assert result.masks["Upper-clothes"].sum() == 4
    assert result.masks["Pants"].sum() == 4

    assert result.attributes["Upper-clothes_present"] is True
    assert result.attributes["Pants_present"] is True

    # Verify exact coverage: 4 pixels out of 16.
    assert result.attributes["Upper-clothes_coverage"] == 0.25
    assert result.attributes["Pants_coverage"] == 0.25

    assert fake_model.to_count == 1
    assert fake_model.eval_count == 1
    assert fake_model.call_count == 1
    assert fake_model.device == "cpu"

    assert fake_processor.received_image is not None
    assert fake_processor.received_image.shape == person.image.shape


def test_bgr_image_is_converted_to_rgb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that BGR channels are correctly converted to RGB."""
    install_fake_torch(monkeypatch)
    fashion_model, _, processor = create_model()

    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :] = [10, 50, 200]

    fashion_model.predict(create_person(image))

    assert processor.received_image is not None

    np.testing.assert_array_equal(
        processor.received_image[0, 0],
        np.array([200, 50, 10], dtype=np.uint8),
    )


def test_repeated_predictions_prepare_model_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that model.to() and model.eval() run only once."""
    install_fake_torch(monkeypatch)
    fashion_model, model, processor = create_model()

    fashion_model.predict(create_person())
    fashion_model.predict(create_person())

    assert model.to_count == 1
    assert model.eval_count == 1
    assert model.call_count == 2
    assert processor.call_count == 2


@pytest.mark.parametrize(
    ("device", "cuda_available", "expected"),
    [
        ("auto", False, "cpu"),
        ("auto", True, "cuda"),
        ("cpu", True, "cpu"),
        ("cuda", True, "cuda"),
    ],
)
def test_device_selection(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    cuda_available: bool,
    expected: str,
) -> None:
    """Test automatic and explicit device selection."""
    install_fake_torch(monkeypatch, cuda_available)

    fashion_model, model, _ = create_model(device)

    fashion_model.predict(create_person())

    assert model.device == expected


def test_cuda_unavailable_raises_model_load_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_torch(monkeypatch, cuda_available=False)

    fashion_model, _, _ = create_model(device="cuda")

    with pytest.raises(ModelLoadError, match="CUDA"):
        fashion_model.predict(create_person())


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((4, 4), dtype=np.uint8),
        np.zeros((4, 4, 4), dtype=np.uint8),
        np.zeros((4, 4, 3), dtype=np.float32),
        np.empty((0, 4, 3), dtype=np.uint8),
    ],
)
def test_predict_rejects_invalid_images(
    image: np.ndarray,
) -> None:
    """Test rejection of invalid person crops."""
    with pytest.raises(InvalidFrameError):
        FashionModel().predict(create_person(image))


def test_predict_without_torch_raises_model_load_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)

    with pytest.raises(ModelLoadError):
        FashionModel().predict(create_person())


def test_missing_label_mapping_raises_model_load_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_torch(monkeypatch)

    fashion_model, model, _ = create_model()
    model.config.id2label = {}

    with pytest.raises(ModelLoadError, match="id2label"):
        fashion_model.predict(create_person())


@pytest.mark.parametrize(
    "mapping",
    [
        {1.5: "Upper-clothes"},
        {True: "Upper-clothes"},
        {1: "Upper-clothes", "1": "Pants"},
    ],
)
def test_invalid_class_ids_raise_model_load_error(
    monkeypatch: pytest.MonkeyPatch,
    mapping: dict,
) -> None:
    install_fake_torch(monkeypatch)

    fashion_model, model, _ = create_model()
    model.config.id2label = mapping

    with pytest.raises(ModelLoadError):
        fashion_model.predict(create_person())


def test_missing_eval_method_raises_model_load_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_torch(monkeypatch)

    fashion_model, model, _ = create_model()
    model.eval = None

    with pytest.raises(ModelLoadError, match="evaluation mode"):
        fashion_model.predict(create_person())


def test_initialization_can_retry_after_transfer_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test retry after model device transfer fails."""
    install_fake_torch(monkeypatch)

    model = FakeModel(
        create_logits(),
        fail_transfer=True,
    )
    processor = FakeProcessor()

    fashion_model = FashionModel(
        model=model,
        processor=processor,
    )

    with pytest.raises(ModelLoadError):
        fashion_model.predict(create_person())

    assert fashion_model._prepared is False
    assert fashion_model.model is None
    assert fashion_model.processor is None

    model.fail_transfer = False
    fashion_model.predict(create_person())

    assert fashion_model._prepared is True
    assert model.to_count == 2
    assert model.eval_count == 1


def test_processor_failure_does_not_corrupt_initialized_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_torch(monkeypatch)

    model = FakeModel(create_logits())
    processor = FakeProcessor(fail=True)

    fashion_model = FashionModel(
        model=model,
        processor=processor,
    )

    with pytest.raises(PipelineError):
        fashion_model.predict(create_person())

    assert fashion_model._prepared is True
    assert model.to_count == 1
    assert model.eval_count == 1


def test_processor_loading_failure_raises_model_load_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_torch(monkeypatch)

    transformers = ModuleType("transformers")

    class FakeAutoImageProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str, *, use_fast: bool) -> None:
            assert use_fast is False
            raise RuntimeError("Processor loading failed")

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, model_id: str) -> FakeModel:
            return FakeModel()

    transformers.AutoImageProcessor = FakeAutoImageProcessor
    transformers.AutoModelForSemanticSegmentation = FakeAutoModel

    monkeypatch.setitem(sys.modules, "transformers", transformers)

    fashion_model = FashionModel()

    with pytest.raises(ModelLoadError, match="initialize"):
        fashion_model.predict(create_person())

    assert fashion_model._prepared is False
    assert fashion_model.model is None


def test_model_loading_failure_raises_model_load_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_torch(monkeypatch)

    transformers = ModuleType("transformers")

    class FakeAutoImageProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str, *, use_fast: bool) -> FakeProcessor:
            assert use_fast is False
            return FakeProcessor()

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, model_id: str) -> None:
            raise RuntimeError("Model loading failed")

    transformers.AutoImageProcessor = FakeAutoImageProcessor
    transformers.AutoModelForSemanticSegmentation = FakeAutoModel

    monkeypatch.setitem(sys.modules, "transformers", transformers)

    fashion_model = FashionModel()

    with pytest.raises(ModelLoadError, match="initialize"):
        fashion_model.predict(create_person())

    assert fashion_model._prepared is False
    assert fashion_model.model is None


def test_real_torch_resizes_logits_inside_fashion_prediction() -> None:
    """Test real PyTorch interpolation when PyTorch is installed."""
    torch = pytest.importorskip("torch")

    image = np.zeros((8, 6, 3), dtype=np.uint8)

    logits = torch.zeros(
        (1, 3, 2, 2),
        dtype=torch.float32,
    )
    logits[:, 1, :, :] = 5.0

    class TorchProcessor:
        def __call__(
            self,
            images: np.ndarray,
            return_tensors: str,
        ) -> dict[str, object]:
            return {
                "pixel_values": torch.zeros(
                    (1, 3, 8, 6),
                    dtype=torch.float32,
                )
            }

    class TorchModel:
        config = SimpleNamespace(
            id2label={
                0: "Background",
                1: "Upper-clothes",
                2: "Pants",
            }
        )

        def to(self, device: str) -> "TorchModel":
            return self

        def eval(self) -> "TorchModel":
            return self

        def __call__(self, **inputs: Any) -> Any:
            return SimpleNamespace(logits=logits)

    fashion_model = FashionModel(
        model=TorchModel(),
        processor=TorchProcessor(),
        device="cpu",
    )

    result = fashion_model.predict(create_person(image))

    assert result.masks["Upper-clothes"].shape == (8, 6)
    assert "Pants" not in result.masks

    assert result.masks["Upper-clothes"].dtype == np.bool_

    assert result.masks["Upper-clothes"].all()


@pytest.mark.parametrize("shape", [(2, 3, 4, 4), (1, 2, 4, 4), (1, 3, 0, 4)])
def test_invalid_logit_dimensions(monkeypatch: pytest.MonkeyPatch, shape: tuple) -> None:
    install_fake_torch(monkeypatch)
    model = FashionModel(model=FakeModel(np.zeros(shape)), processor=FakeProcessor())
    with pytest.raises(PipelineError, match="inconsistent"):
        model.predict(create_person())


def test_nonfinite_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_torch(monkeypatch)
    model = FashionModel(model=FakeModel(np.full((1, 3, 4, 4), np.nan)), processor=FakeProcessor())
    with pytest.raises(PipelineError, match="non-finite"):
        model.predict(create_person())
