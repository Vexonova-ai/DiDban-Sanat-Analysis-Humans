import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="requires the local inference environment")
from torch import nn  # noqa: E402

from src.tracking import reid_model  # noqa: E402
from src.tracking.reid_model import ReIDConfig, ReIDModel  # noqa: E402


def small_config(**overrides) -> ReIDConfig:
    """Tiny input size and identity normalization, so tests are fast and easy to reason about."""
    values = {
        "device": "cpu",
        "input_height": 32,
        "input_width": 16,
        "mean": (0.0, 0.0, 0.0),
        "std": (1.0, 1.0, 1.0),
    }
    values.update(overrides)
    return ReIDConfig(**values)


class ChannelMean(nn.Module):
    """Fake network: embedding = mean of each (R, G, B) channel of the input."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3))


class Recorder(nn.Module):
    """Fake network that remembers how it was called."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(1, 1)
        self.calls: list[dict] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls.append(
            {
                "shape": tuple(x.shape),
                "dtype": x.dtype,
                "training": self.training,
                "inference_mode": torch.is_inference_mode_enabled(),
            }
        )
        return torch.ones(x.shape[0], 4)


class Constant(nn.Module):
    def __init__(self, value) -> None:
        super().__init__()
        self.value = value

    def forward(self, x):
        return self.value


def bgr_image(b: int, g: int, r: int, h: int = 40, w: int = 20) -> np.ndarray:
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[..., 0], image[..., 1], image[..., 2] = b, g, r
    return image


# ---------------------------------------------------------------- output contract


def test_output_is_a_finite_unit_vector():
    model = ReIDModel(small_config(), backbone=ChannelMean())
    rng = np.random.default_rng(0)
    image = rng.integers(1, 255, size=(80, 30, 3), dtype=np.uint8)

    embedding = model.extract(image)

    assert isinstance(embedding, np.ndarray)
    assert embedding.dtype == np.float32
    assert embedding.shape == (3,)
    assert np.all(np.isfinite(embedding))
    assert np.linalg.norm(embedding) == pytest.approx(1.0, abs=1e-6)


def test_same_input_gives_same_output_and_input_is_not_modified():
    model = ReIDModel(small_config(), backbone=ChannelMean())
    image = np.random.default_rng(1).integers(1, 255, size=(60, 25, 3), dtype=np.uint8)
    before = image.copy()

    first = model.extract(image)
    second = model.extract(image)

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(image, before)


def test_non_contiguous_crop_is_accepted():
    model = ReIDModel(small_config(), backbone=ChannelMean())
    big = np.random.default_rng(2).integers(1, 255, size=(100, 60, 3), dtype=np.uint8)
    crop = big[10:70, 5:35]  # a view, not contiguous
    assert not crop.flags["C_CONTIGUOUS"]
    assert model.extract(crop).shape == (3,)


# ---------------------------------------------------------------- preprocessing


def test_bgr_is_converted_to_rgb():
    model = ReIDModel(small_config(), backbone=ChannelMean())

    blue = model.extract(bgr_image(b=255, g=0, r=0))  # pure blue in BGR
    red = model.extract(bgr_image(b=0, g=0, r=255))

    # the fake network returns (R, G, B) channel means
    np.testing.assert_allclose(blue, [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(red, [1, 0, 0], atol=1e-6)


def test_mean_and_std_are_applied():
    config = small_config(mean=(0.5, 0.0, 0.0), std=(0.5, 1.0, 1.0))
    model = ReIDModel(config, backbone=ChannelMean())
    # white image: R channel = (1 - 0.5) / 0.5 = 1, G = 1, B = 1  -> equal components
    out = model.extract(bgr_image(255, 255, 255))
    np.testing.assert_allclose(out, np.full(3, 1 / np.sqrt(3)), atol=1e-6)
    # black image: R = (0 - 0.5) / 0.5 = -1, G = B = 0
    out = model.extract(bgr_image(0, 0, 0))
    np.testing.assert_allclose(out, [-1, 0, 0], atol=1e-6)


@pytest.mark.parametrize("shape", [(1, 1), (7, 3), (400, 200), (30, 500)])
def test_any_crop_size_is_resized_to_the_network_input_size(shape):
    net = Recorder()
    model = ReIDModel(small_config(), backbone=net)
    model.extract(np.full((*shape, 3), 100, dtype=np.uint8))
    assert net.calls[-1]["shape"] == (1, 3, 32, 16)
    assert net.calls[-1]["dtype"] == torch.float32


# ---------------------------------------------------------------- inference behaviour


def test_network_runs_in_eval_and_inference_mode_without_gradients():
    net = Recorder()
    assert net.training  # a fresh nn.Module starts in training mode
    model = ReIDModel(small_config(), backbone=net)
    model.extract(bgr_image(10, 20, 30))

    assert net.calls[0]["training"] is False
    assert net.calls[0]["inference_mode"] is True
    assert all(not p.requires_grad for p in net.parameters())


def test_weights_are_loaded_only_once(monkeypatch):
    calls = []

    def fake_loader(config):
        calls.append(config)
        return ChannelMean()

    monkeypatch.setattr(reid_model, "_load_osnet", fake_loader)
    model = ReIDModel(small_config())
    for _ in range(3):
        model.extract(bgr_image(1, 2, 3))

    assert len(calls) == 1


def test_changing_the_config_after_build_has_no_effect():
    config = small_config()
    net = Recorder()
    model = ReIDModel(config, backbone=net)
    config.input_height = 64
    model.extract(bgr_image(1, 2, 3))
    assert net.calls[0]["shape"] == (1, 3, 32, 16)


# ---------------------------------------------------------------- invalid input / output


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(np.zeros((10, 10), dtype=np.uint8), id="2d"),
        pytest.param(np.zeros((10, 10, 4), dtype=np.uint8), id="4-channels"),
        pytest.param(np.zeros((10, 10, 3), dtype=np.float32), id="float"),
        pytest.param(np.zeros((0, 10, 3), dtype=np.uint8), id="empty-h"),
        pytest.param(np.zeros((10, 0, 3), dtype=np.uint8), id="empty-w"),
        pytest.param([[[0, 0, 0]]], id="list"),
        pytest.param(None, id="none"),
    ],
)
def test_invalid_images_are_rejected(bad):
    model = ReIDModel(small_config(), backbone=ChannelMean())
    with pytest.raises(ValueError):
        model.extract(bad)


@pytest.mark.parametrize(
    "output",
    [
        pytest.param(torch.tensor([[float("nan"), 1.0, 0.0]]), id="nan"),
        pytest.param(torch.tensor([[float("inf"), 1.0, 0.0]]), id="inf"),
        pytest.param(torch.zeros(1, 3), id="zero-vector"),
        pytest.param(torch.ones(2, 3), id="batch-of-two"),
        pytest.param(torch.ones(3), id="1d"),
        pytest.param((torch.ones(1, 3),), id="tuple"),
    ],
)
def test_bad_network_output_is_rejected(output):
    model = ReIDModel(small_config(), backbone=Constant(output))
    with pytest.raises(ValueError):
        model.extract(bgr_image(1, 2, 3))


# ---------------------------------------------------------------- config / loading


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_name": ""},
        {"model_name": None},
        {"device": "tpu"},
        {"device": "cudaa"},
        {"input_height": 0},
        {"input_width": -1},
        {"input_height": True},
        {"input_width": 16.5},
        {"mean": (0.5, 0.5)},
        {"mean": (0.5, 0.5, float("nan"))},
        {"std": (1.0, 0.0, 1.0)},
        {"weights_path": 123},
    ],
)
def test_invalid_config_is_rejected(overrides):
    with pytest.raises(ValueError):
        ReIDModel(small_config(**overrides), backbone=ChannelMean())


def test_missing_weights_file_is_reported():
    with pytest.raises(FileNotFoundError):
        ReIDModel(small_config(weights_path="does/not/exist.pth"))


def test_missing_checkpoint_never_triggers_a_download():
    with pytest.raises(FileNotFoundError):
        ReIDModel(small_config())


@pytest.mark.parametrize("invalid", [False, True])
def test_checkpoint_requires_complete_feature_weights(tmp_path, monkeypatch, invalid):
    net = Recorder()
    checkpoint = {"module." + key: value for key, value in net.state_dict().items()}
    if invalid:
        checkpoint.pop("module.layer.weight")
    path = tmp_path / "weights.pth"
    torch.save({"state_dict": checkpoint}, path)
    calls = []

    def build(**kwargs):
        calls.append(kwargs)
        return Recorder()

    monkeypatch.setitem(
        sys.modules, "torchreid", SimpleNamespace(models=SimpleNamespace(build_model=build))
    )
    if invalid:
        with pytest.raises(ValueError, match="feature weights"):
            ReIDModel(small_config(weights_path=str(path)))
    else:
        model = ReIDModel(small_config(weights_path=str(path)))
        torch.testing.assert_close(model._net.layer.weight, net.layer.weight)
    assert calls[0]["pretrained"] is False


def test_missing_torchreid_gives_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torchreid", None)  # makes `import torchreid` fail
    weights = tmp_path / "model.pth"
    weights.touch()
    with pytest.raises(ImportError, match="torchreid"):
        ReIDModel(small_config(weights_path=str(weights)))


# ---------------------------------------------------------------- real model (opt-in)


@pytest.mark.skipif(
    not os.environ.get("REID_WEIGHTS_PATH"),
    reason="needs a local weights file: set REID_WEIGHTS_PATH",
)
def test_real_osnet_smoke():
    try:
        import torchreid  # noqa: F401
    except ImportError:  # not installed, or installed without its undeclared dependencies
        pytest.skip("torchreid cannot be imported in this environment")

    config = ReIDConfig(
        model_name=os.environ.get("REID_MODEL_NAME", "osnet_x1_0"),
        weights_path=os.environ["REID_WEIGHTS_PATH"],
        device="cpu",
    )
    model = ReIDModel(config)
    image = np.random.default_rng(0).integers(0, 255, size=(180, 70, 3), dtype=np.uint8)

    embedding = model.extract(image)

    assert embedding.ndim == 1 and embedding.size > 0
    assert np.all(np.isfinite(embedding))
    assert np.linalg.norm(embedding) == pytest.approx(1.0, abs=1e-5)
