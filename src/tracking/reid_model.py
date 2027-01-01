from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import cv2
import numpy as np

from src.cuda_replay import CudaReplay

try:
    import torch
except ModuleNotFoundError:
    torch = None


@dataclass
class ReIDConfig:
    """
    Settings of the ReID feature extractor (OSNet, `torchreid` package).

    Args:
        model_name: Name of the OSNet variant in torchreid, e.g. "osnet_x1_0"
            (512-dim embedding, best accuracy) or "osnet_x0_25" (much faster).
        weights_path: Local path of a person-ReID checkpoint (for example a Market1501 or
            MSMT17 file from the torchreid Model Zoo). Required for real inference;
            no implicit downloads or ImageNet fallback. Weight files never belong in Git.
        device: "auto" (CUDA if available, otherwise CPU), "cpu" or "cuda" / "cuda:N".
        input_height: Height the crop is resized to. 256 is the standard ReID size.
        input_width: Width the crop is resized to. 128 is the standard ReID size.
        mean: Per-channel mean (RGB order) used by the weights. ImageNet values by default.
        std: Per-channel std (RGB order) used by the weights. ImageNet values by default.

    The defaults match what torchreid uses to train and test OSNet (256x128, ImageNet
    normalization). The model copies these values when it is built, so changing the config
    object afterwards has no effect on an existing ``ReIDModel``.
    """

    model_name: str = "osnet_x1_0"
    weights_path: str | None = None
    device: str = "auto"
    input_height: int = 256
    input_width: int = 128
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _validate(config: ReIDConfig) -> None:
    """Check config values; raise ValueError for the first bad one."""
    if not isinstance(config.model_name, str) or not config.model_name.strip():
        raise ValueError(f"model_name must be a non-empty string, got {config.model_name!r}")

    if config.weights_path is not None and not isinstance(config.weights_path, (str, Path)):
        raise ValueError(f"weights_path must be a path or None, got {config.weights_path!r}")

    device = config.device
    if not isinstance(device, str) or not (
        device in ("auto", "cpu") or device == "cuda" or device.startswith("cuda:")
    ):
        raise ValueError(f"device must be 'auto', 'cpu' or 'cuda[:N]', got {device!r}")

    for name in ("input_height", "input_width"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")

    for name in ("mean", "std"):
        values = getattr(config, name)
        if not isinstance(values, (tuple, list)) or len(values) != 3:
            raise ValueError(f"{name} must contain exactly 3 numbers (R, G, B), got {values!r}")
        for v in values:
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
                raise ValueError(f"{name} must contain finite numbers, got {values!r}")

    if any(v <= 0 for v in config.std):
        raise ValueError(f"std values must be > 0, got {config.std!r}")


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device={name!r} was requested but CUDA is not available")
    return torch.device(name)


def _load_osnet(config: ReIDConfig) -> torch.nn.Module:
    """Build OSNet with torchreid (and load the weights). Called once per ReIDModel."""
    if config.weights_path is None or not Path(config.weights_path).is_file():
        raise FileNotFoundError(f"ReID weights not found: {config.weights_path}")

    try:
        import torchreid  # heavy import, kept lazy so unit tests never need it
    except ImportError as exc:
        raise ImportError(
            "torchreid is required for the real OSNet model but is not installed. "
            "Install the documented inference extra while preserving the local PyTorch wheels."
        ) from exc

    # The classifier is unused in eval mode and may differ between training datasets.
    # Every feature tensor must match; never silently retain random backbone weights.
    model = torchreid.models.build_model(
        name=config.model_name,
        num_classes=1000,
        loss="softmax",
        pretrained=False,
    )
    checkpoint = torch.load(config.weights_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("OSNet checkpoint must contain a state dictionary")
    state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state, dict):
        raise ValueError("OSNet checkpoint must contain a state dictionary")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    expected = model.state_dict()
    features = {key for key in expected if not key.startswith("classifier.")}
    if any(
        key not in state
        or not isinstance(state[key], torch.Tensor)
        or state[key].shape != expected[key].shape
        or not torch.isfinite(state[key]).all()
        for key in features
    ):
        raise ValueError("OSNet checkpoint has missing, incompatible or non-finite feature weights")
    model.load_state_dict({key: state[key] for key in features}, strict=False)
    return model


class ReIDModel:
    """
    Turns a person crop into an L2-normalized appearance embedding (OSNet).

    Pipeline per crop: validate -> BGR to RGB -> resize -> scale to [0, 1] -> normalize with
    mean/std -> network (eval mode, no gradients) -> L2 normalization.

    The network is built and its weights are loaded ONCE, in ``__init__``.
    """

    def __init__(
        self, config: ReIDConfig | None = None, backbone: torch.nn.Module | None = None
    ) -> None:
        """
        Args:
            config: Extractor settings. If None, default values are used.
            backbone: A ready network that maps a (N, 3, H, W) float tensor to (N, D)
                embeddings. Meant for unit tests (a tiny fake network, no weights to
                download). If None, OSNet is built from the config.

        Raises:
            ValueError: If a config value is invalid.
            FileNotFoundError: If `config.weights_path` does not exist.
            ImportError: If torchreid is needed but not installed.
        """
        if torch is None:
            raise ImportError("ReID inference requires the documented local PyTorch installation")
        self._config = config or ReIDConfig()
        _validate(self._config)
        c = self._config

        self._device = _resolve_device(c.device)
        net = backbone if backbone is not None else _load_osnet(c)
        self._net = net.to(self._device).eval()
        self._graph: CudaReplay | None = None
        self._can_capture = (
            backbone is None and self._device.type == "cuda" and c.model_name == "osnet_x1_0"
        )
        for param in self._net.parameters():
            param.requires_grad_(False)

        # Copy what extract() needs, so later changes of the config object do nothing.
        self._size = (int(c.input_width), int(c.input_height))  # cv2.resize wants (w, h)
        self._mean = torch.tensor(c.mean, dtype=torch.float32, device=self._device).view(1, 3, 1, 1)
        self._std = torch.tensor(c.std, dtype=torch.float32, device=self._device).view(1, 3, 1, 1)

    def warmup(self) -> None:
        """Exercise preprocessing and inference on an artificial crop."""
        width, height = self._size
        sample = np.full((height, width, 3), 127, dtype=np.uint8)
        self.extract(sample)
        if self._can_capture:
            self._graph = CudaReplay.prepare(self._preprocess(sample), self._net)

    def release_session(self) -> None:
        """Clear the graph's last appearance input and embedding between sessions."""
        if self._graph is not None:
            self._graph.clear()

    def runtime_info(self) -> dict:
        """Return the actual network parameter device and dtype."""
        parameter = next(self._net.parameters(), None)
        return {
            "cuda_graph": self._graph is not None,
            "device": str(parameter.device) if parameter is not None else None,
            "dtype": str(parameter.dtype) if parameter is not None else None,
        }

    def _preprocess(self, person_image: np.ndarray) -> torch.Tensor:
        """BGR uint8 H x W x 3 crop -> normalized (1, 3, H', W') float tensor (RGB)."""
        if (
            not isinstance(person_image, np.ndarray)
            or person_image.dtype != np.uint8
            or person_image.ndim != 3
            or person_image.shape[2] != 3
            or person_image.size == 0
        ):
            got = (
                f"dtype={person_image.dtype}, shape={person_image.shape}"
                if isinstance(person_image, np.ndarray)
                else type(person_image).__name__
            )
            raise ValueError(
                f"person_image must be a non-empty uint8 BGR array (H, W, 3), got {got}"
            )

        rgb = cv2.cvtColor(person_image, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, self._size, interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(rgb).to(self._device).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.float().div_(255.0)
        return (tensor - self._mean) / self._std

    def extract(self, person_image: np.ndarray) -> np.ndarray:
        """
        Compute the embedding of one person crop.

        Args:
            person_image: BGR crop, uint8, shape (H, W, 3). It is not modified.

        Returns:
            A 1-D float32 array with L2 norm 1 (so cosine similarity is a plain dot product).

        Raises:
            ValueError: If the image is invalid, or the network returned a non-finite,
                zero or wrongly shaped output.
        """
        batch = self._preprocess(person_image)

        with torch.inference_mode():
            if self._graph is not None and self._graph.matches(batch):
                try:
                    output = self._graph(batch)
                except RuntimeError:
                    self._graph = None
                    output = self._net(batch)
            else:
                output = self._net(batch)

        if not isinstance(output, torch.Tensor) or output.ndim != 2 or output.shape[0] != 1:
            raise ValueError("the ReID network must return a tensor of shape (1, D)")

        vector = output[0].detach().cpu().numpy().astype(np.float64)
        if not np.all(np.isfinite(vector)):
            raise ValueError("the ReID network returned a non-finite embedding")
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm < 1e-12:
            raise ValueError("the ReID network returned a zero embedding")

        return (vector / norm).astype(np.float32)
