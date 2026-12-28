"""Run human parsing inference using a pretrained SegFormer model."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from src.core.exceptions import InvalidFrameError, ModelLoadError, PipelineError
from src.core.interfaces import IFashionModel
from src.core.schemas import ConfirmedPerson, FashionResult
from src.fashion.attribute_extractor import AttributeExtractor
from src.fashion.mask_extractor import MaskExtractor


class FashionModel(IFashionModel):
    """Perform clothing segmentation on confirmed person crops."""

    MODEL_ID = "mattmdjaga/segformer_b2_clothes"

    def __init__(
        self,
        model: Any = None,
        processor: Any = None,
        device: str | None = "auto",
        model_id: str = MODEL_ID,
        *,
        attributes: AttributeExtractor | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Configure lazy model loading and feature extractors."""
        if (model is None) != (processor is None):
            raise ValueError("Model and processor must be provided together.")

        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")

        if device is not None and (
            not isinstance(device, str) or device.lower() not in {"auto", "cpu", "cuda"}
        ):
            raise ValueError("device must be 'auto', 'cpu', 'cuda', or None.")

        self.model_id = model_id.strip()
        self.revision = revision
        self.local_files_only = local_files_only
        self._device_request = "auto" if device is None else device.lower()

        self._provided_model = model
        self._provided_processor = processor

        self.model = None
        self.processor = None
        self.device: str | None = None
        self.id2label: dict[int, str] = {}
        self._prepared = False

        self.mask_extractor = MaskExtractor()
        self.attribute_extractor = attributes if attributes is not None else AttributeExtractor()

    def warmup(self) -> None:
        """Initialize the model and run a synthetic crop without session state."""
        image = np.full((256, 128, 3), 127, dtype=np.uint8)
        self.predict(ConfirmedPerson(0, 0, 0.0, 1, (0, 0, 128, 256), image))

    def runtime_info(self) -> dict:
        """Describe actual parameters and preprocessing when initialized."""
        parameters = getattr(self.model, "parameters", None)
        parameter = next(parameters(), None) if callable(parameters) else None
        return {
            "device": str(parameter.device) if parameter is not None else None,
            "dtype": str(parameter.dtype) if parameter is not None else None,
            "processor": type(self.processor).__name__ if self._prepared else None,
        }

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        """Validate a source person crop before inference."""
        if not isinstance(image, np.ndarray):
            raise InvalidFrameError("Person image must be a NumPy array.")

        if image.ndim != 3 or image.shape[2] != 3:
            raise InvalidFrameError("Person image must have three color channels.")

        if image.size == 0:
            raise InvalidFrameError("Person image cannot be empty.")

        if image.dtype != np.uint8:
            raise InvalidFrameError("Person image must have uint8 data type.")

    def _resolve_device(self, torch: Any) -> str:
        """Resolve the requested inference device."""
        if self._device_request == "cpu":
            return "cpu"

        cuda_available = bool(torch.cuda.is_available())

        if self._device_request == "cuda":
            if not cuda_available:
                raise ModelLoadError("CUDA was requested but is not available.")
            return "cuda"

        return "cuda" if cuda_available else "cpu"

    @staticmethod
    def _validate_label_mapping(model: Any) -> dict[int, str]:
        """Validate and normalize the model category mapping."""
        config = getattr(model, "config", None)
        mapping = getattr(config, "id2label", None)

        if not isinstance(mapping, Mapping) or not mapping:
            raise ModelLoadError("The model has no valid config.id2label mapping.")

        normalized: dict[int, str] = {}

        for class_id, label in mapping.items():
            if isinstance(class_id, (bool, np.bool_)):
                raise ModelLoadError("Model class IDs must be integers.")

            if isinstance(class_id, (int, np.integer)):
                normalized_id = int(class_id)
            elif isinstance(class_id, str) and class_id.isdecimal():
                normalized_id = int(class_id)
            else:
                raise ModelLoadError("Model class IDs must be integers.")

            if not isinstance(label, str) or not label.strip():
                raise ModelLoadError("Model category labels must be non-empty strings.")

            if normalized_id in normalized:
                raise ModelLoadError("Model class IDs must be unique.")

            normalized[normalized_id] = label.strip()

        if len(set(normalized.values())) != len(normalized):
            raise ModelLoadError("Model category labels must be unique.")

        return normalized

    def _ensure_model(self, torch: Any) -> None:
        """Load and prepare the model only once."""
        if self._prepared:
            return

        try:
            resolved_device = self._resolve_device(torch)

            if self._provided_model is None:
                from transformers import (
                    AutoImageProcessor,
                    AutoModelForSemanticSegmentation,
                )

                options = {}
                if self.revision is not None:
                    options["revision"] = self.revision
                if self.local_files_only:
                    options["local_files_only"] = True
                # Preserve the qualified slow preprocessing behavior explicitly.
                processor = AutoImageProcessor.from_pretrained(
                    self.model_id, use_fast=False, **options
                )
                model = AutoModelForSemanticSegmentation.from_pretrained(self.model_id, **options)
            else:
                model = self._provided_model
                processor = self._provided_processor

            if not callable(processor):
                raise ModelLoadError("The image processor must be callable.")

            if not callable(model):
                raise ModelLoadError("The segmentation model must be callable.")

            id2label = self._validate_label_mapping(model)

            if not callable(getattr(model, "to", None)):
                raise ModelLoadError("The segmentation model must support device transfer.")

            if not callable(getattr(model, "eval", None)):
                raise ModelLoadError("The segmentation model must support evaluation mode.")

            model.to(resolved_device)
            model.eval()

            # Publish the initialized objects only after every step succeeds.
            self.model = model
            self.processor = processor
            self.device = resolved_device
            self.id2label = id2label
            self._prepared = True

        except ModelLoadError:
            raise
        except ImportError as exc:
            raise ModelLoadError(
                "PyTorch and Transformers are required for fashion inference."
            ) from exc
        except Exception as exc:
            raise ModelLoadError("Could not initialize the pretrained fashion model.") from exc

    def _prepare_inputs(self, image_rgb: np.ndarray) -> Any:
        """Preprocess the RGB image and move tensors to the inference device."""
        inputs = self.processor(
            images=image_rgb,
            return_tensors="pt",
        )

        if callable(getattr(inputs, "to", None)):
            return inputs.to(self.device)

        if not isinstance(inputs, Mapping):
            raise PipelineError("The image processor returned unsupported inputs.")

        return {
            key: value.to(self.device) if callable(getattr(value, "to", None)) else value
            for key, value in inputs.items()
        }

    @staticmethod
    def _to_numpy(class_map: Any) -> np.ndarray:
        """Convert a model segmentation result to a NumPy array."""
        if callable(getattr(class_map, "detach", None)):
            class_map = class_map.detach()

        if callable(getattr(class_map, "cpu", None)):
            class_map = class_map.cpu()

        if callable(getattr(class_map, "numpy", None)):
            class_map = class_map.numpy()

        result = np.asarray(class_map)

        if result.ndim != 2:
            raise PipelineError("Segmentation output must be a 2D class map.")

        return result

    def predict(self, person: ConfirmedPerson) -> FashionResult:
        """Generate clothing masks and attributes for a confirmed person."""
        self._validate_image(person.image)

        try:
            import torch
            import torch.nn.functional as functional

            self._ensure_model(torch)

            # OpenCV images are BGR; the processor expects RGB.
            image_rgb = np.ascontiguousarray(person.image[:, :, ::-1])
            inputs = self._prepare_inputs(image_rgb)

            with torch.inference_mode():
                outputs = self.model(**inputs)

                logits = getattr(outputs, "logits", None)

                if logits is None or getattr(logits, "ndim", None) != 4:
                    raise PipelineError("The segmentation model must return 4D logits.")

                if (
                    logits.shape[0] != 1
                    or min(logits.shape[1:]) < 1
                    or set(self.id2label) != set(range(logits.shape[1]))
                ):
                    raise PipelineError(
                        "Logit dimensions and model label mapping are inconsistent."
                    )
                finite = (
                    np.isfinite(logits) if isinstance(logits, np.ndarray) else logits.isfinite()
                )
                if not bool(finite.all()):
                    raise PipelineError("Segmentation logits contain non-finite values.")

                resized_logits = functional.interpolate(
                    logits,
                    size=person.image.shape[:2],
                    mode="bilinear",
                    align_corners=False,
                )

                class_map = torch.argmax(resized_logits, dim=1)[0]

            class_map = self._to_numpy(class_map)

            if class_map.shape != person.image.shape[:2]:
                raise PipelineError(
                    "Segmentation map dimensions do not match the source person crop."
                )

            masks = self.mask_extractor.extract(
                label_map=class_map,
                id2label=self.id2label,
            )

            attributes = self.attribute_extractor.extract(
                image=person.image,
                masks=masks,
            )

            return FashionResult(
                person_id=person.person_id,
                frame_id=person.frame_id,
                masks=masks,
                attributes=attributes,
            )

        except (InvalidFrameError, ModelLoadError, PipelineError):
            raise
        except ImportError as exc:
            raise ModelLoadError("PyTorch is required for fashion model inference.") from exc
        except Exception as exc:
            raise PipelineError("Fashion inference failed.") from exc
