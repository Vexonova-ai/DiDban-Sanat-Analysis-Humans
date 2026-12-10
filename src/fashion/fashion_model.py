
"""Run human parsing inference using a pretrained SegFormer model."""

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
        model: object | None = None,
        processor: object | None = None,
        device: str | None = None,
    ) -> None:
        """Initialize the model configuration and feature extractors."""
        if (model is None) != (processor is None):
            raise ValueError("Model and processor must be provided together.")

        self.model = model
        self.processor = processor
        self.device = device
        self.id2label: dict[int, str] = {}

        self.mask_extractor = MaskExtractor()
        self.attribute_extractor = AttributeExtractor()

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

    def _load_model(self, torch: object) -> None:
        """Load the pretrained processor and segmentation model."""
        try:
            from transformers import (
                AutoImageProcessor,
                AutoModelForSemanticSegmentation,
            )

            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"

            self.processor = AutoImageProcessor.from_pretrained(self.MODEL_ID)
            self.model = AutoModelForSemanticSegmentation.from_pretrained(
                self.MODEL_ID
            )

            self.model.to(self.device)
            self.id2label = self.model.config.id2label

            if not self.id2label:
                raise ModelLoadError("The model has no valid id2label mapping.")

        except ModelLoadError:
            raise
        except ImportError as exc:
            raise ModelLoadError(
                "PyTorch and Transformers are required for fashion inference."
            ) from exc
        except Exception as exc:
            raise ModelLoadError(
                "Could not load the pretrained fashion model."
            ) from exc

    def _prepare_device(self, torch: object) -> None:
        """Configure the inference device and model."""
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.model is None or self.processor is None:
            self._load_model(torch)
            return

        if not self.id2label:
            config = getattr(self.model, "config", None)
            mapping = getattr(config, "id2label", None)

            if not mapping:
                raise ModelLoadError(
                    "The model must provide a valid config.id2label mapping."
                )

            self.id2label = mapping

        if hasattr(self.model, "to"):
            self.model.to(self.device)

    def _prepare_inputs(self, image_rgb: np.ndarray) -> object:
        """Preprocess the RGB image and move tensors to the inference device."""
        inputs = self.processor(
            images=image_rgb,
            return_tensors="pt",
        )

        if hasattr(inputs, "to"):
            return inputs.to(self.device)

        return {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

    @staticmethod
    def _to_numpy(class_map: object) -> np.ndarray:
        """Convert a model segmentation result to a NumPy array."""
        if hasattr(class_map, "detach"):
            class_map = class_map.detach()

        if hasattr(class_map, "cpu"):
            class_map = class_map.cpu()

        if hasattr(class_map, "numpy"):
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

            self._prepare_device(torch)

            image_rgb = np.ascontiguousarray(person.image[:, :, ::-1])
            inputs = self._prepare_inputs(image_rgb)

            if hasattr(self.model, "eval"):
                self.model.eval()

            with torch.inference_mode():
                outputs = self.model(**inputs)

                resized_logits = functional.interpolate(
                    outputs.logits,
                    size=person.image.shape[:2],
                    mode="bilinear",
                    align_corners=False,
                )

                class_map = torch.argmax(resized_logits, dim=1)[0]

            class_map = self._to_numpy(class_map)

            if class_map.shape != person.image.shape[:2]:
                raise PipelineError(
                    "Segmentation map dimensions do not match "
                    "the source person crop."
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
            raise ModelLoadError(
                "PyTorch is required for fashion model inference."
            ) from exc
        except Exception as exc:
            raise PipelineError("Fashion inference failed.") from exc
