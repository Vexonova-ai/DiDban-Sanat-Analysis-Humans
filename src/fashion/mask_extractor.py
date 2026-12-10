
"""Extract Boolean category masks from human parsing predictions."""

import numpy as np


class MaskExtractor:
    """Extract category masks from a semantic segmentation map."""

    def extract(
        self,
        label_map: np.ndarray,
        id2label: dict[int, str],
    ) -> dict[str, np.ndarray]:
        """Create Boolean masks for categories present in the label map."""
        if not isinstance(label_map, np.ndarray) or label_map.ndim != 2:
            raise ValueError("label_map must be a 2D NumPy array.")

        if label_map.size == 0:
            raise ValueError("label_map cannot be empty.")

        if not isinstance(id2label, dict) or not id2label:
            raise ValueError("id2label must be a non-empty dictionary.")

        masks: dict[str, np.ndarray] = {}

        for class_id, label in id2label.items():
            if (
                not isinstance(class_id, (int, np.integer))
                or isinstance(class_id, (bool, np.bool_))
            ):
                raise ValueError("Every class ID must be an integer.")

            if not isinstance(label, str) or not label.strip():
                raise ValueError("Every category label must be a non-empty string.")

            if label.strip().lower() == "background":
                continue

            mask = label_map == class_id

            if np.any(mask):
                masks[label] = mask.astype(bool)

        return masks
