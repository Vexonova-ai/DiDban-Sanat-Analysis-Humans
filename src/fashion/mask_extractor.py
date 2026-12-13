"""Extract Boolean category masks from human parsing predictions."""

import numpy as np


class MaskExtractor:
    """Extract present category masks from a segmentation map."""

    def extract(
        self,
        label_map: np.ndarray,
        id2label: dict[int, str],
    ) -> dict[str, np.ndarray]:
        """Return one crop-sized Boolean mask for each present foreground category.

        Absent categories are omitted; an all-background prediction returns an empty dict.
        Background is excluded. Unknown class IDs are rejected.
        """
        if not isinstance(label_map, np.ndarray) or label_map.ndim != 2:
            raise ValueError("label_map must be a 2D NumPy array.")

        if label_map.size == 0:
            raise ValueError("label_map cannot be empty.")

        if not np.issubdtype(label_map.dtype, np.integer):
            raise ValueError("label_map must contain integer class IDs.")

        if not isinstance(id2label, dict) or not id2label:
            raise ValueError("id2label must be a non-empty dictionary.")

        normalized_labels: dict[int, str] = {}

        for class_id, label in id2label.items():
            if not isinstance(class_id, (int, np.integer)) or isinstance(
                class_id, (bool, np.bool_)
            ):
                raise ValueError("Every class ID must be an integer.")

            if not isinstance(label, str) or not label.strip():
                raise ValueError("Every category label must be a non-empty string.")

            if class_id < 0:
                raise ValueError("Class IDs must be nonnegative.")
            normalized_labels[int(class_id)] = label.strip()

        if len(set(normalized_labels.values())) != len(normalized_labels):
            raise ValueError("Category labels must be unique.")

        predicted_ids = set(np.unique(label_map).tolist())
        unknown_ids = predicted_ids - set(normalized_labels)

        if unknown_ids:
            raise ValueError(f"label_map contains unknown class IDs: {sorted(unknown_ids)}.")

        masks: dict[str, np.ndarray] = {}

        for class_id, label in normalized_labels.items():
            if label.lower() == "background" or class_id not in predicted_ids:
                continue

            masks[label] = label_map == class_id

        return masks
