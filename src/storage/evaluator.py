"""Explicitly matched sample metrics, without inventing ground-truth associations."""

import math
from collections import defaultdict

import numpy as np


class Evaluator:
    """Evaluate ordered frame records and optional manually matched annotations."""

    def evaluate(self, records: list[dict], ground_truth: list[dict] | None) -> dict:
        """Compute sequential throughput, mean stage times, matched IoU and ID switches.

        Records contain session, frame_id, elapsed_seconds, optional stage_seconds,
        identities (annotation identity -> predicted person ID), and masks (label -> bool
        array). Ground truth contains session, frame_id, identities (annotation IDs),
        and masks using the same explicitly matched labels.
        """

        def key(record: dict) -> tuple:
            return record["session"], record["frame_id"]

        if len({key(r) for r in records}) != len(records):
            raise ValueError("Duplicate session/frame records are not allowed.")
        durations = [float(r["elapsed_seconds"]) for r in records]
        if any(not math.isfinite(t) or t <= 0 for t in durations):
            raise ValueError("Elapsed durations must be positive finite seconds.")
        stages = defaultdict(list)
        for record in records:
            for name, value in record.get("stage_seconds", {}).items():
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Stage times must be finite and nonnegative.")
                stages[name].append(value)
        report = dict(
            frame_count=len(records),
            fps=len(records) / sum(durations) if durations else None,
            mean_stage_seconds={k: sum(v) / len(v) for k, v in stages.items()},
            mask_sample_count=0,
            mean_mask_iou=None,
            identity_sample_count=0,
            id_switches=None,
            limitations=[
                "FPS uses summed frame processing times, not concurrent wall time.",
                "No automatic ground-truth matching or accuracy inference.",
            ],
        )
        if ground_truth is None:
            report["limitations"].append("No ground truth: quality metrics are unavailable.")
            return report
        truth = {key(r): r for r in ground_truth}
        if len(truth) != len(ground_truth):
            raise ValueError("Duplicate ground-truth frames are not allowed.")
        previous, ious = {}, []
        switches = 0
        for record in sorted(records, key=key):
            annotation = truth.get(key(record))
            if annotation is None:
                continue
            for identity in annotation.get("identities", []):
                predicted = record.get("identities", {}).get(identity)
                if predicted is None:
                    continue
                identity_key = (record["session"], identity)
                switches += identity_key in previous and previous[identity_key] != predicted
                previous[identity_key] = predicted
                report["identity_sample_count"] += 1
            for label, expected in annotation.get("masks", {}).items():
                predicted = record.get("masks", {}).get(label)
                if predicted is None:
                    predicted = np.zeros_like(expected)
                if (
                    expected.dtype != np.bool_
                    or predicted.dtype != np.bool_
                    or expected.ndim != 2
                    or not expected.size
                    or expected.shape != predicted.shape
                ):
                    raise ValueError(
                        "Matched masks must be nonempty Boolean arrays of equal shape."
                    )
                union = np.count_nonzero(expected | predicted)
                ious.append(np.count_nonzero(expected & predicted) / union if union else 1.0)
        report.update(
            mask_sample_count=len(ious),
            mean_mask_iou=sum(ious) / len(ious) if ious else None,
            id_switches=int(switches) if report["identity_sample_count"] else None,
        )
        report["limitations"].append("Quality metrics cover only supplied matched annotations.")
        return report
