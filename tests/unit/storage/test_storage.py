"""Synthetic persistence, rendering and annotated evaluation checks."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.exceptions import InvalidFrameError, StorageError
from src.core.schemas import FashionResult, FrameData, TrackedPerson
from src.fashion.categories import mask_color
from src.storage.evaluator import Evaluator
from src.storage.mask_storage import MaskStorage
from src.storage.renderer import VideoRenderer
from src.storage.repository import DataStorage


def test_overlay_switches_opacity_and_source_alignment():
    image = np.full((100, 160, 3), 30, dtype=np.uint8)
    frame = FrameData(4, 0.4, image)
    track = TrackedPerson(4, 0.4, 7, 1, (20, 20, 60, 60), image[20:60, 20:60].copy())
    mask = np.ones((40, 40), dtype=bool)
    result = FashionResult(1, 4, {"Shirt": mask}, {})
    disabled = VideoRenderer(draw_boxes=False, draw_masks=False).render(frame, [track], [result])
    np.testing.assert_array_equal(disabled, image)
    assert not np.shares_memory(disabled, image)
    blended = VideoRenderer(draw_boxes=False, mask_opacity=1).render(frame, [track], [result])
    assert tuple(blended[30, 30]) == mask_color("Shirt")
    assert mask_color("Upper-clothes") == mask_color("upper_clothes")
    assert mask_color("Upper-clothes") != mask_color("Pants")
    assert tuple(blended[0, 0]) == (30, 30, 30)
    transparent = VideoRenderer(draw_boxes=False, mask_opacity=0).render(frame, [track], [result])
    np.testing.assert_array_equal(transparent, image)
    with pytest.raises(InvalidFrameError):
        VideoRenderer(draw_boxes=False, draw_masks=False).render(
            frame, [track], [FashionResult(1, 3, {"Shirt": mask}, {})]
        )


def test_storage_roundtrip_and_sessions(tmp_path: Path) -> None:
    mask = np.array([[True, False], [False, True]])
    result = FashionResult(1, 0, {"../../unsafe": mask}, {"color": "blue"})
    stores = [MaskStorage(tmp_path / "Unicode-é", name) for name in ["first", "second"]]
    for store in stores:
        repository = DataStorage(store.root, store)
        repository.save(result)
        record = json.loads(repository.path.read_text())
        assert record["session"] == store.session_id
        path = store.root / record["paths"]["../../unsafe"]
        decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(decoded, mask.astype(np.uint8) * 255)
        with pytest.raises(StorageError):
            repository.save(result)
    with pytest.raises(StorageError):
        MaskStorage(stores[0].root, "first")
    with pytest.raises(StorageError):
        MaskStorage(tmp_path, "../escape")


def test_invalid_data_and_write_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = MaskStorage(tmp_path)
    repository = DataStorage(tmp_path, store)
    with pytest.raises(StorageError):
        repository.save(FashionResult(1, 0, {}, {"array": np.zeros(2)}))
    with pytest.raises(StorageError):
        store.save(FashionResult(1, 0, {"bad": np.zeros((2, 2))}, {}))
    monkeypatch.setattr(cv2, "imencode", lambda *args: (False, None))
    with pytest.raises(StorageError):
        store.save(FashionResult(1, 0, {"mask": np.ones((2, 2), dtype=bool)}, {}))


def test_render_and_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    frame = FrameData(0, 0.0, image)
    track = TrackedPerson(0, 0.0, 7, 1, (2, 2, 6, 6), image[2:6, 2:6].copy())
    mask = np.ones((4, 4), dtype=bool)
    result = FashionResult(1, 0, {"region": mask}, {})
    labels = []
    put_text = cv2.putText

    def capture_label(image, text, *args):
        labels.append(text)
        return put_text(image, text, *args)

    monkeypatch.setattr(cv2, "putText", capture_label)
    rendered = VideoRenderer().render(frame, [track], [result])
    assert rendered.shape == image.shape and rendered.any() and not image.any()
    assert labels == ["P ID 1 | T 7"]
    VideoRenderer().render(frame, [track], [result], confirmed_ids={1})
    assert labels[-1] == "C ID 1 | T 7"
    with pytest.raises(InvalidFrameError):
        VideoRenderer().render(FrameData(1, 0.1, image), [track], [result])
    # Boundary integration: render, store, then evaluate the same synthetic source.
    store = MaskStorage(tmp_path)
    DataStorage(tmp_path, store).save(result)
    records = [
        dict(
            session="s",
            frame_id=i,
            elapsed_seconds=0.1,
            stage_seconds={"render": 0.02},
            identities={"manual-id": i + 1},
            masks={"region": mask},
        )
        for i in [0, 1]
    ]
    truth = [
        dict(session="s", frame_id=i, identities=["manual-id"], masks={"region": mask})
        for i in [0, 1]
    ]
    report = Evaluator().evaluate(records, truth)
    assert report["fps"] == 10
    assert report["id_switches"] == 1
    assert report["mean_mask_iou"] == 1
    assert report["mask_sample_count"] == 2
    assert Evaluator().evaluate(records, None)["id_switches"] is None
    records[1]["session"] = "another"
    truth[1]["session"] = "another"
    assert Evaluator().evaluate(records, truth)["id_switches"] == 0


def test_evaluation_missing_mask_and_invalid_duration() -> None:
    records = [dict(session="s", frame_id=0, elapsed_seconds=1)]
    truth = [dict(session="s", frame_id=0, masks={"x": np.ones((2, 2), dtype=bool)})]
    assert Evaluator().evaluate(records, truth)["mean_mask_iou"] == 0
    with pytest.raises(ValueError):
        Evaluator().evaluate(records * 2, truth)
    records[0]["elapsed_seconds"] = 0
    with pytest.raises(ValueError):
        Evaluator().evaluate(records, None)
