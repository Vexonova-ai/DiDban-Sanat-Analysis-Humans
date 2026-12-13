"""Opt-in real SegFormer smoke test using an entirely synthetic, nonpersonal image."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from src.core.schemas import ConfirmedPerson
from src.fashion.attribute_extractor import AttributeExtractor
from src.fashion.fashion_model import FashionModel


def main() -> None:
    """Save a synthetic input, real predictions, overlay and measured runtime report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--model", default=FashionModel.MODEL_ID)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    import torch
    from PIL import Image, ImageDraw

    folder = Path("outputs") / ("fashion-smoke-" + uuid4().hex)
    folder.mkdir(parents=True)
    image = Image.new("RGB", (160, 240), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((60, 10, 100, 50), fill="gray")
    draw.rectangle((40, 50, 120, 140), fill="red")
    draw.rectangle((45, 140, 70, 225), fill="blue")
    draw.rectangle((90, 140, 115, 225), fill="blue")
    image.save(folder / "synthetic-input.png")
    person = ConfirmedPerson(
        1, 14, 14 / 30, 15, (0, 0, 160, 240), np.asarray(image)[:, :, ::-1].copy()
    )
    model = FashionModel(
        device=args.device,
        model_id=args.model,
        revision=args.revision,
        local_files_only=args.offline,
        attributes=AttributeExtractor(colors=True),
    )
    start = perf_counter()
    result = model.predict(person)
    if model.device == "cuda":
        torch.cuda.synchronize()
    first_seconds = perf_counter() - start
    start = perf_counter()
    result = model.predict(person)
    if model.device == "cuda":
        torch.cuda.synchronize()
    warm_seconds = perf_counter() - start
    assert result.person_id == 1 and result.frame_id == 14
    overlay = np.asarray(image).copy()
    summary = {}
    for index, (label, mask) in enumerate(result.masks.items()):
        assert mask.dtype == np.bool_ and mask.shape == (240, 160)
        Image.fromarray(mask.astype(np.uint8) * 255).save(folder / f"mask-{index}.png")
        color = np.array([(index * 67 + 40) % 256, (index * 103 + 80) % 256, 200])
        overlay[mask] = ((overlay[mask].astype(float) + color) / 2).astype(np.uint8)
        summary[label] = {
            "shape": list(mask.shape),
            "dtype": str(mask.dtype),
            "pixels": int(mask.sum()),
            "file": f"mask-{index}.png",
        }
    Image.fromarray(overlay).save(folder / "overlay.png")
    report = dict(
        model=args.model,
        revision=getattr(model.model.config, "_commit_hash", None),
        device=model.device,
        torch=version("torch"),
        transformers=version("transformers"),
        first_seconds=first_seconds,
        warm_seconds=warm_seconds,
        masks=summary,
        attributes=result.attributes,
        limitation="Real checkpoint execution on synthetic shapes; not accuracy evidence.",
    )
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Artifacts:", folder.as_posix())


if __name__ == "__main__":
    main()
