from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np


def samples(path: Path):
    with ZipFile(path) as archive:
        images = sorted(
            name for name in archive.namelist() if name.startswith("PennFudanPed/PNGImages/") and name.endswith(".png")
        )
        for name in images:
            stem = Path(name).stem
            image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            labels = archive.read(f"PennFudanPed/PedMasks/{stem}_mask.png")
            mask = cv2.imdecode(np.frombuffer(labels, np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or mask is None or mask.shape != image.shape[:2] or not mask.any():
                raise ValueError(f"Invalid Penn-Fudan image or mask for {stem}")
            # Each nonzero ID represents a separate pedestrian.
            yield stem, image, mask > 0


def mask_scores(expected: np.ndarray, actual: np.ndarray) -> dict:
    if actual.shape != expected.shape:
        raise ValueError("Mask dimensions do not match the annotation")
    intersection = np.count_nonzero(expected & actual)
    return {
        "iou": intersection / np.count_nonzero(expected | actual),
        "precision": intersection / max(1, np.count_nonzero(actual)),
        "recall": intersection / np.count_nonzero(expected),
    }


def evaluate(path: Path, reference, candidate) -> dict:
    rows = {}
    for name, image, mask in samples(path):
        rows[name] = {
            "tf": mask_scores(mask, reference.process(image).mask),
            "candidate": mask_scores(mask, candidate.process(image).mask),
        }
    if len(rows) != 170:
        raise ValueError(f"Expected 170 Penn-Fudan samples, got {len(rows)}")

    means = {}
    for model in ("tf", "candidate"):
        means[model] = {
            key: float(np.mean([row[model][key] for row in rows.values()])) for key in ("iou", "precision", "recall")
        }
    wins = sum(1 for row in rows.values() if row["candidate"]["iou"] > row["tf"]["iou"])
    return {"count": len(rows), "mean": means, "candidate_iou_wins": wins, "images": rows}
