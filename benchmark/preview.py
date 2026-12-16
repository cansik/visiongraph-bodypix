from pathlib import Path

import cv2
import numpy as np

from benchmark.metrics import Prediction
from visiongraph_bodypix.vendor.types import BODY_COLORS


def panel(image: np.ndarray, title: str) -> np.ndarray:
    result = cv2.copyMakeBorder(image, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(result, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def overlay(image: np.ndarray, prediction: Prediction) -> np.ndarray:
    result = image.copy()
    mask = prediction.mask
    result[mask] = np.asarray(BODY_COLORS)[prediction.parts[mask]]
    result = cv2.addWeighted(result, 0.8, image, 0.2, 0)
    for x, y in prediction.keypoints.values():
        cv2.circle(result, (round(x), round(y)), 4, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(result, (round(x), round(y)), 2, (255, 255, 255), -1, cv2.LINE_AA)
    return result


def save_preview(path: Path, image: np.ndarray, reference: Prediction, candidate: Prediction, backend: str):
    diff = image // 3
    diff[reference.mask & ~candidate.mask] = (0, 165, 255)
    diff[candidate.mask & ~reference.mask] = (255, 220, 0)
    diff[reference.mask & candidate.mask & (reference.parts != candidate.parts)] = (220, 90, 240)
    preview = np.hstack(
        [
            panel(overlay(image, reference), "TensorFlow"),
            panel(overlay(image, candidate), backend),
            panel(diff, "Orange: missed   Cyan: extra   Pink: wrong part"),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), preview):
        raise OSError(f"Could not write {path}")
