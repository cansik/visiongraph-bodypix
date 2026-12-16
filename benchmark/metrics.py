from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Prediction:
    mask: np.ndarray
    parts: np.ndarray
    keypoints: dict[int, tuple[float, float]]  # COCO id to (x, y) in original pixels


def centroid(mask: np.ndarray) -> np.ndarray:
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    return np.array([m["m10"], m["m01"]]) / m["m00"]


def compare(reference: Prediction, candidate: Prediction) -> dict:
    shape = reference.mask.shape
    if any(a.shape != shape for a in (candidate.mask, reference.parts, candidate.parts)):
        raise ValueError("Predictions must be in the same image coordinates")

    common = reference.mask & candidate.mask
    union = reference.mask | candidate.mask
    shift = None
    if reference.mask.any() and candidate.mask.any():
        shift = (centroid(candidate.mask) - centroid(reference.mask)).tolist()

    # Zero is a valid face label. Only use the foreground masks to exclude background.
    part_iou = {}
    for label in range(24):
        expected = reference.mask & (reference.parts == label)
        actual = candidate.mask & (candidate.parts == label)
        count = np.count_nonzero(expected | actual)
        if count:
            part_iou[label] = np.count_nonzero(expected & actual) / count

    matched = reference.keypoints.keys() & candidate.keypoints.keys()
    errors = {i: float(np.linalg.norm(np.subtract(reference.keypoints[i], candidate.keypoints[i]))) for i in matched}
    return {
        "mask_iou": float(common.sum() / union.sum()) if union.any() else None,
        "centroid_shift_xy_px": shift,
        "part_agreement": float(np.mean(reference.parts[common] == candidate.parts[common])) if common.any() else None,
        "mean_part_iou": float(np.mean(list(part_iou.values()))) if part_iou else None,
        "part_iou": part_iou,
        "reference_joints": len(reference.keypoints),
        "matched_joints": len(matched),
        "missing_joints": sorted(reference.keypoints.keys() - matched),
        "extra_joints": sorted(candidate.keypoints.keys() - matched),
        "mean_joint_error_px": float(np.mean(list(errors.values()))) if errors else None,
        "joint_errors_px": errors,
    }
