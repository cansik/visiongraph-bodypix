import numpy as np
import pytest

from benchmark.metrics import Prediction, compare


def test_shifted_mask_with_face_label():
    parts = np.zeros((1, 3), dtype=np.uint8)
    expected = Prediction(np.array([[True, True, False]]), parts, {})
    actual = Prediction(np.array([[False, True, True]]), parts, {})
    scores = compare(expected, actual)
    assert scores["mask_iou"] == pytest.approx(1 / 3)
    assert scores["centroid_shift_xy_px"] == [1, 0]
    assert scores["part_agreement"] == 1
    assert scores["part_iou"] == {0: pytest.approx(1 / 3)}


def test_wrong_part_and_missing_keypoint():
    mask = np.ones((1, 2), dtype=bool)
    expected = Prediction(mask, np.array([[1, 2]]), {1: (0, 0), 2: (2, 3)})
    actual = Prediction(mask, np.array([[1, 1]]), {2: (5, 7), 3: (0, 0)})
    scores = compare(expected, actual)
    assert scores["part_agreement"] == 0.5
    assert scores["mean_part_iou"] == 0.25
    assert scores["missing_joints"] == [1]
    assert scores["extra_joints"] == [3]
    assert scores["matched_joints"] == 1
    assert scores["mean_joint_error_px"] == 5


def test_no_detections():
    mask = np.zeros((1, 2), dtype=bool)
    empty = Prediction(mask, np.array([[0, 0]]), {})
    scores = compare(empty, empty)
    assert scores["mask_iou"] is None
    assert scores["mean_part_iou"] is None
    assert scores["part_agreement"] is None
    assert scores["mean_joint_error_px"] is None
    scores = compare(Prediction(~mask, empty.parts, {0: (1, 0)}), empty)
    assert scores["mask_iou"] == 0
    assert scores["mean_part_iou"] == 0
    assert scores["missing_joints"] == [0]
