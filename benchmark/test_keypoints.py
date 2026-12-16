import numpy as np
import pytest

from visiongraph_bodypix import BodyPixPoseEstimator
from visiongraph_bodypix.vendor.utils import select_keypoints


def test_keypoint_votes_are_independent_of_grid_order():
    mask = np.ones((96, 96), np.uint8)
    points = np.array(
        [
            [0, 0.25, 10, 10],
            [0, 0.95, 60, 40],
            [9, 0.99, 12, 80],
            [9, 0.80, 70, 45],
            [9, 0.85, 73, 43],
        ]
    )
    for candidates in (points, points[::-1]):
        np.testing.assert_array_equal(select_keypoints(candidates, mask), points[[1, 4]])


def test_keypoints_stay_on_main_person():
    mask = np.zeros((96, 160), np.uint8)
    mask[20:50, 10:30] = 255
    mask[10:90, 80:140] = 255
    points = np.array([[0, 0.99, 20, 24], [0, 0.85, 110, 20], [15, 0.8, 20, 49], [16, 0.7, 120, 92]])
    np.testing.assert_array_equal(select_keypoints(points, mask), points[[1, 3]])


def test_padding_and_missing_joints():
    class Model:
        input_size = (96, 96)

        def __call__(self, image):
            points = np.array([[5, 0.99, 48, 10], [5, 0.8, 48, 36], [6, 0.1, 65, 40], [7, 0.9, 96, 72]])
            return np.zeros_like(image), np.zeros(image.shape[:2], np.uint8), points

    estimator = BodyPixPoseEstimator.from_onnx()
    estimator.model = Model()
    pose = estimator.process(np.zeros((48, 96, 3), np.uint8))[0]
    assert len(pose.landmarks) == 17
    assert (pose.left_shoulder.x, pose.left_shoulder.y, pose.left_shoulder.t) == pytest.approx((0.5, 0.25, 0.8))
    assert np.flatnonzero(pose.landmarks.t != -1).tolist() == [5]
