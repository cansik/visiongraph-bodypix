from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from visiongraph.data.Asset import Asset
from visiongraph.data.LocalAsset import LocalAsset
from visiongraph.estimator.spatial.pose.PoseEstimator import PoseEstimator
from visiongraph.result.ResultList import ResultList
from visiongraph.util import ImageUtils
from visiongraph.util.VectorUtils import list_of_vector4D

from visiongraph_bodypix.BodyPixBackend import BodyPixBackend
from visiongraph_bodypix.BodyPixPose import BodyPixPose
from visiongraph_bodypix.BodyPixPoseConfig import BodyPixPoseConfig
from visiongraph_bodypix.vendor.BodyPixModel import BodyPix
from visiongraph_bodypix.vendor.utils import select_keypoints


class BodyPixPoseEstimator(PoseEstimator[BodyPixPose]):
    def __init__(
        self,
        model_asset: Asset,
        *,
        backend: BodyPixBackend = BodyPixBackend.ONNX,
        min_score: float = 0.2,
        mask_min_score: float = 0.6,
    ):
        super().__init__(min_score)

        self.mask_min_score: float = mask_min_score

        self.model_asset = model_asset

        self.model: Optional[BodyPix] = None

        self.backend = BodyPixBackend(backend)
        self.providers: List[str | tuple[str, dict[str, str]]] = ["CPUExecutionProvider"]
        if self.backend is BodyPixBackend.COREML:
            options = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}
            self.providers.insert(0, ("CoreMLExecutionProvider", options))
        elif self.backend is BodyPixBackend.OPENVINO:
            self.providers = ["AUTO"]

        self.padding_color = (114, 114, 114)

    def setup(self):
        self.model = BodyPix(
            model_path=self.model_asset.path,
            providers=self.providers,
            runtime="openvino" if self.backend is BodyPixBackend.OPENVINO else "onnx",
            map_score_th=self.mask_min_score,
        )

    def process(self, image: np.ndarray) -> ResultList[BodyPixPose]:
        h, w = image.shape[:2]
        tensor_w, tensor_h = self.model.input_size

        # pad input
        padded_image, pad_box = ImageUtils.resize_and_pad(image, (tensor_w, tensor_h), color=self.padding_color)

        foreground_mask, parts, keypoints = self.model(padded_image)

        # Remove letterboxing from both masks and keypoints in model pixels.
        foreground_mask = ImageUtils.roi(foreground_mask, pad_box)
        parts = ImageUtils.roi(parts, pad_box)

        keypoints = keypoints[keypoints[:, 1] >= self.min_score]
        keypoints[:, 2:] -= (pad_box.x_min, pad_box.y_min)
        keypoints = select_keypoints(keypoints, foreground_mask[:, :, 0])

        results = ResultList()
        if len(keypoints) == 0:
            return results

        if foreground_mask.shape[:2] != (h, w):
            foreground_mask = cv2.resize(foreground_mask, (w, h))
            parts = cv2.resize(parts, (w, h), interpolation=cv2.INTER_NEAREST)

        # Keep a slot for each COCO landmark, including missing points.
        points = [(0.0, 0.0, 0.0, -1.0)] * 17
        for index, score, x, y in keypoints:
            points[int(index)] = (x / pad_box.width, y / pad_box.height, 0.0, score)

        pose = BodyPixPose(
            float(sum(point[3] for point in points) / len(points)),
            list_of_vector4D(points),
            cv2.cvtColor(foreground_mask, cv2.COLOR_BGR2GRAY),
            parts.reshape(h, w),
        )
        results.append(pose)
        return results

    def release(self):
        pass

    @classmethod
    def from_onnx(
        cls, path: str | Path | None = None, *, backend: BodyPixBackend = BodyPixBackend.ONNX, min_score: float = 0.2
    ) -> "BodyPixPoseEstimator":
        asset = LocalAsset(path) if path is not None else BodyPixPoseConfig.RESNET_S16_480x640.value
        return cls(asset, backend=backend, min_score=min_score)

    @classmethod
    def create(
        cls,
        config: BodyPixPoseConfig = BodyPixPoseConfig.RESNET_S16_480x640,
        *,
        backend: BodyPixBackend = BodyPixBackend.ONNX,
    ) -> "BodyPixPoseEstimator":
        return cls(config.value, backend=backend)
