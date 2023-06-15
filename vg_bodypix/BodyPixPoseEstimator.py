from enum import Enum
from typing import List, Optional, Tuple

import cv2
import numpy as np

from visiongraph.data.Asset import Asset
from visiongraph.data.RepositoryAsset import RepositoryAsset
from visiongraph.estimator.engine.InferenceEngineFactory import InferenceEngine, InferenceEngineFactory
from visiongraph.estimator.spatial.pose.PoseEstimator import PoseEstimator
from visiongraph.model.geometry.Size2D import Size2D
from visiongraph.model.types.InputShapeOrder import InputShapeOrder
from visiongraph.result.ResultList import ResultList
from visiongraph.result.spatial.pose.COCOPose import COCOPose
from visiongraph.util.VectorUtils import list_of_vector4D

from vg_bodypix.BodyPixPose import BodyPixPose
from vg_bodypix.bodypix_js_utils.keypoints import PART_NAMES
from vg_bodypix.bodypix_js_utils.multi_person.decode_multiple_poses import decodeMultiplePoses

_RESNET_PARAMS = 1.0, [123.15, 115.90, 103.06]


class BodyPixPoseConfig(Enum):
    MOBILE_NET_S16_480x640 = RepositoryAsset("bodypix-mobilenet100-stride16-480x640.onnx"), 17, 16
    RESNET_S16_240x320 = RepositoryAsset("bodypix-resnet-stride16-240x320.onnx"), 17, 16
    RESNET_S16_480x640 = RepositoryAsset("bodypix-resnet-stride16-480x640.onnx"), 17, 16
    RESNET_S32_240x320 = RepositoryAsset("bodypix-resnet-stride32-240x320.onnx"), 17, 32
    RESNET_S32_480x640 = RepositoryAsset("bodypix-resnet-stride32-480x640.onnx"), 17, 32


class BodyPixPoseEstimator(PoseEstimator[BodyPixPose]):
    def __init__(self, *assets: Asset, num_keypoints: int, stride: int, min_score: float = 0.2,
                 engine: InferenceEngine = InferenceEngine.ONNX):
        super().__init__(min_score)

        self.num_keypoints = num_keypoints
        self.stride = stride

        self.engine = InferenceEngineFactory.create(engine, assets,
                                                    flip_channels=False,
                                                    scale=1.0,
                                                    mean=[123.15, 115.90, 103.06],
                                                    padding=True,
                                                    transpose=False,
                                                    order=InputShapeOrder.NWHC)
        # set padding color
        self.engine.padding_color = (0, 0, 0)

        self.displacement_fwd_name = "displacement_fwd"
        self.displacement_bwd_name = "displacement_bwd"

        self.max_pose_detection = 1

    def setup(self):
        self.engine.setup()

        self.displacement_bwd_name = self._get_fuzzy_output_name(self.displacement_bwd_name)
        self.displacement_fwd_name = self._get_fuzzy_output_name(self.displacement_fwd_name)

    def process(self, image: np.ndarray) -> ResultList[BodyPixPose]:
        w, h = self.engine.first_input_shape[1:3]

        output = self.engine.process(image)
        tensor_size = output.image_size

        # segments
        segments_logits = output["float_segments"]
        part_heatmap_logits = output["float_part_heatmaps"]

        # keypoints
        heatmap_logits = output["float_heatmaps"]
        long_offsets = output["float_long_offsets"]
        short_offsets = output["float_short_offsets"]

        # displacement
        displacement_bwd = output[self.displacement_bwd_name]
        displacement_fwd = output[self.displacement_fwd_name]

        self._visualize_heatmaps(heatmap_logits)

        results = ResultList()

        raw_poses = self._decode_poses(heatmap_logits, short_offsets, displacement_fwd, displacement_bwd)
        for raw_pose in raw_poses:
            score = raw_pose.score
            key_points: List[Tuple[float, float, float, float]] = []

            kp_ordered = sorted(list(raw_pose.keypoints.values()), key=lambda x: PART_NAMES.index(x.part))

            for kp in kp_ordered:
                key_points.append((kp.position.x / tensor_size.width,
                                   kp.position.y / tensor_size.height,
                                   0, 1.0))

            pose = COCOPose(float(score), list_of_vector4D(key_points))
            pose.map_coordinates(output.image_size, Size2D.from_image(image), src_roi=output.padding_box)
            results.append(pose)

        return results

    def _get_fuzzy_output_name(self, name: str) -> Optional[str]:
        names = self.engine.output_names
        for output_name in names:
            if name in output_name:
                return output_name
        raise Exception(f"Output Name '{name}' not found in {names}")

    def _visualize_heatmaps(self,  heatmap_logits: np.ndarray):
        import matplotlib.pyplot as plt

        hmaps = np.asarray(heatmap_logits[0])
        hmaps = hmaps.reshape((17, 20, 15))

        fig = plt.figure(figsize=(8, 8))
        columns = 4
        rows = 5
        for i in range(0, hmaps.shape[0]):
            img = hmaps[i]
            fig.add_subplot(rows, columns, i + 1)
            plt.imshow(img)
        plt.show()

    def _decode_poses(self, heatmap_logits: np.ndarray, short_offsets: np.ndarray,
                      displacement_fwd: np.ndarray, displacement_bwd: np.ndarray):
        poses = decodeMultiplePoses(
            scoresBuffer=np.asarray(heatmap_logits[0]),
            offsetsBuffer=np.asarray(short_offsets[0]),
            displacementsFwdBuffer=np.asarray(displacement_fwd[0]),
            displacementsBwdBuffer=np.asarray(displacement_bwd[0]),
            outputStride=self.stride,
            maxPoseDetections=self.max_pose_detection,
            scoreThreshold=self.min_score
        )

        return poses

    def release(self):
        self.engine.release()

    @staticmethod
    def create(config: BodyPixPoseConfig = BodyPixPoseConfig.MOBILE_NET_S16_480x640) -> "BodyPixPoseEstimator":
        model, num_keypoints, stride = config.value
        return BodyPixPoseEstimator(model, num_keypoints=num_keypoints, stride=stride)
