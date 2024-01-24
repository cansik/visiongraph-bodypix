from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple, Sequence

import cv2
import numpy as np
from visiongraph import LocalAsset
from visiongraph.data.Asset import Asset
from visiongraph.data.RepositoryAsset import RepositoryAsset
from visiongraph.estimator.engine.InferenceEngineFactory import InferenceEngine, InferenceEngineFactory
from visiongraph.estimator.spatial.pose.PoseEstimator import PoseEstimator
from visiongraph.external.intel.models.yolo import sigmoid
from visiongraph.model.geometry.Size2D import Size2D
from visiongraph.model.types.InputShapeOrder import InputShapeOrder
from visiongraph.result.ResultList import ResultList
from visiongraph.util.VectorUtils import list_of_vector4D

from vg_bodypix.BodyPixPose import BodyPixPose
from vg_bodypix.bodypix_js_utils.decode_part_map import to_mask_tensor
from vg_bodypix.bodypix_js_utils.keypoints import PART_NAMES
from vg_bodypix.bodypix_js_utils.multi_person.decode_multiple_poses import decodeMultiplePoses
from vg_bodypix.bodypix_js_utils.util import scale_and_crop_to_input_tensor_shape, Padding

_NUM_KEYPOINTS = 17

_IMAGENET_SCALE = 1.0
_IMAGENET_MEAN = [123.15, 115.90, 103.06]

_MOBILENET_SCALE = 127.5
_MOBILENET_MEAN = [128, 128, 128]


@dataclass
class _Config:
    assets: Sequence[Asset]
    num_keypoints: int
    stride: int
    scale: float
    mean: Sequence[float]


class BodyPixPoseConfig(Enum):
    MOBILENET_S8_480x640_FP32 = _Config(
        [LocalAsset("media/bodypix-mobilenet-100-s8-fp32-480x640.xml"),
         LocalAsset("media/bodypix-mobilenet-100-s8-fp32-480x640.bin")],
        _NUM_KEYPOINTS, 8, _MOBILENET_SCALE, _MOBILENET_MEAN)

    RESNET_S16_240x320_FP32 = _Config(
        RepositoryAsset.openVino("bodypix-resnet-stride16-240x320-fp32"),
        _NUM_KEYPOINTS, 16, _IMAGENET_SCALE, _IMAGENET_MEAN)
    RESNET_S16_480x640_FP32 = _Config(
        RepositoryAsset.openVino("bodypix-resnet-stride16-480x640-fp32"),
        _NUM_KEYPOINTS, 16, _IMAGENET_SCALE, _IMAGENET_MEAN)

    RESNET_S32_240x320_FP32 = _Config(
        RepositoryAsset.openVino("bodypix-resnet-stride32-240x320-fp32"),
        _NUM_KEYPOINTS, 32, _IMAGENET_SCALE, _IMAGENET_MEAN)
    RESNET_S32_480x640_FP32 = _Config(
        RepositoryAsset.openVino("bodypix-resnet-stride32-480x640-fp32"),
        _NUM_KEYPOINTS, 32, _IMAGENET_SCALE, _IMAGENET_MEAN)


class BodyPixPoseEstimator(PoseEstimator[BodyPixPose]):
    def __init__(self, config: _Config, min_score: float = 0.2,
                 engine: InferenceEngine = InferenceEngine.OpenVINO2):
        super().__init__(min_score)

        self.num_keypoints = config.num_keypoints
        self.stride = config.stride

        self.engine = InferenceEngineFactory.create(engine, config.assets,
                                                    flip_channels=False,
                                                    scale=config.scale,
                                                    mean=config.mean,
                                                    padding=True,
                                                    transpose=True,
                                                    order=InputShapeOrder.NCHW)
        # mask
        self.mask_threshold: float = 0.01

        # set padding color
        self.engine.padding_color = (0, 0, 0)

        # output names
        self.segments_logits_name = "float_segments"
        self.part_heatmaps_name = "float_part_heatmaps"

        self.heatmaps_name = "float_heatmaps"
        self.long_offsets_name = "float_long_offsets"
        self.short_offsets_name = "float_short_offsets"

        self.displacement_fwd_name = "displacement_fwd"
        self.displacement_bwd_name = "displacement_bwd"

        self.max_pose_detection = 1

        self.debug = False

    def setup(self):
        self.engine.setup()

        self.segments_logits_name = self._get_fuzzy_output_name(self.segments_logits_name)
        self.part_heatmaps_name = self._get_fuzzy_output_name(self.part_heatmaps_name)

        self.heatmaps_name = self._get_fuzzy_output_name(self.heatmaps_name)
        self.long_offsets_name = self._get_fuzzy_output_name(self.long_offsets_name)
        self.short_offsets_name = self._get_fuzzy_output_name(self.short_offsets_name)

        self.displacement_bwd_name = self._get_fuzzy_output_name(self.displacement_bwd_name)
        self.displacement_fwd_name = self._get_fuzzy_output_name(self.displacement_fwd_name)

    def process(self, image: np.ndarray) -> ResultList[BodyPixPose]:
        output = self.engine.process(image)
        tensor_size = output.image_size

        # segments
        segments_logits = output[self.segments_logits_name]
        part_heatmap_logits = output[self.part_heatmaps_name]

        # keypoints
        heatmap_logits = output[self.heatmaps_name]
        long_offsets = output[self.long_offsets_name]
        short_offsets = output[self.short_offsets_name]

        # displacement
        displacement_bwd = output[self.displacement_bwd_name]
        displacement_fwd = output[self.displacement_fwd_name]

        if self.debug:
            self._visualize_heatmaps(heatmap_logits)

        # prepare outputs
        segments_logits = self._prepare_output(segments_logits)
        part_heatmap_logits = self._prepare_output(part_heatmap_logits)

        heatmap_logits = self._prepare_output(heatmap_logits)
        short_offsets = self._prepare_output(short_offsets)
        displacement_bwd = self._prepare_output(displacement_bwd)
        displacement_fwd = self._prepare_output(displacement_fwd)

        image_size = Size2D.from_image(image)
        padding = self._calculate_padding(image_size, output.image_size)

        # segment logits hack
        h, w = segments_logits.shape[:2]
        sig2 = np.zeros(shape=(h + 1, w + 1, 1))
        sig2[0:h, 0:w, :] = segments_logits[:]
        segments_logits = sig2

        # bodypix decoding
        raw_poses = self._decode_poses(heatmap_logits, short_offsets, displacement_fwd, displacement_bwd)

        mask = self._decode_segment(segments_logits, image_size, output.image_size,
                                    padding, self.mask_threshold)
        mask = (mask * 255).astype(np.uint8)

        segmentation_masks = self._decode_segment(part_heatmap_logits, image_size, output.image_size,
                                                  padding, self.mask_threshold)

        # debugging code
        if False:
            pre_processed = self.engine.pre_process_image(image, self.engine.first_input_name, flip_channels=False,
                                                          padding=True)
            img: np.ndarray = pre_processed[0]
            img = np.rollaxis(img.squeeze(), 0, 3).astype(np.uint8)

            cv2.imshow("Input", img)

            segments_logits = sigmoid(segments_logits)
            # n_mask = cv2.normalize(segments_logits,  None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            # b_mask = segments_logits.astype(np.uint8)
            b_mask = cv2.resize(segments_logits, (int(output.image_size.width), int(output.image_size.height)),
                                interpolation=cv2.INTER_LANCZOS4)
            b_mask = np.expand_dims(b_mask, axis=2)
            b_mask = (b_mask * 255).astype(np.uint8)
            cv2.imshow("Segment", b_mask)

            hand_mask = segmentation_masks[:, :, 10]
            b_hand_mask = cv2.resize(hand_mask, (int(output.image_size.width), int(output.image_size.height)),
                                     interpolation=cv2.INTER_NEAREST)
            b_hand_mask = np.expand_dims(b_hand_mask, axis=2)
            b_hand_mask = b_hand_mask.astype(np.uint8) * 255

            # img[:, :, 0] = b_mask[:, :, 0]
            img[:, :, 2] = b_mask[:, :, 0]

            cv2.imshow("Combined", img)
            cv2.waitKey(0)

        # fix format of masks
        mask = mask.squeeze()
        segmentation_masks = np.transpose(segmentation_masks, (2, 0, 1))

        # visiongraph conversion
        results = ResultList()
        for raw_pose in raw_poses:
            score = raw_pose.score
            key_points: List[Tuple[float, float, float, float]] = []

            kp_ordered = sorted(list(raw_pose.keypoints.values()), key=lambda x: PART_NAMES.index(x.part))

            for kp in kp_ordered:
                key_points.append((kp.position.x / tensor_size.width,
                                   kp.position.y / tensor_size.height,
                                   0, 1.0))

            pose = BodyPixPose(float(score), list_of_vector4D(key_points), mask, segmentation_masks)
            pose.map_coordinates(output.image_size, Size2D.from_image(image), src_roi=output.padding_box)
            results.append(pose)

        return results

    def _get_fuzzy_output_name(self, name: str) -> Optional[str]:
        names = self.engine.output_names
        for output_name in names:
            if name in output_name:
                return output_name
        raise Exception(f"Output Name '{name}' not found in {names}")

    def _visualize_heatmaps(self, heatmap_logits: np.ndarray):
        import matplotlib.pyplot as plt

        hmaps = np.asarray(heatmap_logits[0])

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
            scoresBuffer=heatmap_logits,
            offsetsBuffer=short_offsets,
            displacementsFwdBuffer=displacement_fwd,
            displacementsBwdBuffer=displacement_bwd,
            outputStride=self.stride,
            maxPoseDetections=self.max_pose_detection,
            scoreThreshold=self.min_score
        )

        return poses

    def _decode_segment(self, segments_logits: np.ndarray,
                        original_size: Size2D, model_input_size: Size2D,
                        padding: Padding, threshold: float) -> np.ndarray:
        tensors = scale_and_crop_to_input_tensor_shape(
            segments_logits,
            int(original_size.height), int(original_size.width),
            int(model_input_size.height), int(model_input_size.width),
            padding=padding, apply_sigmoid_activation=True, resize_method=None,
            skip_padding_and_resize=False
        )

        return to_mask_tensor(tensors, threshold)

    def _calculate_padding(self, input_size: Size2D, target_size: Size2D) -> Padding:
        input_height, input_width = input_size.height, input_size.width
        target_aspect = target_size.width / target_size.height
        aspect = input_width / input_height
        if aspect < target_aspect:
            # pads the width
            padding = Padding(
                top=0,
                bottom=0,
                left=round(0.5 * (target_aspect * input_height - input_width)),
                right=round(0.5 * (target_aspect * input_height - input_width))
            )
        else:
            # pads the height
            padding = Padding(
                top=round(0.5 * ((1.0 / target_aspect) * input_width - input_height)),
                bottom=round(0.5 * ((1.0 / target_aspect) * input_width - input_height)),
                left=0,
                right=0
            )

        return padding

    def _prepare_output(self, tensor: np.ndarray) -> np.ndarray:
        t = np.asarray(tensor[0])
        if self.engine.order == InputShapeOrder.NCHW:
            t = np.rollaxis(t, 0, 3)
        return t

    def release(self):
        self.engine.release()

    @staticmethod
    def create(config: BodyPixPoseConfig = BodyPixPoseConfig.RESNET_S16_480x640_FP32) -> "BodyPixPoseEstimator":
        return BodyPixPoseEstimator(config.value)
