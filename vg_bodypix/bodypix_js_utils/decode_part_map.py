# based on:
# https://github.com/tensorflow/tfjs-models/blob/body-pix-v2.0.4/body-pix/src/decode_part_map.ts

import numpy as np

DEFAULT_DTYPE = (
    np.int32
)


def to_mask_tensor(
        segment_scores: np.ndarray,
        threshold: float,
        dtype: type = DEFAULT_DTYPE
) -> np.ndarray:
    return (segment_scores > threshold).astype(dtype)
