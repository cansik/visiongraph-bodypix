# visiongraph-bodypix [![PyPI](https://img.shields.io/pypi/v/visiongraph-bodypix)](https://pypi.org/project/visiongraph-bodypix/)

[BodyPix](https://blog.tensorflow.org/2019/11/updated-bodypix-2.html) pose estimation and body part segmentation for [Visiongraph](https://github.com/cansik/visiongraph). Each detection includes 17 COCO landmarks, a foreground mask and a map of 24 body parts.

![BodyPix pose landmarks and body-part segmentation on a synthetic image](https://raw.githubusercontent.com/cansik/visiongraph-bodypix/main/documentation/bodypix.jpg)

## Installation

Requires Python 3.12 or newer.

```bash
pip install "visiongraph-bodypix>=0.2.0"
```

## Usage

```python
import cv2
from visiongraph_bodypix import BodyPixBackend, BodyPixPoseEstimator

estimator = BodyPixPoseEstimator.create(backend=BodyPixBackend.ONNX)
estimator.setup()

image = cv2.imread("person.jpg")
for pose in estimator.process(image):
    cv2.imwrite("mask.png", pose.mask)
    pose.annotate(image, show_info=False)
    cv2.imwrite("pose.png", image)
    parts = pose.colored_part_map
    parts[pose.mask < 128] = 0
    cv2.imwrite("parts.png", parts)

estimator.release()
```

The 640×480 model downloads on first use. ONNX Runtime on CPU is the default.
Use `BodyPixBackend.COREML` for GPU acceleration on macOS. For native OpenVINO, install
`pip install "visiongraph-bodypix[openvino]>=0.2.0"` and select `BodyPixBackend.OPENVINO`.

## Development

Run `uv sync` from the project directory.

- `make test` runs the tests.
- `make benchmark` compares predictions and timings with TensorFlow and evaluates masks on [Penn-Fudan](https://www.cis.upenn.edu/~jshi/ped_html/). Reports and previews go to `.benchmark/`.
- `make export` converts the TensorFlow model to ONNX. To export all five sizes, run `uv run --group export python convert.py --repository-dir models/upload`.

To benchmark a different backend, run one of the following commands.

```bash
uv run --group benchmark python -m benchmark.compare --backend coreml
uv run --extra openvino --group benchmark python -m benchmark.compare --backend openvino
```
