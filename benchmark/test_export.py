from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pytest
from visiongraph.data.LocalAsset import LocalAsset
from visiongraph.util import ImageUtils

from benchmark.assets import DEFAULT_MODEL, cases
from visiongraph_bodypix import BodyPixBackend, BodyPixPoseConfig, BodyPixPoseEstimator
from visiongraph_bodypix.BodyPixPoseConfig import MODEL_REVISION, BodyPixAsset

ASSETS = Path(".benchmark/assets")
MODELS = ASSETS / MODEL_REVISION
MODEL_PATH = MODELS / DEFAULT_MODEL.name


def test_default_backend():
    for estimator in (
        BodyPixPoseEstimator.create(),
        BodyPixPoseEstimator.from_onnx(),
        BodyPixPoseEstimator(DEFAULT_MODEL),
    ):
        assert estimator.backend is BodyPixBackend.ONNX
        assert estimator.providers == ["CPUExecutionProvider"]


def test_backend_selection():
    estimator = BodyPixPoseEstimator.create(backend=BodyPixBackend.COREML)
    assert estimator.backend is BodyPixBackend.COREML
    assert estimator.providers[0][0] == "CoreMLExecutionProvider"
    assert BodyPixBackend("openvino") is BodyPixBackend.OPENVINO
    with pytest.raises(ValueError):
        BodyPixPoseEstimator.create(backend="unknown")


def test_openvino_is_opt_in(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "openvino", None)
    estimator = BodyPixPoseEstimator.create(backend=BodyPixBackend.OPENVINO)
    monkeypatch.setattr(estimator, "model_asset", LocalAsset(MODEL_PATH))
    with pytest.raises(ImportError, match=r"visiongraph-bodypix\[openvino\]"):
        estimator.setup()


def test_coreml_unavailable(monkeypatch):
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    estimator = BodyPixPoseEstimator.from_onnx(MODEL_PATH, backend=BodyPixBackend.COREML)
    with pytest.raises(RuntimeError, match="does not support Core ML"):
        estimator.setup()


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Run make benchmark first")
def test_cpu_inference():
    estimator = BodyPixPoseEstimator.from_onnx(MODEL_PATH)
    estimator.setup()
    assert estimator.model.input_size == (640, 480)
    mask, parts, joints = estimator.model(np.zeros((480, 640, 3), dtype=np.uint8))
    assert mask.shape == (480, 640, 3)
    assert parts.shape == (480, 640, 1)
    assert joints.shape == (1200, 4)


@pytest.mark.skipif(
    not MODEL_PATH.exists()
    or not all((ASSETS / name).exists() for name in ("saved_model.pb", "pose.jpg", "messi5.jpg", "astronaut.png")),
    reason="Run make benchmark first",
)
def test_export_matches_stride_grid():
    tf = pytest.importorskip("tensorflow")
    predict = tf.saved_model.load(str(ASSETS)).signatures["serving_default"]
    estimator = BodyPixPoseEstimator.from_onnx(MODEL_PATH)
    estimator.setup()

    # Independent sampling of the TensorFlow logits at the stride-16 grid locations.
    y, x = np.mgrid[:480, :640].astype(np.float32) / 16
    for name, image in cases(ASSETS).items():
        padded, _ = ImageUtils.resize_and_pad(image, (640, 480), color=(114, 114, 114))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb -= [123.15, 115.90, 103.06]
        outputs = predict(sub_2=tf.constant(rgb[None]))

        def sample(key):
            return cv2.remap(outputs[key][0].numpy(), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        expected = sample("float_segments") >= np.log(0.6 / 0.4)
        parts = sample("float_part_heatmaps").argmax(axis=-1)
        result = estimator.process(padded)[0]
        assert np.mean(expected == (result.mask > 0)) > 0.9999, name
        assert np.mean(parts[expected] == result.body_parts_map[expected]) > 0.999, name


def test_dynamic_batch():
    path = MODELS / BodyPixPoseConfig.RESNET_S16_384x288.value.name
    if not path.exists():
        pytest.skip("Run the benchmark with --model 384x288 first")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    images = np.random.default_rng(0).uniform(0, 255, (2, 3, 384, 288)).astype(np.float32)
    batch = session.run(None, {"input": images})
    for index, image in enumerate(images):
        single = session.run(None, {"input": image[None]})
        for outputs, expected in zip(batch, single, strict=True):
            np.testing.assert_allclose(outputs[index], expected[0], atol=1e-5)


def test_repository_cache_ignores_unversioned_models(tmp_path, monkeypatch):
    monkeypatch.setenv("VISIONGRAPH_ASSET_DIR", str(tmp_path))
    (tmp_path / DEFAULT_MODEL.name).write_bytes(b"old")
    current = tmp_path / "bodypix" / MODEL_REVISION / DEFAULT_MODEL.name
    current.parent.mkdir(parents=True)
    current.write_bytes(b"current")

    asset = BodyPixAsset(480, 640)
    assert Path(asset.path) == current
    assert MODEL_REVISION in asset.repository_url
    assert asset.download(tmp_path / "bodypix") == current


def test_empty_detection():
    class EmptyModel:
        input_size = (32, 32)

        def __call__(self, image):
            return image, image[..., 0], np.empty((0, 4))

    estimator = BodyPixPoseEstimator.from_onnx()
    estimator.model = EmptyModel()
    assert len(estimator.process(np.zeros((32, 32, 3), dtype=np.uint8))) == 0
