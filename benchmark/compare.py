import argparse
import json
import platform
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from tf_bodypix.api import load_model
from tf_bodypix.model import BodyPixModelWrapper, ModelArchitectureNames
from visiongraph.data.LocalAsset import LocalAsset
from visiongraph.util import ImageUtils

from benchmark import penn_fudan
from benchmark.assets import DEFAULT_MODEL, PENN_FUDAN, cases, prepare_assets
from benchmark.metrics import Prediction, compare
from benchmark.preview import save_preview
from visiongraph_bodypix import BodyPixBackend, BodyPixPoseConfig, BodyPixPoseEstimator
from visiongraph_bodypix.BodyPixPoseConfig import MODEL_REVISION

MODELS = {config.name.removeprefix("RESNET_S16_"): config.value for config in BodyPixPoseConfig}
MASK_THRESHOLD = 0.6
JOINT_THRESHOLD = 0.2


class Reference(BodyPixModelWrapper):
    def __init__(self, directory: Path, size: tuple[int, int]):
        self.size = size
        model = load_model(str(directory), output_stride=16, architecture_name=ModelArchitectureNames.RESNET_50)
        super().__init__(model.predict_fn, model.output_stride)

    def get_bodypix_input_size(self, original_size):
        # The ONNX export has a fixed input. Skip tf-bodypix's internal downsampling.
        return original_size

    def process(self, image: np.ndarray) -> Prediction:
        h, w = image.shape[:2]
        padded, box = ImageUtils.resize_and_pad(image, self.size, color=(114, 114, 114))
        result = self.predict_single(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))

        def restore(array):
            crop = ImageUtils.roi(np.asarray(array, dtype=np.uint8).squeeze(), box)
            return cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST)

        mask = restore(result.get_mask(MASK_THRESHOLD)).astype(bool)
        parts = restore(result.get_scaled_part_segmentation())
        poses = result.get_poses()
        joints = {}
        if poses:
            for i, point in poses[0].keypoints.items():
                # tf-bodypix 0.4.2 decodes raw heatmap logits, ONNX returns probabilities.
                if 1 / (1 + np.exp(-point.score)) >= JOINT_THRESHOLD:
                    joints[int(i)] = (
                        (point.position.x - box.x_min) * w / box.width,
                        (point.position.y - box.y_min) * h / box.height,
                    )
        return Prediction(mask, parts, joints)


class Candidate:
    def __init__(self, path: Path, backend: BodyPixBackend):
        self.estimator = BodyPixPoseEstimator(
            LocalAsset(path), backend=backend, min_score=JOINT_THRESHOLD, mask_min_score=MASK_THRESHOLD
        )
        if backend is BodyPixBackend.OPENVINO:
            self.estimator.providers = ["CPU"]
        self.estimator.setup()
        self.size = self.estimator.model.input_size

    def process(self, image: np.ndarray) -> Prediction:
        h, w = image.shape[:2]
        results = self.estimator.process(image)
        if not results:
            return Prediction(np.zeros((h, w), bool), np.zeros((h, w), np.uint8), {})
        pose = results[0]
        points = pose.landmarks
        joints = {i: (points.x[i] * w, points.y[i] * h) for i, score in enumerate(points.t) if score >= JOINT_THRESHOLD}
        return Prediction(pose.mask >= 128, pose.body_parts_map, joints)


def measure(model, image, repeats):
    prediction = model.process(image)  # warm up separately for each shape
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        model.process(image)
        samples.append((perf_counter() - start) * 1000)
    return prediction, {"p50_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95))}


def main():
    parser = argparse.ArgumentParser(description="Compare ResNet50 stride 16 BodyPix pipelines")
    parser.add_argument("--backend", type=BodyPixBackend, choices=list(BodyPixBackend), default=BodyPixBackend.ONNX)
    parser.add_argument("--assets", type=Path, default=Path(".benchmark/assets"))
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", choices=MODELS, help="Published input shape (height x width, default 480x640)")
    models.add_argument("--onnx-model", type=Path, help="Use a local ONNX export")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--skip-penn-fudan", action="store_true", help="Run only the six comparison cases")
    args = parser.parse_args()
    if args.backend is BodyPixBackend.OPENVINO and find_spec("openvino") is None:
        parser.error(
            "OpenVINO requires the openvino extra. Run uv run --extra openvino --group benchmark python -m benchmark.compare --backend openvino"
        )
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    model = MODELS[args.model] if args.model else DEFAULT_MODEL
    path = args.onnx_model or model.download(args.assets)
    prepare_assets(args.assets, not args.skip_penn_fudan)
    suffix = f"-{args.model}" if args.model else ""
    output = args.output or Path(f".benchmark/{args.backend}{suffix}.json")
    report = {
        "backend": args.backend.value,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            name: version(name)
            for name in (
                "tensorflow",
                "tf-bodypix",
                "visiongraph",
                "openvino" if args.backend is BodyPixBackend.OPENVINO else "onnxruntime",
                "opencv-contrib-python",
                "numpy",
            )
        },
        "onnx_model": path.name,
        "model_revision": MODEL_REVISION if args.onnx_model is None else None,
        "repeats": args.repeats,
        "cases": {},
    }
    if output.suffix != ".json":
        parser.error("--output must be a .json file")
    try:
        start = perf_counter()
        candidate = Candidate(path, args.backend)
        report["candidate_setup_ms"] = (perf_counter() - start) * 1000
        start = perf_counter()
        reference = Reference(args.assets, candidate.size)
        report["tf_setup_ms"] = (perf_counter() - start) * 1000
        print("case         mask IoU   parts   joints   error px   TF p50 ms   candidate p50 ms")
        for name, image in cases(args.assets).items():
            expected, tf_time = measure(reference, image, args.repeats)
            actual, backend_time = measure(candidate, image, args.repeats)
            metrics = compare(expected, actual)
            save_preview(output.parent / output.stem / f"{name}.png", image, expected, actual, args.backend)
            report["cases"][name] = {
                "size": list(image.shape[:2][::-1]),
                "tf": tf_time,
                "candidate": backend_time,
                **metrics,
            }
            values = [
                f"{value:.3f}" if value is not None else "n/a"
                for value in (metrics["mask_iou"], metrics["part_agreement"], metrics["mean_joint_error_px"])
            ]
            joints = f"{metrics['matched_joints']}/{metrics['reference_joints']}"
            print(
                f"{name:12} {values[0]:>8} {values[1]:>7} {joints:>8} {values[2]:>10} {tf_time['p50_ms']:>11.1f} {backend_time['p50_ms']:>18.1f}"
            )
        if not args.skip_penn_fudan:
            print("Evaluating Penn-Fudan masks...")
            scores = penn_fudan.evaluate(args.assets / PENN_FUDAN, reference, candidate)
            report["penn_fudan"] = scores
            for model, values in scores["mean"].items():
                print(
                    f"{model:12} IoU {values['iou']:.3f}   precision {values['precision']:.3f}   recall {values['recall']:.3f}"
                )
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
