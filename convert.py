"""Export the frozen BodyPix ResNet50 stride-16 SavedModel for ONNX Runtime."""

import argparse
from pathlib import Path

import onnx
import tensorflow as tf
import tf2onnx

from benchmark.assets import prepare_asset
from visiongraph_bodypix.BodyPixPoseConfig import BodyPixPoseConfig


def convert(directory: Path, width: int, height: int, dynamic_batch: bool = False) -> onnx.ModelProto:
    if any(n <= 0 or n % 16 for n in (width, height)):
        raise ValueError("Width and height must be positive multiples of 16")

    predict = tf.saved_model.load(str(directory)).signatures["serving_default"]

    batch = None if dynamic_batch else 1

    @tf.function(input_signature=[tf.TensorSpec([batch, 3, height, width], tf.float32, name="input")])
    def bodypix(image):
        rgb = tf.transpose(image, [0, 2, 3, 1])
        outputs = predict(sub_2=rgb - tf.constant([123.15, 115.90, 103.06]))

        # Grid cell (i, j) is centered on input pixel (16*i, 16*j).
        def resize(name):
            return tf.raw_ops.ResizeBilinear(
                images=outputs[name], size=[height, width], align_corners=False, half_pixel_centers=False
            )

        background = tf.sigmoid(resize("float_segments")) < 0.6
        mask = tf.transpose(tf.where(background, 0.0, 255.0), [0, 3, 1, 2])
        parts = tf.argmax(resize("float_part_heatmaps"), axis=3)
        parts = tf.where(background[..., 0], tf.zeros_like(parts), parts)

        # Each grid cell predicts a joint ID, confidence and offset from its stride origin.
        scores = outputs["float_heatmaps"]
        labels = tf.argmax(scores, axis=-1, output_type=tf.int32)
        dy, dx = tf.split(outputs["float_short_offsets"], 2, axis=-1)
        y, x = tf.meshgrid(
            tf.range(0, height, 16, dtype=tf.float32), tf.range(0, width, 16, dtype=tf.float32), indexing="ij"
        )

        def select(data):
            return tf.gather(data, labels, batch_dims=3, axis=3)

        xy = tf.stack([select(dx) + x, select(dy) + y], axis=-1)
        xy = tf.cast(tf.cast(xy, tf.int32), tf.float32)
        joints = tf.concat([tf.cast(labels[..., None], tf.float32), tf.sigmoid(select(scores))[..., None], xy], axis=-1)
        return (
            tf.concat([mask] * 3, axis=1),
            parts[:, None],
            tf.reshape(joints, [-1, (height // 16) * (width // 16), 4]),
        )

    model, _ = tf2onnx.convert.from_function(bodypix, input_signature=bodypix.input_signature, opset=17)
    finalize_graph(model)
    onnx.helper.set_model_props(model, {"bodypix.mask_alignment": "input_pixels", "bodypix.input": "RGB_0_255"})
    if dynamic_batch:
        for value in [*model.graph.input, *model.graph.output]:
            value.type.tensor_type.shape.dim[0].dim_param = "N"
    onnx.checker.check_model(model, full_check=True)
    return model


def finalize_graph(model: onnx.ModelProto):
    graph = model.graph
    for node in graph.node:
        # Core ML requires the pad parameter even for an unpadded MaxPool.
        if node.op_type == "MaxPool" and not any(a.name in ("auto_pad", "pads") for a in node.attribute):
            node.attribute.append(onnx.helper.make_attribute("pads", [0, 0, 0, 0]))

    # OpenVINO uses these names to configure the threshold at setup.
    (threshold,) = [node for node in graph.node if node.op_type == "Less"]
    threshold.name = "mask_score_threshold_less"
    names = {threshold.input[1]: "mask_score_threshold"}
    outputs = ("foreground_mask_zero_or_255", "colored_mask_classid", "keypoints_classidscorexy")
    names.update({output.name: name for output, name in zip(graph.output, outputs, strict=True)})
    for value in [*graph.initializer, *graph.value_info, *graph.output]:
        value.name = names.get(value.name, value.name)
    for node in graph.node:
        for edges in (node.input, node.output):
            for index, name in enumerate(edges):
                if name in names:
                    edges[index] = names[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved-model", type=Path, help="Local SavedModel directory instead of the pinned download")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path)
    destination.add_argument(
        "--repository-dir", type=Path, help="Export every repository model with its published filename"
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    if args.repository_dir and (args.width, args.height) != (640, 480):
        parser.error("Repository exports use the sizes defined by BodyPixPoseConfig")
    source = args.saved_model or prepare_asset(Path(".benchmark/assets"), "saved_model.pb").parent
    if args.repository_dir:
        args.repository_dir.mkdir(parents=True, exist_ok=True)
        for config in BodyPixPoseConfig:
            asset = config.value
            model = convert(source, *asset.size, dynamic_batch=asset.dynamic_batch)
            onnx.save(model, args.repository_dir / asset.name)
            print(f"Saved {asset.name}")
        return

    output = args.output or Path("models/upload") / f"bodypix_resnet50_stride16_1x3x{args.height}x{args.width}.onnx"
    model = convert(source, args.width, args.height)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
