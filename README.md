# visiongraph-bodypix
A BodyPix implementation for visiongraph.

## CPU benchmark

`make benchmark` compares the 640×480 ResNet50 ONNX export (OpenVINO) with TensorFlow on six cases from three photos.
It also scores both models against 170 [Penn-Fudan](https://www.cis.upenn.edu/~jshi/ped_html/) masks, averaging IoU, precision and recall per image.
The first run downloads the models and images (~236 MiB) to `.benchmark/assets`. Use `--skip-penn-fudan` for a quick run.
Run `uv run --locked --group benchmark python -m benchmark.compare --runtime onnx` for ONNX Runtime.
Use `--onnx-model path/to/model.onnx --output .benchmark/trial.json` to compare a new export.

Reports and previews go to `.benchmark/`. Part agreement uses shared foreground, part IoU includes mask errors.
Joint errors use matched IDs in original image pixels. Timings include preprocessing and decoding after one warm-up per case.
