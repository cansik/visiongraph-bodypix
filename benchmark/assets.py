import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import requests

PENN_FUDAN = "PennFudanPed.zip"
ASSETS = {
    PENN_FUDAN: (
        "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip",
        "9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2",
    ),
    "pose.jpg": (
        "https://storage.googleapis.com/mediapipe-assets/pose.jpg",
        "c8a830ed683c0276d713dd5aeda28f415f10cd6291972084a40d0d8b934ed62b",
    ),
    "messi5.jpg": (
        "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/messi5.jpg",
        "1d570e49654e84c7a943918537bd9e5e1ef82920152e147c834006e235be97c9",
    ),
    "astronaut.png": (
        "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/astronaut.png",
        "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
    ),
    "saved_model.pb": (
        "https://github.com/cansik/data-storage/releases/download/bodypix/bodypix-resnet50-s16-480x640.pb",
        "0ae273dd303bca15a5d03fb4b05a85a5e68c150651cdd3083bf2645ab03410a0",
    ),
    "bodypix.onnx": (
        "https://huggingface.co/cansik/visiongraph/resolve/main/bodypix_resnet50_stride16_1x3x480x640.onnx",
        "feb98d98849d09afaf7732f2395dd8585db7ef0156259bd9c2a664bdccfc92c2",
    ),
}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare_assets(directory: Path, onnx_model: Path | None, penn_fudan: bool) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in ASSETS.items():
        if name == PENN_FUDAN and not penn_fudan:
            continue
        if name == "bodypix.onnx" and onnx_model is not None:
            continue
        path = directory / name
        if not path.exists():
            print(f"Downloading {name}")
            with TemporaryDirectory(dir=directory) as tmp:
                download = Path(tmp) / name
                with requests.get(url, stream=True, timeout=60) as response, download.open("wb") as file:
                    response.raise_for_status()
                    for chunk in response.iter_content(1024 * 1024):
                        file.write(chunk)
                if sha256(download) != digest:
                    raise ValueError(f"Unexpected SHA-256 for {url}")
                download.replace(path)
        elif sha256(path) != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")
    return onnx_model or directory / "bodypix.onnx"


def cases(directory: Path) -> dict:
    pose = cv2.imread(str(directory / "pose.jpg"))
    # Keep scale fixed and move the whole person by eight output strides.
    center = cv2.copyMakeBorder(cv2.resize(pose, (640, 426)), 27, 27, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return {
        "center": center,
        "left": cv2.copyMakeBorder(center[:, 128:], 0, 0, 0, 128, cv2.BORDER_REPLICATE),
        "right": cv2.copyMakeBorder(center[:, :-128], 0, 0, 128, 0, cv2.BORDER_REPLICATE),
        "landscape": cv2.imread(str(directory / "messi5.jpg")),
        "square": cv2.imread(str(directory / "astronaut.png")),
        "portrait": pose[:, 220:800],
    }
