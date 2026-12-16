from pathlib import Path

import cv2
from visiongraph.util.NetworkUtils import prepare_data_file

from visiongraph_bodypix.BodyPixPoseConfig import BodyPixPoseConfig

DEFAULT_MODEL = BodyPixPoseConfig.RESNET_S16_480x640.value
PENN_FUDAN = "PennFudanPed.zip"
ASSETS = {
    PENN_FUDAN: "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip",
    "pose.jpg": "https://storage.googleapis.com/mediapipe-assets/pose.jpg",
    "messi5.jpg": "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/messi5.jpg",
    "astronaut.png": "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/astronaut.png",
    "saved_model.pb": "https://github.com/cansik/data-storage/releases/download/bodypix/bodypix-resnet50-s16-480x640.pb",
}


def prepare_asset(directory: Path, name: str) -> Path:
    return Path(prepare_data_file(str((directory / name).resolve()), ASSETS[name]))


def prepare_assets(directory: Path, penn_fudan: bool):
    for name in ASSETS:
        if name == PENN_FUDAN and not penn_fudan:
            continue
        prepare_asset(directory, name)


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
