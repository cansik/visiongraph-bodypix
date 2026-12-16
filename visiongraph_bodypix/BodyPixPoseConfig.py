from enum import Enum
from pathlib import Path

from visiongraph.data.RepositoryAsset import RepositoryAsset
from visiongraph.util.NetworkUtils import get_asset_dir, prepare_data_file

MODEL_REVISION = "cb9a85ab895c6bd96775af9c8e2a16e5b12b924c"
MODEL_URL = f"https://huggingface.co/cansik/visiongraph/resolve/{MODEL_REVISION}/"


class BodyPixAsset(RepositoryAsset):
    def __init__(self, height: int, width: int, dynamic_batch: bool = False):
        batch = "N" if dynamic_batch else "1"
        super().__init__(f"bodypix_resnet50_stride16_{batch}x3x{height}x{width}.onnx", repository_url=MODEL_URL)
        self.size = (width, height)
        self.dynamic_batch = dynamic_batch

    def download(self, directory: Path) -> Path:
        path = directory / MODEL_REVISION / self.name
        return Path(prepare_data_file(str(path.resolve()), self.repository_url + self.name))

    def prepare(self):
        self._local_path = str(self.download(Path(get_asset_dir()) / "bodypix"))


class BodyPixPoseConfig(Enum):
    RESNET_S16_256x320 = BodyPixAsset(256, 320)
    RESNET_S16_384x288 = BodyPixAsset(384, 288, dynamic_batch=True)
    RESNET_S16_480x640 = BodyPixAsset(480, 640)
    RESNET_S16_640x640 = BodyPixAsset(640, 640)
    RESNET_S16_736x1280 = BodyPixAsset(736, 1280)
