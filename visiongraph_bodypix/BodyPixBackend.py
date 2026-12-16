from enum import StrEnum


class BodyPixBackend(StrEnum):
    ONNX = "onnx"
    COREML = "coreml"
    OPENVINO = "openvino"
