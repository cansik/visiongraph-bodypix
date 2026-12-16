import json
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from benchmark import penn_fudan
from benchmark.penn_fudan import mask_scores, samples


def test_instance_ids_are_one_foreground(tmp_path):
    path = tmp_path / "sample.zip"
    labels = np.array([[0, 1], [2, 0]], dtype=np.uint8)
    with ZipFile(path, "w") as archive:
        archive.writestr("PennFudanPed/PNGImages/test.png", cv2.imencode(".png", labels)[1].tobytes())
        archive.writestr("PennFudanPed/PedMasks/test_mask.png", cv2.imencode(".png", labels)[1].tobytes())

    ((name, image, mask),) = samples(path)
    assert name == "test"
    assert image.shape == (2, 2, 3)
    np.testing.assert_array_equal(mask, labels > 0)


def test_mask_scores():
    expected = np.array([[True, True, False, False]])
    actual = np.array([[True, False, True, True]])
    assert mask_scores(expected, actual) == {"iou": 0.25, "precision": pytest.approx(1 / 3), "recall": 0.5}
    assert mask_scores(expected, np.zeros_like(expected)) == {"iou": 0, "precision": 0, "recall": 0}
    with pytest.raises(ValueError):
        mask_scores(expected, actual.T)


def test_report_is_json_serializable(monkeypatch):
    mask = np.array([[True, False]])
    monkeypatch.setattr(penn_fudan, "samples", lambda _: ((str(i), None, mask) for i in range(170)))
    reference = SimpleNamespace(process=lambda _: SimpleNamespace(mask=~mask))
    candidate = SimpleNamespace(process=lambda _: SimpleNamespace(mask=mask))
    report = penn_fudan.evaluate(None, reference, candidate)
    assert json.loads(json.dumps(report, allow_nan=False))["candidate_iou_wins"] == 170
