import numpy as np
import pytest

from clashcv.constants import units_for_card
from clashcv.detection.grow import grow, relative


def test_new_classes_start_from_their_closest_relative():
    known = {"wizard1", "musketeer0", "musketeer1", "bar"}
    assert relative("wizard0", known) == "wizard1"
    assert relative("musketeer-hero0", known) == "musketeer0"
    assert relative("wizard-evolution0", known) == "wizard1"
    assert relative("rune-giant1", known) is None


def test_growing_keeps_old_predictions(tmp_path):
    pytest.importorskip("ultralytics")
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    m = DetectionModel("yolov8n.yaml", nc=120, verbose=False)
    m.names = {i: f"u{i}1" for i in range(120)}
    torch.save({"model": m, "train_args": {}}, tmp_path / "a.pt")
    out = grow(tmp_path / "a.pt", [*(f"u{i}1" for i in range(120)), "u30", "new1"], tmp_path / "b.pt")
    x = torch.rand(1, 3, 64, 64)
    a, b = (YOLO(str(p)).model.float().eval()(x)[0].detach().numpy() for p in (tmp_path / "a.pt", out))
    assert b.shape[1] == a.shape[1] + 2
    assert np.allclose(a, b[:, :124], atol=0.05 * np.abs(a).max())
    assert np.allclose(b[:, 124], b[:, 4 + 3])  # u30 is u31 on the other side
    assert YOLO(str(out)).names[121] == "new1"


def test_hero_counts_as_its_card():
    assert "musketeer-hero" in units_for_card("musketeer")
    assert "skeleton-hero" in units_for_card("skeletons")
