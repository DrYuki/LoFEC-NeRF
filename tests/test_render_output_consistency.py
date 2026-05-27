import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.render_lom_outputs import compute_metrics, error_vis, side_by_side, target_from_batch


def test_low_light_uses_low_target():
    batch = {
        "rgb": torch.full((4, 3), 0.1),
        "rgb_normal": torch.full((4, 3), 0.8),
    }
    target, source = target_from_batch(batch, "low_light", "low")
    assert source == "low"
    assert torch.allclose(target, batch["rgb"])


def test_normal_light_uses_normal_target():
    batch = {
        "rgb": torch.full((4, 3), 0.1),
        "rgb_normal": torch.full((4, 3), 0.8),
    }
    target, source = target_from_batch(batch, "normal_light", "low")
    assert source == "normal"
    assert torch.allclose(target, batch["rgb_normal"])


def test_normal_light_without_normal_gt_is_missing():
    target, source = target_from_batch({"rgb": torch.zeros(4, 3)}, "normal_light", "low")
    assert target is None
    assert source == "missing"


def test_metrics_reject_shape_mismatch():
    pred = np.zeros((2, 2, 3), dtype=np.float32)
    gt = np.zeros((2, 3, 3), dtype=np.float32)
    try:
        compute_metrics(pred, gt)
    except ValueError as exc:
        assert "shape mismatch" in str(exc)
    else:
        raise AssertionError("compute_metrics should reject mismatched pred/GT shapes")


def test_error_map_and_side_by_side_are_deterministic():
    red = np.zeros((2, 2, 3), dtype=np.float32)
    green = np.zeros_like(red)
    blue = np.zeros_like(red)
    red[..., 0] = 1.0
    green[..., 1] = 1.0
    blue[..., 2] = 1.0
    panel = side_by_side([red, green, blue])
    assert panel.shape == (2, 6, 3)
    assert panel[:, :2, 0].max() == 255
    assert panel[:, 2:4, 1].max() == 255
    assert panel[:, 4:6, 2].max() == 255
    err = error_vis(red, green)
    assert err.shape == red.shape
    assert np.isfinite(err).all()


def test_render_index_records_view_and_paths(tmp_path):
    index = {
        "scene": "buu",
        "split": "test",
        "render_mode": "low_light",
        "entries": [
            {
                "view_index": 0,
                "pose_index": 0,
                "render_mode": "low_light",
                "gt_source": "low",
                "paths": {"pred": "000_pred.png", "gt": "000_gt.png"},
            }
        ],
    }
    path = tmp_path / "render_index.json"
    path.write_text(json.dumps(index), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    entry = loaded["entries"][0]
    assert entry["view_index"] == 0
    assert entry["pose_index"] == 0
    assert entry["paths"]["pred"].endswith("_pred.png")


if __name__ == "__main__":
    test_low_light_uses_low_target()
    test_normal_light_uses_normal_target()
    test_normal_light_without_normal_gt_is_missing()
    test_metrics_reject_shape_mismatch()
    test_error_map_and_side_by_side_are_deterministic()
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        class Tmp:
            def __truediv__(self, name):
                return Path(d) / name

        test_render_index_records_view_and_paths(Tmp())
    print("render output consistency tests passed")
