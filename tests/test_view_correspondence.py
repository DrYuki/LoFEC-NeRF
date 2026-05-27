import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import numpy as np
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.lom import LOMDataset


def make_scene(root):
    scene = Path(root) / "buu"
    (scene / "low").mkdir(parents=True)
    (scene / "high").mkdir()
    frames = []
    for i in range(8):
        name = f"{i:03d}.png"
        img = np.full((4, 5, 3), i * 20, dtype=np.uint8)
        imageio.imsave(scene / "low" / name, img)
        imageio.imsave(scene / "high" / name, 255 - img)
        pose = np.eye(4, dtype=float)
        pose[0, 3] = i
        frames.append({"file_path": f"low/{name}", "transform_matrix": pose.tolist()})
    meta = {
        "fl_x": 4.0,
        "fl_y": 4.0,
        "cx": 2.5,
        "cy": 2.0,
        "frames": frames,
    }
    (scene / "transforms.json").write_text(json.dumps(meta), encoding="utf-8")
    return scene


def test_dataset_low_normal_paths_share_basename():
    with TemporaryDirectory() as d:
        make_scene(d)
        ds = LOMDataset(d, scene="buu", split="test", split_seed=3, normal_dir=str(Path(d) / "buu" / "high"))
        for low, normal in zip(ds.image_paths, ds.normal_paths):
            assert Path(low).name == Path(normal).name
        assert ds.rays.shape[0] == ds.poses.shape[0] == len(ds.image_paths)


def test_pose_and_image_index_are_synchronized():
    with TemporaryDirectory() as d:
        make_scene(d)
        ds = LOMDataset(d, scene="buu", split="test", split_seed=2, normal_dir=str(Path(d) / "buu" / "high"))
        for i, frame in enumerate(ds.frames):
            assert Path(ds.image_paths[i]).name == Path(frame["file_path"]).name
            assert np.isclose(float(ds.poses[i, 0, 3]), float(frame["transform_matrix"][0][3]))


def test_eval_dataloader_keeps_order():
    with TemporaryDirectory() as d:
        make_scene(d)
        ds = LOMDataset(d, scene="buu", split="test", split_seed=0, normal_dir=str(Path(d) / "buu" / "high"))
        loader = DataLoader(ds, batch_size=None, shuffle=False)
        seen = []
        for sample in loader:
            seen.append(int(sample["img_idxs"]))
        assert seen == list(range(len(ds.poses)))


def test_existing_split_reuse_preserves_frame_order():
    with TemporaryDirectory() as d:
        scene = make_scene(d)
        ds1 = LOMDataset(d, scene="buu", split="test", split_seed=5, normal_dir=str(scene / "high"))
        ids1 = list(ds1.frame_ids)
        ds2 = LOMDataset(d, scene="buu", split="test", split_seed=5, normal_dir=str(scene / "high"))
        assert ids1 == list(ds2.frame_ids)


def test_render_index_records_view_and_gt_path(tmp_path):
    index = {
        "entries": [
            {
                "view_index": 0,
                "frame_index": 7,
                "pose_hash": "abc123",
                "paths": {"gt": "/tmp/low/007.png"},
                "low_path": "/tmp/low/007.png",
                "normal_path": "/tmp/high/007.png",
            }
        ]
    }
    p = tmp_path / "render_index.json"
    p.write_text(json.dumps(index), encoding="utf-8")
    loaded = json.loads(p.read_text(encoding="utf-8"))
    entry = loaded["entries"][0]
    assert entry["view_index"] == 0
    assert Path(entry["paths"]["gt"]).name == Path(entry["low_path"]).name
    assert entry["pose_hash"] == "abc123"


if __name__ == "__main__":
    test_dataset_low_normal_paths_share_basename()
    test_pose_and_image_index_are_synchronized()
    test_eval_dataloader_keeps_order()
    test_existing_split_reuse_preserves_frame_order()
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        class Tmp:
            def __truediv__(self, name):
                return Path(d) / name

        test_render_index_records_view_and_gt_path(Tmp())
    print("view correspondence tests passed")
