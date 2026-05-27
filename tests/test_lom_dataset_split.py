import json
import shutil
import sys
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.lom import LOMDataset, get_or_create_lom_split, load_lom_metadata  # noqa: E402


def _write_png(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((4, 4, 3), value, dtype=np.uint8)
    imageio.imwrite(path, img)


def _make_scene(root, scene=None, n_images=10, with_normal=True):
    scene_dir = Path(root) / scene if scene else Path(root)
    low_dir = scene_dir / 'low'
    normal_dir = scene_dir / 'normal'
    low_dir.mkdir(parents=True, exist_ok=True)
    if with_normal:
        normal_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for i in range(n_images):
        name = f'image_{i:03d}'
        _write_png(low_dir / f'{name}.png', i)
        if with_normal:
            _write_png(normal_dir / f'{name}.png', 255 - i)
        transform = np.eye(4, dtype=float)
        transform[0, 3] = i * 0.01
        frames.append({'file_path': name, 'transform_matrix': transform.tolist()})

    meta = {
        'camera_angle_x': 0.7,
        'frames': frames,
    }
    with open(scene_dir / 'transforms.json', 'w') as f:
        json.dump(meta, f)
    return scene_dir


def test_same_seed_reuses_identical_split():
    tmp = tempfile.mkdtemp()
    try:
        scene_dir = _make_scene(tmp, 'Buu')
        ds1 = LOMDataset(tmp, scene='Buu', split='train', split_seed=11)
        ds2 = LOMDataset(tmp, scene='Buu', split='train', split_seed=11)
        assert ds1.split_info == ds2.split_info
        assert scene_dir.joinpath('splits', 'lom_split_seed11.json').exists()
    finally:
        shutil.rmtree(tmp)


def test_different_seed_can_change_split():
    tmp = tempfile.mkdtemp()
    try:
        _make_scene(tmp, 'Buu')
        ds1 = LOMDataset(tmp, scene='Buu', split='train', split_seed=1)
        ds2 = LOMDataset(tmp, scene='Buu', split='train', split_seed=2)
        assert ds1.split_info != ds2.split_info
    finally:
        shutil.rmtree(tmp)


def test_train_val_test_counts_are_fixed_for_ten_images():
    tmp = tempfile.mkdtemp()
    try:
        _make_scene(tmp, 'Chair')
        train = LOMDataset(tmp, scene='Chair', split='train', split_seed=0)
        val = LOMDataset(tmp, scene='Chair', split='val', split_seed=0)
        test = LOMDataset(tmp, scene='Chair', split='test', split_seed=0)
        assert len(train.poses) == 4
        assert len(val.poses) == 1
        assert len(test.poses) == 5
        assert train.rays.shape[1:] == (16, 3)
    finally:
        shutil.rmtree(tmp)


def test_existing_split_json_is_reused():
    tmp = tempfile.mkdtemp()
    try:
        scene_dir = _make_scene(tmp, 'Sofa')
        split_dir = scene_dir / 'splits'
        split_dir.mkdir()
        split = {
            'seed': 5,
            'train': ['image_000', 'image_001', 'image_002', 'image_003'],
            'val': ['image_004'],
            'test': ['image_005', 'image_006', 'image_007', 'image_008', 'image_009'],
        }
        with open(split_dir / 'lom_split_seed5.json', 'w') as f:
            json.dump(split, f)
        ds = LOMDataset(tmp, scene='Sofa', split='test', split_seed=5)
        assert ds.frame_ids == split['test']
    finally:
        shutil.rmtree(tmp)


def test_too_few_images_errors_clearly():
    tmp = tempfile.mkdtemp()
    try:
        scene_dir = _make_scene(tmp, 'Bike', n_images=6)
        meta, frames = load_lom_metadata(scene_dir)
        assert meta
        try:
            get_or_create_lom_split(scene_dir, frames, 0)
        except ValueError as exc:
            assert 'at least 7' in str(exc)
        else:
            raise AssertionError('expected ValueError for too few images')
    finally:
        shutil.rmtree(tmp)


def test_missing_normal_directory_still_loads_low():
    tmp = tempfile.mkdtemp()
    try:
        _make_scene(tmp, 'Shrub', with_normal=False)
        ds = LOMDataset(tmp, scene='Shrub', split='train', split_seed=3)
        assert ds.normal_rays is None
        assert torch.is_tensor(ds.rays)
    finally:
        shutil.rmtree(tmp)


def test_scene_subdirectory_and_single_scene_root_are_supported():
    tmp = tempfile.mkdtemp()
    try:
        multi_root = Path(tmp) / 'lom_root'
        _make_scene(multi_root, 'Buu')
        ds_multi = LOMDataset(multi_root, scene='Buu', split='val', split_seed=4)
        assert len(ds_multi.poses) == 1

        single_root = Path(tmp) / 'single_scene'
        _make_scene(single_root, scene=None)
        ds_single = LOMDataset(single_root, split='val', split_seed=4)
        assert len(ds_single.poses) == 1
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    tests = [
        test_same_seed_reuses_identical_split,
        test_different_seed_can_change_split,
        test_train_val_test_counts_are_fixed_for_ten_images,
        test_existing_split_json_is_reused,
        test_too_few_images_errors_clearly,
        test_missing_normal_directory_still_loads_low,
        test_scene_subdirectory_and_single_scene_root_are_supported,
    ]
    failures = 0
    for test in tests:
        try:
            test()
        except Exception as exc:
            failures += 1
            print(f"FAILED {test.__name__}: {exc}", file=sys.stderr)
    if failures:
        raise SystemExit(1)
    print("LOM dataset split tests passed")
