import json
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .base import BaseDataset


LOM_SCENES = ('Buu', 'Chair', 'Sofa', 'Bike', 'Shrub')
IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg')


def _has_transform(scene_dir):
    scene_dir = Path(scene_dir)
    return any((scene_dir / name).exists() for name in (
        'transforms.json',
        'transforms_train.json',
        'transforms_val.json',
        'transforms_test.json',
    ))


def resolve_lom_scene_dir(root_dir, scene=None):
    root_dir = Path(root_dir)
    if scene:
        scene_dir = root_dir / scene
        if not scene_dir.exists():
            raise FileNotFoundError(f'LOM scene directory not found: {scene_dir}')
        return scene_dir

    if _has_transform(root_dir):
        return root_dir

    known_scenes = [root_dir / s for s in LOM_SCENES if (root_dir / s).exists()]
    if len(known_scenes) == 1:
        return known_scenes[0]
    if known_scenes:
        raise ValueError(
            f'LOM root {root_dir} contains multiple scenes; pass scene= one of '
            f'{[p.name for p in known_scenes]}'
        )
    raise FileNotFoundError(
        f'LOM transforms not found in {root_dir}; expected transforms.json or '
        'transforms_train.json/transforms_test.json, or pass a scene name.'
    )


def _load_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def load_lom_metadata(scene_dir):
    scene_dir = Path(scene_dir)
    transform_path = scene_dir / 'transforms.json'
    if transform_path.exists():
        meta = _load_json(transform_path)
        frames = meta.get('frames', [])
        if not frames:
            raise ValueError(f'No frames found in {transform_path}')
        for i, frame in enumerate(frames):
            frame.setdefault('_source_transform_file', transform_path.name)
            frame.setdefault('_source_frame_index', i)
            frame.setdefault('_global_frame_index', i)
            frame.setdefault('_frame_basename', Path(str(frame.get('file_path', ''))).name)
        return meta, frames

    metas = []
    frames = []
    found_paths = []
    global_index = 0
    for name in ('transforms_train.json', 'transforms_val.json', 'transforms_test.json'):
        path = scene_dir / name
        if path.exists():
            meta = _load_json(path)
            metas.append(meta)
            found_paths.append(path)
            for local_index, frame in enumerate(meta.get('frames', [])):
                frame = frame.copy()
                frame['_source_transform_file'] = path.name
                frame['_source_frame_index'] = local_index
                frame['_global_frame_index'] = global_index
                frame['_frame_basename'] = Path(str(frame.get('file_path', ''))).name
                frames.append(frame)
                global_index += 1

    if not frames:
        raise FileNotFoundError(
            f'LOM transforms not found in {scene_dir}; expected transforms.json or '
            'at least one transforms_train.json/transforms_test.json file.'
        )

    deduped = []
    seen = set()
    for frame in frames:
        key = frame.get('file_path')
        if key in seen:
            continue
        seen.add(key)
        deduped.append(frame)
    meta = metas[0].copy()
    meta['frames'] = deduped
    meta['source_transform_files'] = [str(p.name) for p in found_paths]
    return meta, deduped


def get_or_create_lom_split(scene_dir, frames, split_seed):
    scene_dir = Path(scene_dir)
    if len(frames) < 7:
        raise ValueError(
            f'LOM scene {scene_dir} has {len(frames)} frames; at least 7 are '
            'required for fixed 5 test + 1 val + train split.'
        )

    split_dir = scene_dir / 'splits'
    split_path = split_dir / f'lom_split_seed{split_seed}.json'
    if split_path.exists():
        split = _load_json(split_path)
        for key in ('train', 'val', 'test'):
            if key not in split:
                raise ValueError(f'Malformed split file {split_path}: missing "{key}"')
        return split, split_path

    frame_ids = [frame['file_path'] for frame in frames]
    rng = np.random.default_rng(int(split_seed))
    perm = rng.permutation(len(frame_ids))
    test_ids = [frame_ids[i] for i in perm[:5]]
    val_ids = [frame_ids[perm[5]]]
    train_ids = [frame_ids[i] for i in perm[6:]]
    split = {
        'seed': int(split_seed),
        'train': train_ids,
        'val': val_ids,
        'test': test_ids,
    }

    split_dir.mkdir(parents=True, exist_ok=True)
    with open(split_path, 'w') as f:
        json.dump(split, f, indent=2)
    return split, split_path


def _candidate_names(file_path):
    raw = Path(str(file_path))
    names = []
    if raw.suffix:
        names.append(raw)
        names.append(Path(raw.name))
    else:
        for ext in IMAGE_EXTENSIONS:
            names.append(Path(str(raw) + ext))
            names.append(Path(raw.name + ext))
    deduped = []
    seen = set()
    for name in names:
        key = str(name)
        if key not in seen:
            seen.add(key)
            deduped.append(name)
    return deduped


def resolve_lom_image_path(scene_dir, file_path, image_variant='low', normal_dir=None):
    scene_dir = Path(scene_dir)
    variant_root = Path(normal_dir) if image_variant == 'normal' and normal_dir else scene_dir / image_variant

    candidates = []
    for name in _candidate_names(file_path):
        if name.is_absolute():
            candidates.append(name)
        candidates.append(variant_root / name)
        candidates.append(variant_root / name.name)
        candidates.append(scene_dir / name)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f'Image for file_path="{file_path}" not found. Checked variant "{image_variant}" '
        f'under {variant_root} and scene root {scene_dir}.'
    )


def _read_image(path, img_wh):
    img = imageio.imread(path)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=-1)
    img = img.astype(np.float32) / 255.0
    if img.shape[-1] == 4:
        alpha = img[..., 3:4]
        img = img[..., :3] * alpha + (1.0 - alpha)
    else:
        img = img[..., :3]

    w, h = img_wh
    if (img.shape[1], img.shape[0]) != (w, h):
        pil = Image.fromarray((img * 255).astype(np.uint8))
        pil = pil.resize((w, h), Image.BILINEAR)
        img = np.asarray(pil).astype(np.float32) / 255.0
    return img.reshape(-1, 3)


def _get_image_size(path, downsample):
    with Image.open(path) as img:
        w, h = img.size
    return max(int(w * downsample), 1), max(int(h * downsample), 1)


def _get_intrinsics(meta, img_wh, downsample):
    w, h = img_wh
    if 'fl_x' in meta:
        fx = float(meta['fl_x']) * downsample
    elif 'camera_angle_x' in meta:
        fx = 0.5 * w / np.tan(0.5 * float(meta['camera_angle_x']))
    else:
        raise KeyError('LOM transforms missing fl_x or camera_angle_x')

    if 'fl_y' in meta:
        fy = float(meta['fl_y']) * downsample
    elif 'camera_angle_y' in meta:
        fy = 0.5 * h / np.tan(0.5 * float(meta['camera_angle_y']))
    else:
        fy = fx

    cx = float(meta.get('cx', w / 2.0)) * (downsample if 'cx' in meta else 1.0)
    cy = float(meta.get('cy', h / 2.0)) * (downsample if 'cy' in meta else 1.0)
    return np.float32([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


def _get_ray_directions(h, w, K, camera_forward_axis='-z'):
    return _get_ray_directions_with_y_axis(h, w, K, camera_forward_axis, camera_y_axis='auto')


def _get_ray_directions_with_y_axis(h, w, K, camera_forward_axis='-z', camera_y_axis='auto'):
    if camera_forward_axis not in ('+z', '-z'):
        raise ValueError(f'camera_forward_axis must be "+z" or "-z", got {camera_forward_axis}')
    if camera_y_axis not in ('auto', '+y_down', '+y_up'):
        raise ValueError(f'camera_y_axis must be auto, +y_down, or +y_up; got {camera_y_axis}')
    z = 1.0 if camera_forward_axis == '+z' else -1.0
    if camera_y_axis == 'auto':
        # LOM transforms use the common OpenGL/NeRF convention for -z cameras:
        # camera +y points up, while image v grows downward.
        y_sign = -1.0 if camera_forward_axis == '-z' else 1.0
    else:
        y_sign = 1.0 if camera_y_axis == '+y_down' else -1.0
    u, v = torch.meshgrid(
        torch.arange(w, dtype=torch.float32),
        torch.arange(h, dtype=torch.float32),
        indexing='xy',
    )
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    directions = torch.stack([
        (u - cx + 0.5) / fx,
        y_sign * (v - cy + 0.5) / fy,
        torch.full_like(u, z),
    ], dim=-1)
    return directions.reshape(-1, 3)


def _normalize_map(values, eps=1e-6):
    values = values - values.amin(dim=(-2, -1), keepdim=True)
    denom = values.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)
    return values / denom


def build_lom_roi_importance_maps(
    rays,
    img_wh,
    foreground_weight=2.0,
    edge_weight=2.0,
    weight_min=0.25,
    weight_max=4.0,
):
    """Build per-pixel foreground/edge importance maps from low-light GT."""
    if rays.numel() == 0:
        return None, None
    w, h = img_wh
    images = rays[..., :3].reshape(rays.shape[0], h, w, 3).float()
    luminance = (
        images[..., 0] * 0.299 +
        images[..., 1] * 0.587 +
        images[..., 2] * 0.114
    )
    rgb_max = images.amax(dim=-1)
    rgb_min = images.amin(dim=-1)
    saturation = rgb_max - rgb_min

    border = torch.cat([
        luminance[:, 0, :],
        luminance[:, -1, :],
        luminance[:, :, 0],
        luminance[:, :, -1],
    ], dim=1)
    bg_luma = border.median(dim=1).values[:, None, None]
    brightness_deviation = (luminance - bg_luma).abs()

    dx = F.pad((luminance[:, :, 1:] - luminance[:, :, :-1]).abs(), (0, 1, 0, 0))
    dy = F.pad((luminance[:, 1:, :] - luminance[:, :-1, :]).abs(), (0, 0, 0, 1))
    gradient = torch.sqrt(dx ** 2 + dy ** 2 + 1e-12)

    foreground = 0.5 * _normalize_map(saturation) + 0.5 * _normalize_map(brightness_deviation)
    edges = _normalize_map(gradient)
    importance = 1.0 + float(foreground_weight) * foreground + float(edge_weight) * edges
    importance = importance.clamp(float(weight_min), float(weight_max)).reshape(rays.shape[0], -1)
    mean = importance.mean(dim=1, keepdim=True).clamp_min(1e-6)
    importance = importance / mean

    probs = importance.clamp_min(1e-8)
    probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
    cdfs = probs.cumsum(dim=1)
    cdfs[:, -1] = 1.0
    return importance.contiguous(), cdfs.cpu().numpy()


class LOMDataset(BaseDataset):
    def __init__(
        self,
        root_dir,
        split='train',
        downsample=1.0,
        scene=None,
        split_seed=0,
        image_variant='low',
        normal_dir=None,
        camera_forward_axis='-z',
        camera_y_axis='auto',
        **kwargs,
    ):
        if split not in ('train', 'val', 'test', 'all'):
            raise ValueError(f'LOM split must be train, val, or test; got {split}')
        if image_variant not in ('low', 'normal'):
            raise ValueError(f'LOM image_variant must be low or normal; got {image_variant}')

        super().__init__(root_dir, split, downsample)
        self.scene = scene
        self.scene_dir = resolve_lom_scene_dir(root_dir, scene)
        self.split_seed = int(split_seed)
        self.image_variant = image_variant
        self.normal_dir = normal_dir
        self.camera_forward_axis = camera_forward_axis
        self.camera_y_axis = camera_y_axis
        self.use_roi_ray_sampling = bool(kwargs.get('use_roi_ray_sampling', False))
        self.roi_sampling_prob = float(kwargs.get('roi_sampling_prob', 0.0))
        self.use_roi_loss_weighting = bool(kwargs.get('use_roi_loss_weighting', False))
        self.roi_foreground_weight = float(kwargs.get('roi_foreground_weight', 2.0))
        self.roi_edge_weight = float(kwargs.get('roi_edge_weight', 2.0))
        self.roi_weight_min = float(kwargs.get('roi_weight_min', 0.25))
        self.roi_weight_max = float(kwargs.get('roi_weight_max', 4.0))
        self.meta, self.all_frames = load_lom_metadata(self.scene_dir)
        self.split_info, self.split_path = get_or_create_lom_split(
            self.scene_dir, self.all_frames, self.split_seed)

        frame_lookup = {frame['file_path']: frame for frame in self.all_frames}
        if split == 'all':
            self.frames = list(self.all_frames)
        else:
            missing = [fid for fid in self.split_info[split] if fid not in frame_lookup]
            if missing:
                raise ValueError(f'Split file {self.split_path} references missing frames: {missing}')
            self.frames = [frame_lookup[fid] for fid in self.split_info[split]]
        self.frame_ids = [frame['file_path'] for frame in self.frames]
        self.frame_indices = [int(frame.get('_global_frame_index', i)) for i, frame in enumerate(self.frames)]
        self.source_transform_files = [frame.get('_source_transform_file', 'unknown') for frame in self.frames]
        self.source_frame_indices = [int(frame.get('_source_frame_index', -1)) for frame in self.frames]
        self.frame_basenames = [frame.get('_frame_basename', Path(str(frame['file_path'])).name) for frame in self.frames]

        low_dir = self.scene_dir / 'low'
        if not low_dir.exists():
            raise FileNotFoundError(f'LOM low image directory not found: {low_dir}')

        first_image = resolve_lom_image_path(self.scene_dir, self.all_frames[0]['file_path'], 'low')
        self.img_wh = _get_image_size(first_image, self.downsample)
        self.K = torch.FloatTensor(_get_intrinsics(self.meta, self.img_wh, self.downsample))
        self.directions = _get_ray_directions_with_y_axis(
            self.img_wh[1], self.img_wh[0], self.K,
            self.camera_forward_axis, self.camera_y_axis)

        self.rays = []
        self.poses = []
        self.low_paths = []
        self.image_paths = []
        self.normal_paths = []
        self.normal_rays = None
        self.ray_importance_maps = None
        self.ray_importance_cdfs = None
        if kwargs.get('read_meta', True):
            self.read_meta(split)
            if self.split.startswith('train') and (self.use_roi_ray_sampling or self.use_roi_loss_weighting):
                self.ray_importance_maps, self.ray_importance_cdfs = build_lom_roi_importance_maps(
                    self.rays,
                    self.img_wh,
                    foreground_weight=self.roi_foreground_weight,
                    edge_weight=self.roi_edge_weight,
                    weight_min=self.roi_weight_min,
                    weight_max=self.roi_weight_max,
                )

    def read_intrinsics(self):
        return self.K

    def read_meta(self, split):
        normal_root = Path(self.normal_dir) if self.normal_dir else self.scene_dir / 'normal'
        load_normal = normal_root.exists()
        normal_rays = []

        for frame in self.frames:
            if 'transform_matrix' not in frame:
                raise KeyError(f'Frame {frame.get("file_path")} missing transform_matrix')
            c2w = np.asarray(frame['transform_matrix'], dtype=np.float32)
            if c2w.shape == (4, 4):
                c2w = c2w[:3]
            if c2w.shape != (3, 4):
                raise ValueError(
                    f'Frame {frame.get("file_path")} transform_matrix must be 4x4 or 3x4; got {c2w.shape}'
                )
            self.poses.append(c2w)

            low_path = resolve_lom_image_path(
                self.scene_dir, frame['file_path'], 'low', self.normal_dir)
            self.low_paths.append(str(low_path))
            image_path = resolve_lom_image_path(
                self.scene_dir, frame['file_path'], self.image_variant, self.normal_dir)
            self.image_paths.append(str(image_path))
            self.rays.append(_read_image(image_path, self.img_wh))

            if load_normal:
                normal_path = resolve_lom_image_path(
                    self.scene_dir, frame['file_path'], 'normal', self.normal_dir)
                self.normal_paths.append(str(normal_path))
                normal_rays.append(_read_image(normal_path, self.img_wh))
            else:
                self.normal_paths.append(None)

        self.rays = torch.FloatTensor(np.stack(self.rays)) if self.rays else torch.empty(0)
        self.poses = torch.FloatTensor(np.stack(self.poses)) if self.poses else torch.empty(0, 3, 4)
        if load_normal and normal_rays:
            self.normal_rays = torch.FloatTensor(np.stack(normal_rays))
