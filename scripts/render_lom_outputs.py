import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from skimage.metrics import structural_similarity as skimage_ssim

from opt import get_opts


def parse_args():
    parser = argparse.ArgumentParser(description='Unified LOM renderer for eval images, metrics, maps, and videos.')
    parser.add_argument('--ckpt_path', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--root_dir', required=True)
    parser.add_argument('--scene', default='buu')
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test', 'all'])
    parser.add_argument('--render_mode', default='low_light', choices=['low_light', 'normal_light', 'baseline', 'all'])
    parser.add_argument('--image_variant', default=None, choices=['low', 'normal'])
    parser.add_argument('--normal_dir', default=None)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--num_views', type=int, default=-1)
    parser.add_argument('--save_images', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--save_depth', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--save_opacity', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--save_phi', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--save_error', type=str2bool, nargs='?', const=True, default=True)
    parser.add_argument('--save_video', type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument('--video_path_mode', default='test', choices=['test', 'interpolate', 'spiral'])
    parser.add_argument('--fps', type=int, default=8)
    parser.add_argument('--chunk_size', type=int, default=0, help='reserved for future chunked rendering; 0 renders full image')
    parser.add_argument('--eval_lpips', type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--video_name', default=None)
    parser.add_argument('--frame_ids', default=None,
                        help='optional comma-separated frame ids/basenames to render, e.g. "1,13,19" or "high/1.JPG,high/13.JPG"; applied after split loading')
    return parser.parse_args()


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('true', '1', 'yes', 'y', 'on'):
        return True
    if value in ('false', '0', 'no', 'n', 'off'):
        return False
    raise argparse.ArgumentTypeError(f'Expected boolean value, got {value}')


def load_hparams(args, image_variant):
    old_argv = list(os.sys.argv)
    os.sys.argv = [
        old_argv[0],
        '--config', args.config,
        '--root_dir', args.root_dir,
        '--dataset_name', 'lom',
        '--scene', args.scene,
        '--split', args.split,
        '--image_variant', image_variant,
        '--ckpt_path', args.ckpt_path,
        '--exp_name', 'render_lom_outputs',
        '--val_only',
        '--no_save_test',
        '--render_mode', 'low_light',
    ]
    if args.eval_lpips:
        os.sys.argv.append('--eval_lpips')
    if args.normal_dir:
        os.sys.argv += ['--normal_dir', args.normal_dir]
    try:
        hparams = get_opts()
    finally:
        os.sys.argv = old_argv
    hparams.num_gpus = 1
    hparams.train_num_workers = 0
    hparams.val_num_workers = 0
    return hparams


def to_uint8(img):
    img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def save_rgb(path, img):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.imsave(path, to_uint8(img))


def annotate_uint8(img, lines):
    out = img.copy()
    y = 18
    for line in lines:
        cv2.putText(out, str(line), (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, str(line), (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        y += 18
    return out


def gray_to_rgb(values):
    values = np.nan_to_num(values.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    vmin = float(values.min()) if values.size else 0.0
    vmax = float(values.max()) if values.size else 1.0
    if vmax - vmin > 1e-8:
        values = (values - vmin) / (vmax - vmin)
    else:
        values = np.zeros_like(values)
    return np.repeat(values[..., None], 3, axis=-1)


def reshape_rgb(tensor, h):
    arr = tensor.detach().float().cpu().numpy()
    w = arr.shape[0] // h
    return arr.reshape(h, w, arr.shape[-1])


def reshape_gray(tensor, h):
    arr = tensor.detach().float().cpu().numpy()
    w = arr.shape[0] // h
    return arr.reshape(h, w)


def metric_psnr(pred, gt):
    mse = float(np.mean((pred - gt) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(-10.0 * np.log10(mse))


def metric_ssim(pred, gt):
    return float(skimage_ssim(gt, pred, channel_axis=-1, data_range=1.0))


def init_lpips(device):
    try:
        import lpips
    except Exception as exc:
        raise RuntimeError(f'LPIPS requested but lpips import failed: {exc}') from exc
    net = lpips.LPIPS(net='vgg').to(device)
    net.eval()
    return net


def metric_lpips(net, pred, gt, device):
    pred_t = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    gt_t = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    pred_t = pred_t * 2.0 - 1.0
    gt_t = gt_t * 2.0 - 1.0
    with torch.no_grad():
        return float(net(pred_t, gt_t).mean().detach().cpu())


def compute_metrics(pred, gt, lpips_net=None, device=None):
    if pred.shape != gt.shape:
        raise ValueError(f'pred/GT shape mismatch: pred={pred.shape}, gt={gt.shape}')
    err = pred - gt
    out = {
        'PSNR': metric_psnr(pred, gt),
        'SSIM': metric_ssim(pred, gt),
        'LPIPS': metric_lpips(lpips_net, pred, gt, device) if lpips_net is not None else None,
        'pred_mean': float(pred.mean()),
        'pred_std': float(pred.std()),
        'gt_mean': float(gt.mean()),
        'gt_std': float(gt.std()),
        'brightness_ratio': float(pred.mean() / max(float(gt.mean()), 1e-8)),
        'max_abs_error': float(np.abs(err).max()),
        'color_bias_r': float(err[..., 0].mean()),
        'color_bias_g': float(err[..., 1].mean()),
        'color_bias_b': float(err[..., 2].mean()),
    }
    return out


def error_vis(pred, gt):
    err = np.abs(pred - gt)
    return err / max(float(err.max()), 1e-8)


def render_system(system, dataset, idx, mode, device, chunk_size=0):
    batch = {
        'pose': dataset.poses[idx].to(device),
        'img_idxs': idx,
    }
    if len(dataset.rays) > 0:
        batch['rgb'] = dataset.rays[idx, :, :3].to(device)
    if getattr(dataset, 'normal_rays', None) is not None:
        batch['rgb_normal'] = dataset.normal_rays[idx, :, :3].to(device)
    if not chunk_size or chunk_size <= 0:
        with torch.no_grad():
            result = system.forward(batch, split='test', render_mode=mode)
        return result, batch

    full_directions = system.directions
    n_rays = full_directions.shape[0]
    chunks = {'rgb': [], 'depth': [], 'opacity': []}
    phi_bar_chunks = []
    total_samples = []
    from training_utils import compute_phi_bar

    with torch.no_grad():
        try:
            for start in range(0, n_rays, chunk_size):
                end = min(start + chunk_size, n_rays)
                system.directions = full_directions[start:end]
                chunk_result = system.forward(batch, split='test', render_mode=mode)
                for key in chunks:
                    value = chunk_result.get(key)
                    if torch.is_tensor(value) and value.shape[0] == end - start:
                        chunks[key].append(value.detach())
                if 'phi' in chunk_result and ('weights_phi' in chunk_result or 'weights' in chunk_result) and 'rays_a' in chunk_result:
                    try:
                        phi_bar = compute_phi_bar(chunk_result, detach_weights=True)
                        if torch.is_tensor(phi_bar) and phi_bar.shape[0] == end - start:
                            phi_bar_chunks.append(phi_bar.detach())
                    except Exception:
                        pass
                ts = chunk_result.get('total_samples')
                if torch.is_tensor(ts):
                    total_samples.append(ts.detach().reshape(-1))
        finally:
            system.directions = full_directions

    result = {}
    for key, values in chunks.items():
        if values:
            result[key] = torch.cat(values, dim=0)
    if phi_bar_chunks:
        result['phi_bar'] = torch.cat(phi_bar_chunks, dim=0)
    if total_samples:
        result['total_samples'] = torch.cat(total_samples).sum()
    return result, batch


def _normalize_frame_id(value):
    stem = Path(str(value)).stem
    return {
        str(value),
        Path(str(value)).name,
        stem,
        f'{stem}.JPG',
        f'{stem}.jpg',
        f'low/{stem}.JPG',
        f'high/{stem}.JPG',
        f'normal/{stem}.JPG',
    }


def filter_dataset_by_frame_ids(dataset, frame_ids):
    if not frame_ids:
        return []
    requested = []
    for item in frame_ids.split(','):
        item = item.strip()
        if item:
            requested.append(item)
    if not requested:
        return []
    request_keys = set()
    for item in requested:
        request_keys.update(_normalize_frame_id(item))

    selected = []
    for idx in range(len(dataset.poses)):
        keys = set()
        for attr in ('frame_ids', 'frame_basenames', 'low_paths', 'normal_paths', 'image_paths'):
            values = getattr(dataset, attr, None)
            if values is None or idx >= len(values):
                continue
            value = values[idx]
            if value is not None:
                keys.update(_normalize_frame_id(value))
        if keys & request_keys:
            selected.append(idx)
    if not selected:
        raise ValueError(f'No dataset frames matched --frame_ids={frame_ids!r}')

    def filter_list_attr(name):
        values = getattr(dataset, name, None)
        if values is not None:
            setattr(dataset, name, [values[i] for i in selected])

    def filter_tensor_attr(name):
        values = getattr(dataset, name, None)
        if values is not None and torch.is_tensor(values) and values.shape[0] >= max(selected) + 1:
            setattr(dataset, name, values[selected])

    for name in (
        'frames', 'frame_ids', 'frame_indices', 'source_transform_files',
        'source_frame_indices', 'frame_basenames', 'low_paths', 'image_paths',
        'normal_paths',
    ):
        filter_list_attr(name)
    for name in ('rays', 'poses', 'normal_rays', 'ray_importance_maps'):
        filter_tensor_attr(name)
    if getattr(dataset, 'ray_importance_cdfs', None) is not None:
        dataset.ray_importance_cdfs = dataset.ray_importance_cdfs[selected]
    return selected


def pose_hash(pose):
    arr = pose.detach().float().cpu().numpy() if torch.is_tensor(pose) else np.asarray(pose, dtype=np.float32)
    return hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()[:12]


def dataset_item_metadata(dataset, idx):
    pose = dataset.poses[idx]
    low_paths = getattr(dataset, 'low_paths', None)
    low_path = low_paths[idx] if low_paths is not None else getattr(dataset, 'image_paths', [None] * len(dataset.poses))[idx]
    normal_paths = getattr(dataset, 'normal_paths', [None] * len(dataset.poses))
    normal_path = normal_paths[idx] if idx < len(normal_paths) else None
    frame_id = getattr(dataset, 'frame_ids', [None] * len(dataset.poses))[idx]
    frame_indices = getattr(dataset, 'frame_indices', list(range(len(dataset.poses))))
    source_files = getattr(dataset, 'source_transform_files', ['unknown'] * len(dataset.poses))
    source_indices = getattr(dataset, 'source_frame_indices', [-1] * len(dataset.poses))
    basenames = getattr(dataset, 'frame_basenames', [Path(str(frame_id)).name])
    c2w = pose.detach().float().cpu().numpy()
    center = c2w[:, 3].tolist()
    forward = c2w[:, 2].tolist()
    return {
        'view_id': int(idx),
        'dataset_item_index': int(idx),
        'pose_index': int(idx),
        'frame_index': int(frame_indices[idx]),
        'source_transform_file': source_files[idx],
        'source_frame_index': int(source_indices[idx]),
        'frame_file_path': frame_id,
        'low_path': low_path,
        'normal_path': normal_path,
        'basename': basenames[idx],
        'low_basename': Path(str(low_path)).name if low_path else None,
        'normal_basename': Path(str(normal_path)).name if normal_path else None,
        'pose_hash': pose_hash(pose),
        'camera_center': center,
        'camera_forward': forward,
    }


def target_from_batch(batch, mode, fallback_variant):
    if mode == 'normal_light':
        if 'rgb_normal' in batch:
            return batch['rgb_normal'], 'normal'
        if fallback_variant == 'normal' and 'rgb' in batch:
            return batch['rgb'], 'normal'
        return None, 'missing'
    if mode in ('low_light', 'baseline'):
        if 'rgb' in batch:
            return batch['rgb'], 'low' if fallback_variant == 'low' else fallback_variant
    return None, 'missing'


def save_maps(result, h, out_prefix, args):
    paths = {}
    if args.save_depth and 'depth' in result:
        depth = depth2img_safe(reshape_gray(result['depth'], h))[:, :, ::-1]
        path = f'{out_prefix}_depth.png'
        imageio.imsave(path, depth)
        paths['depth'] = path
    else:
        paths['depth'] = 'missing'
    if args.save_opacity and 'opacity' in result:
        opacity = gray_to_rgb(reshape_gray(result['opacity'], h))
        path = f'{out_prefix}_opacity.png'
        save_rgb(path, opacity)
        paths['opacity'] = path
    else:
        paths['opacity'] = 'missing'
    if args.save_phi and 'phi_bar' in result:
        phi_map = gray_to_rgb(reshape_gray(result['phi_bar'], h))
        path = f'{out_prefix}_phi_map.png'
        save_rgb(path, phi_map)
        paths['phi_map'] = path
    elif args.save_phi and 'phi' in result and ('weights_phi' in result or 'weights' in result) and 'rays_a' in result:
        try:
            from training_utils import compute_phi_bar
            phi_bar = compute_phi_bar(result, detach_weights=True)
            phi_map = gray_to_rgb(reshape_gray(phi_bar, h))
            path = f'{out_prefix}_phi_map.png'
            save_rgb(path, phi_map)
            paths['phi_map'] = path
        except Exception as exc:
            paths['phi_map'] = f'missing: {exc}'
    else:
        paths['phi_map'] = 'missing'
    return paths


def depth2img_safe(depth):
    denom = depth.max() - depth.min()
    if denom <= 1e-8:
        depth = np.zeros_like(depth)
    else:
        depth = (depth - depth.min()) / denom
    return cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def side_by_side(images):
    h = min(img.shape[0] for img in images)
    return np.concatenate([to_uint8(img[:h]) for img in images], axis=1)


def read_image_float(path):
    if not path:
        return None
    arr = imageio.imread(path)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    arr = arr[..., :3].astype(np.float32) / 255.0
    return arr


def resize_to(img, shape):
    if img is None:
        return None
    h, w = shape[:2]
    if img.shape[:2] == (h, w):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def write_contact_sheet(mode_dir, rows):
    if not rows:
        return None
    row_imgs = []
    labels = ['pred', 'gt', 'error', 'raw_low', 'raw_normal']
    for row in rows:
        imgs = []
        ref = None
        for key in labels:
            path = row.get(f'{key}_path')
            img = read_png_float(path) if path and path != 'missing' and Path(path).exists() else None
            if img is not None and ref is None:
                ref = img
            imgs.append(img)
        if ref is None:
            continue
        fixed = []
        for label, img in zip(labels, imgs):
            if img is None:
                img = np.zeros_like(ref)
            else:
                img = resize_to(img, ref.shape)
            fixed.append(img)
        panel = side_by_side(fixed)
        panel = annotate_uint8(panel, [
            f"view={row.get('view_index')} frame={row.get('frame_index')} hash={row.get('pose_hash')}",
            f"gt={row.get('gt_source')} base={row.get('basename')}",
        ])
        row_imgs.append(panel.astype(np.float32) / 255.0)
    if not row_imgs:
        return None
    width = max(img.shape[1] for img in row_imgs)
    padded = []
    for img in row_imgs:
        if img.shape[1] < width:
            pad = np.zeros((img.shape[0], width - img.shape[1], 3), dtype=img.dtype)
            img = np.concatenate([img, pad], axis=1)
        padded.append(img)
    sheet = np.concatenate([to_uint8(img) for img in padded], axis=0)
    path = mode_dir / 'contact_sheet.png'
    imageio.imsave(path, sheet)
    return str(path)


def render_mode_outputs(system, dataset, mode, mode_dir, args, device, lpips_net):
    mode_dir.mkdir(parents=True, exist_ok=True)
    w, h = dataset.img_wh
    n_views = len(dataset.poses)
    if args.num_views > 0:
        n_views = min(n_views, args.num_views)
    rows = []
    index = {
        'scene': args.scene,
        'split': args.split,
        'render_mode': mode,
        'image_variant': args.image_variant,
        'ckpt_path': args.ckpt_path,
        'config': args.config,
        'linear_or_srgb': 'saved as clamped [0,1] RGB with no extra gamma/tonemap',
        'entries': [],
    }
    video_frames = []
    pred_frames = []
    for idx in range(n_views):
        item_meta = dataset_item_metadata(dataset, idx)
        result, batch = render_system(system, dataset, idx, mode, device, args.chunk_size)
        pred = np.clip(reshape_rgb(result['rgb'], h), 0.0, 1.0)
        gt_tensor, gt_source = target_from_batch(batch, mode, args.image_variant or 'low')
        gt = reshape_rgb(gt_tensor, h) if gt_tensor is not None else None
        prefix = mode_dir / f'{idx:03d}'
        paths = {'pred': 'missing', 'gt': 'missing', 'error': 'missing'}
        if args.save_images:
            pred_path = f'{prefix}_pred.png'
            save_rgb(pred_path, pred)
            paths['pred'] = pred_path
        panels = [pred]
        metrics = {
            'view_index': idx,
            'pose_index': idx,
            'render_mode': mode,
            'gt_source': gt_source,
        }
        if gt is not None:
            if pred.shape != gt.shape:
                raise ValueError(f'View {idx} pred/GT shape mismatch: pred={pred.shape}, gt={gt.shape}')
            gt_path = f'{prefix}_gt.png'
            save_rgb(gt_path, gt)
            paths['gt'] = gt_path
            if args.save_error:
                err = error_vis(pred, gt)
                err_path = f'{prefix}_error.png'
                save_rgb(err_path, err)
                paths['error'] = err_path
                panels += [gt, err]
            else:
                panels.append(gt)
            metrics.update(compute_metrics(pred, gt, lpips_net, device))
        else:
            metrics.update({
                'PSNR': None, 'SSIM': None, 'LPIPS': None,
                'pred_mean': float(pred.mean()), 'pred_std': float(pred.std()),
                'gt_mean': None, 'gt_std': None, 'brightness_ratio': None,
                'max_abs_error': None, 'color_bias_r': None, 'color_bias_g': None, 'color_bias_b': None,
            })
        map_paths = save_maps(result, h, prefix, args)
        paths.update(map_paths)
        raw_low = resize_to(read_image_float(item_meta.get('low_path')), pred.shape)
        raw_normal = resize_to(read_image_float(item_meta.get('normal_path')), pred.shape)
        if raw_low is not None:
            raw_low_path = f'{prefix}_raw_low.png'
            save_rgb(raw_low_path, raw_low)
            paths['raw_low'] = raw_low_path
        else:
            paths['raw_low'] = 'missing'
        if raw_normal is not None:
            raw_normal_path = f'{prefix}_raw_normal.png'
            save_rgb(raw_normal_path, raw_normal)
            paths['raw_normal'] = raw_normal_path
        else:
            paths['raw_normal'] = 'missing'
        for key in ('depth', 'opacity', 'phi_map'):
            if paths.get(key, 'missing') != 'missing' and not str(paths[key]).startswith('missing:'):
                panels.append(read_png_float(paths[key]))
        sbs = side_by_side(panels)
        sbs = annotate_uint8(sbs, [
            f"view={idx} frame={item_meta['frame_index']} hash={item_meta['pose_hash']} mode={mode}",
            f"gt={gt_source} base={item_meta['basename']}",
        ])
        sbs_path = f'{prefix}_side_by_side.png'
        imageio.imsave(sbs_path, sbs)
        paths['side_by_side'] = sbs_path
        metrics.update({
            'frame_index': item_meta['frame_index'],
            'source_transform_file': item_meta['source_transform_file'],
            'source_frame_index': item_meta['source_frame_index'],
            'frame_file_path': item_meta['frame_file_path'],
            'low_path': item_meta['low_path'],
            'normal_path': item_meta['normal_path'],
            'basename': item_meta['basename'],
            'pose_hash': item_meta['pose_hash'],
            'pred_path': paths['pred'],
            'gt_path': paths['gt'],
            'error_path': paths['error'],
            'raw_low_path': paths['raw_low'],
            'raw_normal_path': paths['raw_normal'],
            'side_by_side_path': sbs_path,
        })
        rows.append(metrics)
        index['entries'].append({
            'view_index': idx,
            'render_mode': mode,
            'gt_source': gt_source,
            'frame_index': item_meta['frame_index'],
            'source_transform_file': item_meta['source_transform_file'],
            'source_frame_index': item_meta['source_frame_index'],
            'frame_file_path': item_meta['frame_file_path'],
            'low_path': item_meta['low_path'],
            'normal_path': item_meta['normal_path'],
            'basename': item_meta['basename'],
            'pose_hash': item_meta['pose_hash'],
            'pred_path': paths['pred'],
            'gt_path': paths['gt'],
            'error_path': paths['error'],
            'raw_low_path': paths['raw_low'],
            'raw_normal_path': paths['raw_normal'],
            'side_by_side_path': paths['side_by_side'],
            'paths': paths,
            'metrics': metrics,
            'camera_center': item_meta['camera_center'],
            'camera_forward': item_meta['camera_forward'],
        })
        pred_frames.append(to_uint8(pred))
        video_frames.append(sbs)
    write_csv(mode_dir / 'per_view_metrics.csv', rows)
    contact_sheet_path = write_contact_sheet(mode_dir, rows)
    summary = summarize_rows(rows)
    summary.update({
        'scene': args.scene,
        'split': args.split,
        'render_mode': mode,
        'num_views': len(rows),
        'ckpt_path': args.ckpt_path,
        'contact_sheet_path': contact_sheet_path,
    })
    (mode_dir / 'metrics_summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    (mode_dir / 'render_index.json').write_text(json.dumps(index, indent=2, sort_keys=True), encoding='utf-8')
    video_status = {}
    if args.save_video:
        video_status = save_videos(mode_dir, mode, pred_frames, video_frames, args)
    return {
        'mode': mode,
        'output_dir': str(mode_dir),
        'metrics_summary': summary,
        'video_status': video_status,
    }


def read_png_float(path):
    arr = imageio.imread(path)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    return arr[..., :3].astype(np.float32) / 255.0


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarize_rows(rows):
    out = {}
    keys = ['PSNR', 'SSIM', 'LPIPS', 'pred_mean', 'pred_std', 'gt_mean', 'gt_std', 'brightness_ratio', 'max_abs_error']
    for key in keys:
        vals = [row[key] for row in rows if row.get(key) is not None]
        out[f'{key}_mean'] = float(np.mean(vals)) if vals else None
        out[f'{key}_std'] = float(np.std(vals)) if vals else None
    return out


def save_videos(mode_dir, mode, pred_frames, side_frames, args):
    status = {}
    if args.video_path_mode == 'spiral':
        status['spiral'] = 'not implemented; test-pose sequence used instead'
    elif args.video_path_mode == 'interpolate':
        status['interpolate'] = 'not implemented; test-pose sequence used instead'
    try:
        pred_path = mode_dir / f'render_test_{mode}.mp4'
        write_mp4_cv2(pred_path, pred_frames, args.fps)
        status['pred_video'] = str(pred_path)
    except Exception as exc:
        status['pred_video'] = f'failed: {exc}'
        seq_dir = mode_dir / f'render_test_{mode}_frames'
        seq_dir.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(pred_frames):
            imageio.imsave(seq_dir / f'{i:03d}.png', frame)
        status['pred_frame_sequence'] = str(seq_dir)
    try:
        side_path = mode_dir / f'render_test_{mode}_side_by_side.mp4'
        write_mp4_cv2(side_path, side_frames, args.fps)
        status['side_by_side_video'] = str(side_path)
    except Exception as exc:
        status['side_by_side_video'] = f'failed: {exc}'
        seq_dir = mode_dir / f'render_test_{mode}_side_by_side_frames'
        seq_dir.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(side_frames):
            imageio.imsave(seq_dir / f'{i:03d}.png', frame)
        status['side_by_side_frame_sequence'] = str(seq_dir)
    return status


def write_mp4_cv2(path, frames, fps):
    if not frames:
        raise ValueError('no frames available for video')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f'cv2.VideoWriter could not open {path}')
    try:
        for frame in frames:
            if frame.shape[:2] != (h, w):
                raise ValueError(f'inconsistent frame shape: expected {(h, w)}, got {frame.shape[:2]}')
            writer.write(frame[..., :3][:, :, ::-1])
    finally:
        writer.release()
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f'video writer produced an empty file: {path}')


def main():
    args = parse_args()
    from train import NeRFSystem
    from utils import load_ckpt

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is false')
    if args.chunk_size:
        print(f'chunk_size={args.chunk_size}; rendering each view in ray chunks.')
    modes = ['low_light', 'normal_light'] if args.render_mode == 'all' else [args.render_mode]
    image_variant = args.image_variant
    if image_variant is None:
        image_variant = 'normal' if modes == ['normal_light'] else 'low'
    hparams = load_hparams(args, image_variant)
    device = torch.device(args.device)
    system = NeRFSystem(hparams)
    system.setup('validate')
    system.to(device)
    load_ckpt(system.model, args.ckpt_path)
    system._ensure_dataset_buffers()
    if getattr(hparams, 'force_full_occupancy', False):
        system.model.density_bitfield.fill_(255)
        system.model.density_grid.fill_(1.0)
    system.eval()
    dataset = system.train_dataset
    selected_indices = filter_dataset_by_frame_ids(dataset, args.frame_ids)
    if selected_indices:
        system._ensure_dataset_buffers()
        print(f'Filtered dataset to frame_ids={args.frame_ids}; original indices={selected_indices}')
    if modes == ['normal_light'] and getattr(dataset, 'normal_rays', None) is None and image_variant != 'normal':
        raise FileNotFoundError('normal_light rendering requires normal/high GT; pass --normal_dir or --image_variant normal')
    lpips_net = init_lpips(device) if args.eval_lpips else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    for mode in modes:
        mode_dir = output_dir if len(modes) == 1 else output_dir / mode
        all_results.append(render_mode_outputs(system, dataset, mode, mode_dir, args, device, lpips_net))
    run_index = {
        'ckpt_path': args.ckpt_path,
        'config': args.config,
        'root_dir': args.root_dir,
        'scene': args.scene,
        'split': args.split,
        'requested_render_mode': args.render_mode,
        'image_variant': image_variant,
        'normal_dir': args.normal_dir,
        'frame_ids': args.frame_ids,
        'selected_indices': selected_indices,
        'outputs': all_results,
    }
    (output_dir / 'render_lom_outputs_index.json').write_text(json.dumps(run_index, indent=2, sort_keys=True), encoding='utf-8')
    print(f'Wrote {output_dir / "render_lom_outputs_index.json"}')


if __name__ == '__main__':
    main()
