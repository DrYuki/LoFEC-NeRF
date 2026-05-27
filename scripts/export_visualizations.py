import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
import torch
from einops import rearrange

from opt import get_opts
from train import NeRFSystem, depth2img
from training_utils import compute_phi_bar
from utils import load_ckpt


def _parse_args():
    parser = argparse.ArgumentParser(description='Export fixed low/normal visualization panels for LOM.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--root_dir', required=True)
    parser.add_argument('--scene', default='buu')
    parser.add_argument('--ckpt_path', required=True)
    parser.add_argument('--normal_dir', default=None)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--num_images', type=int, default=5)
    parser.add_argument('--split_seed', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--branch_debug_path',
        default='logs/diagnostics/phase10e_branch_debug/visualization_branch_check.json',
        help='write low/normal render branch statistics to this JSON path',
    )
    return parser.parse_args()


def _load_hparams(args):
    old_argv = list(os.sys.argv)
    os.sys.argv = [
        old_argv[0],
        '--config', args.config,
        '--root_dir', args.root_dir,
        '--dataset_name', 'lom',
        '--scene', args.scene,
        '--split', 'train',
        '--split_seed', str(args.split_seed),
        '--image_variant', 'low',
        '--ckpt_path', args.ckpt_path,
        '--exp_name', 'visualization_export',
        '--val_only',
        '--no_save_test',
        '--render_mode', 'low_light',
    ]
    if args.normal_dir:
        os.sys.argv += ['--normal_dir', args.normal_dir]
    try:
        hparams = get_opts()
    finally:
        os.sys.argv = old_argv
    hparams.num_gpus = 1
    hparams.val_num_workers = 0
    hparams.train_num_workers = 0
    return hparams


def _to_uint8(img):
    img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _save_rgb(path, img):
    imageio.imsave(path, _to_uint8(img))


def _save_error(path, pred, gt):
    err = np.abs(pred - gt)
    maxv = max(float(err.max()), 1e-6)
    _save_rgb(path, err / maxv)


def _gray_to_rgb(values):
    values = np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=0.0)
    vmin = float(values.min()) if values.size else 0.0
    vmax = float(values.max()) if values.size else 1.0
    if vmax - vmin > 1e-8:
        values = (values - vmin) / (vmax - vmin)
    else:
        values = np.zeros_like(values)
    return np.repeat(values[..., None], 3, axis=-1)


def _reshape_rgb(tensor, h):
    return rearrange(tensor.detach().float().cpu().numpy(), '(h w) c -> h w c', h=h)


def _reshape_gray(tensor, h):
    return rearrange(tensor.detach().float().cpu().numpy(), '(h w) -> h w', h=h)


def _render(system, batch, mode):
    return system.forward(batch, split='test', render_mode=mode)


def _image_stats(img):
    return {
        'mean': float(np.mean(img)),
        'std': float(np.std(img)),
        'min': float(np.min(img)),
        'max': float(np.max(img)),
    }


def main():
    args = _parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for visualization export in this environment')
    device = torch.device(args.device)
    hparams = _load_hparams(args)
    system = NeRFSystem(hparams)
    system.setup('validate')
    system.to(device)
    load_ckpt(system.model, args.ckpt_path)
    system._ensure_dataset_buffers()
    system.eval()

    dataset = system.test_dataset
    if getattr(dataset, 'normal_rays', None) is None:
        raise FileNotFoundError(
            'Normal GT is required for paired visualization; pass --normal_dir pointing to high/normal images.'
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = dataset.img_wh
    entries = []
    branch_records = []
    n = min(args.num_images, len(dataset))
    with torch.no_grad():
        for idx in range(n):
            batch = {
                'pose': dataset.poses[idx].to(device),
                'img_idxs': idx,
                'rgb': dataset.rays[idx, :, :3].to(device),
                'rgb_normal': dataset.normal_rays[idx, :, :3].to(device),
            }
            low = _render(system, batch, 'low_light')
            normal = _render(system, batch, 'normal_light')

            low_pred = _reshape_rgb(low['rgb'], h)
            low_gt = _reshape_rgb(batch['rgb'], h)
            normal_pred = _reshape_rgb(normal['rgb'], h)
            normal_gt = _reshape_rgb(batch['rgb_normal'], h)
            low_normal_abs = np.abs(low_pred - normal_pred)
            branch_record = {
                'view_index': int(idx),
                'low_render_mode': 'low_light',
                'normal_render_mode': 'normal_light',
                'low_pred': _image_stats(low_pred),
                'normal_pred': _image_stats(normal_pred),
                'low_gt': _image_stats(low_gt),
                'normal_gt': _image_stats(normal_gt),
                'max_abs_diff_low_normal': float(low_normal_abs.max()),
                'mean_abs_diff_low_normal': float(low_normal_abs.mean()),
                'low_rgb_tensor_data_ptr': int(low['rgb'].data_ptr()) if torch.is_tensor(low.get('rgb')) else None,
                'normal_rgb_tensor_data_ptr': int(normal['rgb'].data_ptr()) if torch.is_tensor(normal.get('rgb')) else None,
                'same_rgb_tensor_reference': bool(
                    torch.is_tensor(low.get('rgb')) and
                    torch.is_tensor(normal.get('rgb')) and
                    low['rgb'].data_ptr() == normal['rgb'].data_ptr()
                ),
                'phi_mean_low': float(low['phi'].detach().float().mean().cpu()) if 'phi' in low else None,
                'phi_eff_mean_low': float(low['phi_eff'].detach().float().mean().cpu()) if 'phi_eff' in low else None,
                'phi_eff_mean_normal': float(normal['phi_eff'].detach().float().mean().cpu()) if 'phi_eff' in normal else None,
                'opacity_low_mean': float(low['opacity'].detach().float().mean().cpu()) if 'opacity' in low else None,
                'opacity_normal_mean': float(normal['opacity'].detach().float().mean().cpu()) if 'opacity' in normal else None,
            }
            branch_records.append(branch_record)

            prefix = out_dir / f'{idx:03d}'
            paths = {}
            for suffix, img in [
                ('low_pred', low_pred), ('low_gt', low_gt),
                ('normal_pred', normal_pred), ('normal_gt', normal_gt),
            ]:
                p = f'{prefix}_{suffix}.png'
                _save_rgb(p, img)
                paths[suffix] = p

            p = f'{prefix}_low_error.png'
            _save_error(p, low_pred, low_gt)
            paths['low_error'] = p
            p = f'{prefix}_normal_error.png'
            _save_error(p, normal_pred, normal_gt)
            paths['normal_error'] = p

            panels = [
                low_pred, low_gt, np.asarray(imageio.imread(paths['low_error']), dtype=np.float32) / 255.0,
                normal_pred, normal_gt, np.asarray(imageio.imread(paths['normal_error']), dtype=np.float32) / 255.0,
            ]

            if 'phi' in low and ('weights_phi' in low or 'weights' in low) and 'rays_a' in low:
                phi_bar = compute_phi_bar(low, detach_weights=True)
                phi_map = _gray_to_rgb(_reshape_gray(phi_bar, h))
                p = f'{prefix}_phi_map.png'
                _save_rgb(p, phi_map)
                paths['phi_map'] = p
                panels.append(phi_map)
            else:
                paths['phi_map'] = 'missing'

            if 'opacity' in low:
                opacity_map = _gray_to_rgb(_reshape_gray(low['opacity'], h))
                p = f'{prefix}_opacity_map.png'
                _save_rgb(p, opacity_map)
                paths['opacity_map'] = p
                panels.append(opacity_map)
            else:
                paths['opacity_map'] = 'missing'

            if 'depth' in low:
                depth = depth2img(_reshape_gray(low['depth'], h))[:, :, ::-1]
                p = f'{prefix}_depth.png'
                imageio.imsave(p, depth)
                paths['depth'] = p
            else:
                paths['depth'] = 'missing'

            side_by_side = np.concatenate([_to_uint8(panel) for panel in panels], axis=1)
            p = f'{prefix}_side_by_side.png'
            imageio.imsave(p, side_by_side)
            paths['side_by_side'] = p

            entries.append({
                'scene': args.scene,
                'split': 'test',
                'camera_index': idx,
                'method': Path(args.config).stem,
                'checkpoint': args.ckpt_path,
                'low_render_mode': 'low_light',
                'normal_render_mode': 'normal_light',
                'branch_stats': branch_record,
                'paths': paths,
            })

    index = {
        'scene': args.scene,
        'config': args.config,
        'checkpoint': args.ckpt_path,
        'normal_dir': args.normal_dir,
        'num_images': n,
        'entries': entries,
    }
    index_path = out_dir / 'visualization_index.json'
    index_path.write_text(json.dumps(index, indent=2), encoding='utf-8')
    if args.branch_debug_path:
        branch_path = Path(args.branch_debug_path)
        branch_path.parent.mkdir(parents=True, exist_ok=True)
        branch_payload = {
            'scene': args.scene,
            'config': args.config,
            'checkpoint': args.ckpt_path,
            'output_dir': str(out_dir),
            'num_images': n,
            'records': branch_records,
        }
        branch_path.write_text(json.dumps(branch_payload, indent=2, sort_keys=True), encoding='utf-8')
        print(f'Wrote {branch_path}')
    print(f'Wrote {index_path}')


if __name__ == '__main__':
    main()
