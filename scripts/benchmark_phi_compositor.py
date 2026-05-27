import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.rendering import VolumeRenderer, composite_phi_aware_packed


def _blocked_reason():
    if not torch.cuda.is_available():
        return 'CUDA is not available'
    if VolumeRenderer is None:
        return 'vren/VolumeRenderer extension is unavailable'
    return None


def _make_inputs(num_rays, num_samples, phi_min=0.05):
    device = torch.device('cuda')
    n = num_rays * num_samples
    ray_ids = torch.arange(num_rays, device=device, dtype=torch.long)
    rays_a = torch.stack([
        ray_ids,
        ray_ids * num_samples,
        torch.full_like(ray_ids, num_samples),
    ], dim=1)
    sigmas = torch.rand(n, device=device) * 2.0 + 0.01
    rgbs = torch.rand(n, 3, device=device)
    phi = phi_min + (1.0 - phi_min) * torch.rand(n, device=device)
    deltas = torch.full((n,), 0.01, device=device)
    ts_one = torch.arange(num_samples, device=device, dtype=torch.float32) * 0.01
    ts = ts_one.repeat(num_rays)
    return sigmas, rgbs, deltas, ts, rays_a, phi


def _cuda_volume(sigmas, rgbs, deltas, ts, rays_a):
    _, opacity, depth, rgb, ws = VolumeRenderer.apply(
        sigmas, rgbs.contiguous(), deltas, ts, rays_a, 1e-4)
    return {'rgb': rgb, 'opacity': opacity, 'depth': depth, 'weights': ws}


def _sigma_eff_cuda(sigmas, rgbs, deltas, ts, rays_a, phi):
    return _cuda_volume(sigmas * phi, rgbs, deltas, ts, rays_a)


def _baseline_cuda(sigmas, rgbs, deltas, ts, rays_a, phi):
    return _cuda_volume(sigmas, rgbs, deltas, ts, rays_a)


def _pytorch_phi(sigmas, rgbs, deltas, ts, rays_a, phi):
    out = composite_phi_aware_packed(
        sigmas, rgbs, deltas, ts, rays_a, phi,
        render_mode='low_light', bg_color=torch.zeros(3, device=sigmas.device))
    return {
        'rgb': out['rgb_low'],
        'opacity': out['opacity_low'],
        'depth': out['depth'],
        'weights': out['weights_phi'],
    }


def _max_errors(out, ref):
    return {
        'max_abs_rgb_error': float((out['rgb'] - ref['rgb']).abs().max().detach().cpu()),
        'max_abs_opacity_error': float((out['opacity'] - ref['opacity']).abs().max().detach().cpu()),
        'max_abs_depth_error': float((out['depth'] - ref['depth']).abs().max().detach().cpu()),
        'max_abs_weight_error': float((out['weights'] - ref['weights']).abs().max().detach().cpu()),
    }


def _time_forward(fn, inputs, repeats):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn(*inputs)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def _time_backward(fn, base_inputs, repeats):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        sigmas, rgbs, deltas, ts, rays_a, phi = base_inputs
        sigmas = sigmas.detach().clone().requires_grad_(True)
        rgbs = rgbs.detach().clone().requires_grad_(True)
        phi = phi.detach().clone().requires_grad_(True)
        out = fn(sigmas, rgbs, deltas, ts, rays_a, phi)
        loss = out['rgb'].sum() + out['opacity'].sum() + out['depth'].sum() + out['weights'].sum()
        loss.backward()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def _blocked_report(reason, args):
    return {
        'status': 'environment_blocked',
        'reason': reason,
        'num_rays': args.num_rays,
        'num_samples': args.num_samples,
        'repeats': args.repeats,
        'benchmarks': [],
    }


def run_benchmark(args):
    reason = _blocked_reason()
    if reason:
        return _blocked_report(reason, args)

    torch.manual_seed(args.seed)
    inputs = _make_inputs(args.num_rays, args.num_samples)
    total_samples = args.num_rays * args.num_samples

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        reference = _pytorch_phi(*inputs)
        baseline_reference = _baseline_cuda(*inputs)

    modes = [
        ('pytorch_phi_compositor', _pytorch_phi, False, True, reference),
        ('cuda_sigma_eff_compositor', _sigma_eff_cuda, True, False, reference),
        ('baseline_cuda_compositor', _baseline_cuda, False, False, baseline_reference),
    ]

    rows = []
    for name, fn, use_cuda_phi, force_pytorch, ref in modes:
        forward_ms = _time_forward(fn, inputs, args.repeats)
        backward_ms = _time_backward(fn, inputs, args.repeats)
        with torch.no_grad():
            out = fn(*inputs)
        errors = _max_errors(out, ref)
        rows.append({
            'mode': name,
            'status': 'ok',
            'use_cuda_phi_compositor': use_cuda_phi,
            'force_pytorch_phi_renderer': force_pytorch,
            'forward_time_ms': forward_ms,
            'backward_time_ms': backward_ms,
            'samples_per_second': total_samples / (forward_ms / 1000.0),
            'max_cuda_memory_mb': torch.cuda.max_memory_allocated() / (1024 ** 2),
            **errors,
        })

    return {
        'status': 'ok',
        'num_rays': args.num_rays,
        'num_samples': args.num_samples,
        'repeats': args.repeats,
        'total_samples': total_samples,
        'benchmarks': rows,
    }


def write_reports(report, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / 'phi_compositor_benchmark.json'
    md_path = output_dir / 'phi_compositor_benchmark.md'
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')

    lines = ['# Phi Compositor Benchmark', '']
    lines.append(f"status: `{report['status']}`")
    if report.get('reason'):
        lines.append(f"reason: `{report['reason']}`")
    lines.append('')
    lines.append('| mode | status | forward_time_ms | backward_time_ms | samples_per_second | max_cuda_memory_mb | max_abs_rgb_error | max_abs_opacity_error | max_abs_depth_error | max_abs_weight_error |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for row in report.get('benchmarks', []):
        lines.append(
            f"| {row['mode']} | {row['status']} | "
            f"{row['forward_time_ms']:.6f} | {row['backward_time_ms']:.6f} | "
            f"{row['samples_per_second']:.3f} | {row['max_cuda_memory_mb']:.3f} | "
            f"{row['max_abs_rgb_error']:.6g} | {row['max_abs_opacity_error']:.6g} | "
            f"{row['max_abs_depth_error']:.6g} | {row['max_abs_weight_error']:.6g} |"
        )
    md_path.write_text('\n'.join(lines) + '\n')
    return json_path, md_path


def main():
    parser = argparse.ArgumentParser(description='Microbenchmark PyTorch vs CUDA sigma-eff phi compositors.')
    parser.add_argument('--num_rays', type=int, default=4096)
    parser.add_argument('--num_samples', type=int, default=64)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output_dir', type=str, default='benchmarks')
    args = parser.parse_args()

    report = run_benchmark(args)
    json_path, md_path = write_reports(report, Path(args.output_dir))
    print(f'Wrote {json_path}')
    print(f'Wrote {md_path}')
    if report['status'] == 'environment_blocked':
        print(f"environment blocked: {report['reason']}")
    else:
        print(json.dumps(report['benchmarks'], indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
