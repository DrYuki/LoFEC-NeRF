import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSRC_DIR = PROJECT_ROOT / 'models' / 'csrc'
for path in (PROJECT_ROOT, CSRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _run_command(cmd):
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    except FileNotFoundError as exc:
        return {
            'available': False,
            'returncode': None,
            'stdout': '',
            'stderr': str(exc),
        }
    return {
        'available': proc.returncode == 0,
        'returncode': proc.returncode,
        'stdout': proc.stdout.strip(),
        'stderr': proc.stderr.strip(),
    }


def _import_check(module_name, install_hint=None):
    try:
        module = __import__(module_name)
        version = getattr(module, '__version__', None)
        return {
            'available': True,
            'version': version,
            'error': None,
            'install_hint': None,
        }
    except Exception as exc:
        return {
            'available': False,
            'version': None,
            'error': f'{type(exc).__name__}: {exc}',
            'install_hint': install_hint,
        }


def _torch_info():
    info = {
        'available': False,
        'version': None,
        'torch_cuda_version': None,
        'cuda_available': False,
        'device_count': 0,
        'device_name': None,
        'error': None,
    }
    try:
        import torch
        info['available'] = True
        info['version'] = torch.__version__
        info['torch_cuda_version'] = torch.version.cuda
        info['cuda_available'] = bool(torch.cuda.is_available())
        if info['cuda_available']:
            info['device_count'] = torch.cuda.device_count()
            info['device_name'] = torch.cuda.get_device_name(0)
    except Exception as exc:
        info['error'] = f'{type(exc).__name__}: {exc}'
    return info


def _compiled_artifacts():
    patterns = ['vren*.so', 'build/lib*/vren*.so', 'build/**/vren*.so']
    artifacts = []
    for pattern in patterns:
        artifacts.extend(str(p.relative_to(CSRC_DIR)) for p in CSRC_DIR.glob(pattern))
    return sorted(set(artifacts))


def _volume_renderer_check():
    info = {
        'import_available': False,
        'callable': False,
        'error': None,
    }
    try:
        from models.rendering import VolumeRenderer
        info['import_available'] = VolumeRenderer is not None
        if VolumeRenderer is None:
            info['error'] = 'VolumeRenderer is None; vren/custom_functions import failed'
            return info

        import torch
        if not torch.cuda.is_available():
            info['error'] = 'CUDA is not available; skipped call test'
            return info

        sigmas = torch.tensor([1.0], device='cuda')
        rgbs = torch.tensor([[1.0, 1.0, 1.0]], device='cuda')
        deltas = torch.tensor([0.1], device='cuda')
        ts = torch.tensor([0.1], device='cuda')
        rays_a = torch.tensor([[0, 0, 1]], device='cuda', dtype=torch.long)
        VolumeRenderer.apply(sigmas, rgbs.contiguous(), deltas, ts, rays_a, 1e-4)
        torch.cuda.synchronize()
        info['callable'] = True
    except Exception as exc:
        info['error'] = f'{type(exc).__name__}: {exc}'
    return info


def diagnose():
    torch_info = _torch_info()
    nvcc = _run_command(['nvcc', '--version'])
    tinycudann = _import_check(
        'tinycudann',
        install_hint='Install tiny-cuda-nn Python bindings following the official tiny-cuda-nn instructions; do not auto-install from this script.',
    )
    vren = _import_check('vren')
    artifacts = _compiled_artifacts()
    volume_renderer = _volume_renderer_check()

    blockers = []
    if not torch_info['available']:
        blockers.append('torch import failed')
    elif not torch_info['cuda_available']:
        blockers.append('torch.cuda.is_available() is false')
    if not torch_info.get('torch_cuda_version'):
        blockers.append('torch.version.cuda is empty or None')
    if not nvcc['available']:
        blockers.append('nvcc --version failed')
    if not tinycudann['available']:
        blockers.append('tinycudann import failed')
    if not vren['available']:
        blockers.append('vren import failed')
    if not artifacts:
        blockers.append('models/csrc vren build artifact not found')
    if not volume_renderer['callable']:
        blockers.append('VolumeRenderer call test failed or skipped')

    status = 'ok' if not blockers else 'environment_blocked'
    return {
        'status': status,
        'reason': '; '.join(blockers) if blockers else None,
        'python': {
            'version': sys.version,
            'executable': sys.executable,
            'platform': platform.platform(),
        },
        'torch': torch_info,
        'nvcc': nvcc,
        'tinycudann': tinycudann,
        'vren': vren,
        'models_csrc': {
            'path': str(CSRC_DIR),
            'compiled_artifacts': artifacts,
            'has_compiled_artifact': bool(artifacts),
        },
        'VolumeRenderer': volume_renderer,
    }


def main():
    parser = argparse.ArgumentParser(description='Diagnose CUDA, tinycudann, vren, and VolumeRenderer availability.')
    parser.add_argument('--output', type=str, default='logs/cuda_validation/check_cuda_env.json')
    args = parser.parse_args()

    report = diagnose()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, indent=2, sort_keys=True))
    if report['status'] != 'ok':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
