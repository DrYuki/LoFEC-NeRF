import json
import os
import platform
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / 'logs' / 'env_setup' / 'verify_rtx5090_env.json'


def _run(cmd):
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    except FileNotFoundError as exc:
        return {'available': False, 'returncode': None, 'stdout': '', 'stderr': str(exc)}
    return {
        'available': proc.returncode == 0,
        'returncode': proc.returncode,
        'stdout': proc.stdout.strip(),
        'stderr': proc.stderr.strip(),
    }


def _tinycudann_check(torch_module=None):
    info = {
        'import_available': False,
        'hashgrid_forward_ok': False,
        'error': None,
    }
    try:
        import tinycudann as tcnn
        info['import_available'] = True
    except Exception as exc:
        info['error'] = f'{type(exc).__name__}: {exc}'
        return info

    try:
        if torch_module is None or not torch_module.cuda.is_available():
            info['error'] = 'CUDA unavailable; skipped tinycudann HashGrid forward'
            return info
        enc = tcnn.Encoding(
            n_input_dims=3,
            encoding_config={
                'otype': 'Grid',
                'type': 'Hash',
                'n_levels': 2,
                'n_features_per_level': 2,
                'log2_hashmap_size': 8,
                'base_resolution': 4,
                'per_level_scale': 2.0,
                'interpolation': 'Linear',
            },
        )
        x = torch_module.rand(8, 3, device='cuda')
        y = enc(x)
        torch_module.cuda.synchronize()
        info['hashgrid_forward_ok'] = bool(y.shape[0] == 8)
    except Exception as exc:
        info['error'] = f'{type(exc).__name__}: {exc}'
    return info


def verify():
    report = {
        'status': 'ok',
        'reason': None,
        'python': {
            'version': sys.version,
            'executable': sys.executable,
            'platform': platform.platform(),
        },
        'environment': {
            'CUDA_HOME': os.environ.get('CUDA_HOME'),
            'TORCH_CUDA_ARCH_LIST': os.environ.get('TORCH_CUDA_ARCH_LIST'),
            'TCNN_CUDA_ARCHITECTURES': os.environ.get('TCNN_CUDA_ARCHITECTURES'),
        },
        'torch': {
            'import_available': False,
            'version': None,
            'torch_cuda_version': None,
            'cuda_available': False,
            'device_name': None,
            'compute_capability': None,
            'simple_cuda_tensor_ok': False,
            'error': None,
        },
        'tinycudann': None,
        'nvcc': _run(['nvcc', '--version']),
    }

    torch_module = None
    try:
        import torch
        torch_module = torch
        report['torch']['import_available'] = True
        report['torch']['version'] = torch.__version__
        report['torch']['torch_cuda_version'] = torch.version.cuda
        report['torch']['cuda_available'] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            report['torch']['device_name'] = torch.cuda.get_device_name(0)
            report['torch']['compute_capability'] = list(torch.cuda.get_device_capability(0))
            x = torch.ones(4, device='cuda')
            y = (x + 1).sum()
            torch.cuda.synchronize()
            report['torch']['simple_cuda_tensor_ok'] = bool(float(y.detach().cpu()) == 8.0)
    except Exception as exc:
        report['torch']['error'] = f'{type(exc).__name__}: {exc}'

    report['tinycudann'] = _tinycudann_check(torch_module)

    blockers = []
    if not report['torch']['import_available']:
        blockers.append('torch import failed')
    elif not report['torch']['cuda_available']:
        blockers.append('torch.cuda.is_available() is false')
    if not report['torch']['torch_cuda_version']:
        blockers.append('torch.version.cuda is empty or None')
    if not report['torch']['simple_cuda_tensor_ok']:
        blockers.append('simple CUDA tensor operation failed or skipped')
    if report['torch']['compute_capability'] and report['torch']['compute_capability'][0] < 12:
        blockers.append(f"GPU compute capability is {report['torch']['compute_capability']}, expected sm_120-class")
    if not report['nvcc']['available']:
        blockers.append('nvcc --version failed')
    if not report['tinycudann']['import_available']:
        blockers.append('tinycudann import failed')
    elif not report['tinycudann']['hashgrid_forward_ok']:
        blockers.append('tinycudann HashGrid forward failed or skipped')

    if blockers:
        report['status'] = 'environment_blocked'
        report['reason'] = '; '.join(blockers)
    return report


def main():
    report = verify()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, indent=2, sort_keys=True))
    if report['status'] != 'ok':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
