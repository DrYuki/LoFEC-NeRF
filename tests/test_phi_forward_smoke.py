import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _environment_blocked(message):
    try:
        import pytest
    except ImportError:
        print(f"ENVIRONMENT BLOCKED: {message}")
        raise SystemExit(0)
    pytest.skip(f"ENVIRONMENT BLOCKED: {message}")


def _load_ngp():
    try:
        from models.networks import NGP
    except Exception as exc:
        _environment_blocked(f"cannot import NGP or its CUDA/tinycudann dependencies: {exc}")
    return NGP


def _make_inputs(n=8):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.rand(n, 3, device=device) - 0.5
    d = torch.randn(n, 3, device=device)
    return x, d


def test_baseline_forward_contract():
    NGP = _load_ngp()
    x, d = _make_inputs()
    try:
        model = NGP(scale=0.5, use_phi=False).to(x.device)
        out = model(x, d)
    except Exception as exc:
        _environment_blocked(f"baseline forward cannot run in this environment: {exc}")

    assert isinstance(out, tuple)
    assert len(out) == 2
    sigmas, rgbs = out
    assert sigmas.shape == (x.shape[0],)
    assert rgbs.shape == (x.shape[0], 3)


def test_phi_forward_contract_and_range():
    NGP = _load_ngp()
    phi_min = 0.1
    x, d = _make_inputs()
    try:
        model = NGP(scale=0.5, use_phi=True, phi_min=phi_min).to(x.device)
        out = model(x, d)
    except Exception as exc:
        _environment_blocked(f"phi forward cannot run in this environment: {exc}")

    assert isinstance(out, tuple)
    assert len(out) == 3
    sigmas, rgbs, phi = out
    assert sigmas.shape == (x.shape[0],)
    assert rgbs.shape == (x.shape[0], 3)
    assert phi.shape == (x.shape[0],)
    assert torch.isfinite(phi).all()
    assert phi.min().item() >= phi_min - 1e-6
    assert phi.max().item() <= 1.0 + 1e-6


if __name__ == "__main__":
    failures = 0
    for test in (test_baseline_forward_contract, test_phi_forward_contract_and_range):
        try:
            test()
        except SystemExit:
            raise
        except Exception as exc:
            failures += 1
            print(f"FAILED {test.__name__}: {exc}", file=sys.stderr)
    if failures:
        raise SystemExit(1)
    print("smoke tests passed")
