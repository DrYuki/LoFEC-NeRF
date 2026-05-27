import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.rendering import composite_phi_aware_packed


def _synthetic_inputs(phi_value=1.0, bg=None, render_mode="low_light"):
    sigmas = torch.tensor([1.0, 0.5, 0.25, 1.5, 0.75])
    rgbs = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
    ])
    deltas = torch.ones_like(sigmas) * 0.2
    ts = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    rays_a = torch.tensor([
        [0, 0, 3],
        [1, 3, 2],
    ], dtype=torch.long)
    phi = torch.full_like(sigmas, phi_value)
    if bg is None:
        bg = torch.zeros(3)
    return composite_phi_aware_packed(
        sigmas=sigmas,
        rgbs=rgbs,
        deltas=deltas,
        ts=ts,
        rays_a=rays_a,
        phi=phi,
        render_mode=render_mode,
        bg_color=bg,
    )


def test_phi_one_matches_standard_rendering():
    results = _synthetic_inputs(phi_value=1.0, render_mode="low_light")
    assert torch.allclose(results["rgb_low"], results["rgb_baseline"], atol=1e-6)
    assert torch.allclose(results["opacity_low"], results["opacity_baseline"], atol=1e-6)
    assert torch.allclose(results["weights_phi"], results["weights"], atol=1e-6)


def test_smaller_phi_lowers_opacity():
    phi_one = _synthetic_inputs(phi_value=1.0)
    phi_small = _synthetic_inputs(phi_value=0.2)
    assert torch.all(phi_small["opacity_low"] < phi_one["opacity_low"])


def test_weights_phi_sum_per_ray_is_bounded():
    results = _synthetic_inputs(phi_value=0.7)
    weights_phi = results["weights_phi"]
    assert weights_phi[:3].sum().item() <= 1.0 + 1e-6
    assert weights_phi[3:].sum().item() <= 1.0 + 1e-6


def test_exclusive_cumprod_does_not_cross_ray_boundaries():
    results = _synthetic_inputs(phi_value=1.0)
    expected_first_weight_second_ray = 1.0 - torch.exp(torch.tensor(-1.5 * 0.2))
    assert torch.allclose(results["weights"][3], expected_first_weight_second_ray, atol=1e-6)


def test_normal_light_forces_phi_one_output():
    low = _synthetic_inputs(phi_value=0.2, render_mode="low_light")
    normal = _synthetic_inputs(phi_value=0.2, render_mode="normal_light")
    baseline = _synthetic_inputs(phi_value=0.2, render_mode="baseline")
    assert torch.allclose(normal["rgb"], baseline["rgb"], atol=1e-6)
    assert torch.allclose(normal["rgb"], normal["rgb_normal"], atol=1e-6)
    assert not torch.allclose(normal["rgb"], low["rgb"], atol=1e-6)


if __name__ == "__main__":
    tests = [
        test_phi_one_matches_standard_rendering,
        test_smaller_phi_lowers_opacity,
        test_weights_phi_sum_per_ray_is_bounded,
        test_exclusive_cumprod_does_not_cross_ray_boundaries,
        test_normal_light_forces_phi_one_output,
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
    print("phi-aware rendering tests passed")
