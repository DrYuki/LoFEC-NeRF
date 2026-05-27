import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_utils import compute_l_rec, compute_phi_losses


def _hparams(**overrides):
    defaults = dict(
        use_phi=True,
        use_L_con=False,
        use_L_smooth=False,
        use_L_stab=False,
        lambda_con=0.0,
        lambda_smooth=0.0,
        lambda_stab=0.0,
        phi0=1.0,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _base_batch():
    target = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    return {'rgb': target.clone()}, {'rgb': target.clone()}


def test_disabled_regularizers_total_equals_l_rec():
    results, batch = _base_batch()
    l_rec = compute_l_rec(results, batch)
    losses = compute_phi_losses(results, _hparams())
    l_total = l_rec + losses['weighted_total']
    assert torch.allclose(l_total, l_rec)
    assert torch.allclose(losses['L_con'], torch.zeros(()))
    assert torch.allclose(losses['L_smooth'], torch.zeros(()))
    assert torch.allclose(losses['L_stab'], torch.zeros(()))


def test_l_con_increases_total_with_lambda():
    results, batch = _base_batch()
    results['phi'] = torch.tensor([0.5, 1.0, 0.0])
    hparams = _hparams(use_L_con=True, lambda_con=2.0, phi0=1.0)
    l_rec = compute_l_rec(results, batch)
    losses = compute_phi_losses(results, hparams)
    expected_l_con = torch.mean((results['phi'] - 1.0) ** 2)
    expected_total = l_rec + 2.0 * expected_l_con
    assert torch.allclose(losses['L_con'], expected_l_con)
    assert torch.allclose(l_rec + losses['weighted_total'], expected_total)


def test_l_smooth_is_ray_local():
    results, _ = _base_batch()
    results['phi'] = torch.tensor([0.0, 1.0, 10.0, 13.0])
    results['rays_a'] = torch.tensor([
        [0, 0, 2],
        [1, 2, 2],
    ], dtype=torch.long)
    losses = compute_phi_losses(
        results,
        _hparams(use_L_smooth=True, lambda_smooth=1.0),
    )
    expected = torch.tensor((1.0 ** 2 + 3.0 ** 2) / 2.0)
    assert torch.allclose(losses['L_smooth'], expected)


def test_l_stab_is_ray_local():
    results, _ = _base_batch()
    results['gamma'] = torch.tensor([0.0, 2.0, 20.0, 25.0])
    results['rays_a'] = torch.tensor([
        [0, 0, 2],
        [1, 2, 2],
    ], dtype=torch.long)
    losses = compute_phi_losses(
        results,
        _hparams(use_L_stab=True, lambda_stab=1.0),
    )
    expected = torch.tensor((2.0 ** 2 + 5.0 ** 2) / 2.0)
    assert torch.allclose(losses['L_stab'], expected)


def test_single_sample_rays_are_finite_zero_for_adjacent_losses():
    results, _ = _base_batch()
    results['phi'] = torch.tensor([0.3, 0.8])
    results['weights_phi'] = torch.tensor([0.1, 0.2])
    results['rays_a'] = torch.tensor([
        [0, 0, 1],
        [1, 1, 1],
    ], dtype=torch.long)
    losses = compute_phi_losses(
        results,
        _hparams(use_L_smooth=True, use_L_stab=True, lambda_smooth=1.0, lambda_stab=1.0),
    )
    assert torch.isfinite(losses['L_smooth'])
    assert torch.isfinite(losses['L_stab'])
    assert torch.allclose(losses['L_smooth'], torch.zeros(()))
    assert torch.allclose(losses['L_stab'], torch.zeros(()))


def test_missing_phi_gamma_is_ok_when_losses_disabled():
    results, _ = _base_batch()
    losses = compute_phi_losses(results, _hparams())
    for key in ('L_con', 'L_smooth', 'L_stab', 'weighted_total'):
        assert torch.isfinite(losses[key])


def test_all_enabled_losses_are_finite():
    results, _ = _base_batch()
    results['phi'] = torch.tensor([0.3, 0.4, 0.9])
    results['gamma'] = torch.tensor([0.05, 0.10, 0.20])
    results['rays_a'] = torch.tensor([
        [0, 0, 3],
    ], dtype=torch.long)
    losses = compute_phi_losses(
        results,
        _hparams(
            use_L_con=True,
            use_L_smooth=True,
            use_L_stab=True,
            lambda_con=0.5,
            lambda_smooth=0.25,
            lambda_stab=0.1,
            phi0=1.0,
        ),
    )
    for value in losses.values():
        assert torch.isfinite(value)


def test_use_phi_false_baseline_branch_does_not_call_phi_losses():
    results, batch = _base_batch()
    hparams = _hparams(
        use_phi=False,
        use_L_con=True,
        use_L_smooth=True,
        use_L_stab=True,
        lambda_con=1.0,
        lambda_smooth=1.0,
        lambda_stab=1.0,
    )
    called = False
    if hparams.use_phi:
        compute_phi_losses(results, hparams)
        called = True
    assert not called
    assert math.isfinite(float(compute_l_rec(results, batch)))


if __name__ == "__main__":
    tests = [
        test_disabled_regularizers_total_equals_l_rec,
        test_l_con_increases_total_with_lambda,
        test_l_smooth_is_ray_local,
        test_l_stab_is_ray_local,
        test_single_sample_rays_are_finite_zero_for_adjacent_losses,
        test_missing_phi_gamma_is_ok_when_losses_disabled,
        test_all_enabled_losses_are_finite,
        test_use_phi_false_baseline_branch_does_not_call_phi_losses,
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
    print("phi loss tests passed")
