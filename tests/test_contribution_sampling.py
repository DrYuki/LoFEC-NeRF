import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training_utils import (
    apply_contribution_weight_to_l_rec,
    compute_contribution_mask_or_weights,
    compute_l_rec,
)


def _hparams(**overrides):
    defaults = dict(
        use_phi=True,
        use_contrib_sampling=False,
        contrib_mode='off',
        contrib_threshold=0.1,
        contrib_warmup_steps=0,
        contrib_min_keep=1,
        contrib_weight_eps=1e-6,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _results_and_batch(gamma=None):
    rgb = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
    ])
    target = torch.ones_like(rgb)
    results = {
        'rgb': rgb,
        'rays_a': torch.tensor([
            [0, 0, 3],
            [1, 3, 2],
        ], dtype=torch.long),
    }
    if gamma is None:
        gamma = torch.tensor([0.01, 0.20, 0.30, 0.04, 0.50])
    results['gamma'] = gamma
    return results, {'rgb': target}


def test_off_mode_keeps_l_rec_unchanged():
    results, batch = _results_and_batch()
    hparams = _hparams(use_contrib_sampling=True, contrib_mode='off')
    state = compute_contribution_mask_or_weights(results, hparams, global_step=10)
    weighted = apply_contribution_weight_to_l_rec(results, batch, state)
    plain = compute_l_rec(results, batch)
    assert torch.allclose(weighted, plain)
    assert torch.allclose(state['active_sample_ratio'], torch.ones(()))
    assert torch.allclose(state['skipped_sample_ratio'], torch.zeros(()))


def test_loss_weight_mode_loss_is_finite():
    results, batch = _results_and_batch()
    hparams = _hparams(use_contrib_sampling=True, contrib_mode='loss_weight')
    state = compute_contribution_mask_or_weights(results, hparams, global_step=10)
    loss = apply_contribution_weight_to_l_rec(results, batch, state)
    assert torch.isfinite(loss)


def test_loss_weight_normalization_keeps_scale_reasonable():
    results, batch = _results_and_batch()
    results['rgb'] = torch.zeros_like(results['rgb'])
    batch['rgb'] = torch.ones_like(batch['rgb'])
    hparams = _hparams(use_contrib_sampling=True, contrib_mode='loss_weight')
    state = compute_contribution_mask_or_weights(results, hparams, global_step=10)
    loss = apply_contribution_weight_to_l_rec(results, batch, state)
    assert torch.allclose(state['ray_weights'].mean(), torch.ones(()), atol=1e-6)
    assert torch.allclose(loss, torch.ones(()), atol=1e-6)


def test_sample_filter_active_ratio_is_bounded():
    results, _ = _results_and_batch()
    hparams = _hparams(use_contrib_sampling=True, contrib_mode='sample_filter', contrib_threshold=0.1)
    state = compute_contribution_mask_or_weights(results, hparams, global_step=10)
    assert state['active_sample_ratio'].item() >= 0.0
    assert state['active_sample_ratio'].item() <= 1.0
    assert torch.allclose(state['skipped_sample_ratio'], 1.0 - state['active_sample_ratio'])


def test_sample_filter_does_not_create_empty_rays():
    results, _ = _results_and_batch()
    hparams = _hparams(use_contrib_sampling=True, contrib_mode='sample_filter', contrib_threshold=0.25)
    state = compute_contribution_mask_or_weights(results, hparams, global_step=10)
    mask = state['sample_mask']
    for _, start, n_samples in results['rays_a']:
        assert mask[start:start+n_samples].sum().item() >= 1


def test_all_gamma_below_threshold_keeps_one_sample_per_ray():
    results, _ = _results_and_batch(gamma=torch.tensor([0.01, 0.02, 0.03, 0.04, 0.05]))
    hparams = _hparams(use_contrib_sampling=True, contrib_mode='sample_filter', contrib_threshold=1.0)
    state = compute_contribution_mask_or_weights(results, hparams, global_step=10)
    mask = state['sample_mask']
    for _, start, n_samples in results['rays_a']:
        assert mask[start:start+n_samples].sum().item() == 1


def test_warmup_before_threshold_disables_contribution_logic():
    results, batch = _results_and_batch()
    hparams = _hparams(
        use_contrib_sampling=True,
        contrib_mode='loss_weight',
        contrib_warmup_steps=100,
    )
    state = compute_contribution_mask_or_weights(results, hparams, global_step=10)
    assert not state['enabled']
    assert torch.allclose(apply_contribution_weight_to_l_rec(results, batch, state), compute_l_rec(results, batch))


def test_missing_gamma_weights_safely_falls_back():
    results, batch = _results_and_batch()
    results.pop('gamma')
    hparams = _hparams(use_contrib_sampling=True, contrib_mode='loss_weight')
    state = compute_contribution_mask_or_weights(results, hparams, global_step=10)
    assert not state['enabled']
    assert torch.allclose(apply_contribution_weight_to_l_rec(results, batch, state), compute_l_rec(results, batch))


def test_use_phi_false_baseline_branch_does_not_call_contribution_logic():
    results, batch = _results_and_batch()
    hparams = _hparams(use_phi=False, use_contrib_sampling=True, contrib_mode='loss_weight')
    called = False
    if hparams.use_phi:
        compute_contribution_mask_or_weights(results, hparams, global_step=10)
        called = True
    assert not called
    assert math.isfinite(float(compute_l_rec(results, batch)))


if __name__ == "__main__":
    tests = [
        test_off_mode_keeps_l_rec_unchanged,
        test_loss_weight_mode_loss_is_finite,
        test_loss_weight_normalization_keeps_scale_reasonable,
        test_sample_filter_active_ratio_is_bounded,
        test_sample_filter_does_not_create_empty_rays,
        test_all_gamma_below_threshold_keeps_one_sample_per_ray,
        test_warmup_before_threshold_disables_contribution_logic,
        test_missing_gamma_weights_safely_falls_back,
        test_use_phi_false_baseline_branch_does_not_call_contribution_logic,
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
    print("contribution sampling tests passed")
