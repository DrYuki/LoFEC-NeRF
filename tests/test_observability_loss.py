from types import SimpleNamespace
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training_utils import compute_l_obs, compute_phi_losses, compute_phi_bar


def make_results(weights_requires_grad=False):
    phi = torch.tensor([0.2, 0.6, 0.9, 0.5, 0.4], dtype=torch.float32, requires_grad=True)
    weights = torch.tensor(
        [0.25, 0.25, 0.5, 0.1, 0.2],
        dtype=torch.float32,
        requires_grad=weights_requires_grad,
    )
    return {
        "rgb": torch.zeros(2, 3),
        "phi": phi,
        "weights_phi": weights,
        "weights": weights,
        "rays_a": torch.tensor([[0, 0, 3], [1, 3, 2]], dtype=torch.long),
    }


def test_low_brightness_gives_lower_q_than_high_brightness():
    low = {"rgb": torch.full((2, 3), 0.05)}
    high = {"rgb": torch.full((2, 3), 0.8)}
    results = make_results()
    low_loss, low_stats = compute_l_obs(results, low)
    high_loss, high_stats = compute_l_obs(results, high)
    assert torch.isfinite(low_loss)
    assert torch.isfinite(high_loss)
    assert low_stats["q"].mean() < high_stats["q"].mean()


def test_l_obs_finite_for_l1_and_l2():
    batch = {"rgb": torch.tensor([[0.1, 0.1, 0.1], [0.8, 0.8, 0.8]])}
    for loss_type in ("l1", "l2"):
        loss, stats = compute_l_obs(make_results(), batch, loss_type=loss_type)
        assert torch.isfinite(loss)
        assert stats["phi_bar"].shape == (2,)
        assert stats["q"].shape == (2,)


def test_use_l_obs_false_does_not_require_phi_or_weights():
    hparams = SimpleNamespace(
        use_L_con=False,
        use_L_smooth=False,
        use_L_stab=False,
        use_L_obs=False,
        lambda_con=0.0,
        lambda_smooth=0.0,
        lambda_stab=0.0,
        lambda_obs=0.0,
    )
    losses = compute_phi_losses({"rgb": torch.zeros(2, 3)}, hparams, batch={"rgb": torch.zeros(2, 3)})
    assert torch.isfinite(losses["weighted_total"])
    assert losses["L_obs"].item() == 0.0


def test_use_l_obs_true_requires_phi_and_weights():
    hparams = SimpleNamespace(
        use_L_con=False,
        use_L_smooth=False,
        use_L_stab=False,
        use_L_obs=True,
        lambda_con=0.0,
        lambda_smooth=0.0,
        lambda_stab=0.0,
        lambda_obs=0.01,
        lambda_obs_noise=0.05,
        obs_loss_type="l1",
        obs_detach_weights=True,
    )
    try:
        compute_phi_losses({"rgb": torch.zeros(2, 3)}, hparams, batch={"rgb": torch.zeros(2, 3)})
    except KeyError as exc:
        assert "phi" in str(exc)
    else:
        raise AssertionError("expected missing phi/weights KeyError")


def test_detach_weights_blocks_weight_gradient():
    results = make_results(weights_requires_grad=True)
    batch = {"rgb": torch.tensor([[0.2, 0.2, 0.2], [0.7, 0.7, 0.7]])}
    loss, _ = compute_l_obs(results, batch, detach_weights=True)
    loss.backward()
    assert results["phi"].grad is not None
    assert results["weights_phi"].grad is None


def test_non_detached_weights_receive_gradient():
    results = make_results(weights_requires_grad=True)
    batch = {"rgb": torch.tensor([[0.2, 0.2, 0.2], [0.7, 0.7, 0.7]])}
    loss, _ = compute_l_obs(results, batch, detach_weights=False)
    loss.backward()
    assert results["phi"].grad is not None
    assert results["weights_phi"].grad is not None


def test_compute_phi_bar_matches_manual_weighted_mean():
    results = make_results()
    phi_bar = compute_phi_bar(results)
    expected = torch.tensor([
        (0.25 * 0.2 + 0.25 * 0.6 + 0.5 * 0.9) / (0.25 + 0.25 + 0.5),
        (0.1 * 0.5 + 0.2 * 0.4) / (0.1 + 0.2),
    ])
    assert torch.allclose(phi_bar, expected, atol=1e-6)


if __name__ == "__main__":
    test_low_brightness_gives_lower_q_than_high_brightness()
    test_l_obs_finite_for_l1_and_l2()
    test_use_l_obs_false_does_not_require_phi_or_weights()
    test_use_l_obs_true_requires_phi_and_weights()
    test_detach_weights_blocks_weight_gradient()
    test_non_detached_weights_receive_gradient()
    test_compute_phi_bar_matches_manual_weighted_mean()
    print("observability loss tests passed")
