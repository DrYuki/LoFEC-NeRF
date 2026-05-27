import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.rendering import composite_phi_aware_packed
from training_utils import collect_phi_training_logs, compute_l_rec


def _packed_render(render_mode, phi_value=0.25):
    sigmas = torch.tensor([1.0, 0.5, 1.5, 0.75])
    rgbs = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
    ])
    deltas = torch.ones_like(sigmas) * 0.2
    ts = torch.tensor([0.1, 0.2, 0.3, 0.4])
    rays_a = torch.tensor([
        [0, 0, 2],
        [1, 2, 2],
    ], dtype=torch.long)
    phi = torch.full_like(sigmas, phi_value)
    return composite_phi_aware_packed(
        sigmas=sigmas,
        rgbs=rgbs,
        deltas=deltas,
        ts=ts,
        rays_a=rays_a,
        phi=phi,
        render_mode=render_mode,
        bg_color=torch.zeros(3),
    )


def test_l_rec_uses_results_rgb_only():
    target = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    results = {
        'rgb': target.clone(),
        'rgb_low': torch.ones_like(target),
        'rgb_normal': torch.zeros_like(target),
        'rgb_baseline': torch.full_like(target, 0.5),
    }
    batch = {'rgb': target}
    assert torch.allclose(compute_l_rec(results, batch), torch.zeros(()))


def test_render_mode_routes_results_rgb():
    low = _packed_render('low_light')
    normal = _packed_render('normal_light')
    baseline = _packed_render('baseline')

    assert torch.allclose(low['rgb'], low['rgb_low'])
    assert torch.allclose(normal['rgb'], normal['rgb_normal'])
    assert torch.allclose(baseline['rgb'], baseline['rgb_baseline'])
    assert torch.allclose(normal['rgb'], baseline['rgb'], atol=1e-6)
    assert not torch.allclose(low['rgb'], baseline['rgb'], atol=1e-6)


def test_baseline_style_logs_do_not_need_phi():
    l_rec = torch.tensor(0.125)
    logs = collect_phi_training_logs({'rgb': torch.zeros(2, 3)}, l_rec)
    assert torch.equal(logs['train/L_rec'], l_rec)
    assert 'train/phi_mean' not in logs
    assert 'train/gamma_mean' not in logs


def test_missing_optional_log_fields_do_not_error():
    l_rec = torch.tensor(0.25)
    logs = collect_phi_training_logs(
        {
            'opacity': torch.tensor([0.2, 0.4]),
            'active_sample_ratio': torch.tensor(0.75),
            'skipped_sample_ratio': torch.tensor(0.25),
        },
        l_rec,
    )
    assert torch.allclose(logs['train/opacity'], torch.tensor(0.3))
    assert torch.allclose(logs['train/active_sample_ratio'], torch.tensor(0.75))
    assert torch.allclose(logs['train/skipped_sample_ratio'], torch.tensor(0.25))


if __name__ == "__main__":
    tests = [
        test_l_rec_uses_results_rgb_only,
        test_render_mode_routes_results_rgb,
        test_baseline_style_logs_do_not_need_phi,
        test_missing_optional_log_fields_do_not_error,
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
    print("training render-mode consistency tests passed")
