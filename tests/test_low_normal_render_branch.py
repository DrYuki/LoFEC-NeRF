import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.rendering import composite_phi_aware_packed


def _synthetic_inputs(phi_value):
    sigmas = torch.tensor([2.0, 3.0, 4.0, 1.5], dtype=torch.float32)
    rgbs = torch.tensor([
        [0.8, 0.1, 0.1],
        [0.2, 0.7, 0.2],
        [0.1, 0.2, 0.9],
        [0.9, 0.8, 0.1],
    ], dtype=torch.float32)
    deltas = torch.full((4,), 0.25, dtype=torch.float32)
    ts = torch.tensor([0.1, 0.35, 0.1, 0.35], dtype=torch.float32)
    rays_a = torch.tensor([
        [0, 0, 2],
        [1, 2, 2],
    ], dtype=torch.int32)
    phi = torch.full((4,), phi_value, dtype=torch.float32)
    bg = torch.zeros(3, dtype=torch.float32)
    return sigmas, rgbs, deltas, ts, rays_a, phi, bg


def test_low_and_normal_differ_when_phi_less_than_one():
    sigmas, rgbs, deltas, ts, rays_a, phi, bg = _synthetic_inputs(0.5)
    low = composite_phi_aware_packed(sigmas, rgbs, deltas, ts, rays_a, phi, 'low_light', bg)
    normal = composite_phi_aware_packed(sigmas, rgbs, deltas, ts, rays_a, phi, 'normal_light', bg)
    assert torch.max(torch.abs(low['rgb'] - normal['rgb'])) > 1e-4
    assert torch.all(normal['opacity'] >= low['opacity'])


def test_low_and_normal_match_when_phi_is_one():
    sigmas, rgbs, deltas, ts, rays_a, phi, bg = _synthetic_inputs(1.0)
    low = composite_phi_aware_packed(sigmas, rgbs, deltas, ts, rays_a, phi, 'low_light', bg)
    normal = composite_phi_aware_packed(sigmas, rgbs, deltas, ts, rays_a, phi, 'normal_light', bg)
    assert torch.allclose(low['rgb'], normal['rgb'], atol=1e-6)
    assert torch.allclose(low['opacity'], normal['opacity'], atol=1e-6)


if __name__ == '__main__':
    test_low_and_normal_differ_when_phi_less_than_one()
    test_low_and_normal_match_when_phi_is_one()
    print('low/normal render branch tests passed')
