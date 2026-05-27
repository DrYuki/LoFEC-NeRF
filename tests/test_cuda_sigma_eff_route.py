import sys
import json
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import rendering
from models.rendering import VolumeRenderer, composite_phi_aware_packed


METRICS = {}
BLOCKED_REASON = None


def _cuda_blocked_reason():
    if not torch.cuda.is_available():
        return "CUDA is not available"
    if VolumeRenderer is None:
        return "vren/VolumeRenderer extension is unavailable"
    return None


def _cuda_inputs(phi_value=0.5):
    device = torch.device("cuda")
    sigmas = torch.tensor([1.0, 0.5, 0.25, 1.5, 0.75], device=device)
    rgbs = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
    ], device=device)
    deltas = torch.ones_like(sigmas) * 0.2
    ts = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], device=device)
    rays_a = torch.tensor([
        [0, 0, 3],
        [1, 3, 2],
    ], device=device, dtype=torch.long)
    phi = torch.full_like(sigmas, phi_value)
    return sigmas, rgbs, deltas, ts, rays_a, phi


def _volume_render(sigmas, rgbs, deltas, ts, rays_a):
    _, opacity, depth, rgb, ws = VolumeRenderer.apply(
        sigmas, rgbs.contiguous(), deltas, ts, rays_a, 1e-4)
    return opacity, depth, rgb, ws


def _record_max_errors(prefix, rgb, opacity, depth, weights, ref):
    METRICS[f"{prefix}_max_abs_rgb_error"] = float((rgb - ref["rgb_low"]).abs().max().detach().cpu())
    METRICS[f"{prefix}_max_abs_opacity_error"] = float((opacity - ref["opacity_low"]).abs().max().detach().cpu())
    METRICS[f"{prefix}_max_abs_depth_error"] = float((depth - ref["depth"]).abs().max().detach().cpu())
    METRICS[f"{prefix}_max_abs_weight_error"] = float((weights - ref["weights_phi"]).abs().max().detach().cpu())


def test_render_routing():
    assert rendering._select_render_func(
        {"use_phi": False, "test_time": False}).__name__ == "__render_rays_train"
    assert rendering._select_render_func(
        {"use_phi": False, "use_cuda_phi_compositor": True, "test_time": False}).__name__ == "__render_rays_train"
    assert rendering._select_render_func(
        {"use_phi": False, "test_time": True}).__name__ == "__render_rays_test"
    assert rendering._select_render_func(
        {"use_phi": True, "force_pytorch_phi_renderer": True}).__name__ == "__render_rays_phi_pytorch"
    assert rendering._select_render_func(
        {"use_phi": True, "use_cuda_phi_compositor": True}).__name__ == "__render_rays_phi_cuda_sigma_eff"
    assert rendering._select_render_func(
        {"use_phi": True, "use_cuda_phi_compositor": False}).__name__ == "__render_rays_phi_pytorch"


def test_sigma_eff_cuda_matches_pytorch_reference():
    global BLOCKED_REASON
    blocked = _cuda_blocked_reason()
    if blocked:
        BLOCKED_REASON = blocked
        return

    sigmas, rgbs, deltas, ts, rays_a, phi = _cuda_inputs(phi_value=0.4)
    opacity, depth, rgb, ws = _volume_render(sigmas * phi, rgbs, deltas, ts, rays_a)
    reference = composite_phi_aware_packed(
        sigmas, rgbs, deltas, ts, rays_a, phi,
        render_mode="low_light", bg_color=torch.zeros(3, device=sigmas.device))
    _record_max_errors("sigma_eff_vs_pytorch", rgb, opacity, depth, ws, reference)
    assert torch.allclose(rgb, reference["rgb_low"], atol=1e-5)
    assert torch.allclose(opacity, reference["opacity_low"], atol=1e-5)
    assert torch.allclose(depth, reference["depth"], atol=1e-5)
    assert torch.allclose(ws, reference["weights_phi"], atol=1e-5)


def test_phi_one_matches_baseline_cuda():
    global BLOCKED_REASON
    blocked = _cuda_blocked_reason()
    if blocked:
        BLOCKED_REASON = blocked
        return

    sigmas, rgbs, deltas, ts, rays_a, phi = _cuda_inputs(phi_value=1.0)
    opacity_phi, depth_phi, rgb_phi, ws_phi = _volume_render(sigmas * phi, rgbs, deltas, ts, rays_a)
    opacity_base, depth_base, rgb_base, ws_base = _volume_render(sigmas, rgbs, deltas, ts, rays_a)
    METRICS["phi_one_max_abs_rgb_error"] = float((rgb_phi - rgb_base).abs().max().detach().cpu())
    METRICS["phi_one_max_abs_opacity_error"] = float((opacity_phi - opacity_base).abs().max().detach().cpu())
    METRICS["phi_one_max_abs_depth_error"] = float((depth_phi - depth_base).abs().max().detach().cpu())
    METRICS["phi_one_max_abs_weight_error"] = float((ws_phi - ws_base).abs().max().detach().cpu())
    assert torch.allclose(rgb_phi, rgb_base, atol=1e-6)
    assert torch.allclose(opacity_phi, opacity_base, atol=1e-6)
    assert torch.allclose(depth_phi, depth_base, atol=1e-6)
    assert torch.allclose(ws_phi, ws_base, atol=1e-6)


def test_normal_light_ignores_predicted_phi():
    global BLOCKED_REASON
    blocked = _cuda_blocked_reason()
    if blocked:
        BLOCKED_REASON = blocked
        return

    sigmas, rgbs, deltas, ts, rays_a, phi = _cuda_inputs(phi_value=0.2)
    phi_eff = rendering._phi_eff_for_render_mode(phi, "normal_light")
    _, _, rgb_normal, _ = _volume_render(sigmas * phi_eff, rgbs, deltas, ts, rays_a)
    _, _, rgb_baseline, _ = _volume_render(sigmas, rgbs, deltas, ts, rays_a)
    METRICS["normal_light_max_abs_rgb_error"] = float((rgb_normal - rgb_baseline).abs().max().detach().cpu())
    assert torch.allclose(rgb_normal, rgb_baseline, atol=1e-6)


def test_low_light_gradients_reach_sigma_and_phi():
    global BLOCKED_REASON
    blocked = _cuda_blocked_reason()
    if blocked:
        BLOCKED_REASON = blocked
        return

    sigmas, rgbs, deltas, ts, rays_a, phi = _cuda_inputs(phi_value=0.5)
    sigmas.requires_grad_(True)
    phi.requires_grad_(True)
    opacity, _, rgb, _ = _volume_render(sigmas * phi, rgbs, deltas, ts, rays_a)
    loss = rgb.sum() + opacity.sum()
    loss.backward()
    assert sigmas.grad is not None
    assert phi.grad is not None
    assert torch.isfinite(sigmas.grad).all()
    assert torch.isfinite(phi.grad).all()
    METRICS["low_light_sigma_grad_finite"] = bool(torch.isfinite(sigmas.grad).all().item())
    METRICS["low_light_phi_grad_finite"] = bool(torch.isfinite(phi.grad).all().item())


def test_normal_light_phi_gradient_is_none_or_zero():
    global BLOCKED_REASON
    blocked = _cuda_blocked_reason()
    if blocked:
        BLOCKED_REASON = blocked
        return

    sigmas, rgbs, deltas, ts, rays_a, phi = _cuda_inputs(phi_value=0.3)
    sigmas.requires_grad_(True)
    phi.requires_grad_(True)
    phi_eff = rendering._phi_eff_for_render_mode(phi, "normal_light")
    opacity, _, rgb, _ = _volume_render(sigmas * phi_eff, rgbs, deltas, ts, rays_a)
    loss = rgb.sum() + opacity.sum()
    loss.backward()
    if phi.grad is not None:
        assert torch.allclose(phi.grad, torch.zeros_like(phi.grad))
        METRICS["normal_light_phi_grad_max_abs"] = float(phi.grad.abs().max().detach().cpu())
    else:
        METRICS["normal_light_phi_grad_max_abs"] = None


if __name__ == "__main__":
    tests = [
        test_render_routing,
        test_sigma_eff_cuda_matches_pytorch_reference,
        test_phi_one_matches_baseline_cuda,
        test_normal_light_ignores_predicted_phi,
        test_low_light_gradients_reach_sigma_and_phi,
        test_normal_light_phi_gradient_is_none_or_zero,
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
    if BLOCKED_REASON:
        print(f"environment blocked: {BLOCKED_REASON}")
    if METRICS:
        print("CUDA sigma-eff metrics:")
        print(json.dumps(METRICS, indent=2, sort_keys=True))
    print("CUDA sigma-eff route tests completed")
