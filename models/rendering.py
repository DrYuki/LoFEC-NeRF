import torch

try:
    from .custom_functions import RayAABBIntersector, RayMarcher, VolumeRenderer
    import vren
except Exception:  # Allows pure PyTorch tests when CUDA extensions are unavailable.
    RayAABBIntersector = RayMarcher = VolumeRenderer = None
    vren = None

MAX_SAMPLES = 1024
NEAR_DISTANCE = 0.01


def _require_cuda_renderer():
    if RayAABBIntersector is None or RayMarcher is None or VolumeRenderer is None or vren is None:
        raise RuntimeError('CUDA renderer dependencies are unavailable')


def _parse_bg_color(value, device):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=torch.float32).reshape(3)
    if isinstance(value, (list, tuple)):
        return torch.tensor(value, device=device, dtype=torch.float32).reshape(3)
    parts = [float(part.strip()) for part in str(value).split(',') if part.strip()]
    if len(parts) != 3:
        raise ValueError(f'Background color must have 3 comma-separated values, got {value!r}')
    return torch.tensor(parts, device=device, dtype=torch.float32)


def _background_color(
    device,
    exp_step_factor=0.0,
    random_bg=False,
    bg_mode=None,
    bg_color=None,
    dataset_bg_color=None,
):
    explicit = _parse_bg_color(bg_color, device)
    if explicit is not None:
        return explicit

    if bg_mode == 'white':
        return torch.ones(3, device=device)
    if bg_mode in ('black', 'none'):
        return torch.zeros(3, device=device)
    if bg_mode == 'random':
        return torch.rand(3, device=device)
    if bg_mode == 'dataset':
        dataset_color = _parse_bg_color(dataset_bg_color, device)
        return dataset_color if dataset_color is not None else torch.zeros(3, device=device)
    if bg_mode is not None:
        raise ValueError(f'Unknown bg_mode {bg_mode}')

    # Legacy behavior: synthetic scenes used white bg; real scenes used black or random bg.
    if exp_step_factor == 0:
        return torch.ones(3, device=device)
    if random_bg:
        return torch.rand(3, device=device)
    return torch.zeros(3, device=device)


def _select_render_func(kwargs):
    if not kwargs.get('use_phi', False):
        return __render_rays_test if kwargs.get('test_time', False) else __render_rays_train
    if kwargs.get('force_pytorch_phi_renderer', False):
        return __render_rays_phi_pytorch
    if kwargs.get('use_cuda_phi_compositor', False):
        mode = kwargs.get('phi_compositor_mode', 'sigma_eff')
        if mode not in ('sigma_eff', 'rgb_attenuation'):
            raise ValueError(f'Unknown phi_compositor_mode {mode}')
        return __render_rays_phi_cuda_sigma_eff
    return __render_rays_phi_pytorch


def _raymarch_bitfield(model, kwargs, device):
    """Select the bitfield consumed by CUDA ray marching before NN queries."""
    if (
        kwargs.get('use_adaptive_contrib_raymarch', False) and
        hasattr(model, 'contrib_bitfield') and
        getattr(model, '_adaptive_contrib_grid_ready', False)
    ):
        return (
            model.contrib_bitfield,
            torch.ones((), device=device, dtype=torch.int32),
            torch.ones((), device=device, dtype=torch.int32),
        )
    return (
        model.density_bitfield,
        torch.zeros((), device=device, dtype=torch.int32),
        torch.zeros((), device=device, dtype=torch.int32),
    )


def _record_raymarch_source(results, bitfield_source, adaptive_applied):
    results['raymarch_bitfield_source'] = bitfield_source
    results['adaptive_raymarch_applied'] = adaptive_applied


def _zipnerf_multisample_count(kwargs):
    if not kwargs.get('use_zipnerf_multisample_backbone', False):
        return 1
    return max(int(kwargs.get('zipnerf_num_multisamples', 4)), 1)


def _orthogonal_ray_basis(dirs):
    dirs = dirs / torch.clamp(torch.norm(dirs, dim=-1, keepdim=True), min=1e-8)
    z_ref = torch.zeros_like(dirs)
    z_ref[:, 2] = 1.0
    y_ref = torch.zeros_like(dirs)
    y_ref[:, 1] = 1.0
    use_z = dirs[:, 2].abs() < 0.9
    ref = torch.where(use_z[:, None], z_ref, y_ref)
    u = torch.cross(dirs, ref, dim=-1)
    u = u / torch.clamp(torch.norm(u, dim=-1, keepdim=True), min=1e-8)
    v = torch.cross(dirs, u, dim=-1)
    v = v / torch.clamp(torch.norm(v, dim=-1, keepdim=True), min=1e-8)
    return dirs, u, v


def _expand_zipnerf_multisamples(model, xyzs, dirs, ts, deltas, kwargs):
    """Approximate Zip-NeRF cone integration with spiral sub-samples.

    This is a lightweight probe, not the full Zip-NeRF model.  It keeps the
    existing CUDA ray marcher/renderer and anti-aliases the grid query by
    averaging multiple local samples before compositing.
    """
    n = _zipnerf_multisample_count(kwargs)
    if n <= 1 or xyzs.numel() == 0:
        return xyzs, dirs, 1

    dtype = xyzs.dtype
    device = xyzs.device
    dirs_n, u, v = _orthogonal_ray_basis(dirs.float())
    dirs_n = dirs_n.to(dtype=dtype)
    u = u.to(dtype=dtype)
    v = v.to(dtype=dtype)

    sample_ids = torch.arange(n, device=device, dtype=dtype)
    golden_angle = torch.as_tensor(2.399963229728653, device=device, dtype=dtype)
    angles = sample_ids * golden_angle
    radii = torch.sqrt((sample_ids + 0.5) / float(n))

    if deltas is None:
        base_radius = torch.zeros((xyzs.shape[0], 1), device=device, dtype=dtype)
        axial = torch.zeros((xyzs.shape[0], 1), device=device, dtype=dtype)
    else:
        delta = deltas.reshape(-1, 1).to(device=device, dtype=dtype).abs()
        base_radius = float(kwargs.get('zipnerf_cone_radius_scale', 0.35)) * delta
        axial = float(kwargs.get('zipnerf_axial_scale', 0.25)) * delta

    cos_a = torch.cos(angles)[None, :]
    sin_a = torch.sin(angles)[None, :]
    radial = base_radius * radii[None, :]
    offsets = (
        radial[:, :, None] * (
            cos_a[:, :, None] * u[:, None, :] +
            sin_a[:, :, None] * v[:, None, :]
        )
    )
    if axial.abs().max() > 0:
        axial_phase = ((sample_ids + 0.5) / float(n) - 0.5)[None, :]
        offsets = offsets + axial[:, :, None] * axial_phase[:, :, None] * dirs_n[:, None, :]

    xyzs_expanded = xyzs[:, None, :] + offsets.to(dtype=xyzs.dtype)
    if kwargs.get('zipnerf_clamp_to_bbox', True):
        xyz_min = model.xyz_min.to(device=device, dtype=xyzs.dtype)
        xyz_max = model.xyz_max.to(device=device, dtype=xyzs.dtype)
        xyzs_expanded = torch.maximum(torch.minimum(xyzs_expanded, xyz_max), xyz_min)
    dirs_expanded = dirs[:, None, :].expand(-1, n, -1)
    return xyzs_expanded.reshape(-1, 3).contiguous(), dirs_expanded.reshape(-1, 3).contiguous(), n


def _repeat_zipnerf_sample_kwargs(model_kwargs, base_count, n):
    if n <= 1:
        return model_kwargs
    repeated = dict(model_kwargs)
    for k, v in list(repeated.items()):
        if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == base_count:
            repeated[k] = torch.repeat_interleave(v, n, dim=0)
    return repeated


def _model_forward_zipnerf_backbone(model, xyzs, dirs, model_kwargs, ts=None, deltas=None):
    n_base = int(xyzs.shape[0])
    xyzs_q, dirs_q, n = _expand_zipnerf_multisamples(model, xyzs, dirs, ts, deltas, model_kwargs)
    query_kwargs = _repeat_zipnerf_sample_kwargs(model_kwargs, n_base, n)
    model_out = model(xyzs_q, dirs_q, **query_kwargs)
    if n <= 1:
        return model_out, torch.as_tensor(n_base, device=xyzs.device)

    if len(model_out) == 4:
        sigmas, rgbs, phi, phi_raw = model_out
        model_out = (
            sigmas.reshape(n_base, n).mean(dim=1),
            rgbs.reshape(n_base, n, 3).mean(dim=1),
            phi.reshape(n_base, n).mean(dim=1),
            phi_raw.reshape(n_base, n).mean(dim=1),
        )
    elif len(model_out) == 3:
        sigmas, rgbs, phi = model_out
        model_out = (
            sigmas.reshape(n_base, n).mean(dim=1),
            rgbs.reshape(n_base, n, 3).mean(dim=1),
            phi.reshape(n_base, n).mean(dim=1),
        )
    else:
        sigmas, rgbs = model_out
        model_out = (
            sigmas.reshape(n_base, n).mean(dim=1),
            rgbs.reshape(n_base, n, 3).mean(dim=1),
        )
    return model_out, torch.as_tensor(n_base * n, device=xyzs.device)


def _phi_eff_for_render_mode(phi, render_mode):
    if render_mode == 'low_light':
        return phi
    if render_mode in ('normal_light', 'baseline'):
        return torch.ones_like(phi)
    raise ValueError(f'Unknown render_mode {render_mode}')


def _packed_sample_index_in_ray(rays_a, n_samples):
    """Return each packed sample's ordinal position along its ray."""
    if n_samples == 0:
        return torch.empty(0, device=rays_a.device, dtype=torch.long)
    counts = rays_a[:, 2].long()
    starts = torch.cumsum(counts, dim=0) - counts
    sample_ids = torch.arange(n_samples, device=rays_a.device, dtype=torch.long)
    sample_starts = torch.repeat_interleave(starts, counts)
    return sample_ids - sample_starts


def _packed_ray_indices(rays_a):
    counts = rays_a[:, 2].long()
    return torch.repeat_interleave(rays_a[:, 0].long(), counts)


def _global_scale_for_packed_samples(global_phi, rays_a, n_samples, dtype):
    sample_index = _packed_sample_index_in_ray(rays_a, n_samples)
    global_phi = global_phi.to(device=rays_a.device, dtype=dtype).reshape(-1)
    if global_phi.numel() == 0:
        raise ValueError('global_phi must contain at least one sample slot')
    sample_index = sample_index.clamp(min=0, max=global_phi.numel() - 1)
    return global_phi[sample_index]


def _activate_phi(model, phi_raw):
    if hasattr(model, 'activate_phi'):
        return model.activate_phi(phi_raw)
    phi_min = float(getattr(model, 'phi_min', 0.0))
    return phi_min + (1.0 - phi_min) * torch.sigmoid(phi_raw)


def _apply_aleth_local_conv(model, phi_raw, rays_a):
    """Apply learned ray-local 1D filtering to raw darkness logits."""
    if not hasattr(model, 'aleth_local_dark_conv') or phi_raw.numel() == 0:
        return _activate_phi(model, phi_raw), phi_raw, torch.zeros((), device=phi_raw.device)

    counts = rays_a[:, 2].long()
    if counts.numel() == 0 or int(counts.max().item()) <= 0:
        return _activate_phi(model, phi_raw), phi_raw, torch.ones((), device=phi_raw.device)

    n_samples = phi_raw.numel()
    n_rays = len(rays_a)
    max_count = int(counts.max().item())
    ray_indices = _packed_ray_indices(rays_a)
    sample_indices = _packed_sample_index_in_ray(rays_a, n_samples)

    dense = phi_raw.new_zeros((n_rays, max_count))
    dense[ray_indices, sample_indices] = phi_raw.reshape(-1)

    axis = getattr(model, 'aleth_local_conv_axis', 'ray_sample')
    if axis == 'ray_sample':
        filtered_dense = model.aleth_local_dark_conv(dense[:, None, :].float()).squeeze(1)
    elif axis == 'official_batch':
        # The local official Aleth-NeRF code reshapes raw darkness from
        # [B, N, 1] to [N, 1, B] before Conv1d.  This emulates that behavior
        # for packed NGP samples by filtering across the ray/batch dimension
        # separately for each sample slot.
        filtered_dense = model.aleth_local_dark_conv(dense.t()[:, None, :].float()).squeeze(1).t()
    else:
        raise ValueError(f'Unknown aleth_local_conv_axis={axis}')
    filtered_raw = filtered_dense.to(dtype=phi_raw.dtype)[ray_indices, sample_indices]
    return _activate_phi(model, filtered_raw), filtered_raw, torch.ones((), device=phi_raw.device)


def _composite_standard_packed(sigmas, rgbs, deltas, ts, rays_a, bg_color, weight_scale=None):
    """Pure PyTorch volume compositing for packed samples."""
    n_rays = len(rays_a)
    device = sigmas.device
    weights = torch.zeros_like(sigmas)
    opacity = torch.zeros(n_rays, device=device, dtype=sigmas.dtype)
    depth = torch.zeros(n_rays, device=device, dtype=sigmas.dtype)
    rgb = torch.zeros(n_rays, 3, device=device, dtype=rgbs.dtype)

    alpha = 1.0 - torch.exp(-sigmas * deltas)
    alpha = alpha.clamp(min=0.0, max=1.0)
    one = torch.ones(1, device=device, dtype=alpha.dtype)

    for packed_ray in rays_a:
        ray_idx = packed_ray[0].long()
        start = packed_ray[1].long()
        n_samples = packed_ray[2].long()
        if n_samples <= 0:
            continue
        end = start + n_samples
        alpha_ray = alpha[start:end]
        trans_ray = torch.cumprod(torch.cat([one, 1.0 - alpha_ray + 1e-10]), dim=0)[:-1]
        weights_ray = trans_ray * alpha_ray
        if weight_scale is not None:
            weights_ray = weights_ray * weight_scale[start:end].to(dtype=weights_ray.dtype)
        weights[start:end] = weights_ray
        opacity[ray_idx] = weights_ray.sum()
        depth[ray_idx] = (weights_ray * ts[start:end]).sum()
        rgb[ray_idx] = (weights_ray[:, None] * rgbs[start:end]).sum(dim=0)

    rgb = rgb + bg_color.to(rgb.dtype)[None, :] * (1.0 - opacity).clamp(min=0.0)[:, None]
    return {
        'rgb': rgb,
        'opacity': opacity,
        'depth': depth,
        'weights': weights,
        'alpha': alpha,
    }


def composite_phi_aware_packed(
    sigmas,
    rgbs,
    deltas,
    ts,
    rays_a,
    phi,
    render_mode='low_light',
    phi_compositor_mode='sigma_eff',
    bg_color=None,
    contrib_threshold=0.0,
    global_phi=None,
):
    """
    Pure PyTorch phi-aware volume compositing for packed Instant-NGP samples.

    In legacy `sigma_eff` mode, phi modulates density/transmittance. That
    route is useful for diagnostics but is prone to sigma-phi non-identifiability
    in the current LOM setting. In `rgb_attenuation` mode, phi is a removable
    low-light attenuation field: the low-light branch renders shared density
    with phi-attenuated radiance/color, while the normal-light branch removes
    phi and renders the shared density with raw RGB.
    """
    if bg_color is None:
        bg_color = torch.zeros(3, device=sigmas.device, dtype=rgbs.dtype)
    bg_color = bg_color.to(device=sigmas.device)
    if phi is None:
        phi = torch.ones_like(sigmas)
    phi = phi.reshape_as(sigmas)

    global_scale = None
    if global_phi is not None:
        global_scale = _global_scale_for_packed_samples(
            global_phi, rays_a, sigmas.numel(), sigmas.dtype)

    baseline = _composite_standard_packed(sigmas, rgbs, deltas, ts, rays_a, bg_color)
    if phi_compositor_mode == 'sigma_eff':
        normal = _composite_standard_packed(sigmas, rgbs, deltas, ts, rays_a, bg_color)
        low = _composite_standard_packed(
            sigmas * phi, rgbs, deltas, ts, rays_a, bg_color, weight_scale=global_scale)
    elif phi_compositor_mode == 'rgb_attenuation':
        normal = _composite_standard_packed(sigmas, rgbs, deltas, ts, rays_a, bg_color)
        low = _composite_standard_packed(
            sigmas,
            rgbs * phi[:, None].to(rgbs.dtype),
            deltas,
            ts,
            rays_a,
            bg_color,
            weight_scale=global_scale,
        )
    else:
        raise ValueError(f'Unknown phi_compositor_mode {phi_compositor_mode}')

    gamma = low['weights']
    if gamma.numel() > 0:
        active = gamma > contrib_threshold
        active_sample_ratio = active.float().mean()
        skipped_sample_ratio = 1.0 - active_sample_ratio
    else:
        active_sample_ratio = torch.zeros((), device=sigmas.device)
        skipped_sample_ratio = torch.zeros((), device=sigmas.device)

    if render_mode == 'low_light':
        selected_rgb = low['rgb']
        selected_opacity = low['opacity']
        selected_depth = low['depth']
    elif render_mode == 'normal_light':
        selected_rgb = normal['rgb']
        selected_opacity = normal['opacity']
        selected_depth = normal['depth']
    elif render_mode == 'baseline':
        selected_rgb = baseline['rgb']
        selected_opacity = baseline['opacity']
        selected_depth = baseline['depth']
    else:
        raise ValueError(f'Unknown render_mode {render_mode}')

    return {
        'rgb': selected_rgb,
        'rgb_low': low['rgb'],
        'rgb_normal': normal['rgb'],
        'rgb_baseline': baseline['rgb'],
        'opacity': selected_opacity,
        'opacity_low': low['opacity'],
        'opacity_normal': normal['opacity'],
        'opacity_baseline': baseline['opacity'],
        'depth': selected_depth,
        'weights_phi': low['weights'],
        'weights': baseline['weights'],
        'gamma': gamma,
        'phi': phi,
        'aleth_global_scale': global_scale if global_scale is not None else torch.ones_like(phi),
        'active_sample_ratio': active_sample_ratio,
        'skipped_sample_ratio': skipped_sample_ratio,
    }


def _sample_along_rays_dense(rays_o, rays_d, num_samples, near, far, randomized, lindisp):
    """Aleth-NeRF-style dense endpoint sampling; returns N+1 samples."""
    n_rays = rays_o.shape[0]
    t_vals = torch.linspace(
        0.0,
        1.0,
        int(num_samples) + 1,
        device=rays_o.device,
        dtype=rays_o.dtype,
    )
    near = torch.as_tensor(float(near), device=rays_o.device, dtype=rays_o.dtype)
    far = torch.as_tensor(float(far), device=rays_o.device, dtype=rays_o.dtype)
    if lindisp:
        t_vals = 1.0 / (1.0 / near * (1.0 - t_vals) + 1.0 / far * t_vals)
    else:
        t_vals = near * (1.0 - t_vals) + far * t_vals

    if randomized:
        mids = 0.5 * (t_vals[1:] + t_vals[:-1])
        upper = torch.cat([mids, t_vals[-1:]], dim=0)
        lower = torch.cat([t_vals[:1], mids], dim=0)
        t_rand = torch.rand((n_rays, int(num_samples) + 1), device=rays_o.device, dtype=rays_o.dtype)
        t_vals = lower[None, :] + (upper - lower)[None, :] * t_rand
    else:
        t_vals = t_vals.expand(n_rays, int(num_samples) + 1)

    xyzs = rays_o[:, None, :] + t_vals[:, :, None] * rays_d[:, None, :]
    return t_vals, xyzs


def _sorted_piecewise_constant_pdf_dense(bins, weights, num_samples, randomized):
    eps = 1e-5
    weight_sum = weights.sum(dim=-1, keepdim=True)
    padding = torch.clamp(eps - weight_sum, min=0.0)
    weights = weights + padding / weights.shape[-1]
    weight_sum = weight_sum + padding
    pdf = weights / weight_sum.clamp_min(eps)
    cdf = torch.minimum(
        torch.ones_like(pdf[..., :-1]),
        torch.cumsum(pdf[..., :-1], dim=-1),
    )
    cdf = torch.cat(
        [
            torch.zeros(list(cdf.shape[:-1]) + [1], device=weights.device, dtype=weights.dtype),
            cdf,
            torch.ones(list(cdf.shape[:-1]) + [1], device=weights.device, dtype=weights.dtype),
        ],
        dim=-1,
    )

    if randomized:
        u = torch.rand(list(cdf.shape[:-1]) + [int(num_samples)], device=cdf.device, dtype=cdf.dtype)
    else:
        u = torch.linspace(
            0.0,
            1.0 - 2 ** -32,
            int(num_samples),
            device=cdf.device,
            dtype=cdf.dtype,
        )
        u = u.expand(list(cdf.shape[:-1]) + [int(num_samples)])

    mask = u[..., None, :] >= cdf[..., :, None]
    bin0 = (mask * bins[..., None] + ~mask * bins[..., :1, None]).max(dim=-2).values
    bin1 = (~mask * bins[..., None] + mask * bins[..., -1:, None]).min(dim=-2).values
    cdf0 = (mask * cdf[..., None] + ~mask * cdf[..., :1, None]).max(dim=-2).values
    cdf1 = (~mask * cdf[..., None] + mask * cdf[..., -1:, None]).min(dim=-2).values
    t = torch.nan_to_num((u - cdf0) / (cdf1 - cdf0), nan=0.0).clamp(0.0, 1.0)
    return bin0 + t * (bin1 - bin0)


def _sample_pdf_dense(bins, weights, origins, directions, t_vals, num_samples, randomized):
    t_samples = _sorted_piecewise_constant_pdf_dense(
        bins,
        weights,
        int(num_samples),
        randomized,
    ).detach()
    t_vals = torch.sort(torch.cat([t_vals, t_samples], dim=-1), dim=-1).values
    xyzs = origins[:, None, :] + t_vals[:, :, None] * directions[:, None, :]
    return t_vals, xyzs


def _apply_aleth_local_conv_dense(model, phi_raw_dense):
    if not hasattr(model, 'aleth_local_dark_conv') or phi_raw_dense.numel() == 0:
        phi_raw_local = phi_raw_dense
    else:
        axis = getattr(model, 'aleth_local_conv_axis', 'ray_sample')
        if axis == 'ray_sample':
            phi_raw_local = model.aleth_local_dark_conv(
                phi_raw_dense[:, None, :].float()).squeeze(1)
        elif axis == 'official_batch':
            phi_raw_local = model.aleth_local_dark_conv(
                phi_raw_dense.t()[:, None, :].float()).squeeze(1).t()
        else:
            raise ValueError(f'Unknown aleth_local_conv_axis={axis}')
        phi_raw_local = phi_raw_local.to(dtype=phi_raw_dense.dtype)
    return _activate_phi(model, phi_raw_local), phi_raw_local


def _dense_rays_a(n_rays, n_samples, device):
    ray_idx = torch.arange(n_rays, device=device, dtype=torch.int32)
    starts = torch.arange(n_rays, device=device, dtype=torch.int32) * int(n_samples)
    counts = torch.full((n_rays,), int(n_samples), device=device, dtype=torch.int32)
    return torch.stack([ray_idx, starts, counts], dim=-1)


def _dense_global_scale(model, n_samples, device, dtype, enabled):
    if not enabled or not hasattr(model, 'aleth_global_field'):
        return None
    global_phi = model.aleth_global_field.to(device=device, dtype=dtype).reshape(-1)
    if global_phi.numel() == 0:
        return None
    sample_ids = torch.arange(n_samples, device=device).clamp(max=global_phi.numel() - 1)
    return global_phi[sample_ids][None, :]


def _composite_aleth_dense_level(
    sigmas,
    rgbs,
    phi,
    t_vals,
    rays_d,
    bg_color,
    render_mode,
    phi_compositor_mode,
    global_scale,
):
    eps = 1e-6
    dists = torch.cat(
        [
            t_vals[..., 1:] - t_vals[..., :-1],
            torch.ones_like(t_vals[..., :1]) * 1e10,
        ],
        dim=-1,
    )
    dists = dists * torch.norm(rays_d[:, None, :], dim=-1)
    alpha = (1.0 - torch.exp(-sigmas * dists)).clamp(0.0, 1.0)
    trans = torch.cat(
        [
            torch.ones_like(alpha[..., :1]),
            torch.cumprod(1.0 - alpha[..., :-1] + eps, dim=-1),
        ],
        dim=-1,
    )
    weights = alpha * trans

    if phi_compositor_mode == 'sigma_eff':
        alpha_low = (1.0 - torch.exp(-(sigmas * phi) * dists)).clamp(0.0, 1.0)
        trans_low = torch.cat(
            [
                torch.ones_like(alpha_low[..., :1]),
                torch.cumprod(1.0 - alpha_low[..., :-1] + eps, dim=-1),
            ],
            dim=-1,
        )
        weights_low = alpha_low * trans_low
        low_colors = rgbs
    elif phi_compositor_mode == 'rgb_attenuation':
        weights_low = weights
        low_colors = rgbs * phi[..., None].to(dtype=rgbs.dtype)
    else:
        raise ValueError(f'Unknown phi_compositor_mode {phi_compositor_mode}')

    if global_scale is not None:
        weights_low = weights_low * global_scale.to(dtype=weights_low.dtype)

    normal_rgb = (weights[..., None] * rgbs).sum(dim=-2)
    low_rgb = (weights_low[..., None].to(dtype=rgbs.dtype) * low_colors).sum(dim=-2)
    normal_opacity = weights.sum(dim=-1)
    low_opacity = weights_low.sum(dim=-1)
    normal_depth = (weights * t_vals).sum(dim=-1)
    low_depth = (weights_low * t_vals).sum(dim=-1)

    bg_color = bg_color.to(device=rgbs.device, dtype=rgbs.dtype)
    normal_rgb = normal_rgb + bg_color[None, :] * (1.0 - normal_opacity).clamp(min=0.0)[:, None]
    low_rgb = low_rgb + bg_color[None, :] * (1.0 - low_opacity).clamp(min=0.0)[:, None]

    if render_mode == 'low_light':
        selected_rgb = low_rgb
        selected_opacity = low_opacity
        selected_depth = low_depth
    elif render_mode in ('normal_light', 'baseline'):
        selected_rgb = normal_rgb
        selected_opacity = normal_opacity
        selected_depth = normal_depth
    else:
        raise ValueError(f'Unknown render_mode {render_mode}')

    return {
        'rgb': selected_rgb,
        'rgb_low': low_rgb,
        'rgb_normal': normal_rgb,
        'opacity': selected_opacity,
        'opacity_low': low_opacity,
        'opacity_normal': normal_opacity,
        'depth': selected_depth,
        'weights': weights,
        'weights_phi': weights_low,
        'alpha': alpha,
        'phi': phi,
        'deltas': dists,
        'ts': t_vals,
    }


def _query_model_dense(model, xyzs, rays_d, kwargs):
    n_rays, n_samples = xyzs.shape[:2]
    dirs = rays_d[:, None, :].expand(n_rays, n_samples, 3).reshape(-1, 3)
    flat_xyz = xyzs.reshape(-1, 3)
    model_kwargs = dict(kwargs)
    model_kwargs['return_phi_raw'] = bool(
        kwargs.get('use_aleth_local_conv', False) and
        hasattr(model, 'aleth_local_dark_conv')
    )
    model_out = model(flat_xyz, dirs, **model_kwargs)
    if len(model_out) == 4:
        sigmas, rgbs, phi, phi_raw = model_out
        phi_raw_dense = phi_raw.reshape(n_rays, n_samples)
        phi, phi_raw_local = _apply_aleth_local_conv_dense(model, phi_raw_dense)
    elif len(model_out) == 3:
        sigmas, rgbs, phi = model_out
        phi = phi.reshape(n_rays, n_samples)
        phi_raw_dense = None
        phi_raw_local = None
    else:
        sigmas, rgbs = model_out
        phi = torch.ones((n_rays, n_samples), device=xyzs.device, dtype=sigmas.dtype)
        phi_raw_dense = None
        phi_raw_local = None
    return {
        'sigmas': sigmas.reshape(n_rays, n_samples),
        'rgbs': rgbs.reshape(n_rays, n_samples, 3),
        'phi': phi.reshape(n_rays, n_samples),
        'phi_raw': phi_raw_dense,
        'phi_raw_local': phi_raw_local,
    }


def __render_rays_phi_aleth_dense(model, rays_o, rays_d, **kwargs):
    """Dense Aleth-style sampler for parity probes; it bypasses occupancy grids."""
    render_mode = kwargs.get('render_mode', 'low_light')
    sampling_mode = kwargs.get('aleth_sampling_mode', 'uniform')
    randomized = bool(kwargs.get('aleth_randomized_sampling', True)) and not kwargs.get('test_time', False)
    bg_color = _background_color(
        rays_o.device,
        exp_step_factor=0.0,
        random_bg=kwargs.get('random_bg', False),
        bg_mode=kwargs.get('bg_mode', None),
        bg_color=kwargs.get('bg_color', None),
        dataset_bg_color=kwargs.get('dataset_bg_color', None),
    )

    coarse_intervals = int(kwargs.get('aleth_num_coarse_samples', 64))
    fine_samples = int(kwargs.get('aleth_num_fine_samples', 128))
    t_vals, xyzs = _sample_along_rays_dense(
        rays_o,
        rays_d,
        coarse_intervals,
        kwargs.get('aleth_near', 2.0),
        kwargs.get('aleth_far', 6.0),
        randomized=randomized,
        lindisp=bool(kwargs.get('aleth_lindisp', False)),
    )
    coarse_query = _query_model_dense(model, xyzs, rays_d, kwargs)
    coarse_global = _dense_global_scale(
        model,
        t_vals.shape[-1],
        rays_o.device,
        coarse_query['sigmas'].dtype,
        kwargs.get('use_aleth_global_field', False),
    )
    coarse = _composite_aleth_dense_level(
        coarse_query['sigmas'],
        coarse_query['rgbs'],
        coarse_query['phi'],
        t_vals,
        rays_d,
        bg_color,
        render_mode,
        kwargs.get('phi_compositor_mode', 'rgb_attenuation'),
        coarse_global,
    )

    final = coarse
    final_query = coarse_query
    final_t_vals = t_vals
    if sampling_mode == 'coarse_fine':
        t_mids = 0.5 * (t_vals[..., 1:] + t_vals[..., :-1])
        # Official Aleth uses concealed low-light weights for train-time PDF
        # sampling and unconcealed weights for test-time rendering.
        pdf_weights = coarse['weights'] if kwargs.get('test_time', False) else coarse['weights_phi']
        t_vals_fine, xyzs_fine = _sample_pdf_dense(
            t_mids,
            pdf_weights[..., 1:-1],
            rays_o,
            rays_d,
            t_vals,
            fine_samples,
            randomized=randomized,
        )
        final_query = _query_model_dense(model, xyzs_fine, rays_d, kwargs)
        final_global = _dense_global_scale(
            model,
            t_vals_fine.shape[-1],
            rays_o.device,
            final_query['sigmas'].dtype,
            kwargs.get('use_aleth_global_field', False),
        )
        final = _composite_aleth_dense_level(
            final_query['sigmas'],
            final_query['rgbs'],
            final_query['phi'],
            t_vals_fine,
            rays_d,
            bg_color,
            render_mode,
            kwargs.get('phi_compositor_mode', 'rgb_attenuation'),
            final_global,
        )
        final_t_vals = t_vals_fine
    elif sampling_mode != 'uniform':
        raise ValueError(f'Unknown aleth_sampling_mode {sampling_mode}')

    n_rays, n_samples = final['weights'].shape
    rays_a = _dense_rays_a(n_rays, n_samples, rays_o.device)
    results = {
        'rgb': final['rgb'],
        'rgb_low': final['rgb_low'],
        'rgb_normal': final['rgb_normal'],
        'opacity': final['opacity'],
        'opacity_low': final['opacity_low'],
        'opacity_normal': final['opacity_normal'],
        'depth': final['depth'],
        'weights': final['weights'].reshape(-1),
        'weights_phi': final['weights_phi'].reshape(-1),
        'ws': final['weights_phi'].reshape(-1) if render_mode == 'low_light' else final['weights'].reshape(-1),
        'gamma': final['weights_phi'].reshape(-1),
        'alpha': final['alpha'].reshape(-1),
        'phi': final_query['phi'].reshape(-1),
        'phi_eff': (
            final_query['phi'].reshape(-1)
            if render_mode == 'low_light'
            else torch.ones_like(final_query['phi'].reshape(-1))
        ),
        'deltas': final['deltas'].reshape(-1),
        'ts': final['ts'].reshape(-1),
        'rays_a': rays_a,
        'rm_samples': torch.as_tensor(n_rays * n_samples, device=rays_o.device),
        'vr_samples': torch.as_tensor(n_rays * n_samples, device=rays_o.device),
        'total_samples': torch.as_tensor(n_rays * n_samples, device=rays_o.device),
        'aleth_dense_sampling_applied': torch.ones((), device=rays_o.device),
        'aleth_local_conv_applied': torch.ones((), device=rays_o.device)
            if hasattr(model, 'aleth_local_dark_conv') else torch.zeros((), device=rays_o.device),
    }
    if final_query.get('phi_raw') is not None:
        results['phi_raw'] = final_query['phi_raw'].reshape(-1)
    if final_query.get('phi_raw_local') is not None:
        results['phi_raw_local'] = final_query['phi_raw_local'].reshape(-1)

    if sampling_mode == 'coarse_fine':
        n_coarse = coarse['weights'].shape[-1]
        results.update({
            'rgb_coarse': coarse['rgb'],
            'rgb_low_coarse': coarse['rgb_low'],
            'rgb_normal_coarse': coarse['rgb_normal'],
            'opacity_coarse': coarse['opacity'],
            'weights_coarse': coarse['weights'].reshape(-1),
            'weights_phi_coarse': coarse['weights_phi'].reshape(-1),
            'phi_coarse': coarse_query['phi'].reshape(-1),
            'rays_a_coarse': _dense_rays_a(n_rays, n_coarse, rays_o.device),
        })
    return results


@torch.cuda.amp.autocast()
def render(model, rays_o, rays_d, **kwargs):
    """
    Render rays by
    1. Compute the intersection of the rays with the scene bounding box
    2. Follow the process in @render_func (different for train/test)

    Inputs:
        model: NGP
        rays_o: (N_rays, 3) ray origins
        rays_d: (N_rays, 3) ray directions

    Outputs:
        result: dictionary containing final rgb and depth
    """
    _require_cuda_renderer()
    rays_o = rays_o.contiguous(); rays_d = rays_d.contiguous()
    if (
        kwargs.get('use_phi', False) and
        kwargs.get('aleth_sampling_mode', 'ngp_marching') in ('uniform', 'coarse_fine')
    ):
        results = __render_rays_phi_aleth_dense(model, rays_o, rays_d, **kwargs)
        for k, v in results.items():
            if kwargs.get('to_cpu', False) and torch.is_tensor(v):
                v = v.cpu()
                if kwargs.get('to_numpy', False):
                    v = v.numpy()
            results[k] = v
        return results

    _, hits_t, _ = \
        RayAABBIntersector.apply(rays_o, rays_d, model.center, model.half_size, 1)
    hits_t[(hits_t[:, 0, 0]>=0)&(hits_t[:, 0, 0]<NEAR_DISTANCE), 0, 0] = NEAR_DISTANCE

    render_func = _select_render_func(kwargs)

    results = render_func(model, rays_o, rays_d, hits_t, **kwargs)
    for k, v in results.items():
        if kwargs.get('to_cpu', False):
            v = v.cpu()
            if kwargs.get('to_numpy', False):
                v = v.numpy()
        results[k] = v
    return results


def __render_rays_phi_cuda_sigma_eff(model, rays_o, rays_d, hits_t, **kwargs):
    """Phi-aware route that reuses the existing CUDA VolumeRenderer."""
    exp_step_factor = kwargs.get('exp_step_factor', 0.)
    render_mode = kwargs.get('render_mode', 'low_light')
    phi_compositor_mode = kwargs.get('phi_compositor_mode', 'sigma_eff')
    results = {}
    bitfield, bitfield_source, adaptive_applied = _raymarch_bitfield(
        model, kwargs, rays_o.device)

    (rays_a, xyzs, dirs,
     results['deltas'], results['ts'], results['rm_samples']) = \
        RayMarcher.apply(
            rays_o, rays_d, hits_t[:, 0], bitfield,
            model.cascades, model.scale,
            exp_step_factor, model.grid_size, MAX_SAMPLES)
    _record_raymarch_source(results, bitfield_source, adaptive_applied)
    results['network_queries'] = torch.as_tensor(len(xyzs), device=rays_o.device)

    model_kwargs = dict(kwargs)
    for k, v in list(model_kwargs.items()):
        if isinstance(v, torch.Tensor):
            model_kwargs[k] = torch.repeat_interleave(v[rays_a[:, 0]], rays_a[:, 2], 0)

    model_kwargs['return_phi_raw'] = bool(
        kwargs.get('use_aleth_local_conv', False) and
        hasattr(model, 'aleth_local_dark_conv')
    )

    model_out, network_queries = _model_forward_zipnerf_backbone(
        model, xyzs, dirs, model_kwargs, results['ts'], results['deltas'])
    results['network_queries'] = network_queries
    phi_raw = None
    phi_raw_local = None
    local_conv_applied = torch.zeros((), device=rays_o.device)
    if len(model_out) == 4:
        sigmas, rgbs, phi, phi_raw = model_out
        phi, phi_raw_local, local_conv_applied = _apply_aleth_local_conv(
            model, phi_raw.reshape_as(sigmas), rays_a)
    elif len(model_out) == 3:
        sigmas, rgbs, phi = model_out
    else:
        sigmas, rgbs = model_out
        phi = torch.ones_like(sigmas)

    phi = phi.reshape_as(sigmas)
    phi_eff = _phi_eff_for_render_mode(phi, render_mode)
    if phi_compositor_mode == 'sigma_eff':
        render_sigmas = sigmas * phi_eff
        render_rgbs = rgbs.contiguous()
    elif phi_compositor_mode == 'rgb_attenuation':
        render_sigmas = sigmas
        if render_mode == 'low_light':
            render_rgbs = (rgbs * phi[:, None].to(rgbs.dtype)).contiguous()
        elif render_mode in ('normal_light', 'baseline'):
            render_rgbs = rgbs.contiguous()
        else:
            raise ValueError(f'Unknown render_mode {render_mode}')
    else:
        raise ValueError(f'Unknown phi_compositor_mode {phi_compositor_mode}')

    (results['vr_samples'], results['opacity'],
     results['depth'], results['rgb'], results['ws']) = \
        VolumeRenderer.apply(
            render_sigmas, render_rgbs, results['deltas'], results['ts'],
            rays_a, kwargs.get('T_threshold', 1e-4))

    bg_color = _background_color(
        rays_o.device,
        exp_step_factor=exp_step_factor,
        random_bg=kwargs.get('random_bg', False),
        bg_mode=kwargs.get('bg_mode', None),
        bg_color=kwargs.get('bg_color', None),
        dataset_bg_color=kwargs.get('dataset_bg_color', None),
    )
    results['rgb'] = results['rgb'] + bg_color * (1 - results['opacity'])[:, None]

    global_scale = None
    if (
        kwargs.get('use_aleth_global_field', False) and
        render_mode == 'low_light' and
        hasattr(model, 'aleth_global_field')
    ):
        global_scale = _global_scale_for_packed_samples(
            model.aleth_global_field, rays_a, sigmas.numel(), sigmas.dtype)
        global_weights = results['ws'] * global_scale
        ray_indices = _packed_ray_indices(rays_a)
        n_rays = len(rays_a)
        global_opacity = torch.zeros(n_rays, device=sigmas.device, dtype=sigmas.dtype)
        global_depth = torch.zeros(n_rays, device=sigmas.device, dtype=sigmas.dtype)
        global_rgb = torch.zeros(n_rays, 3, device=sigmas.device, dtype=render_rgbs.dtype)
        global_opacity.scatter_add_(0, ray_indices, global_weights)
        global_depth.scatter_add_(0, ray_indices, global_weights * results['ts'])
        global_rgb.scatter_add_(
            0,
            ray_indices[:, None].expand(-1, 3),
            global_weights[:, None].to(render_rgbs.dtype) * render_rgbs,
        )
        results['opacity'] = global_opacity
        results['depth'] = global_depth
        results['rgb'] = global_rgb + bg_color * (1 - global_opacity).clamp(min=0.0)[:, None]
        results['ws'] = global_weights

    gamma = results['ws']
    if gamma.numel() > 0:
        active = gamma > kwargs.get('contrib_threshold', 0.0)
        active_sample_ratio = active.float().mean()
        skipped_sample_ratio = 1.0 - active_sample_ratio
    else:
        active_sample_ratio = torch.zeros((), device=rays_o.device)
        skipped_sample_ratio = torch.zeros((), device=rays_o.device)

    results['rays_a'] = rays_a
    results['weights'] = results['ws']
    results['gamma'] = gamma
    results['phi'] = phi
    if phi_raw is not None:
        results['phi_raw'] = phi_raw.reshape_as(sigmas)
    if phi_raw_local is not None:
        results['phi_raw_local'] = phi_raw_local.reshape_as(sigmas)
    results['aleth_local_conv_applied'] = local_conv_applied
    results['phi_eff'] = phi_eff
    results['aleth_global_scale'] = (
        global_scale if global_scale is not None else torch.ones_like(phi)
    )
    results['phi_compositor_mode_value'] = torch.as_tensor(
        1 if phi_compositor_mode == 'rgb_attenuation' else 0,
        device=rays_o.device,
    )
    results['active_sample_ratio'] = active_sample_ratio
    results['skipped_sample_ratio'] = skipped_sample_ratio
    results['total_samples'] = torch.as_tensor(len(sigmas), device=rays_o.device)

    if render_mode == 'low_light':
        results['weights_phi'] = results['ws']
        results['rgb_low'] = results['rgb']
        results['opacity_low'] = results['opacity']
    elif render_mode == 'normal_light':
        results['rgb_normal'] = results['rgb']
        results['opacity_normal'] = results['opacity']
    elif render_mode == 'baseline':
        results['rgb_baseline'] = results['rgb']
        results['opacity_baseline'] = results['opacity']

    return results


def __render_rays_phi_pytorch(model, rays_o, rays_d, hits_t, **kwargs):
    """Fallback phi-aware renderer. It reuses CUDA ray marching but composites in PyTorch."""
    exp_step_factor = kwargs.get('exp_step_factor', 0.)
    results = {}
    bitfield, bitfield_source, adaptive_applied = _raymarch_bitfield(
        model, kwargs, rays_o.device)

    (rays_a, xyzs, dirs,
     results['deltas'], results['ts'], results['rm_samples']) = \
        RayMarcher.apply(
            rays_o, rays_d, hits_t[:, 0], bitfield,
            model.cascades, model.scale,
            exp_step_factor, model.grid_size, MAX_SAMPLES)
    _record_raymarch_source(results, bitfield_source, adaptive_applied)
    results['network_queries'] = torch.as_tensor(len(xyzs), device=rays_o.device)

    model_kwargs = dict(kwargs)
    for k, v in list(model_kwargs.items()):
        if isinstance(v, torch.Tensor):
            model_kwargs[k] = torch.repeat_interleave(v[rays_a[:, 0]], rays_a[:, 2], 0)

    model_kwargs['return_phi_raw'] = bool(
        kwargs.get('use_aleth_local_conv', False) and
        hasattr(model, 'aleth_local_dark_conv')
    )

    model_out, network_queries = _model_forward_zipnerf_backbone(
        model, xyzs, dirs, model_kwargs, results['ts'], results['deltas'])
    results['network_queries'] = network_queries
    phi_raw = None
    phi_raw_local = None
    local_conv_applied = torch.zeros((), device=rays_o.device)
    if len(model_out) == 4:
        sigmas, rgbs, phi, phi_raw = model_out
        phi, phi_raw_local, local_conv_applied = _apply_aleth_local_conv(
            model, phi_raw.reshape_as(sigmas), rays_a)
    elif len(model_out) == 3:
        sigmas, rgbs, phi = model_out
    else:
        sigmas, rgbs = model_out
        phi = torch.ones_like(sigmas)

    bg_color = _background_color(
        rays_o.device,
        exp_step_factor=exp_step_factor,
        random_bg=kwargs.get('random_bg', False),
        bg_mode=kwargs.get('bg_mode', None),
        bg_color=kwargs.get('bg_color', None),
        dataset_bg_color=kwargs.get('dataset_bg_color', None),
    )
    composite = composite_phi_aware_packed(
        sigmas=sigmas,
        rgbs=rgbs.contiguous(),
        deltas=results['deltas'],
        ts=results['ts'],
        rays_a=rays_a,
        phi=phi,
        render_mode=kwargs.get('render_mode', 'low_light'),
        phi_compositor_mode=kwargs.get('phi_compositor_mode', 'sigma_eff'),
        bg_color=bg_color,
        contrib_threshold=kwargs.get('contrib_threshold', 0.0),
        global_phi=(
            getattr(model, 'aleth_global_field', None)
            if kwargs.get('use_aleth_global_field', False)
            else None
        ),
    )
    results.update(composite)
    if phi_raw is not None:
        results['phi_raw'] = phi_raw.reshape_as(sigmas)
    if phi_raw_local is not None:
        results['phi_raw_local'] = phi_raw_local.reshape_as(sigmas)
    results['aleth_local_conv_applied'] = local_conv_applied
    results['rays_a'] = rays_a
    results['ws'] = results['weights']
    results['vr_samples'] = torch.as_tensor(len(sigmas), device=rays_o.device)
    results['total_samples'] = torch.as_tensor(len(sigmas), device=rays_o.device)
    return results


@torch.no_grad()
def __render_rays_test(model, rays_o, rays_d, hits_t, **kwargs):
    """
    Render rays by

    while (a ray hasn't converged)
        1. Move each ray to its next occupied @N_samples (initially 1) samples 
           and evaluate the properties (sigmas, rgbs) there
        2. Composite the result to output; if a ray has transmittance lower
           than a threshold, mark this ray as converged and stop marching it.
           When more rays are dead, we can increase the number of samples
           of each marching (the variable @N_samples)
    """
    exp_step_factor = kwargs.get('exp_step_factor', 0.)
    results = {}
    bitfield, bitfield_source, adaptive_applied = _raymarch_bitfield(
        model, kwargs, rays_o.device)
    _record_raymarch_source(results, bitfield_source, adaptive_applied)

    # output tensors to be filled in
    N_rays = len(rays_o)
    device = rays_o.device
    opacity = torch.zeros(N_rays, device=device)
    depth = torch.zeros(N_rays, device=device)
    rgb = torch.zeros(N_rays, 3, device=device)

    samples = total_samples = 0
    total_queries = torch.zeros((), device=device, dtype=torch.int64)
    alive_indices = torch.arange(N_rays, device=device)
    # if it's synthetic data, bg is majority so min_samples=1 effectively covers the bg
    # otherwise, 4 is more efficient empirically
    min_samples = 1 if exp_step_factor==0 else 4

    while samples < kwargs.get('max_samples', MAX_SAMPLES):
        N_alive = len(alive_indices)
        if N_alive==0: break

        # the number of samples to add on each ray
        N_samples = max(min(N_rays//N_alive, 64), min_samples)
        samples += N_samples

        xyzs, dirs, deltas, ts, N_eff_samples = \
            vren.raymarching_test(rays_o, rays_d, hits_t[:, 0], alive_indices,
                                  bitfield, model.cascades,
                                  model.scale, exp_step_factor,
                                  model.grid_size, MAX_SAMPLES, N_samples)
        total_samples += N_eff_samples.sum()
        xyzs = xyzs.reshape(-1, xyzs.shape[-1])
        dirs = dirs.reshape(-1, dirs.shape[-1])
        valid_mask = ~torch.all(dirs==0, dim=1)
        if valid_mask.sum()==0: break

        sigmas = torch.zeros(len(xyzs), device=device)
        rgbs = torch.zeros(len(xyzs), 3, device=device)
        flat_ts = ts.reshape(-1)[valid_mask]
        flat_deltas = deltas.reshape(-1)[valid_mask]
        model_out, query_count = _model_forward_zipnerf_backbone(
            model,
            xyzs[valid_mask],
            dirs[valid_mask],
            dict(kwargs),
            flat_ts,
            flat_deltas,
        )
        total_queries += query_count
        sigmas_valid, _rgbs = model_out
        sigmas[valid_mask] = sigmas_valid
        rgbs[valid_mask] = _rgbs.float()
        sigmas = sigmas.reshape(-1, N_samples)
        rgbs = rgbs.reshape(-1, N_samples, 3)

        vren.composite_test_fw(
            sigmas, rgbs, deltas, ts,
            hits_t[:, 0], alive_indices, kwargs.get('T_threshold', 1e-4),
            N_eff_samples, opacity, depth, rgb)
        alive_indices = alive_indices[alive_indices>=0] # remove converged rays

    if not torch.is_tensor(total_samples):
        total_samples = torch.as_tensor(total_samples, device=device)
    results['opacity'] = opacity
    results['depth'] = depth
    results['rgb'] = rgb
    results['total_samples'] = total_samples # total samples for all rays
    results['rm_samples'] = total_samples
    results['vr_samples'] = total_samples
    results['network_queries'] = total_queries

    rgb_bg = _background_color(
        device,
        exp_step_factor=exp_step_factor,
        random_bg=kwargs.get('random_bg', False),
        bg_mode=kwargs.get('bg_mode', None),
        bg_color=kwargs.get('bg_color', None),
        dataset_bg_color=kwargs.get('dataset_bg_color', None),
    )
    results['rgb'] += rgb_bg * (1 - opacity)[:, None]

    return results


def __render_rays_train(model, rays_o, rays_d, hits_t, **kwargs):
    """
    Render rays by
    1. March the rays along their directions, querying @density_bitfield
       to skip empty space, and get the effective sample points (where
       there is object)
    2. Infer the NN at these positions and view directions to get properties
       (currently sigmas and rgbs)
    3. Use volume rendering to combine the result (front to back compositing
       and early stop the ray if its transmittance is below a threshold)
    """
    exp_step_factor = kwargs.get('exp_step_factor', 0.)
    results = {}
    bitfield, bitfield_source, adaptive_applied = _raymarch_bitfield(
        model, kwargs, rays_o.device)

    (rays_a, xyzs, dirs,
    results['deltas'], results['ts'], results['rm_samples']) = \
        RayMarcher.apply(
            rays_o, rays_d, hits_t[:, 0], bitfield,
            model.cascades, model.scale,
            exp_step_factor, model.grid_size, MAX_SAMPLES)
    _record_raymarch_source(results, bitfield_source, adaptive_applied)
    results['network_queries'] = torch.as_tensor(len(xyzs), device=rays_o.device)

    for k, v in kwargs.items(): # supply additional inputs, repeated per ray
        if isinstance(v, torch.Tensor):
            kwargs[k] = torch.repeat_interleave(v[rays_a[:, 0]], rays_a[:, 2], 0)
    model_out, network_queries = _model_forward_zipnerf_backbone(
        model, xyzs, dirs, dict(kwargs), results['ts'], results['deltas'])
    sigmas, rgbs = model_out
    results['network_queries'] = network_queries

    (results['vr_samples'], results['opacity'],
    results['depth'], results['rgb'], results['ws']) = \
        VolumeRenderer.apply(sigmas, rgbs.contiguous(), results['deltas'], results['ts'],
                             rays_a, kwargs.get('T_threshold', 1e-4))
    results['rays_a'] = rays_a

    rgb_bg = _background_color(
        rays_o.device,
        exp_step_factor=exp_step_factor,
        random_bg=kwargs.get('random_bg', False),
        bg_mode=kwargs.get('bg_mode', None),
        bg_color=kwargs.get('bg_color', None),
        dataset_bg_color=kwargs.get('dataset_bg_color', None),
    )
    results['rgb'] = results['rgb'] + \
                     rgb_bg * (1 - results['opacity'])[:, None]

    return results
