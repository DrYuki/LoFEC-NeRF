import torch
import torch.nn.functional as F


def compute_l_rec(results, batch):
    """Reconstruction loss for the active render_mode output."""
    return F.mse_loss(results['rgb'], batch['rgb'])


def inverse_tone_curve(x, eps=1e-4):
    """Aleth-NeRF-style inverse tone curve used for low-light reconstruction."""
    x = torch.clip(x, min=eps, max=1.0 - eps)
    return 0.5 - torch.sin(torch.asin(1.0 - 2.0 * x) / 3.0)


def compute_l_rec_tone(results, batch):
    """Tone-curve reconstruction loss for low-light targets."""
    return F.mse_loss(inverse_tone_curve(results['rgb']), inverse_tone_curve(batch['rgb']))


def normalize_ray_weights(ray_weights, eps=1e-6):
    ray_weights = torch.nan_to_num(ray_weights.detach(), nan=1.0, posinf=1.0, neginf=0.0)
    ray_weights = ray_weights.clamp_min(0.0)
    mean_weight = ray_weights.mean()
    if (not torch.isfinite(mean_weight)) or mean_weight <= eps:
        return torch.ones_like(ray_weights)
    ray_weights = ray_weights / mean_weight.clamp_min(eps)
    return torch.nan_to_num(ray_weights, nan=1.0, posinf=1.0, neginf=0.0)


def _compute_l_rec_with_ray_weights(results, batch, ray_weights, eps=1e-6):
    per_ray_loss = ((results['rgb'] - batch['rgb']) ** 2).mean(dim=-1)
    ray_weights = ray_weights.to(device=per_ray_loss.device, dtype=per_ray_loss.dtype)
    ray_weights = normalize_ray_weights(ray_weights, eps=eps)
    return (per_ray_loss * ray_weights).mean()


def compute_l_rec_with_ray_weights(results, batch, ray_weights, eps=1e-6):
    """Reconstruction loss with detached, mean-normalized ray weights."""
    return _compute_l_rec_with_ray_weights(results, batch, ray_weights, eps=eps)


def roi_ray_weights_from_batch(batch, enabled=False, eps=1e-6):
    if not enabled or 'ray_importance' not in batch:
        return None
    return normalize_ray_weights(batch['ray_importance'], eps=eps)


def _default_contribution_state(results, enabled=False, mode='off'):
    device = None
    dtype = torch.float32
    n_rays = 0
    rgb = results.get('rgb')
    if torch.is_tensor(rgb):
        device = rgb.device
        dtype = rgb.dtype
        n_rays = len(rgb)
    elif 'opacity' in results and torch.is_tensor(results['opacity']):
        device = results['opacity'].device
        dtype = results['opacity'].dtype
        n_rays = len(results['opacity'])
    if device is None:
        device = torch.device('cpu')

    return {
        'enabled': enabled,
        'mode': mode,
        'ray_weights': torch.ones(n_rays, device=device, dtype=dtype),
        'sample_mask': None,
        'active_sample_ratio': torch.ones((), device=device, dtype=dtype),
        'skipped_sample_ratio': torch.zeros((), device=device, dtype=dtype),
    }


def _get_contribution_values(results):
    contribution = results.get('gamma')
    if contribution is None:
        contribution = results.get('weights_phi')
    return contribution


def _normalize_ray_weights(ray_weights, eps):
    return normalize_ray_weights(ray_weights, eps=eps)


def _packed_sample_ray_indices(rays_a, total_samples, device):
    if rays_a.numel() == 0 or total_samples == 0:
        return torch.empty(0, device=device, dtype=torch.long)
    ray_ids = rays_a[:, 0].to(device=device, dtype=torch.long)
    n_samples = rays_a[:, 2].to(device=device, dtype=torch.long).clamp_min(0)
    return torch.repeat_interleave(ray_ids, n_samples)[:total_samples]


def _sum_contribution_per_ray(contribution, rays_a, n_rays):
    ray_indices = _packed_sample_ray_indices(rays_a, contribution.numel(), contribution.device)
    scores = torch.zeros(n_rays, device=contribution.device, dtype=contribution.dtype)
    if ray_indices.numel() > 0:
        scores.scatter_add_(0, ray_indices, contribution[:ray_indices.numel()])
    return scores, ray_indices


def compute_contribution_mask_or_weights(results, hparams, global_step=None):
    """Safe contribution-aware loss weighting; it does not alter CUDA marching."""
    mode = getattr(hparams, 'contrib_mode', 'off')
    if (not getattr(hparams, 'use_contrib_sampling', False)) or mode == 'off':
        return _default_contribution_state(results, enabled=False, mode='off')

    warmup_steps = int(getattr(hparams, 'contrib_warmup_steps', 0))
    if global_step is not None and global_step < warmup_steps:
        return _default_contribution_state(results, enabled=False, mode=mode)

    contribution = _get_contribution_values(results)
    rays_a = results.get('rays_a')
    if contribution is None or rays_a is None or 'rgb' not in results:
        return _default_contribution_state(results, enabled=False, mode=mode)

    contribution = torch.nan_to_num(contribution.detach().reshape(-1).float(), nan=0.0, posinf=0.0, neginf=0.0)
    contribution = contribution.clamp_min(0.0)
    eps = float(getattr(hparams, 'contrib_weight_eps', 1e-6))
    n_rays = len(results['rgb'])
    ray_weights = torch.ones(n_rays, device=contribution.device, dtype=contribution.dtype)

    if mode == 'loss_weight':
        scores, _ = _sum_contribution_per_ray(contribution, rays_a, n_rays)
        ray_weights = _normalize_ray_weights(scores + eps, eps)
        state = _default_contribution_state(results, enabled=True, mode=mode)
        state['ray_weights'] = ray_weights.to(dtype=results['rgb'].dtype)
        return state

    if mode == 'sample_filter':
        threshold = float(getattr(hparams, 'contrib_threshold', 0.0))
        min_keep = max(int(getattr(hparams, 'contrib_min_keep', 1)), 1)
        original_numel = contribution.numel()
        ray_indices = _packed_sample_ray_indices(rays_a, original_numel, contribution.device)
        if ray_indices.numel() == 0:
            sample_mask = torch.zeros_like(contribution, dtype=torch.bool)
            active_sample_ratio = contribution.new_ones(())
            scores = torch.ones_like(ray_weights)
        else:
            contribution = contribution[:ray_indices.numel()]
            sample_mask = contribution >= threshold

            if min_keep == 1:
                max_per_ray = torch.full_like(ray_weights, -float('inf'))
                max_per_ray.scatter_reduce_(0, ray_indices, contribution, reduce='amax', include_self=True)
                keep_count = torch.zeros_like(ray_weights)
                keep_count.scatter_add_(0, ray_indices, sample_mask.to(dtype=ray_weights.dtype))
                needs_keep = keep_count[ray_indices] < 1
                sample_mask = sample_mask | (needs_keep & (contribution == max_per_ray[ray_indices]))
            else:
                # Rare debug path: preserve exact top-k semantics for min_keep > 1.
                loop_mask = torch.zeros_like(contribution, dtype=torch.bool)
                for packed_ray in rays_a:
                    start = int(packed_ray[1].item())
                    n_samples = int(packed_ray[2].item())
                    if n_samples <= 0:
                        continue
                    end = start + n_samples
                    ray_contrib = contribution[start:end]
                    keep = ray_contrib >= threshold
                    required_keep = min(min_keep, n_samples)
                    if int(keep.sum().item()) < required_keep:
                        topk = torch.topk(ray_contrib, k=required_keep).indices
                        keep = torch.zeros_like(keep)
                        keep[topk] = True
                    loop_mask[start:end] = keep
                sample_mask = loop_mask

            total = torch.zeros_like(ray_weights)
            kept = torch.zeros_like(ray_weights)
            keep_count = torch.zeros_like(ray_weights)
            n_per_ray = torch.zeros_like(ray_weights)
            total.scatter_add_(0, ray_indices, contribution)
            kept.scatter_add_(0, ray_indices, contribution * sample_mask.to(dtype=contribution.dtype))
            keep_count.scatter_add_(0, ray_indices, sample_mask.to(dtype=ray_weights.dtype))
            n_per_ray.scatter_add_(0, ray_indices, torch.ones_like(contribution))
            scores = torch.where(
                total > eps,
                kept / total.clamp_min(eps),
                keep_count / n_per_ray.clamp_min(1.0),
            )
            active_sample_ratio = sample_mask.float().mean()

        if sample_mask.numel() != original_numel:
            padded_mask = torch.zeros(original_numel, device=sample_mask.device, dtype=torch.bool)
            padded_mask[:sample_mask.numel()] = sample_mask
            sample_mask = padded_mask

        state = _default_contribution_state(results, enabled=True, mode=mode)
        state['ray_weights'] = _normalize_ray_weights(scores + eps, eps).to(dtype=results['rgb'].dtype)
        state['sample_mask'] = sample_mask
        state['active_sample_ratio'] = active_sample_ratio.to(dtype=results['rgb'].dtype)
        state['skipped_sample_ratio'] = (1.0 - active_sample_ratio).to(dtype=results['rgb'].dtype)
        return state

    return _default_contribution_state(results, enabled=False, mode='off')


def apply_contribution_weight_to_l_rec(results, batch, contribution_state, eps=1e-6):
    """Apply safe contribution-derived ray weights to L_rec when enabled."""
    if not contribution_state.get('enabled', False):
        return compute_l_rec(results, batch)
    return _compute_l_rec_with_ray_weights(
        results,
        batch,
        contribution_state['ray_weights'],
        eps=eps,
    )


def _zero_like_results(results):
    for value in results.values():
        if torch.is_tensor(value):
            return value.new_zeros(())
    return torch.zeros(())


def compute_l_con(phi, phi0):
    """Concealing-field constraint: keep phi near the configured prior phi0."""
    if phi.numel() == 0:
        return phi.new_zeros(())
    return ((phi.float() - float(phi0)) ** 2).mean()


def _raywise_adjacent_square_loss(values, rays_a):
    values = values.reshape(-1).float()
    if values.numel() == 0:
        return values.new_zeros(())

    n_values = values.numel()
    if n_values <= 1 or rays_a.numel() == 0:
        return values.new_zeros(())
    starts = rays_a[:, 1].to(device=values.device, dtype=torch.long)
    n_samples = rays_a[:, 2].to(device=values.device, dtype=torch.long).clamp_min(0)
    valid = n_samples > 0
    if not torch.any(n_samples > 1):
        return values.new_zeros(())

    adjacent_mask = torch.ones(n_values - 1, device=values.device, dtype=torch.bool)
    last_indices = starts[valid] + n_samples[valid] - 1
    last_indices = last_indices[(last_indices >= 0) & (last_indices < n_values - 1)]
    adjacent_mask[last_indices] = False
    diffs = values[1:] - values[:-1]
    diffs = diffs[adjacent_mask]
    if diffs.numel() == 0:
        return values.new_zeros(())
    return (diffs ** 2).mean()


def compute_l_smooth(phi, rays_a):
    """Ray-local smoothness over adjacent phi samples."""
    return _raywise_adjacent_square_loss(phi, rays_a)


def compute_l_stab(gamma_or_weights_phi, rays_a):
    """Ray-local stability over adjacent contribution values."""
    return _raywise_adjacent_square_loss(gamma_or_weights_phi, rays_a)


def compute_phi_bar(results, eps=1e-6, detach_weights=True):
    """Aggregate per-sample phi into ray-level observability using volume weights."""
    if 'phi' not in results:
        raise KeyError('results["phi"] is required to compute phi_bar')
    weights = results.get('weights_phi')
    if weights is None:
        weights = results.get('weights')
    if weights is None:
        raise KeyError('results["weights_phi"] or results["weights"] is required to compute phi_bar')
    if 'rays_a' not in results:
        raise KeyError('results["rays_a"] is required to compute phi_bar from packed samples')
    if 'rgb' not in results:
        raise KeyError('results["rgb"] is required to infer ray count for phi_bar')

    phi = results['phi'].reshape(-1).float()
    weights = weights.reshape(-1).float()
    if detach_weights:
        weights = weights.detach()
    n = min(phi.numel(), weights.numel())
    phi = phi[:n]
    weights = weights[:n]
    n_rays = len(results['rgb'])
    ray_indices = _packed_sample_ray_indices(results['rays_a'], n, phi.device)
    n = min(n, ray_indices.numel())
    phi = phi[:n]
    weights = weights[:n]
    ray_indices = ray_indices[:n]

    numerator = torch.zeros(n_rays, device=phi.device, dtype=phi.dtype)
    denominator = torch.zeros_like(numerator)
    if n > 0:
        numerator.scatter_add_(0, ray_indices, weights * phi)
        denominator.scatter_add_(0, ray_indices, weights)
    return numerator / denominator.clamp_min(float(eps))


def _target_observability_q(batch, lambda_obs_noise):
    if 'rgb' not in batch:
        raise KeyError('batch["rgb"] is required to compute observability target q')
    rgb = batch['rgb'].float()
    coeffs = rgb.new_tensor([0.299, 0.587, 0.114])
    luminance = (rgb * coeffs).sum(dim=-1)
    return luminance / (luminance + float(lambda_obs_noise))


def compute_l_obs(results, batch, lambda_obs_noise=0.05, loss_type='l1', detach_weights=True):
    """Ray-level low-light observability constraint against target luminance reliability."""
    phi_bar = compute_phi_bar(results, detach_weights=detach_weights)
    q = _target_observability_q(batch, lambda_obs_noise).to(device=phi_bar.device, dtype=phi_bar.dtype)
    if phi_bar.shape != q.shape:
        raise ValueError(f'phi_bar shape {tuple(phi_bar.shape)} does not match q shape {tuple(q.shape)}')
    if loss_type == 'l1':
        loss = (phi_bar - q).abs().mean()
    elif loss_type == 'l2':
        loss = ((phi_bar - q) ** 2).mean()
    else:
        raise ValueError(f'obs_loss_type must be "l1" or "l2", got {loss_type}')
    return torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0), {
        'phi_bar': torch.nan_to_num(phi_bar, nan=0.0, posinf=0.0, neginf=0.0),
        'q': torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0),
    }


def compute_phi_losses(results, hparams, batch=None):
    """Compute optional paper regularizers for the phi-enabled training path."""
    zero = _zero_like_results(results)
    losses = {
        'L_con': zero,
        'L_smooth': zero,
        'L_stab': zero,
        'L_obs': zero,
    }

    if getattr(hparams, 'use_L_con', False):
        if 'phi' not in results:
            raise KeyError('results["phi"] is required when use_L_con=True')
        losses['L_con'] = compute_l_con(results['phi'], getattr(hparams, 'phi0', 1.0))

    if getattr(hparams, 'use_L_smooth', False):
        if 'phi' not in results:
            raise KeyError('results["phi"] is required when use_L_smooth=True')
        if 'rays_a' not in results:
            raise KeyError('results["rays_a"] is required when use_L_smooth=True')
        losses['L_smooth'] = compute_l_smooth(results['phi'], results['rays_a'])

    if getattr(hparams, 'use_L_stab', False):
        contribution = results.get('gamma', results.get('weights_phi'))
        if contribution is None:
            raise KeyError('results["gamma"] or results["weights_phi"] is required when use_L_stab=True')
        if 'rays_a' not in results:
            raise KeyError('results["rays_a"] is required when use_L_stab=True')
        losses['L_stab'] = compute_l_stab(contribution, results['rays_a'])

    if getattr(hparams, 'use_L_obs', False):
        if batch is None:
            raise KeyError('batch is required when use_L_obs=True')
        losses['L_obs'], obs_stats = compute_l_obs(
            results,
            batch,
            lambda_obs_noise=getattr(hparams, 'lambda_obs_noise', 0.05),
            loss_type=getattr(hparams, 'obs_loss_type', 'l1'),
            detach_weights=getattr(hparams, 'obs_detach_weights', True),
        )
        losses.update(obs_stats)

    losses['weighted_total'] = (
        float(getattr(hparams, 'lambda_con', 0.0)) * losses['L_con'] +
        float(getattr(hparams, 'lambda_smooth', 0.0)) * losses['L_smooth'] +
        float(getattr(hparams, 'lambda_stab', 0.0)) * losses['L_stab'] +
        float(getattr(hparams, 'lambda_obs', 0.0)) * losses['L_obs']
    )
    return losses


def _aleth_luma(rgb):
    return rgb.float().mean(dim=-1, keepdim=True)


def compute_aleth_exposure_loss(normal_rgb, eta=0.45):
    """Global brightness control for the concealed-free normal-light branch."""
    luma = _aleth_luma(normal_rgb)
    return (luma.mean() - float(eta)) ** 2


def compute_aleth_structure_loss(low_rgb, normal_rgb, contrast=5.0):
    """Aleth-NeRF-style 1D structure loss over the sampled ray batch."""
    low = _aleth_luma(low_rgb).reshape(1, 1, -1)
    normal = _aleth_luma(normal_rgb).reshape(1, 1, -1)
    if low.shape[-1] < 3:
        return low.new_zeros(())

    pool_size = min(4, low.shape[-1])
    if pool_size > 1:
        low = F.avg_pool1d(low, pool_size)
        normal = F.avg_pool1d(normal, pool_size)
    if low.shape[-1] < 3:
        return low.new_zeros(())

    kernel_left = low.new_tensor([-1.0, 1.0, 0.0]).reshape(1, 1, 3)
    kernel_right = low.new_tensor([0.0, 1.0, -1.0]).reshape(1, 1, 3)
    low_left = F.conv1d(low, kernel_left, padding=1)
    low_right = F.conv1d(low, kernel_right, padding=1)
    normal_left = F.conv1d(normal, kernel_left, padding=1)
    normal_right = F.conv1d(normal, kernel_right, padding=1)
    return (
        (float(contrast) * low_left - normal_left) ** 2 +
        (float(contrast) * low_right - normal_right) ** 2
    ).mean()


def compute_aleth_color_loss(normal_rgb):
    """Gray-world colour constancy regularizer for the normal-light branch."""
    mean_rgb = normal_rgb.float().mean(dim=0)
    drg = (mean_rgb[0] - mean_rgb[1]) ** 2
    drb = (mean_rgb[1] - mean_rgb[2]) ** 2
    dgb = (mean_rgb[2] - mean_rgb[0]) ** 2
    return torch.sqrt(drg ** 2 + drb ** 2 + dgb ** 2 + 1e-12)


def compute_aleth_lowonly_losses(low_results, normal_results, batch, hparams):
    """Low-only Concealing-Field priors inspired by Aleth-NeRF."""
    normal_rgb = normal_results['rgb']
    normal_rgb_coarse = normal_results.get('rgb_coarse')
    low_target = batch['rgb']
    zero = normal_rgb.new_zeros(())
    losses = {
        'L_aleth_exp': zero,
        'L_aleth_structure': zero,
        'L_aleth_color': zero,
    }

    losses['L_aleth_exp'] = compute_aleth_exposure_loss(
        normal_rgb,
        eta=getattr(hparams, 'aleth_eta', 0.45),
    )
    if getattr(hparams, 'aleth_use_coarse_loss', False) and normal_rgb_coarse is not None:
        losses['L_aleth_exp'] = losses['L_aleth_exp'] + compute_aleth_exposure_loss(
            normal_rgb_coarse,
            eta=getattr(hparams, 'aleth_eta', 0.45),
        )
    if getattr(hparams, 'aleth_loss_variant', 'current') == 'official':
        structure_contrast = float(getattr(hparams, 'aleth_eta', 0.45)) * float(
            getattr(hparams, 'aleth_con', 12.0)
        )
    else:
        structure_contrast = getattr(hparams, 'aleth_contrast', 5.0)
    losses['L_aleth_structure'] = compute_aleth_structure_loss(
        low_target,
        normal_rgb,
        contrast=structure_contrast,
    )
    if getattr(hparams, 'aleth_use_coarse_loss', False) and normal_rgb_coarse is not None:
        losses['L_aleth_structure'] = losses['L_aleth_structure'] + compute_aleth_structure_loss(
            low_target,
            normal_rgb_coarse,
            contrast=structure_contrast,
        )
    losses['L_aleth_color'] = compute_aleth_color_loss(normal_rgb)
    if getattr(hparams, 'aleth_use_coarse_loss', False) and normal_rgb_coarse is not None:
        losses['L_aleth_color'] = losses['L_aleth_color'] + compute_aleth_color_loss(normal_rgb_coarse)

    losses['weighted_total'] = (
        float(getattr(hparams, 'lambda_aleth_exp', 0.0)) * losses['L_aleth_exp'] +
        float(getattr(hparams, 'lambda_aleth_structure', 0.0)) * losses['L_aleth_structure'] +
        float(getattr(hparams, 'lambda_aleth_color', 0.0)) * losses['L_aleth_color']
    )
    with torch.no_grad():
        losses['aleth_normal_pred_mean'] = normal_rgb.float().mean()
        losses['aleth_low_pred_mean'] = low_results['rgb'].float().mean()
        losses['aleth_low_gt_mean'] = low_target.float().mean()
    return losses


def _mean_if_tensor(value):
    if torch.is_tensor(value):
        if value.numel() == 0:
            return value.new_zeros(())
        return value.float().mean()
    return value


def _log_tensor_stats(logs, prefix, value):
    if value is None:
        return
    value = value.float()
    if value.numel() == 0:
        zero = value.new_zeros(())
        logs[f'{prefix}_mean'] = zero
        logs[f'{prefix}_min'] = zero
        logs[f'{prefix}_max'] = zero
        return
    logs[f'{prefix}_mean'] = value.mean()
    logs[f'{prefix}_min'] = value.min()
    logs[f'{prefix}_max'] = value.max()


def collect_phi_training_logs(results, l_rec, phi_losses=None, total_loss=None, contribution_state=None):
    """Collect optional phi-renderer logs without requiring every field."""
    logs = {'train/L_rec': l_rec}
    if total_loss is not None:
        logs['train/L_total'] = total_loss
    if phi_losses is not None:
        logs['train/L_con'] = phi_losses.get('L_con', l_rec.new_zeros(()))
        logs['train/L_smooth'] = phi_losses.get('L_smooth', l_rec.new_zeros(()))
        logs['train/L_stab'] = phi_losses.get('L_stab', l_rec.new_zeros(()))
        logs['train/L_obs'] = phi_losses.get('L_obs', l_rec.new_zeros(()))
        phi_bar = phi_losses.get('phi_bar')
        _log_tensor_stats(logs, 'train/phi_bar', phi_bar)
        q = phi_losses.get('q')
        _log_tensor_stats(logs, 'train/q', q)

    phi = results.get('phi')
    _log_tensor_stats(logs, 'train/phi', phi)

    phi_raw_local = results.get('phi_raw_local')
    _log_tensor_stats(logs, 'train/phi_raw_local', phi_raw_local)

    aleth_local_conv_applied = results.get('aleth_local_conv_applied')
    if aleth_local_conv_applied is not None:
        logs['train/aleth_local_conv_applied'] = _mean_if_tensor(aleth_local_conv_applied)

    gamma = results.get('gamma')
    if gamma is not None:
        logs['train/gamma_mean'] = _mean_if_tensor(gamma)

    aleth_global_scale = results.get('aleth_global_scale')
    _log_tensor_stats(logs, 'train/aleth_global_scale', aleth_global_scale)

    opacity = results.get('opacity')
    if opacity is not None:
        logs['train/opacity'] = _mean_if_tensor(opacity)

    active_sample_ratio = None
    skipped_sample_ratio = None
    if contribution_state is not None:
        active_sample_ratio = contribution_state.get('active_sample_ratio')
        skipped_sample_ratio = contribution_state.get('skipped_sample_ratio')
    if active_sample_ratio is None:
        active_sample_ratio = results.get('active_sample_ratio')
    if active_sample_ratio is not None:
        logs['train/active_sample_ratio'] = _mean_if_tensor(active_sample_ratio)

    if skipped_sample_ratio is None:
        skipped_sample_ratio = results.get('skipped_sample_ratio')
    if skipped_sample_ratio is not None:
        logs['train/skipped_sample_ratio'] = _mean_if_tensor(skipped_sample_ratio)

    return logs


def append_aleth_training_logs(logs, aleth_losses, normal_results=None, batch=None):
    """Append low-only Aleth-style diagnostics to the train log dictionary."""
    if not aleth_losses:
        return logs
    for name in (
        'L_aleth_exp',
        'L_aleth_structure',
        'L_aleth_color',
        'aleth_normal_pred_mean',
        'aleth_low_pred_mean',
        'aleth_low_gt_mean',
    ):
        if name in aleth_losses:
            logs[f'train/{name}'] = aleth_losses[name]
    if normal_results is not None:
        opacity = normal_results.get('opacity')
        if opacity is not None:
            logs['train/aleth_normal_opacity'] = _mean_if_tensor(opacity)
    if normal_results is not None and batch is not None and 'rgb_normal' in batch:
        with torch.no_grad():
            mse = F.mse_loss(normal_results['rgb'], batch['rgb_normal']).clamp_min(1e-12)
            logs['train/aleth_normal_psnr_eval_only'] = -10.0 * torch.log10(mse)
            logs['train/aleth_normal_gt_mean_eval_only'] = batch['rgb_normal'].float().mean()
    return logs
