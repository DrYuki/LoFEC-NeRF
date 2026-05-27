import torch
from torch import nn
from opt import get_opts
import os
import glob
import json
import time
import imageio
import numpy as np
import cv2
from einops import rearrange

# data
from torch.utils.data import DataLoader
from datasets import dataset_dict
from datasets.ray_utils import axisangle_to_R, get_rays

# models
from kornia.utils.grid import create_meshgrid3d
from models.networks import NGP
from models.rendering import render, MAX_SAMPLES

# optimizer, losses
try:
    from apex.optimizers import FusedAdam as ApexFusedAdam
except Exception:
    ApexFusedAdam = None
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from losses import NeRFLoss
from training_utils import (
    compute_phi_losses,
    compute_l_rec_tone,
    compute_aleth_lowonly_losses,
    append_aleth_training_logs,
    compute_contribution_mask_or_weights,
    apply_contribution_weight_to_l_rec,
    compute_l_rec_with_ray_weights,
    normalize_ray_weights,
    roi_ray_weights_from_batch,
    collect_phi_training_logs,
)
import torch.nn.functional as F

# metrics
from torchmetrics import (
    PeakSignalNoiseRatio, 
    StructuralSimilarityIndexMeasure
)
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

# pytorch-lightning
try:
    from pytorch_lightning.strategies import DDPStrategy
except Exception:  # Lightning < 2.0 compatibility
    from pytorch_lightning.plugins import DDPPlugin as DDPStrategy
from pytorch_lightning import LightningModule, Trainer
from pytorch_lightning.callbacks import TQDMProgressBar, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
try:
    from pytorch_lightning.utilities.distributed import all_gather_ddp_if_available
except Exception:  # Lightning >= 2.0 moved this helper to lightning-fabric
    from lightning_fabric.utilities.distributed import _all_gather_ddp_if_available as all_gather_ddp_if_available

from utils import slim_ckpt, load_ckpt

import warnings; warnings.filterwarnings("ignore")


def FusedAdam(params, lr, eps=1e-15, **kwargs):
    if ApexFusedAdam is not None:
        try:
            return ApexFusedAdam(params, lr, eps=eps, **kwargs)
        except RuntimeError as exc:
            if 'requires cuda extensions' not in str(exc):
                raise
            print('WARNING: apex FusedAdam CUDA extensions unavailable; falling back to torch.optim.Adam')
    return Adam(params, lr=lr, eps=eps, **kwargs)


def depth2img(depth):
    depth = (depth-depth.min())/(depth.max()-depth.min())
    depth_img = cv2.applyColorMap((depth*255).astype(np.uint8),
                                  cv2.COLORMAP_TURBO)

    return depth_img


class NeRFSystem(LightningModule):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)

        self.warmup_steps = 256
        self.update_interval = 16

        self.loss = NeRFLoss(
            lambda_opacity=getattr(self.hparams, 'lambda_opacity', 1e-3),
            lambda_distortion=self.hparams.distortion_loss_w,
        )
        self.train_psnr = PeakSignalNoiseRatio(data_range=1)
        self.val_psnr = PeakSignalNoiseRatio(data_range=1)
        self.val_ssim = StructuralSimilarityIndexMeasure(data_range=1)
        if self.hparams.eval_lpips:
            self.strict_loading = False
            self.val_lpips = LearnedPerceptualImagePatchSimilarity('vgg')
            for p in self.val_lpips.net.parameters():
                p.requires_grad = False
        self.validation_step_outputs = []
        self._perf_records = []
        self._perf_current = None
        self._perf_last_batch_end = None
        self._perf_step_start = None
        self._perf_backward_start = None
        self._perf_optimizer_start = None
        self._branch_debug_records = []
        self._density_grid_updates = 0
        self._adaptive_contrib_grid_updates = 0

        rgb_act = 'None' if self.hparams.use_exposure else 'Sigmoid'
        self.model = NGP(
            scale=self.hparams.scale,
            rgb_act=rgb_act,
            use_phi=self.hparams.use_phi,
            phi_min=self.hparams.phi_min,
            tcnn_density_network_backend=getattr(self.hparams, 'tcnn_density_network_backend', 'fully_fused'),
            tcnn_rgb_network_backend=getattr(self.hparams, 'tcnn_rgb_network_backend', 'fully_fused'),
            tcnn_phi_network_backend=getattr(self.hparams, 'tcnn_phi_network_backend', 'fully_fused'),
            tcnn_force_contiguous_inputs=getattr(self.hparams, 'tcnn_force_contiguous_inputs', True),
            tcnn_forward_precision=getattr(self.hparams, 'tcnn_forward_precision', 'auto'),
            disable_tcnn=getattr(self.hparams, 'disable_tcnn', False),
            use_aleth_global_field=getattr(self.hparams, 'use_aleth_global_field', False),
            aleth_global_field_size=getattr(self.hparams, 'aleth_global_field_size', 1024),
            aleth_global_field_init=getattr(self.hparams, 'aleth_global_field_init', 0.5),
            use_aleth_local_conv=getattr(self.hparams, 'use_aleth_local_conv', False),
            aleth_local_conv_kernel_size=getattr(self.hparams, 'aleth_local_conv_kernel_size', 7),
            aleth_local_conv_init=getattr(self.hparams, 'aleth_local_conv_init', 'torch_default'),
            aleth_local_conv_axis=getattr(self.hparams, 'aleth_local_conv_axis', 'ray_sample'),
        )
        G = self.model.grid_size
        self.model.register_buffer('density_grid',
            torch.zeros(self.model.cascades, G**3))
        self.model.register_buffer('grid_coords',
            create_meshgrid3d(G, G, G, False, dtype=torch.int32).reshape(-1, 3))
        self.model.register_buffer('contrib_grid',
            torch.zeros(self.model.cascades, G**3), persistent=False)
        self.model.register_buffer('contrib_bitfield',
            torch.zeros_like(self.model.density_bitfield), persistent=False)
        self.model._adaptive_contrib_grid_ready = False

    def _ensure_dataset_buffers(self):
        directions = self.train_dataset.directions.to(self.device)
        poses = self.train_dataset.poses.to(self.device)
        if 'directions' in self._buffers:
            self.directions = directions
        else:
            self.register_buffer('directions', directions)
        if 'poses' in self._buffers:
            self.poses = poses
        else:
            self.register_buffer('poses', poses)

    def on_load_checkpoint(self, checkpoint):
        # Dataset-dependent ray buffers are rebuilt from the active dataset in
        # setup/_ensure_dataset_buffers.  Older checkpoints may contain them
        # before this module has registered the buffers, which breaks strict
        # Lightning resume with "unexpected key" errors.
        state = checkpoint.get('state_dict', {})
        state.pop('directions', None)
        state.pop('poses', None)

    def forward(self, batch, split, render_mode=None):
        if split=='train':
            poses = self.poses[batch['img_idxs']]
            directions = self.directions[batch['pix_idxs']]
        else:
            poses = batch['pose']
            directions = self.directions

        if self.hparams.optimize_ext:
            dR = axisangle_to_R(self.dR[batch['img_idxs']])
            poses[..., :3] = dR @ poses[..., :3]
            poses[..., 3] += self.dT[batch['img_idxs']]

        rays_o, rays_d = get_rays(
            directions,
            poses,
            normalize=getattr(self.hparams, 'aleth_normalize_ray_dirs', True),
        )

        kwargs = {'test_time': split!='train',
                  'random_bg': self.hparams.random_bg,
                  'use_phi': self.hparams.use_phi,
                  'use_phi_transmittance': self.hparams.use_phi_transmittance,
                  'render_mode': render_mode or self.hparams.render_mode,
                  'use_cuda_phi_compositor': self.hparams.use_cuda_phi_compositor,
                  'force_pytorch_phi_renderer': self.hparams.force_pytorch_phi_renderer,
                  'use_aleth_global_field': getattr(self.hparams, 'use_aleth_global_field', False),
                  'use_aleth_local_conv': getattr(self.hparams, 'use_aleth_local_conv', False),
                  'aleth_local_conv_axis': getattr(self.hparams, 'aleth_local_conv_axis', 'ray_sample'),
                  'aleth_sampling_mode': getattr(self.hparams, 'aleth_sampling_mode', 'ngp_marching'),
                  'aleth_near': getattr(self.hparams, 'aleth_near', 2.0),
                  'aleth_far': getattr(self.hparams, 'aleth_far', 6.0),
                  'aleth_num_coarse_samples': getattr(self.hparams, 'aleth_num_coarse_samples', 64),
                  'aleth_num_fine_samples': getattr(self.hparams, 'aleth_num_fine_samples', 128),
                  'aleth_randomized_sampling': getattr(self.hparams, 'aleth_randomized_sampling', True),
                  'aleth_lindisp': getattr(self.hparams, 'aleth_lindisp', False),
                  'phi_compositor_mode': self.hparams.phi_compositor_mode,
                  'contrib_threshold': self.hparams.contrib_threshold,
                  'use_adaptive_contrib_raymarch': getattr(self.hparams, 'use_adaptive_contrib_raymarch', False),
                  'use_zipnerf_multisample_backbone': getattr(self.hparams, 'use_zipnerf_multisample_backbone', False),
                  'zipnerf_num_multisamples': getattr(self.hparams, 'zipnerf_num_multisamples', 4),
                  'zipnerf_cone_radius_scale': getattr(self.hparams, 'zipnerf_cone_radius_scale', 0.35),
                  'zipnerf_axial_scale': getattr(self.hparams, 'zipnerf_axial_scale', 0.25),
                  'zipnerf_clamp_to_bbox': getattr(self.hparams, 'zipnerf_clamp_to_bbox', True),
                  'bg_mode': self.hparams.bg_mode,
                  'bg_color': self.hparams.bg_color,
                  'dataset_bg_color': self.hparams.dataset_bg_color}
        if self.hparams.scale > 0.5:
            kwargs['exp_step_factor'] = 1/256
        if self.hparams.use_exposure:
            kwargs['exposure'] = batch['exposure']

        return render(self.model, rays_o, rays_d, **kwargs)

    def setup(self, stage):
        dataset = dataset_dict[self.hparams.dataset_name]
        kwargs = {'root_dir': self.hparams.root_dir,
                  'downsample': self.hparams.downsample,
                  'scene': self.hparams.scene,
                  'split_seed': self.hparams.split_seed,
                  'image_variant': self.hparams.image_variant,
                  'normal_dir': self.hparams.normal_dir,
                  'camera_forward_axis': self.hparams.lom_camera_forward_axis,
                  'camera_y_axis': self.hparams.lom_camera_y_axis,
                  'use_roi_ray_sampling': self.hparams.use_roi_ray_sampling,
                  'roi_sampling_prob': self.hparams.roi_sampling_prob,
                  'use_roi_loss_weighting': self.hparams.use_roi_loss_weighting,
                  'roi_foreground_weight': self.hparams.roi_foreground_weight,
                  'roi_edge_weight': self.hparams.roi_edge_weight,
                  'roi_weight_min': self.hparams.roi_weight_min,
                  'roi_weight_max': self.hparams.roi_weight_max}
        self.train_dataset = dataset(split=self.hparams.split, **kwargs)
        self.train_dataset.batch_size = self.hparams.batch_size
        self.train_dataset.ray_sampling_strategy = self.hparams.ray_sampling_strategy
        if getattr(self.hparams, 'use_normal_supervision', False):
            if not getattr(self.hparams, 'use_phi', False):
                raise ValueError('use_normal_supervision=True currently requires use_phi=True')
            if getattr(self.train_dataset, 'normal_rays', None) is None:
                raise FileNotFoundError(
                    'use_normal_supervision=True requires paired normal GT. '
                    f'No normal rays were loaded for scene={self.hparams.scene}; '
                    'set --normal_dir to the normal/high image directory.'
                )
        if getattr(self.hparams, 'use_aleth_lowonly', False):
            if not getattr(self.hparams, 'use_phi', False):
                raise ValueError('use_aleth_lowonly=True requires use_phi=True')
            if getattr(self.hparams, 'phi_compositor_mode', 'sigma_eff') != 'rgb_attenuation':
                raise ValueError(
                    'use_aleth_lowonly=True requires phi_compositor_mode=rgb_attenuation '
                    'so the concealing field can be removed from normal-light rendering.'
                )
            if getattr(self.hparams, 'use_normal_supervision', False):
                raise ValueError(
                    'use_aleth_lowonly=True is a low-only protocol. Disable '
                    'use_normal_supervision and reserve high/normal images for evaluation.'
                )

        self.test_dataset = dataset(split='test', **kwargs)
        if getattr(self.hparams, 'val_only', False):
            self._ensure_dataset_buffers()

    def configure_optimizers(self):
        # define additional parameters
        self._ensure_dataset_buffers()

        if self.hparams.optimize_ext:
            N = len(self.train_dataset.poses)
            self.register_parameter('dR',
                nn.Parameter(torch.zeros(N, 3, device=self.device)))
            self.register_parameter('dT',
                nn.Parameter(torch.zeros(N, 3, device=self.device)))

        load_ckpt(self.model, self.hparams.weight_path)

        net_params = []
        for n, p in self.named_parameters():
            if n not in ['dR', 'dT']: net_params += [p]

        opts = []
        self.net_opt = FusedAdam(net_params, self.hparams.lr, eps=1e-15)
        opts += [self.net_opt]
        if self.hparams.optimize_ext:
            opts += [FusedAdam([self.dR, self.dT], 1e-6)] # learning rate is hard-coded
        if getattr(self.hparams, 'lr_scheduler_type', 'cosine_epoch') == 'aleth_exponential_delay':
            lr_init = float(self.hparams.lr)
            lr_final = float(getattr(self.hparams, 'lr_final', 5e-6))
            lr_delay_steps = int(getattr(self.hparams, 'lr_delay_steps', 2500))
            lr_delay_mult = float(getattr(self.hparams, 'lr_delay_mult', 0.01))
            max_steps = int(getattr(self.hparams, 'max_steps', -1))
            if max_steps <= 0:
                max_steps = max(int(getattr(self.hparams, 'num_epochs', 1)), 1)

            def aleth_lr_lambda(step):
                if lr_delay_steps > 0:
                    delay_rate = lr_delay_mult + (1.0 - lr_delay_mult) * np.sin(
                        0.5 * np.pi * np.clip(step / lr_delay_steps, 0.0, 1.0)
                    )
                else:
                    delay_rate = 1.0
                t = np.clip(step / max_steps, 0.0, 1.0)
                scaled_lr = np.exp(np.log(lr_init) * (1.0 - t) + np.log(lr_final) * t)
                return float(delay_rate * scaled_lr / lr_init)

            net_sch = {
                'scheduler': LambdaLR(self.net_opt, aleth_lr_lambda),
                'interval': 'step',
                'frequency': 1,
            }
        else:
            net_sch = CosineAnnealingLR(self.net_opt,
                                        self.hparams.num_epochs,
                                        self.hparams.lr/30)

        return opts, [net_sch]

    def train_dataloader(self):
        kwargs = {}
        if self.hparams.train_num_workers > 0:
            kwargs['persistent_workers'] = self.hparams.persistent_workers
            kwargs['prefetch_factor'] = self.hparams.prefetch_factor
        return DataLoader(self.train_dataset,
                          num_workers=self.hparams.train_num_workers,
                          batch_size=None,
                          pin_memory=self.hparams.pin_memory,
                          **kwargs)

    def val_dataloader(self):
        kwargs = {}
        if self.hparams.val_num_workers > 0:
            kwargs['persistent_workers'] = self.hparams.persistent_workers
            kwargs['prefetch_factor'] = self.hparams.prefetch_factor
        return DataLoader(self.test_dataset,
                          num_workers=self.hparams.val_num_workers,
                          batch_size=None,
                          pin_memory=self.hparams.pin_memory,
                          **kwargs)

    def _perf_enabled(self):
        return bool(getattr(self.hparams, 'enable_performance_logging', False))

    def _perf_sync(self):
        if torch.cuda.is_available() and getattr(self.device, 'type', None) == 'cuda':
            torch.cuda.synchronize(self.device)

    def _perf_scalar(self, value):
        if value is None:
            return None
        if torch.is_tensor(value):
            value = value.detach()
            if value.numel() == 1:
                return float(value.cpu())
            return float(value.float().mean().cpu())
        return float(value)

    def _perf_mean_std(self, records, key):
        values = [r[key] for r in records if r.get(key) is not None]
        if not values:
            return None, None
        mean = float(np.mean(values))
        std = float(np.std(values))
        return mean, std

    def _performance_meta_path(self):
        if getattr(self.hparams, 'performance_meta_path', None):
            return self.hparams.performance_meta_path
        return os.path.join(
            'logs',
            'performance',
            self.hparams.dataset_name,
            self.hparams.exp_name,
            'performance_meta.json',
        )

    def _branch_debug_enabled(self):
        return bool(getattr(self.hparams, 'enable_branch_debug', False))

    def _branch_debug_path(self):
        if getattr(self.hparams, 'branch_debug_path', None):
            return self.hparams.branch_debug_path
        return os.path.join(
            'logs',
            'diagnostics',
            'phase10e_branch_debug',
            f'{self.hparams.exp_name}_train_branch_debug.json',
        )

    def _debug_scalar(self, value):
        if value is None:
            return None
        if torch.is_tensor(value):
            value = value.detach()
            if value.numel() == 0:
                return None
            return float(value.float().mean().cpu())
        return float(value)

    def _record_branch_debug(
        self,
        batch,
        low_results,
        normal_results,
        loss_low,
        loss_normal,
    ):
        if not self._branch_debug_enabled():
            return
        max_steps = max(int(getattr(self.hparams, 'branch_debug_steps', 5)), 0)
        if len(self._branch_debug_records) >= max_steps:
            return

        with torch.no_grad():
            low_rgb = low_results['rgb'].detach()
            normal_rgb = normal_results['rgb'].detach()
            diff = (low_rgb - normal_rgb).abs()
            record = {
                'global_step': int(self.global_step),
                'low_render_mode': 'low_light',
                'normal_render_mode': 'normal_light',
                'low_pred_mean': self._debug_scalar(low_rgb),
                'low_pred_min': self._debug_scalar(low_rgb.min()),
                'low_pred_max': self._debug_scalar(low_rgb.max()),
                'normal_pred_mean': self._debug_scalar(normal_rgb),
                'normal_pred_min': self._debug_scalar(normal_rgb.min()),
                'normal_pred_max': self._debug_scalar(normal_rgb.max()),
                'max_abs_diff_low_normal': self._debug_scalar(diff.max()),
                'mean_abs_diff_low_normal': self._debug_scalar(diff.mean()),
                'L_low': self._debug_scalar(loss_low),
                'L_normal': self._debug_scalar(loss_normal),
                'lambda_normal': float(getattr(self.hparams, 'lambda_normal', 0.0)),
                'batch_rgb_mean': self._debug_scalar(batch['rgb']),
                'batch_rgb_normal_mean': self._debug_scalar(batch.get('rgb_normal')),
                'phi_mean': self._debug_scalar(low_results.get('phi')),
                'aleth_local_conv_applied': self._debug_scalar(low_results.get('aleth_local_conv_applied')),
                'aleth_global_scale_mean': self._debug_scalar(low_results.get('aleth_global_scale')),
                'phi_eff_low_mean': self._debug_scalar(low_results.get('phi_eff')),
                'phi_eff_normal_mean': self._debug_scalar(normal_results.get('phi_eff')),
                'opacity_low_mean': self._debug_scalar(low_results.get('opacity')),
                'opacity_normal_mean': self._debug_scalar(normal_results.get('opacity')),
            }
            self._branch_debug_records.append(record)

        path = self._branch_debug_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            'exp_name': self.hparams.exp_name,
            'scene': self.hparams.scene,
            'config': getattr(self.hparams, 'config', None),
            'use_normal_supervision': bool(getattr(self.hparams, 'use_normal_supervision', False)),
            'records': self._branch_debug_records,
        }
        with open(path, 'w') as f:
            json.dump(payload, f, indent=2, sort_keys=True)

    def on_train_batch_start(self, batch, batch_idx):
        if not self._perf_enabled():
            return
        self._perf_sync()
        now = time.perf_counter()
        data_time = 0.0 if self._perf_last_batch_end is None else now - self._perf_last_batch_end
        self._perf_current = {
            'global_step': int(self.global_step),
            'batch_idx': int(batch_idx),
            'data_time': data_time,
            'forward_time': None,
            'loss_time': None,
            'backward_time': None,
            'optimizer_time': None,
            'step_time': None,
            'rm_samples': None,
            'vr_samples': None,
            'samples_per_ray': None,
            'vr_samples_per_ray': None,
            'network_queries': None,
            'queries_per_ray': None,
            'adaptive_raymarch_applied': None,
            'raymarch_bitfield_source': None,
            'max_memory_allocated_mb': None,
            'max_memory_reserved_mb': None,
        }
        self._perf_step_start = now
        self._perf_backward_start = None
        self._perf_optimizer_start = None
        if torch.cuda.is_available() and getattr(self.device, 'type', None) == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)

    def on_train_start(self):
        if getattr(self.hparams, 'force_full_occupancy', False):
            self.model.density_bitfield.fill_(255)
            self.model.density_grid.fill_(1.0)
            if hasattr(self.model, 'contrib_bitfield'):
                self.model.contrib_bitfield.fill_(255)
                self.model.contrib_grid.fill_(1.0)
                self.model._adaptive_contrib_grid_ready = False
        if not self.hparams.disable_mark_invisible_cells:
            self.model.mark_invisible_cells(self.train_dataset.K.to(self.device),
                                            self.poses,
                                            self.train_dataset.img_wh)
        if getattr(self.hparams, 'force_full_occupancy', False):
            self.model.density_bitfield.fill_(255)
            self.model.density_grid.fill_(1.0)
            if hasattr(self.model, 'contrib_bitfield'):
                self.model.contrib_bitfield.fill_(255)
                self.model.contrib_grid.fill_(1.0)
                self.model._adaptive_contrib_grid_ready = False

    def training_step(self, batch, batch_nb, *args):
        update_interval = int(getattr(self.hparams, 'density_grid_update_interval', self.update_interval))
        max_density_updates = int(getattr(self.hparams, 'max_density_grid_updates', -1))
        density_warmup_steps = int(getattr(self.hparams, 'density_grid_update_warmup_steps', -1))
        if density_warmup_steps < 0:
            density_warmup_steps = self.warmup_steps
        should_update_density = (
            update_interval > 0 and
            self.global_step % update_interval == 0 and
            (max_density_updates < 0 or self._density_grid_updates < max_density_updates)
        )
        density_threshold = 0.01*MAX_SAMPLES/3**0.5
        if should_update_density:
            self.model.update_density_grid(density_threshold,
                                           warmup=self.global_step<density_warmup_steps,
                                           erode=self.hparams.dataset_name=='colmap',
                                           chunk_size=getattr(self.hparams, 'density_grid_update_chunk_size', 0),
                                           precision=getattr(self.hparams, 'density_grid_update_precision', 'auto'),
                                           debug=getattr(self.hparams, 'density_grid_update_debug', False),
                                           morton_backend=getattr(self.hparams, 'density_grid_update_morton_backend', 'vren'))
            self._density_grid_updates += 1
            if getattr(self.hparams, 'force_full_occupancy', False):
                self.model.density_bitfield.fill_(255)
                self.model.density_grid.fill_(1.0)
            if getattr(self.hparams, 'use_adaptive_contrib_raymarch', False):
                adaptive_warmup_steps = int(getattr(self.hparams, 'adaptive_contrib_warmup_steps', -1))
                if adaptive_warmup_steps < 0:
                    adaptive_warmup_steps = density_warmup_steps
                self.model.update_contrib_grid(
                    density_threshold,
                    warmup=self.global_step < adaptive_warmup_steps,
                    decay=getattr(self.hparams, 'adaptive_contrib_decay', 0.95),
                    mode=getattr(self.hparams, 'adaptive_contrib_grid_mode', 'sigma_phi_clamped'),
                    threshold=getattr(self.hparams, 'adaptive_contrib_threshold', 0.0),
                    phi_floor=getattr(self.hparams, 'adaptive_contrib_phi_floor', 0.2),
                    chunk_size=getattr(self.hparams, 'density_grid_update_chunk_size', 0),
                    precision=getattr(self.hparams, 'density_grid_update_precision', 'auto'),
                    debug=getattr(self.hparams, 'adaptive_contrib_grid_debug', False),
                    morton_backend=getattr(self.hparams, 'density_grid_update_morton_backend', 'vren'),
                )
                self._adaptive_contrib_grid_updates += 1

        if self._perf_enabled():
            self._perf_sync()
            forward_start = time.perf_counter()
        if self.hparams.use_phi and (
            getattr(self.hparams, 'use_normal_supervision', False) or
            getattr(self.hparams, 'use_aleth_lowonly', False)
        ):
            results = self(batch, split='train', render_mode='low_light')
        else:
            results = self(batch, split='train')
        if self._perf_enabled():
            self._perf_sync()
            self._perf_current['forward_time'] = time.perf_counter() - forward_start
            loss_start = time.perf_counter()

        if self.hparams.use_phi:
            normal_results = None
            aleth_loss_d = {}
            contribution_state = compute_contribution_mask_or_weights(
                results,
                self.hparams,
                global_step=self.global_step,
            )
            roi_weights = roi_ray_weights_from_batch(
                batch,
                enabled=getattr(self.hparams, 'use_roi_loss_weighting', False),
                eps=getattr(self.hparams, 'roi_weight_eps', 1e-6),
            )
            if (
                getattr(self.hparams, 'use_aleth_lowonly', False) and
                getattr(self.hparams, 'aleth_low_loss_type', 'mse') == 'tone_mse'
            ):
                loss_rec = compute_l_rec_tone(results, batch)
                if (
                    getattr(self.hparams, 'aleth_use_coarse_loss', False) and
                    'rgb_coarse' in results
                ):
                    loss_rec = loss_rec + compute_l_rec_tone(
                        {'rgb': results['rgb_coarse']}, batch)
            elif roi_weights is not None:
                if contribution_state.get('enabled', False):
                    combined_weights = normalize_ray_weights(
                        contribution_state['ray_weights'].to(roi_weights.device) * roi_weights,
                        eps=getattr(self.hparams, 'roi_weight_eps', 1e-6),
                    )
                else:
                    combined_weights = roi_weights
                loss_rec = compute_l_rec_with_ray_weights(
                    results,
                    batch,
                    combined_weights,
                    eps=getattr(self.hparams, 'roi_weight_eps', 1e-6),
                )
            else:
                loss_rec = apply_contribution_weight_to_l_rec(
                    results,
                    batch,
                    contribution_state,
                    eps=self.hparams.contrib_weight_eps,
                )
            loss_normal = loss_rec.new_zeros(())
            if getattr(self.hparams, 'use_normal_supervision', False):
                if 'rgb_normal' not in batch:
                    raise KeyError(
                        'batch["rgb_normal"] is required when use_normal_supervision=True. '
                        'Check normal_dir/high availability and LOM loader settings.'
                    )
                normal_results = self(batch, split='train', render_mode='normal_light')
                if self.hparams.normal_loss_type == 'mse':
                    loss_normal = F.mse_loss(normal_results['rgb'], batch['rgb_normal'])
                elif self.hparams.normal_loss_type == 'l1':
                    loss_normal = F.l1_loss(normal_results['rgb'], batch['rgb_normal'])
                else:
                    raise ValueError(f'Unknown normal_loss_type {self.hparams.normal_loss_type}')
                self._record_branch_debug(
                    batch=batch,
                    low_results=results,
                    normal_results=normal_results,
                    loss_low=loss_rec,
                    loss_normal=loss_normal,
                )
            elif getattr(self.hparams, 'use_aleth_lowonly', False):
                normal_results = self(batch, split='train', render_mode='normal_light')
                aleth_loss_d = compute_aleth_lowonly_losses(
                    low_results=results,
                    normal_results=normal_results,
                    batch=batch,
                    hparams=self.hparams,
                )
                self._record_branch_debug(
                    batch=batch,
                    low_results=results,
                    normal_results=normal_results,
                    loss_low=loss_rec,
                    loss_normal=aleth_loss_d['weighted_total'],
                )
            phi_loss_d = compute_phi_losses(results, self.hparams, batch=batch)
            geometry_loss_d = self.loss(results, batch)
            geometry_loss = sum(
                lo.mean() for name, lo in geometry_loss_d.items()
                if name != 'rgb'
            )
            loss = (
                loss_rec +
                float(getattr(self.hparams, 'lambda_normal', 0.0)) * loss_normal +
                phi_loss_d['weighted_total'] +
                aleth_loss_d.get('weighted_total', loss_rec.new_zeros(())) +
                geometry_loss
            )
            phi_logs = collect_phi_training_logs(
                results,
                loss_rec,
                phi_losses=phi_loss_d,
                total_loss=loss,
                contribution_state=contribution_state,
            )
            phi_logs['train/L_low'] = loss_rec
            phi_logs['train/L_normal'] = loss_normal
            phi_logs['train/L_geometry'] = geometry_loss
            if 'opacity' in geometry_loss_d:
                phi_logs['train/L_opacity_entropy'] = geometry_loss_d['opacity'].mean()
            if 'distortion' in geometry_loss_d:
                phi_logs['train/L_distortion'] = geometry_loss_d['distortion'].mean()
            append_aleth_training_logs(
                phi_logs,
                aleth_loss_d,
                normal_results=normal_results,
                batch=batch,
            )
            if normal_results is not None:
                with torch.no_grad():
                    if 'rgb_normal' in batch:
                        normal_psnr = -10.0 * torch.log10(
                            F.mse_loss(normal_results['rgb'], batch['rgb_normal']).clamp_min(1e-12)
                        )
                        phi_logs['train/normal_psnr'] = normal_psnr
        else:
            loss_d = self.loss(results, batch)
            roi_weights = roi_ray_weights_from_batch(
                batch,
                enabled=getattr(self.hparams, 'use_roi_loss_weighting', False),
                eps=getattr(self.hparams, 'roi_weight_eps', 1e-6),
            )
            if roi_weights is not None:
                per_ray_rgb_loss = ((results['rgb'] - batch['rgb']) ** 2).mean(dim=-1)
                loss_d['rgb'] = per_ray_rgb_loss * roi_weights.to(
                    device=per_ray_rgb_loss.device,
                    dtype=per_ray_rgb_loss.dtype,
                )
            if self.hparams.use_exposure:
                zero_radiance = torch.zeros(1, 3, device=self.device)
                unit_exposure_rgb = self.model.log_radiance_to_rgb(zero_radiance,
                                        **{'exposure': torch.ones(1, 1, device=self.device)})
                loss_d['unit_exposure'] = \
                    0.5*(unit_exposure_rgb-self.train_dataset.unit_exposure_rgb)**2
            loss = sum(lo.mean() for lo in loss_d.values())
            phi_logs = {}

        if self._perf_enabled():
            self._perf_sync()
            self._perf_current['loss_time'] = time.perf_counter() - loss_start
            n_rays = max(len(batch['rgb']), 1)
            rm_samples = self._perf_scalar(results.get('rm_samples'))
            vr_samples = self._perf_scalar(results.get('vr_samples'))
            network_queries = self._perf_scalar(results.get('network_queries'))
            self._perf_current['rm_samples'] = rm_samples
            self._perf_current['vr_samples'] = vr_samples
            self._perf_current['network_queries'] = network_queries
            self._perf_current['samples_per_ray'] = None if rm_samples is None else rm_samples / n_rays
            self._perf_current['vr_samples_per_ray'] = None if vr_samples is None else vr_samples / n_rays
            self._perf_current['queries_per_ray'] = None if network_queries is None else network_queries / n_rays
            self._perf_current['adaptive_raymarch_applied'] = self._perf_scalar(
                results.get('adaptive_raymarch_applied'))
            self._perf_current['raymarch_bitfield_source'] = self._perf_scalar(
                results.get('raymarch_bitfield_source'))

        with torch.no_grad():
            self.train_psnr(results['rgb'], batch['rgb'])
        self.log('lr', self.net_opt.param_groups[0]['lr'])
        self.log('train/loss', loss)
        # ray marching samples per ray (occupied space on the ray)
        self.log('train/rm_s', results['rm_samples']/len(batch['rgb']), True)
        # volume rendering samples per ray (stops marching when transmittance drops below 1e-4)
        self.log('train/vr_s', results['vr_samples']/len(batch['rgb']), True)
        if 'network_queries' in results:
            self.log('train/queries_per_ray', results['network_queries']/len(batch['rgb']), True)
        if 'adaptive_raymarch_applied' in results:
            self.log('train/adaptive_raymarch_applied', results['adaptive_raymarch_applied'], True)
        for name, value in phi_logs.items():
            self.log(name, value)
        if 'ray_importance' in batch:
            ray_importance = batch['ray_importance'].float()
            self.log('train/roi_weight_mean', ray_importance.mean())
            self.log('train/roi_weight_min', ray_importance.min())
            self.log('train/roi_weight_max', ray_importance.max())
        self.log('train/psnr', self.train_psnr, True)

        return loss

    def on_before_backward(self, loss):
        if not self._perf_enabled():
            return
        self._perf_sync()
        self._perf_backward_start = time.perf_counter()

    def on_after_backward(self):
        if not self._perf_enabled() or self._perf_current is None or self._perf_backward_start is None:
            return
        self._perf_sync()
        self._perf_current['backward_time'] = time.perf_counter() - self._perf_backward_start

    def on_before_optimizer_step(self, optimizer):
        if not self._perf_enabled():
            return
        self._perf_sync()
        self._perf_optimizer_start = time.perf_counter()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if not self._perf_enabled() or self._perf_current is None:
            return
        self._perf_sync()
        now = time.perf_counter()
        if self._perf_optimizer_start is not None:
            self._perf_current['optimizer_time'] = now - self._perf_optimizer_start
        if self._perf_step_start is not None:
            self._perf_current['step_time'] = now - self._perf_step_start
        if torch.cuda.is_available() and getattr(self.device, 'type', None) == 'cuda':
            self._perf_current['max_memory_allocated_mb'] = (
                torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            )
            self._perf_current['max_memory_reserved_mb'] = (
                torch.cuda.max_memory_reserved(self.device) / (1024 ** 2)
            )

        record = dict(self._perf_current)
        self._perf_records.append(record)
        for key in (
            'step_time',
            'forward_time',
            'loss_time',
            'backward_time',
            'optimizer_time',
            'data_time',
        ):
            value = record.get(key)
            if value is not None:
                self.log(f'perf/{key}_ms', value * 1000.0, on_step=True, on_epoch=False)
        for key in (
            'max_memory_allocated_mb',
            'max_memory_reserved_mb',
            'rm_samples',
            'network_queries',
            'samples_per_ray',
            'vr_samples_per_ray',
            'queries_per_ray',
            'adaptive_raymarch_applied',
            'raymarch_bitfield_source',
        ):
            value = record.get(key)
            if value is not None:
                self.log(f'perf/{key}', value, on_step=True, on_epoch=False)

        self._perf_last_batch_end = now
        self._perf_current = None

    def on_train_end(self):
        if not self._perf_enabled():
            return
        path = self._performance_meta_path()
        records = self._perf_records
        warmup = max(int(getattr(self.hparams, 'performance_log_warmup_steps', 0)), 0)
        summary_records = records[warmup:] if len(records) > warmup else records
        summary = {}
        for key in (
            'step_time',
            'forward_time',
            'loss_time',
            'backward_time',
            'optimizer_time',
            'data_time',
            'samples_per_ray',
            'vr_samples_per_ray',
            'queries_per_ray',
        ):
            mean, std = self._perf_mean_std(summary_records, key)
            summary[f'{key}_mean'] = mean
            summary[f'{key}_std'] = std
        for key in ('max_memory_allocated_mb', 'max_memory_reserved_mb', 'rm_samples', 'vr_samples', 'network_queries'):
            values = [r[key] for r in records if r.get(key) is not None]
            summary[f'{key}_max'] = float(max(values)) if values else None
        if summary.get('step_time_mean'):
            summary['rays_per_second'] = float(self.hparams.batch_size) / summary['step_time_mean']
        else:
            summary['rays_per_second'] = None

        meta = {
            'exp_name': self.hparams.exp_name,
            'dataset_name': self.hparams.dataset_name,
            'scene': self.hparams.scene,
            'batch_size': int(self.hparams.batch_size),
            'num_steps_recorded': len(records),
            'performance_log_warmup_steps': warmup,
            'dataloader': {
                'train_num_workers': int(self.hparams.train_num_workers),
                'val_num_workers': int(self.hparams.val_num_workers),
                'pin_memory': bool(self.hparams.pin_memory),
                'persistent_workers': bool(self.hparams.persistent_workers),
                'prefetch_factor': int(self.hparams.prefetch_factor),
            },
            'renderer': {
                'use_phi': bool(self.hparams.use_phi),
                'use_cuda_phi_compositor': bool(self.hparams.use_cuda_phi_compositor),
                'force_pytorch_phi_renderer': bool(self.hparams.force_pytorch_phi_renderer),
                'render_mode': self.hparams.render_mode,
                'use_adaptive_contrib_raymarch': bool(getattr(self.hparams, 'use_adaptive_contrib_raymarch', False)),
                'adaptive_contrib_grid_mode': getattr(self.hparams, 'adaptive_contrib_grid_mode', None),
                'adaptive_contrib_threshold': float(getattr(self.hparams, 'adaptive_contrib_threshold', 0.0)),
                'adaptive_contrib_grid_updates': int(self._adaptive_contrib_grid_updates),
                'adaptive_contrib_last_stats': getattr(self.model, '_last_adaptive_contrib_stats', None),
                'use_zipnerf_multisample_backbone': bool(getattr(self.hparams, 'use_zipnerf_multisample_backbone', False)),
                'zipnerf_num_multisamples': int(getattr(self.hparams, 'zipnerf_num_multisamples', 1)),
                'zipnerf_cone_radius_scale': float(getattr(self.hparams, 'zipnerf_cone_radius_scale', 0.0)),
                'zipnerf_axial_scale': float(getattr(self.hparams, 'zipnerf_axial_scale', 0.0)),
            },
            'summary': summary,
            'records': records,
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(meta, f, indent=2, sort_keys=True)
        print(f'Wrote {path}')

    def on_validation_start(self):
        self._ensure_dataset_buffers()
        if getattr(self.hparams, 'force_full_occupancy', False):
            self.model.density_bitfield.fill_(255)
            self.model.density_grid.fill_(1.0)
            if hasattr(self.model, 'contrib_bitfield'):
                self.model.contrib_bitfield.fill_(255)
                self.model.contrib_grid.fill_(1.0)
                self.model._adaptive_contrib_grid_ready = False
        torch.cuda.empty_cache()
        if not self.hparams.no_save_test:
            self.val_dir = f'results/{self.hparams.dataset_name}/{self.hparams.exp_name}'
            os.makedirs(self.val_dir, exist_ok=True)

    def validation_step(self, batch, batch_nb):
        rgb_gt = batch['rgb']
        results = self(batch, split='test')

        logs = {}
        # compute each metric per image
        self.val_psnr(results['rgb'], rgb_gt)
        logs['psnr'] = self.val_psnr.compute()
        self.val_psnr.reset()

        w, h = self.train_dataset.img_wh
        rgb_pred = rearrange(results['rgb'], '(h w) c -> 1 c h w', h=h)
        rgb_gt = rearrange(rgb_gt, '(h w) c -> 1 c h w', h=h)
        self.val_ssim(rgb_pred, rgb_gt)
        logs['ssim'] = self.val_ssim.compute()
        self.val_ssim.reset()
        if self.hparams.eval_lpips:
            self.val_lpips(torch.clip(rgb_pred*2-1, -1, 1),
                           torch.clip(rgb_gt*2-1, -1, 1))
            logs['lpips'] = self.val_lpips.compute()
            self.val_lpips.reset()

        if not self.hparams.no_save_test: # save test image to disk
            idx = batch['img_idxs']
            rgb_pred = rearrange(results['rgb'].cpu().numpy(), '(h w) c -> h w c', h=h)
            rgb_pred = (rgb_pred*255).astype(np.uint8)
            depth = depth2img(rearrange(results['depth'].cpu().numpy(), '(h w) -> h w', h=h))
            imageio.imsave(os.path.join(self.val_dir, f'{idx:03d}.png'), rgb_pred)
            imageio.imsave(os.path.join(self.val_dir, f'{idx:03d}_d.png'), depth)

        self.validation_step_outputs.append(logs)
        return logs

    def _validation_epoch_end_impl(self, outputs):
        psnrs = torch.stack([x['psnr'] for x in outputs])
        mean_psnr = all_gather_ddp_if_available(psnrs).mean()
        self.log('test/psnr', mean_psnr, True)
        metrics = {'PSNR': float(mean_psnr.detach().cpu())}

        ssims = torch.stack([x['ssim'] for x in outputs])
        mean_ssim = all_gather_ddp_if_available(ssims).mean()
        self.log('test/ssim', mean_ssim)
        metrics['SSIM'] = float(mean_ssim.detach().cpu())

        if self.hparams.eval_lpips:
            lpipss = torch.stack([x['lpips'] for x in outputs])
            mean_lpips = all_gather_ddp_if_available(lpipss).mean()
            self.log('test/lpips_vgg', mean_lpips)
            metrics['LPIPS'] = float(mean_lpips.detach().cpu())
        else:
            metrics['LPIPS'] = None

        if getattr(self.hparams, 'val_only', False):
            metrics.update({
                'scene': self.hparams.scene,
                'render_mode': self.hparams.render_mode,
                'image_variant': self.hparams.image_variant,
                'ckpt_path': self.hparams.ckpt_path,
            })
            metrics_dir = f'results/{self.hparams.dataset_name}/{self.hparams.exp_name}'
            os.makedirs(metrics_dir, exist_ok=True)
            metrics_path = os.path.join(metrics_dir, 'metrics.json')
            with open(metrics_path, 'w') as f:
                json.dump(metrics, f, indent=2, sort_keys=True)
            print(f'Wrote {metrics_path}')

    def on_validation_epoch_end(self):
        outputs = self.validation_step_outputs
        if outputs:
            self._validation_epoch_end_impl(outputs)
        self.validation_step_outputs.clear()

    def get_progress_bar_dict(self):
        # don't show the version number
        items = super().get_progress_bar_dict()
        items.pop("v_num", None)
        return items


if __name__ == '__main__':
    hparams = get_opts()
    if hparams.val_only and (not hparams.ckpt_path):
        raise ValueError('You need to provide a @ckpt_path for validation!')
    system = NeRFSystem(hparams)

    checkpoint_every_n_epochs = hparams.checkpoint_every_n_epochs or hparams.num_epochs
    check_val_every_n_epoch = hparams.check_val_every_n_epoch or hparams.num_epochs

    ckpt_cb = ModelCheckpoint(dirpath=f'ckpts/{hparams.dataset_name}/{hparams.exp_name}',
                              filename='{epoch:d}',
                              save_weights_only=hparams.save_weights_only_checkpoint,
                              every_n_epochs=checkpoint_every_n_epochs,
                              save_on_train_epoch_end=True,
                              save_last=hparams.save_last_checkpoint,
                              save_top_k=-1)
    callbacks = [ckpt_cb, TQDMProgressBar(refresh_rate=hparams.progress_refresh_rate)]

    logger = TensorBoardLogger(save_dir=f"logs/{hparams.dataset_name}",
                               name=hparams.exp_name,
                               default_hp_metric=False)

    trainer_kwargs = dict(max_epochs=hparams.num_epochs,
                          max_steps=hparams.max_steps if hparams.max_steps > 0 else -1,
                          check_val_every_n_epoch=check_val_every_n_epoch,
                          callbacks=callbacks,
                          logger=logger,
                          enable_model_summary=False,
                          accelerator='gpu',
                          devices=hparams.num_gpus,
                          num_sanity_val_steps=-1 if hparams.val_only else 0,
                          precision=hparams.precision)
    if hparams.num_gpus > 1:
        trainer_kwargs['strategy'] = DDPStrategy(find_unused_parameters=False)

    trainer = Trainer(**trainer_kwargs)

    if hparams.val_only:
        trainer.validate(system, ckpt_path=hparams.ckpt_path)
    else:
        trainer.fit(system, ckpt_path=hparams.ckpt_path)

    if not hparams.val_only: # save slimmed ckpt for the last epoch
        ckpt_path = f'ckpts/{hparams.dataset_name}/{hparams.exp_name}/epoch={hparams.num_epochs-1}.ckpt'
        if os.path.exists(ckpt_path):
            ckpt_ = slim_ckpt(ckpt_path, save_poses=hparams.optimize_ext)
            torch.save(ckpt_, f'ckpts/{hparams.dataset_name}/{hparams.exp_name}/epoch={hparams.num_epochs-1}_slim.ckpt')
        else:
            print(f'Skipping slim checkpoint export; checkpoint not found: {ckpt_path}')

    if (not hparams.no_save_test) and \
       hparams.dataset_name=='nsvf' and \
       'Synthetic' in hparams.root_dir: # save video
        imgs = sorted(glob.glob(os.path.join(system.val_dir, '*.png')))
        imageio.mimsave(os.path.join(system.val_dir, 'rgb.mp4'),
                        [imageio.imread(img) for img in imgs[::2]],
                        fps=30, macro_block_size=1)
        imageio.mimsave(os.path.join(system.val_dir, 'depth.mp4'),
                        [imageio.imread(img) for img in imgs[1::2]],
                        fps=30, macro_block_size=1)
