import argparse
import json


def _str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('true', '1', 'yes', 'y', 'on'):
        return True
    if value in ('false', '0', 'no', 'n', 'off'):
        return False
    raise argparse.ArgumentTypeError(f'Expected a boolean value, got {value}')


def get_opts():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--config', type=str, default=None,
                               help='optional JSON config file; CLI args override it')
    config_args, remaining_args = config_parser.parse_known_args()

    config_defaults = {}
    if config_args.config:
        with open(config_args.config, 'r') as f:
            config_defaults = json.load(f)

    parser = argparse.ArgumentParser(parents=[config_parser])

    # dataset parameters
    parser.add_argument('--root_dir', type=str, required='root_dir' not in config_defaults,
                        help='root directory of dataset')
    parser.add_argument('--dataset_name', type=str, default='nsvf',
                        choices=['nerf', 'nsvf', 'colmap', 'nerfpp', 'rtmv', 'lom'],
                        help='which dataset to train/test')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'val', 'test', 'all', 'trainval', 'trainvaltest'],
                        help='use which split to train')
    parser.add_argument('--downsample', type=float, default=1.0,
                        help='downsample factor (<=1.0) for the images')
    parser.add_argument('--scene', type=str, default=None,
                        help='LOM scene name, e.g. Buu, Chair, Sofa, Bike, or Shrub')
    parser.add_argument('--split_seed', type=int, default=0,
                        help='LOM fixed split seed')
    parser.add_argument('--image_variant', type=str, default='low',
                        choices=['low', 'normal'],
                        help='LOM image variant to load as training/evaluation RGB')
    parser.add_argument('--normal_dir', type=str, default=None,
                        help='optional LOM normal image directory override')
    parser.add_argument('--lom_camera_forward_axis', type=str, default='-z',
                        choices=['+z', '-z'],
                        help='LOM camera forward axis convention for transform matrices')
    parser.add_argument('--lom_camera_y_axis', type=str, default='auto',
                        choices=['auto', '+y_down', '+y_up'],
                        help='LOM camera vertical axis convention; auto uses +y_up for -z/OpenGL cameras')

    # model parameters
    parser.add_argument('--scale', type=float, default=0.5,
                        help='scene scale (whole scene must lie in [-scale, scale]^3')
    parser.add_argument('--use_exposure', action='store_true', default=False,
                        help='whether to train in HDR-NeRF setting')
    parser.add_argument('--use_phi', type=_str2bool, nargs='?', const=True, default=False,
                        help='enable the concealing-field phi branch')
    parser.add_argument('--use_phi_transmittance', type=_str2bool, nargs='?', const=True, default=False,
                        help='future switch for phi-aware transmittance rendering')
    parser.add_argument('--phi_min', type=float, default=0.05,
                        help='minimum value for the constrained phi branch')
    parser.add_argument('--phi0', type=float, default=1.0,
                        help='target normal-light/unoccluded phi value for future constraints')
    parser.add_argument('--render_mode', type=str, default='low_light',
                        choices=['low_light', 'normal_light', 'baseline'],
                        help='future switch selecting low-light, normal-light, or baseline rendering')
    parser.add_argument('--use_cuda_phi_compositor', type=_str2bool, nargs='?', const=True, default=False,
                        help='use Python-side sigma_eff with the existing CUDA VolumeRenderer for phi rendering')
    parser.add_argument('--force_pytorch_phi_renderer', type=_str2bool, nargs='?', const=True, default=False,
                        help='force the PyTorch phi-aware compositor reference path')
    parser.add_argument('--phi_compositor_mode', type=str, default='sigma_eff',
                        choices=['sigma_eff', 'rgb_attenuation'],
                        help='phi compositor mode; sigma_eff modulates density, rgb_attenuation modulates low-light radiance/color')
    parser.add_argument('--use_aleth_global_field', type=_str2bool, nargs='?', const=True, default=False,
                        help='enable Aleth-NeRF-style trainable global concealing field in the PyTorch phi compositor')
    parser.add_argument('--aleth_global_field_size', type=int, default=1024,
                        help='number of per-ray sample slots in the Aleth-style global concealing field')
    parser.add_argument('--aleth_global_field_init', type=float, default=0.5,
                        help='initial value for the Aleth-style global concealing field')
    parser.add_argument('--use_aleth_local_conv', type=_str2bool, nargs='?', const=True, default=False,
                        help='enable Aleth-NeRF-style learned 1D filtering of local darkness along samples on each ray')
    parser.add_argument('--aleth_local_conv_kernel_size', type=int, default=7,
                        help='kernel size for the Aleth-style local darkness 1D convolution')
    parser.add_argument('--aleth_local_conv_init', type=str, default='torch_default',
                        choices=['torch_default', 'identity', 'mean'],
                        help='initialization for the Aleth-style local darkness 1D convolution')
    parser.add_argument('--aleth_local_conv_axis', type=str, default='ray_sample',
                        choices=['ray_sample', 'official_batch'],
                        help='axis used by Aleth-style Conv1d; ray_sample filters samples within each ray, official_batch emulates the local official Aleth code reshape that filters across ray/batch order for each sample slot')
    parser.add_argument('--aleth_sampling_mode', type=str, default='ngp_marching',
                        choices=['ngp_marching', 'uniform', 'coarse_fine'],
                        help='diagnostic Aleth parity sampler; ngp_marching keeps Instant-NGP occupancy marching, uniform/coarse_fine use fixed Aleth-style near/far dense samples')
    parser.add_argument('--aleth_near', type=float, default=2.0,
                        help='near plane for Aleth-style dense sampling probes')
    parser.add_argument('--aleth_far', type=float, default=6.0,
                        help='far plane for Aleth-style dense sampling probes')
    parser.add_argument('--aleth_num_coarse_samples', type=int, default=64,
                        help='number of coarse intervals for Aleth-style dense sampling; produces N+1 sample points like official Aleth-NeRF')
    parser.add_argument('--aleth_num_fine_samples', type=int, default=128,
                        help='number of PDF resampled fine points for Aleth-style coarse_fine sampling')
    parser.add_argument('--aleth_randomized_sampling', type=_str2bool, nargs='?', const=True, default=True,
                        help='use stratified/randomized Aleth-style sampling during training; eval remains deterministic')
    parser.add_argument('--aleth_lindisp', type=_str2bool, nargs='?', const=True, default=False,
                        help='use inverse-depth spacing for Aleth-style dense sampling')
    parser.add_argument('--aleth_normalize_ray_dirs', type=_str2bool, nargs='?', const=True, default=True,
                        help='normalize ray directions before rendering; set false for closer official Aleth fixed near/far semantics')
    parser.add_argument('--aleth_use_coarse_loss', type=_str2bool, nargs='?', const=True, default=False,
                        help='when coarse_fine dense sampling is enabled, include the coarse low-light reconstruction and Aleth priors in the loss')
    parser.add_argument('--use_zipnerf_multisample_backbone', type=_str2bool, nargs='?', const=True, default=False,
                        help='experimental Zip-NeRF-style anti-aliased multisample grid query before volume compositing')
    parser.add_argument('--zipnerf_num_multisamples', type=int, default=4,
                        help='number of local spiral sub-samples per ray-marching sample for the Zip-NeRF-style probe')
    parser.add_argument('--zipnerf_cone_radius_scale', type=float, default=0.35,
                        help='transverse sub-sample radius as a multiplier of the ray-marching delta')
    parser.add_argument('--zipnerf_axial_scale', type=float, default=0.25,
                        help='axial sub-sample spread along the ray as a multiplier of the ray-marching delta')
    parser.add_argument('--zipnerf_clamp_to_bbox', type=_str2bool, nargs='?', const=True, default=True,
                        help='clamp Zip-NeRF-style local sub-samples to the NGP scene bbox before hash-grid encoding')

    # loss parameters
    parser.add_argument('--distortion_loss_w', type=float, default=0,
                        help='''weight of distortion loss (see losses.py),
                        0 to disable (default), to enable,
                        a good value is 1e-3 for real scene and 1e-2 for synthetic scene
                        ''')
    parser.add_argument('--lambda_opacity', type=float, default=1e-3,
                        help='weight of opacity entropy regularization in NeRFLoss')
    parser.add_argument('--use_L_con', type=_str2bool, nargs='?', const=True, default=False,
                        help='future switch for phi magnitude/physical constraint')
    parser.add_argument('--use_L_smooth', type=_str2bool, nargs='?', const=True, default=False,
                        help='future switch for ray-wise phi smoothness loss')
    parser.add_argument('--use_L_stab', type=_str2bool, nargs='?', const=True, default=False,
                        help='future switch for ray-wise contribution stability loss')
    parser.add_argument('--use_L_obs', type=_str2bool, nargs='?', const=True, default=False,
                        help='enable ray-level low-light observability loss for phi')
    parser.add_argument('--lambda_con', type=float, default=0.0,
                        help='future weight for L_con')
    parser.add_argument('--lambda_smooth', type=float, default=0.0,
                        help='future weight for L_smooth')
    parser.add_argument('--lambda_stab', type=float, default=0.0,
                        help='future weight for L_stab')
    parser.add_argument('--lambda_obs', type=float, default=0.0,
                        help='weight for L_obs observability loss')
    parser.add_argument('--lambda_obs_noise', type=float, default=0.05,
                        help='noise floor in q=Y/(Y+lambda_obs_noise)')
    parser.add_argument('--obs_loss_type', type=str, default='l1',
                        choices=['l1', 'l2'],
                        help='observability loss type')
    parser.add_argument('--obs_detach_weights', type=_str2bool, nargs='?', const=True, default=True,
                        help='detach volume weights when computing phi_bar for L_obs')
    parser.add_argument('--use_normal_supervision', type=_str2bool, nargs='?', const=True, default=False,
                        help='enable paired low/normal supervision when normal GT is available')
    parser.add_argument('--lambda_normal', type=float, default=0.0,
                        help='weight for paired normal-light reconstruction loss')
    parser.add_argument('--normal_loss_type', type=str, default='mse',
                        choices=['mse', 'l1'],
                        help='loss type for paired normal-light supervision')
    parser.add_argument('--use_aleth_lowonly', type=_str2bool, nargs='?', const=True, default=False,
                        help='train from low-light images only with Aleth-style concealed-free normal-light priors')
    parser.add_argument('--aleth_loss_variant', type=str, default='current',
                        choices=['current', 'official'],
                        help='diagnostic label for Aleth-style priors; official uses the local code path aligned to the released Aleth-NeRF losses')
    parser.add_argument('--aleth_low_loss_type', type=str, default='mse',
                        choices=['mse', 'tone_mse'],
                        help='low-light reconstruction loss for Aleth-style low-only training')
    parser.add_argument('--lambda_aleth_exp', type=float, default=0.0,
                        help='weight for Aleth-style normal-light exposure control')
    parser.add_argument('--lambda_aleth_structure', type=float, default=0.0,
                        help='weight for Aleth-style structure preservation from low target to normal branch')
    parser.add_argument('--lambda_aleth_color', type=float, default=0.0,
                        help='weight for Aleth-style gray-world color constancy')
    parser.add_argument('--aleth_eta', type=float, default=0.45,
                        help='target concealed-free normal-light luminance for Aleth-style exposure control')
    parser.add_argument('--aleth_con', type=float, default=12.0,
                        help='official Aleth-NeRF contrast degree; official structure contrast is aleth_eta * aleth_con')
    parser.add_argument('--aleth_contrast', type=float, default=5.0,
                        help='contrast factor for Aleth-style structure loss')
    parser.add_argument('--normal_image_variant', type=str, default='normal',
                        choices=['normal'],
                        help='LOM image variant used as paired normal-light target')
    parser.add_argument('--visualize_eval', type=_str2bool, nargs='?', const=True, default=False,
                        help='enable downstream evaluation visualization export')
    parser.add_argument('--num_visualize_images', type=int, default=5,
                        help='number of eval images to visualize')
    parser.add_argument('--save_error_maps', type=_str2bool, nargs='?', const=True, default=True,
                        help='save absolute-error maps in visualization export')
    parser.add_argument('--save_phi_maps', type=_str2bool, nargs='?', const=True, default=True,
                        help='save phi maps in visualization export when available')
    parser.add_argument('--save_opacity_maps', type=_str2bool, nargs='?', const=True, default=True,
                        help='save opacity maps in visualization export when available')

    # training options
    parser.add_argument('--batch_size', type=int, default=8192,
                        help='number of rays in a batch')
    parser.add_argument('--ray_sampling_strategy', type=str, default='all_images',
                        choices=['all_images', 'same_image'],
                        help='''
                        all_images: uniformly from all pixels of ALL images
                        same_image: uniformly from all pixels of a SAME image
                        ''')
    parser.add_argument('--use_roi_ray_sampling', type=_str2bool, nargs='?', const=True, default=False,
                        help='sample a configurable fraction of train rays from foreground/edge ROI importance maps')
    parser.add_argument('--roi_sampling_prob', type=float, default=0.0,
                        help='probability of drawing each train ray from the ROI importance distribution')
    parser.add_argument('--use_roi_loss_weighting', type=_str2bool, nargs='?', const=True, default=False,
                        help='weight RGB reconstruction by foreground/edge ROI importance')
    parser.add_argument('--roi_weight_min', type=float, default=0.25,
                        help='minimum ROI ray weight before normalization')
    parser.add_argument('--roi_weight_max', type=float, default=4.0,
                        help='maximum ROI ray weight before normalization')
    parser.add_argument('--roi_foreground_weight', type=float, default=2.0,
                        help='foreground/color/brightness component weight for ROI importance maps')
    parser.add_argument('--roi_edge_weight', type=float, default=2.0,
                        help='edge/gradient component weight for ROI importance maps')
    parser.add_argument('--roi_weight_eps', type=float, default=1e-6,
                        help='epsilon for ROI ray-weight normalization')
    parser.add_argument('--num_epochs', type=int, default=30,
                        help='number of training epochs')
    parser.add_argument('--max_steps', type=int, default=-1,
                        help='maximum optimizer steps; <=0 keeps epoch-based training')
    parser.add_argument('--num_gpus', type=int, default=1,
                        help='number of gpus')
    parser.add_argument('--lr', type=float, default=1e-2,
                        help='learning rate')
    parser.add_argument('--lr_scheduler_type', type=str, default='cosine_epoch',
                        choices=['cosine_epoch', 'aleth_exponential_delay'],
                        help='learning-rate schedule; aleth_exponential_delay follows the released Aleth-NeRF warmup/exponential decay')
    parser.add_argument('--lr_final', type=float, default=5e-6,
                        help='final learning rate for aleth_exponential_delay')
    parser.add_argument('--lr_delay_steps', type=int, default=2500,
                        help='delay/warmup steps for aleth_exponential_delay')
    parser.add_argument('--lr_delay_mult', type=float, default=0.01,
                        help='initial delay multiplier for aleth_exponential_delay')
    parser.add_argument('--train_num_workers', type=int, default=16,
                        help='number of train dataloader workers')
    parser.add_argument('--val_num_workers', type=int, default=8,
                        help='number of validation dataloader workers')
    parser.add_argument('--pin_memory', type=_str2bool, nargs='?', const=True, default=True,
                        help='enable DataLoader pin_memory')
    parser.add_argument('--persistent_workers', type=_str2bool, nargs='?', const=True, default=True,
                        help='enable DataLoader persistent_workers when num_workers > 0')
    parser.add_argument('--prefetch_factor', type=int, default=2,
                        help='DataLoader prefetch_factor when num_workers > 0')
    parser.add_argument('--precision', type=int, default=16,
                        help='PyTorch Lightning precision setting')
    parser.add_argument('--disable_mark_invisible_cells', type=_str2bool, nargs='?', const=True, default=False,
                        help='skip camera-visibility density-grid prefiltering for incompatible pose conventions')
    parser.add_argument('--density_grid_update_interval', type=int, default=16,
                        help='steps between density-grid updates; <=0 disables periodic updates after the first allowed update')
    parser.add_argument('--max_density_grid_updates', type=int, default=-1,
                        help='maximum number of density-grid updates during training; -1 keeps default unlimited behavior')
    parser.add_argument('--density_grid_update_chunk_size', type=int, default=0,
                        help='chunk size for density-grid model queries; <=0 keeps original unchunked behavior')
    parser.add_argument('--density_grid_update_precision', type=str, default='auto',
                        choices=['auto', 'fp32', 'fp16'],
                        help='precision for density-grid update model queries')
    parser.add_argument('--density_grid_update_warmup_steps', type=int, default=-1,
                        help='override warmup steps for density-grid full-grid updates; -1 uses the default warmup_steps')
    parser.add_argument('--density_grid_update_debug', type=_str2bool, nargs='?', const=True, default=False,
                        help='print and synchronize around density-grid updates for debugging')
    parser.add_argument('--density_grid_update_morton_backend', type=str, default='vren',
                        choices=['vren', 'torch'],
                        help='Morton encode/decode backend used during density-grid updates')
    parser.add_argument('--force_full_occupancy', type=_str2bool, nargs='?', const=True, default=False,
                        help='diagnostic option: fill density_bitfield with ones to approximate full occupancy and reduce occupancy pruning')
    parser.add_argument('--tcnn_density_network_backend', type=str, default='fully_fused',
                        choices=['fully_fused', 'cutlass', 'torch'],
                        help='density HashGrid MLP backend')
    parser.add_argument('--tcnn_rgb_network_backend', type=str, default='fully_fused',
                        choices=['fully_fused', 'cutlass', 'torch'],
                        help='RGB MLP backend')
    parser.add_argument('--tcnn_phi_network_backend', type=str, default='fully_fused',
                        choices=['fully_fused', 'cutlass', 'torch'],
                        help='phi MLP backend')
    parser.add_argument('--tcnn_force_contiguous_inputs', type=_str2bool, nargs='?', const=True, default=True,
                        help='make tiny-cuda-nn network inputs contiguous')
    parser.add_argument('--tcnn_forward_precision', type=str, default='auto',
                        choices=['auto', 'fp16', 'fp32'],
                        help='precision cast before MLP/tcnn forwards')
    parser.add_argument('--disable_tcnn', type=_str2bool, nargs='?', const=True, default=False,
                        help='use PyTorch MLP fallback where possible; HashGrid encoding still uses tiny-cuda-nn')
    parser.add_argument('--check_val_every_n_epoch', type=int, default=None,
                        help='validation frequency in epochs; default uses num_epochs')
    parser.add_argument('--checkpoint_every_n_epochs', type=int, default=None,
                        help='checkpoint frequency in epochs; default uses num_epochs')
    parser.add_argument('--save_last_checkpoint', type=_str2bool, nargs='?', const=True, default=False,
                        help='save a last.ckpt checkpoint via the Lightning checkpoint callback')
    parser.add_argument('--save_weights_only_checkpoint', type=_str2bool, nargs='?', const=True, default=True,
                        help='save only model weights in checkpoints; set false for exact optimizer resume')
    parser.add_argument('--progress_refresh_rate', type=int, default=1,
                        help='TQDM progress bar refresh rate')
    parser.add_argument('--enable_performance_logging', type=_str2bool, nargs='?', const=True, default=False,
                        help='record per-step timing and CUDA memory statistics')
    parser.add_argument('--performance_log_warmup_steps', type=int, default=5,
                        help='number of initial steps to exclude from performance summary statistics')
    parser.add_argument('--performance_meta_path', type=str, default=None,
                        help='optional output path for performance_meta.json')
    parser.add_argument('--enable_branch_debug', type=_str2bool, nargs='?', const=True, default=False,
                        help='record low/normal paired-render branch diagnostics for the first few train steps')
    parser.add_argument('--branch_debug_steps', type=int, default=5,
                        help='number of initial training steps to record when enable_branch_debug is true')
    parser.add_argument('--branch_debug_path', type=str, default=None,
                        help='optional output path for paired low/normal branch debug JSON')
    # experimental training options
    parser.add_argument('--optimize_ext', action='store_true', default=False,
                        help='whether to optimize extrinsics')
    parser.add_argument('--random_bg', action='store_true', default=False,
                        help='''whether to train with random bg color (real scene only)
                        to avoid objects with black color to be predicted as transparent
                        ''')
    parser.add_argument('--bg_mode', type=str, default=None,
                        choices=['white', 'black', 'random', 'dataset', 'none'],
                        help='explicit background mode; unset keeps legacy scale/exp_step_factor behavior')
    parser.add_argument('--bg_color', type=str, default=None,
                        help='explicit RGB background color, e.g. "0,0,0" or "1,1,1"')
    parser.add_argument('--dataset_bg_color', type=str, default=None,
                        help='dataset-provided RGB background fallback for bg_mode=dataset')
    parser.add_argument('--use_contrib_sampling', type=_str2bool, nargs='?', const=True, default=False,
                        help='future switch for contribution-aware sampling/filtering')
    parser.add_argument('--contrib_mode', type=str, default='loss_weight',
                        choices=['off', 'loss_weight', 'sample_filter'],
                        help='future safe contribution mode before CUDA sampling changes')
    parser.add_argument('--contrib_threshold', type=float, default=0.0,
                        help='future threshold for contribution-aware filtering')
    parser.add_argument('--contrib_warmup_steps', type=int, default=0,
                        help='future warmup steps before contribution filtering is applied')
    parser.add_argument('--contrib_min_keep', type=int, default=1,
                        help='minimum samples kept per ray in safe sample_filter mode')
    parser.add_argument('--contrib_weight_eps', type=float, default=1e-6,
                        help='epsilon for contribution-weight normalization')
    parser.add_argument('--use_adaptive_contrib_raymarch', type=_str2bool, nargs='?', const=True, default=False,
                        help='experimental true pre-query adaptive ray marching: use an auxiliary contribution bitfield in CUDA RayMarcher')
    parser.add_argument('--adaptive_contrib_grid_mode', type=str, default='sigma_phi_clamped',
                        choices=['density', 'sigma_phi', 'sigma_phi_clamped', 'phi'],
                        help='score used to build the adaptive contribution bitfield before network queries')
    parser.add_argument('--adaptive_contrib_threshold', type=float, default=0.0,
                        help='packbits threshold for adaptive contribution grid; <=0 uses min(mean_score, density_threshold)')
    parser.add_argument('--adaptive_contrib_decay', type=float, default=0.95,
                        help='EMA decay for the adaptive contribution grid')
    parser.add_argument('--adaptive_contrib_phi_floor', type=float, default=0.2,
                        help='minimum phi multiplier for sigma_phi_clamped adaptive contribution scoring')
    parser.add_argument('--adaptive_contrib_warmup_steps', type=int, default=-1,
                        help='full-grid warmup steps for adaptive contribution grid; -1 mirrors density_grid_update_warmup_steps')
    parser.add_argument('--adaptive_contrib_grid_debug', type=_str2bool, nargs='?', const=True, default=False,
                        help='print and synchronize around adaptive contribution grid updates')

    # validation options
    parser.add_argument('--eval_lpips', action='store_true', default=False,
                        help='evaluate lpips metric (consumes more VRAM)')
    parser.add_argument('--val_only', action='store_true', default=False,
                        help='run only validation (need to provide ckpt_path)')
    parser.add_argument('--no_save_test', action='store_true', default=False,
                        help='whether to save test image and video')

    # misc
    parser.add_argument('--exp_name', type=str, default='exp',
                        help='experiment name')
    parser.add_argument('--ckpt_path', type=str, default=None,
                        help='pretrained checkpoint to load (including optimizers, etc)')
    parser.add_argument('--weight_path', type=str, default=None,
                        help='pretrained checkpoint to load (excluding optimizers, etc)')

    parser.set_defaults(config=config_args.config, **config_defaults)
    return parser.parse_args(remaining_args)
