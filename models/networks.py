import torch
from torch import nn
import tinycudann as tcnn
import vren
from einops import rearrange
from .custom_functions import TruncExp
import numpy as np

from .rendering import NEAR_DISTANCE


def _backend_to_tcnn_otype(backend):
    if backend == 'fully_fused':
        return 'FullyFusedMLP'
    if backend == 'cutlass':
        return 'CutlassMLP'
    raise ValueError(f'No tiny-cuda-nn otype for backend={backend}')


class TorchMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=64, n_hidden_layers=1, activation='ReLU', output_activation='None'):
        super().__init__()
        layers = []
        dim = in_dim
        act = nn.ReLU
        for _ in range(n_hidden_layers):
            layers.append(nn.Linear(dim, hidden_dim))
            if activation == 'ReLU':
                layers.append(act(inplace=True))
            elif activation != 'None':
                raise ValueError(f'Unsupported TorchMLP activation={activation}')
            dim = hidden_dim
        layers.append(nn.Linear(dim, out_dim))
        if output_activation == 'Sigmoid':
            layers.append(nn.Sigmoid())
        elif output_activation != 'None':
            raise ValueError(f'Unsupported TorchMLP output_activation={output_activation}')
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.float())


def make_tcnn_or_torch_network(in_dim, out_dim, backend, activation, output_activation, n_neurons, n_hidden_layers):
    if backend == 'torch':
        return TorchMLP(
            in_dim,
            out_dim,
            hidden_dim=n_neurons,
            n_hidden_layers=n_hidden_layers,
            activation=activation,
            output_activation=output_activation,
        )
    return tcnn.Network(
        n_input_dims=in_dim,
        n_output_dims=out_dim,
        network_config={
            "otype": _backend_to_tcnn_otype(backend),
            "activation": activation,
            "output_activation": output_activation,
            "n_neurons": n_neurons,
            "n_hidden_layers": n_hidden_layers,
        }
    )


class NGP(nn.Module):
    def __init__(
        self,
        scale,
        rgb_act='Sigmoid',
        use_phi=False,
        phi_min=0.05,
        tcnn_density_network_backend='fully_fused',
        tcnn_rgb_network_backend='fully_fused',
        tcnn_phi_network_backend='fully_fused',
        tcnn_force_contiguous_inputs=True,
        tcnn_forward_precision='auto',
        disable_tcnn=False,
        use_aleth_global_field=False,
        aleth_global_field_size=1024,
        aleth_global_field_init=0.5,
        use_aleth_local_conv=False,
        aleth_local_conv_kernel_size=7,
        aleth_local_conv_init='torch_default',
        aleth_local_conv_axis='ray_sample',
    ):
        super().__init__()

        self.rgb_act = rgb_act
        self.use_phi = use_phi
        self.phi_min = phi_min
        if disable_tcnn:
            tcnn_density_network_backend = 'torch'
            tcnn_rgb_network_backend = 'torch'
            tcnn_phi_network_backend = 'torch'
        self.tcnn_density_network_backend = tcnn_density_network_backend
        self.tcnn_rgb_network_backend = tcnn_rgb_network_backend
        self.tcnn_phi_network_backend = tcnn_phi_network_backend
        self.tcnn_force_contiguous_inputs = tcnn_force_contiguous_inputs
        self.tcnn_forward_precision = tcnn_forward_precision
        self.use_aleth_global_field = use_aleth_global_field
        self.use_aleth_local_conv = use_aleth_local_conv
        self.aleth_local_conv_axis = aleth_local_conv_axis

        # scene bounding box
        self.scale = scale
        self.register_buffer('center', torch.zeros(1, 3))
        self.register_buffer('xyz_min', -torch.ones(1, 3)*scale)
        self.register_buffer('xyz_max', torch.ones(1, 3)*scale)
        self.register_buffer('half_size', (self.xyz_max-self.xyz_min)/2)

        # each density grid covers [-2^(k-1), 2^(k-1)]^3 for k in [0, C-1]
        self.cascades = max(1+int(np.ceil(np.log2(2*scale))), 1)
        self.grid_size = 128
        self.register_buffer('density_bitfield',
            torch.zeros(self.cascades*self.grid_size**3//8, dtype=torch.uint8))

        # constants
        L = 16; F = 2; log2_T = 19; N_min = 16
        b = np.exp(np.log(2048*scale/N_min)/(L-1))
        print(f'GridEncoding: Nmin={N_min} b={b:.5f} F={F} T=2^{log2_T} L={L}')

        self.encoding_output_dims = L * F
        self.hashgrid_config = {
            "otype": "Grid",
            "type": "Hash",
            "n_levels": L,
            "n_features_per_level": F,
            "log2_hashmap_size": log2_T,
            "base_resolution": N_min,
            "per_level_scale": b,
            "interpolation": "Linear"
        }
        if self.tcnn_density_network_backend == 'torch':
            self.xyz_encoding = tcnn.Encoding(
                n_input_dims=3,
                encoding_config=self.hashgrid_config,
            )
            self.xyz_mlp = TorchMLP(
                self.encoding_output_dims,
                16,
                hidden_dim=64,
                n_hidden_layers=1,
                activation='ReLU',
                output_activation='None',
            )
        else:
            self.xyz_encoder = \
                tcnn.NetworkWithInputEncoding(
                n_input_dims=3, n_output_dims=16,
                encoding_config=self.hashgrid_config,
                network_config={
                    "otype": _backend_to_tcnn_otype(self.tcnn_density_network_backend),
                    "activation": "ReLU",
                    "output_activation": "None",
                    "n_neurons": 64,
                    "n_hidden_layers": 1,
                }
            )

        self.dir_encoder = \
            tcnn.Encoding(
                n_input_dims=3,
                encoding_config={
                    "otype": "SphericalHarmonics",
                    "degree": 4,
                },
            )

        self.rgb_net = make_tcnn_or_torch_network(
            32, 3, self.tcnn_rgb_network_backend, 'ReLU', self.rgb_act, 64, 2)

        if self.use_phi:
            self.phi_net = make_tcnn_or_torch_network(
                16, 1, self.tcnn_phi_network_backend, 'ReLU', 'None', 64, 1)

        if self.use_phi and self.use_aleth_global_field:
            self.aleth_global_field = nn.Parameter(
                torch.full(
                    (int(aleth_global_field_size),),
                    float(aleth_global_field_init),
                    dtype=torch.float32,
                )
            )

        if self.use_phi and self.use_aleth_local_conv:
            if int(aleth_local_conv_kernel_size) <= 0:
                raise ValueError('aleth_local_conv_kernel_size must be positive')
            if int(aleth_local_conv_kernel_size) % 2 == 0:
                raise ValueError('aleth_local_conv_kernel_size must be odd for same-length filtering')
            self.aleth_local_dark_conv = nn.Conv1d(
                1,
                1,
                kernel_size=int(aleth_local_conv_kernel_size),
                padding=int(aleth_local_conv_kernel_size) // 2,
            )
            if aleth_local_conv_init == 'identity':
                nn.init.zeros_(self.aleth_local_dark_conv.weight)
                nn.init.zeros_(self.aleth_local_dark_conv.bias)
                center = int(aleth_local_conv_kernel_size) // 2
                with torch.no_grad():
                    self.aleth_local_dark_conv.weight[0, 0, center] = 1.0
            elif aleth_local_conv_init == 'mean':
                nn.init.constant_(self.aleth_local_dark_conv.weight, 1.0 / float(aleth_local_conv_kernel_size))
                nn.init.zeros_(self.aleth_local_dark_conv.bias)
            elif aleth_local_conv_init != 'torch_default':
                raise ValueError(f'Unknown aleth_local_conv_init={aleth_local_conv_init}')

        if self.rgb_act == 'None': # rgb_net output is log-radiance
            for i in range(3): # independent tonemappers for r,g,b
                tonemapper_net = \
                    tcnn.Network(
                        n_input_dims=1, n_output_dims=1,
                        network_config={
                            "otype": "FullyFusedMLP",
                            "activation": "ReLU",
                            "output_activation": "Sigmoid",
                            "n_neurons": 64,
                            "n_hidden_layers": 1,
                        }
                    )
                setattr(self, f'tonemapper_net_{i}', tonemapper_net)

    def density(self, x, return_feat=False):
        """
        Inputs:
            x: (N, 3) xyz in [-scale, scale]
            return_feat: whether to return intermediate feature

        Outputs:
            sigmas: (N)
        """
        x = self._prepare_network_input((x-self.xyz_min)/(self.xyz_max-self.xyz_min))
        if self.tcnn_density_network_backend == 'torch':
            h = self.xyz_mlp(self.xyz_encoding(x))
        else:
            h = self.xyz_encoder(x)
        sigmas = TruncExp.apply(h[:, 0])
        if return_feat: return sigmas, h
        return sigmas

    def _prepare_network_input(self, x):
        if self.tcnn_forward_precision == 'fp32':
            x = x.float()
        elif self.tcnn_forward_precision == 'fp16':
            x = x.half()
        if self.tcnn_force_contiguous_inputs:
            x = x.contiguous()
        return x

    def log_radiance_to_rgb(self, log_radiances, **kwargs):
        """
        Convert log-radiance to rgb as the setting in HDR-NeRF.
        Called only when self.rgb_act == 'None' (with exposure)

        Inputs:
            log_radiances: (N, 3)

        Outputs:
            rgbs: (N, 3)
        """
        if 'exposure' in kwargs:
            log_exposure = torch.log(kwargs['exposure'])
        else: # unit exposure by default
            log_exposure = 0

        out = []
        for i in range(3):
            inp = log_radiances[:, i:i+1]+log_exposure
            out += [getattr(self, f'tonemapper_net_{i}')(inp)]
        rgbs = torch.cat(out, 1)
        return rgbs

    def forward(self, x, d, **kwargs):
        """
        Inputs:
            x: (N, 3) xyz in [-scale, scale]
            d: (N, 3) directions

        Outputs:
            sigmas: (N)
            rgbs: (N, 3)
            phi: (N), only when use_phi=True
        """
        sigmas, h = self.density(x, return_feat=True)
        d = d/torch.norm(d, dim=1, keepdim=True)
        d = self.dir_encoder(self._prepare_network_input((d+1)/2))
        rgb_in = self._prepare_network_input(torch.cat([d, h], 1))
        rgbs = self.rgb_net(rgb_in)

        if self.rgb_act == 'None': # rgbs is log-radiance
            if kwargs.get('output_radiance', False): # output HDR map
                rgbs = TruncExp.apply(rgbs)
            else: # convert to LDR using tonemapper networks
                rgbs = self.log_radiance_to_rgb(rgbs, **kwargs)

        if self.use_phi:
            phi_raw = self.phi_net(self._prepare_network_input(h)).squeeze(-1)
            phi = self.activate_phi(phi_raw)
            if kwargs.get('return_phi_raw', False):
                return sigmas, rgbs, phi, phi_raw
            return sigmas, rgbs, phi

        return sigmas, rgbs

    def activate_phi(self, phi_raw):
        return self.phi_min + (1 - self.phi_min) * torch.sigmoid(phi_raw)

    @torch.no_grad()
    def get_all_cells(self):
        """
        Get all cells from the density grid.
        
        Outputs:
            cells: list (of length self.cascades) of indices and coords
                   selected at each cascade
        """
        indices = vren.morton3D(self.grid_coords).long()
        cells = [(indices, self.grid_coords)] * self.cascades

        return cells

    @staticmethod
    def _morton3D_torch(coords):
        coords64 = coords.to(torch.int64)
        x, y, z = coords64[:, 0], coords64[:, 1], coords64[:, 2]
        def split(v):
            v = (v | (v << 16)) & 0x030000FF
            v = (v | (v << 8)) & 0x0300F00F
            v = (v | (v << 4)) & 0x030C30C3
            v = (v | (v << 2)) & 0x09249249
            return v
        return (split(x) | (split(y) << 1) | (split(z) << 2)).to(torch.int64)

    @staticmethod
    def _morton3D_invert_torch(indices):
        ind = indices.to(torch.int64)
        def compact(v):
            v = v & 0x09249249
            v = (v ^ (v >> 2)) & 0x030C30C3
            v = (v ^ (v >> 4)) & 0x0300F00F
            v = (v ^ (v >> 8)) & 0x030000FF
            v = (v ^ (v >> 16)) & 0x000003FF
            return v
        coords = torch.stack([
            compact(ind >> 0),
            compact(ind >> 1),
            compact(ind >> 2),
        ], dim=-1)
        return coords.to(torch.int32)

    def _morton3D(self, coords, backend='vren'):
        if backend == 'torch':
            return self._morton3D_torch(coords)
        return vren.morton3D(coords).long()

    def _morton3D_invert(self, indices, backend='vren'):
        if backend == 'torch':
            return self._morton3D_invert_torch(indices)
        return vren.morton3D_invert(indices.int())

    @torch.no_grad()
    def sample_uniform_and_occupied_cells(self, M, density_threshold, morton_backend='vren'):
        """
        Sample both M uniform and occupied cells (per cascade)
        occupied cells are sample from cells with density > @density_threshold
        
        Outputs:
            cells: list (of length self.cascades) of indices and coords
                   selected at each cascade
        """
        cells = []
        for c in range(self.cascades):
            # uniform cells
            coords1 = torch.randint(self.grid_size, (M, 3), dtype=torch.int32,
                                    device=self.density_grid.device)
            indices1 = self._morton3D(coords1, morton_backend).long()
            # occupied cells
            indices2 = torch.nonzero(self.density_grid[c]>density_threshold)[:, 0]
            if len(indices2)>0:
                rand_idx = torch.randint(len(indices2), (M,),
                                         device=self.density_grid.device)
                indices2 = indices2[rand_idx]
            coords2 = self._morton3D_invert(indices2, morton_backend)
            # concatenate
            cells += [(torch.cat([indices1, indices2]), torch.cat([coords1, coords2]))]

        return cells

    @torch.no_grad()
    def mark_invisible_cells(self, K, poses, img_wh, chunk=64**3):
        """
        mark the cells that aren't covered by the cameras with density -1
        only executed once before training starts

        Inputs:
            K: (3, 3) camera intrinsics
            poses: (N, 3, 4) camera to world poses
            img_wh: image width and height
            chunk: the chunk size to split the cells (to avoid OOM)
        """
        N_cams = poses.shape[0]
        self.count_grid = torch.zeros_like(self.density_grid)
        w2c_R = rearrange(poses[:, :3, :3], 'n a b -> n b a') # (N_cams, 3, 3)
        w2c_T = -w2c_R@poses[:, :3, 3:] # (N_cams, 3, 1)
        cells = self.get_all_cells()
        for c in range(self.cascades):
            indices, coords = cells[c]
            for i in range(0, len(indices), chunk):
                xyzs = coords[i:i+chunk]/(self.grid_size-1)*2-1
                s = min(2**(c-1), self.scale)
                half_grid_size = s/self.grid_size
                xyzs_w = (xyzs*(s-half_grid_size)).T # (3, chunk)
                xyzs_c = w2c_R @ xyzs_w + w2c_T # (N_cams, 3, chunk)
                uvd = K @ xyzs_c # (N_cams, 3, chunk)
                uv = uvd[:, :2]/uvd[:, 2:] # (N_cams, 2, chunk)
                in_image = (uvd[:, 2]>=0)& \
                           (uv[:, 0]>=0)&(uv[:, 0]<img_wh[0])& \
                           (uv[:, 1]>=0)&(uv[:, 1]<img_wh[1])
                covered_by_cam = (uvd[:, 2]>=NEAR_DISTANCE)&in_image # (N_cams, chunk)
                # if the cell is visible by at least one camera
                self.count_grid[c, indices[i:i+chunk]] = \
                    count = covered_by_cam.sum(0)/N_cams

                too_near_to_cam = (uvd[:, 2]<NEAR_DISTANCE)&in_image # (N, chunk)
                # if the cell is too close (in front) to any camera
                too_near_to_any_cam = too_near_to_cam.any(0)
                # a valid cell should be visible by at least one camera and not too close to any camera
                valid_mask = (count>0)&(~too_near_to_any_cam)
                self.density_grid[c, indices[i:i+chunk]] = \
                    torch.where(valid_mask, 0., -1.)

    @torch.no_grad()
    def update_density_grid(
        self,
        density_threshold,
        warmup=False,
        decay=0.95,
        erode=False,
        chunk_size=0,
        precision='auto',
        debug=False,
        morton_backend='vren',
    ):
        density_grid_tmp = torch.zeros_like(self.density_grid)
        if warmup: # during the first steps
            cells = self.get_all_cells()
        else:
            cells = self.sample_uniform_and_occupied_cells(self.grid_size**3//4,
                                                           density_threshold,
                                                           morton_backend=morton_backend)
        # infer sigmas
        for c in range(self.cascades):
            indices, coords = cells[c]
            s = min(2**(c-1), self.scale)
            half_grid_size = s/self.grid_size
            xyzs_w = (coords/(self.grid_size-1)*2-1)*(s-half_grid_size)
            # pick random position in the cell by adding noise in [-hgs, hgs]
            xyzs_w += (torch.rand_like(xyzs_w)*2-1) * half_grid_size
            xyzs_w = xyzs_w.contiguous()
            if precision == 'fp32':
                xyzs_w = xyzs_w.float()
            elif precision == 'fp16':
                xyzs_w = xyzs_w.half()
            if debug:
                print(
                    'density_grid_update',
                    f'cascade={c}',
                    f'warmup={warmup}',
                    f'coords={tuple(coords.shape)}',
                    f'indices={tuple(indices.shape)}',
                    f'xyzs={tuple(xyzs_w.shape)}',
                    f'dtype={xyzs_w.dtype}',
                    f'chunk_size={chunk_size}',
                    flush=True,
                )
                if xyzs_w.is_cuda:
                    torch.cuda.synchronize(xyzs_w.device)
            if chunk_size and chunk_size > 0:
                outputs = []
                for i in range(0, xyzs_w.shape[0], int(chunk_size)):
                    chunk = xyzs_w[i:i+int(chunk_size)].contiguous()
                    if precision == 'fp32':
                        with torch.cuda.amp.autocast(enabled=False):
                            outputs.append(self.density(chunk.float()))
                    else:
                        outputs.append(self.density(chunk))
                    if debug and chunk.is_cuda:
                        torch.cuda.synchronize(chunk.device)
                density_grid_tmp[c, indices] = torch.cat(outputs, dim=0).to(density_grid_tmp.dtype)
            else:
                if precision == 'fp32':
                    with torch.cuda.amp.autocast(enabled=False):
                        density_grid_tmp[c, indices] = self.density(xyzs_w.float()).to(density_grid_tmp.dtype)
                else:
                    density_grid_tmp[c, indices] = self.density(xyzs_w).to(density_grid_tmp.dtype)

        if erode:
            # My own logic. decay more the cells that are visible to few cameras
            decay = torch.clamp(decay**(1/self.count_grid), 0.1, 0.95)
        self.density_grid = \
            torch.where(self.density_grid<0,
                        self.density_grid,
                        torch.maximum(self.density_grid*decay, density_grid_tmp))

        mean_density = self.density_grid[self.density_grid>0].mean().item()

        if debug and self.density_grid.is_cuda:
            torch.cuda.synchronize(self.density_grid.device)
        vren.packbits(self.density_grid.contiguous(), min(mean_density, density_threshold),
                      self.density_bitfield)
        if debug and self.density_grid.is_cuda:
            torch.cuda.synchronize(self.density_grid.device)
            print(
                'density_grid_update_done',
                f'mean_density={mean_density:.6g}',
                f'threshold={min(mean_density, density_threshold):.6g}',
                flush=True,
            )

    @torch.no_grad()
    def update_contrib_grid(
        self,
        density_threshold,
        warmup=False,
        decay=0.95,
        mode='sigma_phi_clamped',
        threshold=0.0,
        phi_floor=0.2,
        chunk_size=0,
        precision='auto',
        debug=False,
        morton_backend='vren',
    ):
        """Build an auxiliary bitfield for true pre-query adaptive ray marching.

        Unlike the older contribution loss weighting/filtering, this grid is
        packed into a CUDA bitfield and passed to RayMarcher before the network
        is queried.  If the auxiliary grid becomes empty, we fall back to the
        normal density bitfield to avoid invalid all-empty training steps.
        """
        if not hasattr(self, 'contrib_grid') or not hasattr(self, 'contrib_bitfield'):
            raise RuntimeError(
                'Adaptive contribution ray marching requires contrib_grid and '
                'contrib_bitfield buffers to be registered on the model.'
            )
        if mode not in ('density', 'sigma_phi', 'sigma_phi_clamped', 'phi'):
            raise ValueError(f'Unknown adaptive contribution grid mode: {mode}')

        contrib_grid_tmp = torch.zeros_like(self.contrib_grid)
        if warmup:
            cells = self.get_all_cells()
        else:
            cells = self.sample_uniform_and_occupied_cells(
                self.grid_size**3//4,
                density_threshold,
                morton_backend=morton_backend,
            )

        def score_chunk(chunk):
            if precision == 'fp32':
                with torch.cuda.amp.autocast(enabled=False):
                    sigmas, h = self.density(chunk.float(), return_feat=True)
            else:
                sigmas, h = self.density(chunk, return_feat=True)

            if mode == 'density':
                return sigmas

            if self.use_phi and hasattr(self, 'phi_net'):
                phi_raw = self.phi_net(self._prepare_network_input(h)).squeeze(-1)
                phi = self.activate_phi(phi_raw)
            else:
                phi = torch.ones_like(sigmas)

            if mode == 'phi':
                return phi
            if mode == 'sigma_phi':
                return sigmas * phi
            return sigmas * torch.clamp(phi, min=float(phi_floor), max=1.0)

        for c in range(self.cascades):
            indices, coords = cells[c]
            s = min(2**(c-1), self.scale)
            half_grid_size = s/self.grid_size
            xyzs_w = (coords/(self.grid_size-1)*2-1)*(s-half_grid_size)
            xyzs_w += (torch.rand_like(xyzs_w)*2-1) * half_grid_size
            xyzs_w = xyzs_w.contiguous()
            if precision == 'fp32':
                xyzs_w = xyzs_w.float()
            elif precision == 'fp16':
                xyzs_w = xyzs_w.half()

            if debug:
                print(
                    'contrib_grid_update',
                    f'cascade={c}',
                    f'warmup={warmup}',
                    f'mode={mode}',
                    f'coords={tuple(coords.shape)}',
                    f'indices={tuple(indices.shape)}',
                    f'xyzs={tuple(xyzs_w.shape)}',
                    f'dtype={xyzs_w.dtype}',
                    f'chunk_size={chunk_size}',
                    flush=True,
                )
                if xyzs_w.is_cuda:
                    torch.cuda.synchronize(xyzs_w.device)

            if chunk_size and chunk_size > 0:
                outputs = []
                for i in range(0, xyzs_w.shape[0], int(chunk_size)):
                    chunk = xyzs_w[i:i+int(chunk_size)].contiguous()
                    outputs.append(score_chunk(chunk))
                    if debug and chunk.is_cuda:
                        torch.cuda.synchronize(chunk.device)
                if outputs:
                    contrib_grid_tmp[c, indices] = torch.cat(outputs, dim=0).to(contrib_grid_tmp.dtype)
            else:
                contrib_grid_tmp[c, indices] = score_chunk(xyzs_w).to(contrib_grid_tmp.dtype)

        invisible = self.density_grid < 0
        old_grid = torch.where(
            invisible,
            torch.full_like(self.contrib_grid, -1.0),
            torch.clamp(self.contrib_grid, min=0.0),
        )
        self.contrib_grid = torch.where(
            invisible,
            torch.full_like(self.contrib_grid, -1.0),
            torch.maximum(old_grid * decay, contrib_grid_tmp),
        )

        positive = self.contrib_grid[self.contrib_grid > 0]
        if positive.numel() == 0:
            self.contrib_bitfield.copy_(self.density_bitfield)
            self._adaptive_contrib_grid_ready = False
            self._last_adaptive_contrib_stats = {
                'mode': mode,
                'threshold': None,
                'mean_score': None,
                'occupied_bytes': int(self.contrib_bitfield.sum().item()),
                'fallback_to_density': True,
            }
            if debug:
                print('contrib_grid_update_empty fallback_to_density=True', flush=True)
            return self._last_adaptive_contrib_stats

        mean_score = float(positive.mean().item())
        pack_threshold = float(threshold) if float(threshold) > 0 else min(mean_score, float(density_threshold))
        if debug and self.contrib_grid.is_cuda:
            torch.cuda.synchronize(self.contrib_grid.device)
        vren.packbits(self.contrib_grid.contiguous(), pack_threshold, self.contrib_bitfield)
        occupied_bytes = int(self.contrib_bitfield.sum().item())
        fallback_to_density = occupied_bytes == 0
        if fallback_to_density:
            self.contrib_bitfield.copy_(self.density_bitfield)
        self._adaptive_contrib_grid_ready = not fallback_to_density
        self._last_adaptive_contrib_stats = {
            'mode': mode,
            'threshold': pack_threshold,
            'mean_score': mean_score,
            'occupied_bytes': int(self.contrib_bitfield.sum().item()),
            'fallback_to_density': fallback_to_density,
        }
        if debug and self.contrib_grid.is_cuda:
            torch.cuda.synchronize(self.contrib_grid.device)
            print(
                'contrib_grid_update_done',
                f'mode={mode}',
                f'mean_score={mean_score:.6g}',
                f'threshold={pack_threshold:.6g}',
                f'fallback_to_density={fallback_to_density}',
                flush=True,
            )
        return self._last_adaptive_contrib_stats
