from torch.utils.data import Dataset
import numpy as np


def _sample_pixels_from_importance(cdfs, img_idxs, batch_size, image_size, prob):
    pix_idxs = np.random.choice(image_size, batch_size)
    if cdfs is None or prob <= 0:
        return pix_idxs

    use_importance = np.random.random(batch_size) < prob
    if not np.any(use_importance):
        return pix_idxs

    selected = np.nonzero(use_importance)[0]
    selected_img_idxs = np.asarray(img_idxs)[selected]
    for img_idx in np.unique(selected_img_idxs):
        group = selected[selected_img_idxs == img_idx]
        draws = np.random.random(len(group))
        pix_idxs[group] = np.searchsorted(cdfs[int(img_idx)], draws, side='right')
    return np.clip(pix_idxs, 0, image_size - 1)


class BaseDataset(Dataset):
    """
    Define length and sampling method
    """
    def __init__(self, root_dir, split='train', downsample=1.0):
        self.root_dir = root_dir
        self.split = split
        self.downsample = downsample

    def read_intrinsics(self):
        raise NotImplementedError

    def __len__(self):
        if self.split.startswith('train'):
            return 1000
        return len(self.poses)

    def __getitem__(self, idx):
        if self.split.startswith('train'):
            # training pose is retrieved in train.py
            if self.ray_sampling_strategy == 'all_images': # randomly select images
                img_idxs = np.random.choice(len(self.poses), self.batch_size)
            elif self.ray_sampling_strategy == 'same_image': # randomly select ONE image
                img_idxs = np.random.choice(len(self.poses), 1)[0]
            else:
                raise ValueError(f'Unknown ray_sampling_strategy: {self.ray_sampling_strategy}')
            # randomly select pixels
            image_size = self.img_wh[0] * self.img_wh[1]
            cdfs = getattr(self, 'ray_importance_cdfs', None)
            sampling_prob = float(getattr(self, 'roi_sampling_prob', 0.0)) \
                if getattr(self, 'use_roi_ray_sampling', False) else 0.0
            pix_idxs = _sample_pixels_from_importance(
                cdfs,
                img_idxs,
                self.batch_size,
                image_size,
                sampling_prob,
            )
            rays = self.rays[img_idxs, pix_idxs]
            sample = {'img_idxs': img_idxs, 'pix_idxs': pix_idxs,
                      'rgb': rays[:, :3]}
            importance_maps = getattr(self, 'ray_importance_maps', None)
            if importance_maps is not None:
                sample['ray_importance'] = importance_maps[img_idxs, pix_idxs]
            if getattr(self, 'normal_rays', None) is not None:
                sample['rgb_low'] = sample['rgb']
                sample['rgb_normal'] = self.normal_rays[img_idxs, pix_idxs, :3]
            if self.rays.shape[-1] == 4: # HDR-NeRF data
                sample['exposure'] = rays[:, 3:]
        else:
            sample = {'pose': self.poses[idx], 'img_idxs': idx}
            if len(self.rays)>0: # if ground truth available
                rays = self.rays[idx]
                sample['rgb'] = rays[:, :3]
                if getattr(self, 'normal_rays', None) is not None:
                    sample['rgb_low'] = sample['rgb']
                    sample['rgb_normal'] = self.normal_rays[idx, :, :3]
                if rays.shape[1] == 4: # HDR-NeRF data
                    sample['exposure'] = rays[0, 3] # same exposure for all rays

        return sample
