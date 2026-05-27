import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.base import BaseDataset
from datasets.lom import build_lom_roi_importance_maps
from training_utils import compute_l_rec_with_ray_weights, roi_ray_weights_from_batch


def _make_rays(num_images=2, h=4, w=4):
    rays = torch.zeros(num_images, h * w, 3)
    rays[:, :, :] = 0.05
    rays[0, 5] = torch.tensor([1.0, 0.0, 0.0])
    rays[1, 10] = torch.tensor([0.0, 1.0, 0.0])
    return rays


def test_lom_roi_importance_maps_are_positive_and_normalized():
    rays = _make_rays()
    maps, cdfs = build_lom_roi_importance_maps(
        rays,
        img_wh=(4, 4),
        foreground_weight=2.0,
        edge_weight=2.0,
        weight_min=0.25,
        weight_max=4.0,
    )
    assert maps.shape == (2, 16)
    assert cdfs.shape == (2, 16)
    assert torch.isfinite(maps).all()
    assert maps.min() > 0
    assert torch.allclose(maps.mean(dim=1), torch.ones(2), atol=1e-5)
    assert abs(float(cdfs[:, -1].min()) - 1.0) < 1e-6


def test_base_dataset_returns_ray_importance_for_train_batch():
    dataset = BaseDataset(root_dir="unused", split="train")
    dataset.rays = _make_rays()
    dataset.poses = torch.zeros(2, 3, 4)
    dataset.img_wh = (4, 4)
    dataset.batch_size = 32
    dataset.ray_sampling_strategy = "all_images"
    dataset.use_roi_ray_sampling = True
    dataset.roi_sampling_prob = 1.0
    dataset.ray_importance_maps, dataset.ray_importance_cdfs = build_lom_roi_importance_maps(
        dataset.rays,
        dataset.img_wh,
    )
    sample = dataset[0]
    assert sample["rgb"].shape == (32, 3)
    assert sample["ray_importance"].shape == (32,)
    assert torch.isfinite(sample["ray_importance"]).all()


def test_roi_weighted_l_rec_uses_results_rgb_and_normalized_weights():
    results = {"rgb": torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])}
    batch = {
        "rgb": torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        "ray_importance": torch.tensor([2.0, 0.5]),
    }
    weights = roi_ray_weights_from_batch(batch, enabled=True)
    loss = compute_l_rec_with_ray_weights(results, batch, weights)
    assert torch.isfinite(loss)
    assert loss > 0.5
    assert torch.allclose(weights.mean(), torch.ones(()), atol=1e-6)


if __name__ == "__main__":
    test_lom_roi_importance_maps_are_positive_and_normalized()
    test_base_dataset_returns_ray_importance_for_train_batch()
    test_roi_weighted_l_rec_uses_results_rgb_and_normalized_weights()
    print("roi importance training tests passed")
