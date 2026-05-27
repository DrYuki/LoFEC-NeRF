from importlib import import_module


def _optional_import(import_fn):
    try:
        return import_fn()
    except Exception:
        return None


NeRFDataset = _optional_import(lambda: import_module('.nerf', __name__).NeRFDataset)
NSVFDataset = _optional_import(lambda: import_module('.nsvf', __name__).NSVFDataset)
ColmapDataset = _optional_import(lambda: import_module('.colmap', __name__).ColmapDataset)
NeRFPPDataset = _optional_import(lambda: import_module('.nerfpp', __name__).NeRFPPDataset)
RTMVDataset = _optional_import(lambda: import_module('.rtmv', __name__).RTMVDataset)
from .lom import LOMDataset


dataset_dict = {}
if NeRFDataset is not None:
    dataset_dict['nerf'] = NeRFDataset
if NSVFDataset is not None:
    dataset_dict['nsvf'] = NSVFDataset
if ColmapDataset is not None:
    dataset_dict['colmap'] = ColmapDataset
if NeRFPPDataset is not None:
    dataset_dict['nerfpp'] = NeRFPPDataset
if RTMVDataset is not None:
    dataset_dict['rtmv'] = RTMVDataset
dataset_dict['lom'] = LOMDataset
