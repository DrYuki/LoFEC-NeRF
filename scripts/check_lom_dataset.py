import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.lom import (  # noqa: E402
    LOM_SCENES,
    get_or_create_lom_split,
    load_lom_metadata,
    resolve_lom_image_path,
    resolve_lom_scene_dir,
)


def check_scene(root_dir, scene, split_seed):
    scene_dir = resolve_lom_scene_dir(root_dir, scene)
    low_dir = scene_dir / 'low'
    if not low_dir.exists():
        raise FileNotFoundError(f'missing low image directory: {low_dir}')

    meta, frames = load_lom_metadata(scene_dir)
    if not frames:
        raise ValueError(f'no frames found for scene {scene}')

    for frame in frames:
        resolve_lom_image_path(scene_dir, frame['file_path'], 'low')

    split, split_path = get_or_create_lom_split(scene_dir, frames, split_seed)
    return {
        'scene': scene,
        'scene_dir': scene_dir,
        'transforms': meta.get('source_transform_files', ['transforms.json']),
        'low_images': len(frames),
        'split_path': split_path,
        'train': len(split['train']),
        'val': len(split['val']),
        'test': len(split['test']),
    }


def main():
    parser = argparse.ArgumentParser(description='Check LOM dataset layout and fixed split generation.')
    parser.add_argument('root_dir', type=str, help='LOM root containing scenes, or a single-scene root')
    parser.add_argument('--scenes', nargs='*', default=list(LOM_SCENES),
                        help='scene names to check')
    parser.add_argument('--split_seed', type=int, default=0,
                        help='fixed split seed')
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    had_error = False
    for scene in args.scenes:
        try:
            info = check_scene(root_dir, scene, args.split_seed)
            print(
                f"{info['scene']}: low={info['low_images']} "
                f"train={info['train']} val={info['val']} test={info['test']} "
                f"split={info['split_path']}"
            )
        except Exception as exc:
            had_error = True
            print(f'{scene}: ERROR {exc}', file=sys.stderr)

    if had_error:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
