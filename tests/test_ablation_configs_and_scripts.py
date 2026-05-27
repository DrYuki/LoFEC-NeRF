import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / 'configs' / 'ablation'
SCRIPT_DIR = PROJECT_ROOT / 'scripts'

REQUIRED_CONFIGS = [
    'baseline_ngp',
    'phi_ngp',
    'sampling_ngp',
    'full_method',
    'normal_light_eval',
]

REQUIRED_KEYS = [
    '_description',
    'use_phi',
    'use_phi_transmittance',
    'phi_min',
    'phi0',
    'render_mode',
    'use_contrib_sampling',
    'contrib_mode',
    'contrib_threshold',
    'contrib_warmup_steps',
    'contrib_min_keep',
    'contrib_weight_eps',
    'use_L_con',
    'use_L_smooth',
    'use_L_stab',
    'lambda_con',
    'lambda_smooth',
    'lambda_stab',
]


def _load_config(name):
    with open(CONFIG_DIR / f'{name}.json', 'r') as f:
        return json.load(f)


def test_all_json_configs_parse_and_have_keys():
    for name in REQUIRED_CONFIGS:
        cfg = _load_config(name)
        missing = [key for key in REQUIRED_KEYS if key not in cfg]
        assert not missing, f'{name} missing keys: {missing}'


def test_baseline_and_full_method_switches():
    baseline = _load_config('baseline_ngp')
    full = _load_config('full_method')
    assert baseline['use_phi'] is False
    assert baseline['use_contrib_sampling'] is False
    assert baseline['render_mode'] == 'baseline'
    assert full['use_phi'] is True
    assert full['use_contrib_sampling'] is True
    assert full['use_phi_transmittance'] is True


def test_shell_scripts_exist_and_are_executable():
    for name in ('train_lom_all.sh', 'eval_lom_all.sh', 'ablation_lom.sh'):
        path = SCRIPT_DIR / name
        assert path.exists()
        assert os.access(path, os.X_OK)


def test_export_tables_outputs_csv_and_markdown_without_fake_missing_metrics():
    tmp = tempfile.mkdtemp()
    try:
        tmp_path = Path(tmp)
        result_path = tmp_path / 'result.json'
        missing_path = tmp_path / 'missing.json'
        output_dir = tmp_path / 'tables'
        result = {
            'scene': 'Buu',
            'method': 'full_method',
            'seed': 0,
            'render_mode': 'low_light',
            'PSNR': 21.5,
            'SSIM': 0.81,
            'LPIPS': 0.22,
            'train_time': 12.3,
            'render_time': 1.2,
            'gpu_memory': 4096,
            'active_sample_ratio': 0.7,
            'skipped_sample_ratio': 0.3,
        }
        result_path.write_text(json.dumps(result))

        cmd = [
            sys.executable,
            str(SCRIPT_DIR / 'export_tables.py'),
            '--inputs',
            str(result_path),
            str(missing_path),
            '--output_dir',
            str(output_dir),
        ]
        subprocess.run(cmd, check=True)

        per_scene = output_dir / 'per_scene_results.csv'
        summary = output_dir / 'summary_mean_std.csv'
        markdown = output_dir / 'table_markdown.md'
        assert per_scene.exists()
        assert summary.exists()
        assert markdown.exists()

        with open(per_scene, newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        ok_row = next(row for row in rows if row['status'] == 'ok')
        missing_row = next(row for row in rows if row['status'] == 'missing')
        assert ok_row['PSNR'] == '21.5'
        assert missing_row['PSNR'] == ''
        assert missing_row['SSIM'] == ''
        assert missing_row['LPIPS'] == ''
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    tests = [
        test_all_json_configs_parse_and_have_keys,
        test_baseline_and_full_method_switches,
        test_shell_scripts_exist_and_are_executable,
        test_export_tables_outputs_csv_and_markdown_without_fake_missing_metrics,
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
    print("ablation config and script tests passed")
