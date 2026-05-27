import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / 'scripts'


def test_scripts_exist():
    for name in ('check_cuda_env.py', 'build_vren.sh', 'run_cuda_validation.sh'):
        assert (SCRIPTS / name).exists()


def test_check_cuda_env_writes_truthful_blocked_or_ok_report():
    tmp = tempfile.mkdtemp()
    try:
        output = Path(tmp) / 'check_cuda_env.json'
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / 'check_cuda_env.py'), '--output', str(output)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        assert output.exists()
        report = json.loads(output.read_text())
        assert report['status'] in ('ok', 'environment_blocked')
        if report['status'] == 'ok':
            assert proc.returncode == 0
            assert report['reason'] is None
            assert report['torch']['cuda_available'] is True
            assert report['tinycudann']['available'] is True
            assert report['vren']['available'] is True
            assert report['VolumeRenderer']['callable'] is True
        else:
            assert proc.returncode != 0
            assert report['reason']
            blockers = [
                report['torch']['cuda_available'] is False,
                report['tinycudann']['available'] is False,
                report['vren']['available'] is False,
                report['VolumeRenderer']['callable'] is False,
                report['models_csrc']['has_compiled_artifact'] is False,
                report['nvcc']['available'] is False,
            ]
            assert any(blockers)
    finally:
        shutil.rmtree(tmp)


def test_build_and_validation_scripts_parse_with_bash():
    for name in ('build_vren.sh', 'run_cuda_validation.sh'):
        proc = subprocess.run(
            ['bash', '-n', str(SCRIPTS / name)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


if __name__ == "__main__":
    tests = [
        test_scripts_exist,
        test_check_cuda_env_writes_truthful_blocked_or_ok_report,
        test_build_and_validation_scripts_parse_with_bash,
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
    print("CUDA environment script tests passed")
