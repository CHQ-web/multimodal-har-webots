"""PyCharm entry point for the partial-sitting experiment with D-v2 and H."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    python = ROOT / '.venv/Scripts/python.exe'
    pose_python = ROOT / '.venv-pose/Scripts/python.exe'
    for interpreter in (python, pose_python):
        if not interpreter.is_file():
            raise FileNotFoundError(interpreter)
    stages = [
        (python, 'capture_partial_sitting.py', '--capture'),
        (python, 'prepare_masked_recovery.py', 'tracking'),
        (pose_python, 'prepare_masked_recovery.py', 'pose'),
        (python, 'masked_recovery_windows.py'),
        (python, 'train_masked_recovery.py'),
        (python, 'evaluate_masked_recovery.py'),
    ]
    for interpreter, script, *args in stages:
        print(f'Running {script} {" ".join(args)}', flush=True)
        subprocess.run([str(interpreter), '-u', script, *args], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
