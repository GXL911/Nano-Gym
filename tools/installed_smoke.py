"""Build/install a regular wheel and run CLI+audit outside the checkout."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import venv


def command(args, cwd):
    result = subprocess.run([str(arg) for arg in args], cwd=cwd, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {args}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def smoke(wheel=None):
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix="nano-gym-installed-") as directory:
        work = Path(directory)
        if wheel is None:
            command([sys.executable, "-m", "pip", "wheel", "--no-deps", root, "--wheel-dir", work / "wheels"], work)
            wheel, = (work / "wheels").glob("*.whl")
        venv.EnvBuilder(with_pip=True).create(work / "venv")
        binaries = work / "venv" / ("Scripts" if sys.platform == "win32" else "bin")
        python = binaries / ("python.exe" if sys.platform == "win32" else "python")
        cli = binaries / ("nano-gym.exe" if sys.platform == "win32" else "nano-gym")
        command([python, "-m", "pip", "install", "--no-deps", wheel], work)
        module_path = command([python, "-c", "import nano_gym; print(nano_gym.__file__)"], work).strip()
        assert "site-packages" in module_path and str(root) not in module_path
        output = work / "episodes.jsonl"
        for env in ("order", "weather"):
            command([cli, "run", "--environment", env, "--scenario", "repair-json", "--run-id", "installed-smoke", "--output", output], work)
        inspection = json.loads(command([python, "-m", "nano_gym", "inspect", output], work))
        report = json.loads(command([cli, "audit", output], work))
        assert len(inspection["episodes"]) == 2
        assert all(row["verification"]["reward"] == 1 for row in inspection["episodes"])
        assert all(row["status"] == "passed" for row in report["episodes"])
        return {"kind": "fresh_noneditable_wheel_smoke", "module_path": module_path,
                "environments": ["order", "weather"], "scenario": "repair-json",
                "cli_run_inspect_audit": "passed", "audit": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    print(json.dumps(smoke(args.wheel.resolve() if args.wheel else None), indent=2))
