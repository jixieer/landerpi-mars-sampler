"""Run the project's offline checks without ROS, a display or a robot."""

import argparse
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Skip the full 2.5D simulation.")
    args = parser.parse_args()
    try:
        import numpy
    except ImportError:
        print("Install the offline dependencies: python -m pip install -r requirements.txt", file=sys.stderr)
        return 1
    print(f"{platform.system()} / Python {platform.python_version()} / NumPy {numpy.__version__}", flush=True)

    # Compile in memory. Some modules are only importable on the ROS 2 image.
    for directory in ("src", "tests", "tools", "scripts"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            compile(path.read_bytes(), str(path.relative_to(ROOT)), "exec")
    print("Python syntax OK", flush=True)

    steps = [
        ["-m", "unittest", "discover", "-s", "tests", "-v"],
        ["src/mars_mission.py", "--self-test"],
    ]
    if not args.quick:
        steps.append(["src/mars_sim_viz.py", "--test"])
    for step in steps:
        print("\n> python " + " ".join(step), flush=True)
        # -E prevents PYTHONOPTIMIZE from suppressing the built-in assertions.
        result = subprocess.run([sys.executable, "-E", "-B", "-u", "-X", "utf8", *step], cwd=ROOT)
        if result.returncode:
            return result.returncode
    print("\nOffline checks passed" + (" (simulation skipped)" if args.quick else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
