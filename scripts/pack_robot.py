"""Package exactly the two files needed on the robot, without connecting to it."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
ROBOT_FILES = ("mars_mission.py", "straight_pick_demo.py")


def build(destination: Path) -> None:
    files = {name: (ROOT / "src" / name).read_bytes() for name in ROBOT_FILES}
    for name, data in files.items():
        compile(data, name, "exec")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as out:
        for name, data in files.items():
            out.writestr(name, data)
    with ZipFile(destination) as archive:
        if archive.namelist() != list(ROBOT_FILES) or any(
            archive.read(name) != data for name, data in files.items()
        ):
            raise RuntimeError("The deployment package differs from the checked source files.")


if __name__ == "__main__":
    target = ROOT / "build" / "robot.zip"
    build(target)
    print(f"Created {target} ({', '.join(ROBOT_FILES)})")
