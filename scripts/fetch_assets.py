"""Download the UR5e model of MuJoCo Menagerie (BSD-3) into assets/. It is not redistributed here.

python scripts/fetch_assets.py
"""

import argparse
import subprocess
from pathlib import Path

URL = "https://github.com/google-deepmind/mujoco_menagerie"
COMMIT = "b0655057a9df2abe39ea7fc989914ba6f248301c"  # the version used for the results
MODEL = "universal_robots_ur5e"
DEST = Path(__file__).resolve().parents[1] / "assets" / "mujoco_menagerie"


def git(*args):
    subprocess.run(["git", *args], cwd=DEST, check=True)


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    if (DEST / MODEL / "ur5e.xml").exists():
        print("already there:", DEST / MODEL)
        return
    DEST.mkdir(parents=True, exist_ok=True)
    if not (DEST / ".git").exists():  # an interrupted download can be run again
        git("init", "-q")
        git("remote", "add", "origin", URL)
    git("sparse-checkout", "set", MODEL)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
    git("checkout", "-q", COMMIT)  # downloads the files of this one model
    print("done:", DEST / MODEL)


if __name__ == "__main__":
    main()
