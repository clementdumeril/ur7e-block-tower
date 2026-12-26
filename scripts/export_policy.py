"""Export a PPO policy and its VecNormalize statistics to plain numpy arrays for the real arm.

The lab machine (ROS 2 Humble, numpy 1.x) then needs neither torch nor stable-baselines3, and does not have
to unpickle files written with numpy 2. tower_ros.policy.NumpyPolicy reads the result.

python scripts/export_policy.py runs/tower_v6
"""

import argparse
from pathlib import Path

from ur7e_tower.checkpoints import export_numpy, load_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="run folder with final_model.zip, vecnormalize.pkl and config.json")
    ap.add_argument("--out", type=Path, help="default: policy.npz in the run folder")
    args = ap.parse_args()
    run = load_run(args.run)
    export_numpy(run, args.out or run.folder / "policy.npz")


if __name__ == "__main__":
    main()
