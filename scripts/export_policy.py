"""Export a PPO policy and its observation statistics to plain numpy arrays, for the real arm.

python scripts/export_policy.py runs/tower_v6

The lab computer (ROS 2 Humble, numpy 1.x) then needs neither torch nor Stable-Baselines3, and unpickles nothing.
ros2/tower_ros reads the result.
"""

import argparse
from pathlib import Path

from ur7e_tower.checkpoints import export_numpy, load_run


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="run folder with final_model.zip, vecnormalize.pkl and config.json")
    ap.add_argument("--out", type=Path, help="default: policy.npz in the run folder")
    args = ap.parse_args()
    run = load_run(args.run)
    if run.algo != "ppo" or run.model.suffix != ".zip":
        raise SystemExit(f"{run.model} is not a PPO model zip")
    export_numpy(run, args.out or run.folder / "policy.npz")


if __name__ == "__main__":
    main()
