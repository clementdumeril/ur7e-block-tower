"""Evaluate the pen grasp, scripted or learned: success rate, overall and per support.

python scripts/pen/evaluate.py --scripted --episodes 300 --out results/pen/scripted_noisy.json
python scripts/pen/evaluate.py --policy runs/residual --episodes 300 --video runs/residual/grasp.mp4
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ur7e_tower.checkpoints import code_version, load_run
from ur7e_tower.config import EnvConfig
from ur7e_tower.evaluation import EVAL_SEED, ScriptPolicy, run_episode
from ur7e_tower.pen.env import PenGraspEnv
from ur7e_tower.pen.scripted import ScriptedGrasp


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scripted", action="store_true", help="the scripted grasp")
    src.add_argument("--policy", type=Path, help="run folder, or a model file in one")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=EVAL_SEED, help="first seed; the next ones follow")
    ap.add_argument("--noiseless", action="store_true", help="exact pen pose, no latency")
    ap.add_argument("--noise-scale", type=float, default=1.0, help="multiplies the pose estimate error")
    ap.add_argument("--out", type=Path, help="json summary, with the environment settings")
    ap.add_argument("--video", type=Path, help="mp4 of the first --video-episodes episodes")
    ap.add_argument("--video-episodes", type=int, default=4)
    args = ap.parse_args()

    run = load_run(args.policy) if args.policy else None
    cfg = run.cfg if run else EnvConfig()
    if args.noiseless:
        cfg = cfg.noiseless()
    cfg.pos_noise *= args.noise_scale
    cfg.yaw_noise *= args.noise_scale
    render_mode = "rgb_array" if args.video else None
    env = run.make_env(cfg, render_mode) if run else PenGraspEnv(cfg, render_mode)
    policy = run.policy() if run else ScriptPolicy(ScriptedGrasp())

    frames, dropped, success = [], [], defaultdict(list)  # success per support
    for k in range(args.episodes):
        film = (lambda *_: frames.append(env.render())) if args.video and k < args.video_episodes else None
        obs, _ = env.reset(seed=args.seed + k)
        info = run_episode(env, policy, obs, film)
        success[info["support"]].append(info["is_success"])
        dropped.append(info["dropped"])

    summary = {"source": run.model.as_posix() if run else "scripted", "commit": code_version(), "seed": args.seed,
               "episodes": args.episodes, "noiseless": args.noiseless, "noise_scale": args.noise_scale,
               "success": float(np.mean(sum(success.values(), []))), "dropped": float(np.mean(dropped)),
               "per_support": {k: {"n": len(v), "success": float(np.mean(v))} for k, v in sorted(success.items())}}
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**summary, "env": asdict(cfg)}, indent=2))
    if args.video:
        import imageio.v2 as imageio

        args.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=env.metadata["render_fps"])
        print("video:", args.video)


if __name__ == "__main__":
    main()
