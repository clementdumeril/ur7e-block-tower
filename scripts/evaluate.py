"""Tower building: success of each placement, and of the full tower with the two placements chained.

python scripts/evaluate.py --scripted --episodes 200
python scripts/evaluate.py --policy runs/tower_v6 --episodes 200
python scripts/evaluate.py --policy runs/tower_sac/best --episodes 100 --blocks random --video results/tower.mp4
python scripts/evaluate.py --policy runs/tower_sac --phases --episodes 50   # from each phase of the script

A policy runs in the environment of its own config.json (ur7e_tower/checkpoints.py).
"""

import argparse
import json
from pathlib import Path

from ur7e_tower.checkpoints import code_version, load_run
from ur7e_tower.config import TowerConfig, block_sizes
from ur7e_tower.evaluation import BLOCK_SETS, EVAL_SEED, ScriptPolicy, evaluate_phases, evaluate_towers, summarize
from ur7e_tower.scripted_stack import ScriptedStack
from ur7e_tower.tower_env import TowerEnv


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scripted", action="store_true")
    src.add_argument("--policy", type=Path, help="run folder, or a model file in one")
    ap.add_argument("--episodes", type=int, default=200, help="full towers to build")
    ap.add_argument("--blocks", choices=BLOCK_SETS, default="measured")
    ap.add_argument("--block-sizes", type=float, nargs=6, metavar="M",
                    help="instead of --blocks: width and height of the base, middle and top blocks")
    ap.add_argument("--noiseless", action="store_true", help="exact block poses, no latency")
    ap.add_argument("--noise-scale", type=float, default=1.0, help="multiplies the pose estimate error")
    ap.add_argument("--no-wrist", action="store_true", help="only the first camera estimate, no wrist close-up")
    ap.add_argument("--phases", action="store_true",
                    help="end-to-end policies: --episodes from each start phase, random blocks, instead of towers")
    ap.add_argument("--seed", type=int, default=EVAL_SEED)
    ap.add_argument("--video", type=Path, help="mp4 of the first --video-episodes towers")
    ap.add_argument("--video-episodes", type=int, default=3)
    ap.add_argument("--out", type=Path, help="json summary")
    args = ap.parse_args()

    run = load_run(args.policy) if args.policy else None
    cfg = run.cfg if run else TowerConfig()
    if args.noiseless:
        cfg = cfg.noiseless()
    cfg.pos_noise *= args.noise_scale
    cfg.yaw_noise *= args.noise_scale
    cfg.wrist_pos_noise *= args.noise_scale
    cfg.wrist_yaw_noise *= args.noise_scale
    if args.no_wrist:
        cfg.wrist_camera = False
    summary = {"source": run.model.as_posix() if run else "scripted", "commit": code_version(), "seed": args.seed,
               "noiseless": args.noiseless, "noise_scale": args.noise_scale, "wrist_camera": cfg.wrist_camera}

    if args.phases:
        if run is None or not run.curriculum:
            ap.error("--phases is for policies trained with the start-state curriculum")
        summary |= {"episodes": args.episodes, "phases": evaluate_phases(cfg, run.policy(), args.episodes, args.seed)}
    else:
        render_mode = "rgb_array" if args.video else None
        env = run.make_env(cfg, render_mode) if run else TowerEnv(cfg, render_mode)
        policy = run.policy() if run else ScriptPolicy(ScriptedStack())
        sizes = block_sizes(args.block_sizes) if args.block_sizes else BLOCK_SETS[args.blocks]
        frames = []
        towers = evaluate_towers(env, policy, args.episodes, args.seed, sizes, frames,
                                 film=args.video_episodes if args.video else 0)
        summary |= {"blocks": args.block_sizes or args.blocks, **summarize(towers)}
    print(json.dumps(summary, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))
    if args.video and not args.phases:
        import imageio.v2 as imageio

        args.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=env.metadata["render_fps"])
        print("video:", args.video)


if __name__ == "__main__":
    main()
