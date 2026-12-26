"""Evaluate tower building: success of each placement, and of the full tower with the two placements chained.

python scripts/evaluate.py --scripted --episodes 200
python scripts/evaluate.py --policy runs/tower_v6 --episodes 200 --out runs/tower_v6.json
python scripts/evaluate.py --policy runs/tower_sac/best --episodes 100 --blocks random --video runs/tower.mp4
python scripts/evaluate.py --policy runs/tower_sac --phases --episodes 50

A policy runs in the environment of its own config.json (ur7e_tower/checkpoints.py), with the start positions of the
benchmark: half of the episodes start over the tower.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ur7e_tower.checkpoints import code_version, load_run
from ur7e_tower.config import TowerConfig, block_sizes
from ur7e_tower.evaluation import BLOCK_SETS, EVAL_SEED, ScriptPolicy, evaluate_phases, evaluate_towers, summarize
from ur7e_tower.scripted_stack import ScriptedStack
from ur7e_tower.tower_env import TowerEnv


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scripted", action="store_true", help="the scripted stack")
    src.add_argument("--policy", type=Path, help="run folder, or a model file in one")
    ap.add_argument("--episodes", type=int, default=200, help="full towers to build")
    ap.add_argument("--seed", type=int, default=EVAL_SEED, help="first seed; the next ones follow")
    ap.add_argument("--blocks", choices=BLOCK_SETS, default="measured", help="block sizes")
    ap.add_argument("--block-sizes", type=float, nargs=6, metavar="M",
                    help="instead of --blocks: width and height of the base, middle and top blocks")
    ap.add_argument("--phases", action="store_true",
                    help="curriculum policies: --episodes from each start phase, random blocks, instead of towers")
    ap.add_argument("--noiseless", action="store_true", help="exact block poses, no latency")
    ap.add_argument("--noise-scale", type=float, default=1.0, help="multiplies the pose estimate error")
    ap.add_argument("--no-wrist", action="store_true", help="only the first camera estimate, no wrist close-up")
    ap.add_argument("--out", type=Path, help="json summary, with the environment settings")
    ap.add_argument("--video", type=Path, help="mp4 of the first --video-episodes towers")
    ap.add_argument("--video-episodes", type=int, default=3)
    args = ap.parse_args()
    if args.phases and (args.scripted or args.video):
        ap.error("--phases needs --policy and has no --video")
    return args


def eval_config(args, cfg: TowerConfig) -> TowerConfig:
    """The config of the run with the start positions of the benchmark, the same for every policy."""
    cfg.start_over_target = TowerConfig.start_over_target
    if args.noiseless:
        cfg = cfg.noiseless()
    for name in ("pos_noise", "yaw_noise", "wrist_pos_noise", "wrist_yaw_noise"):
        setattr(cfg, name, getattr(cfg, name) * args.noise_scale)
    if args.no_wrist:
        cfg.wrist_camera = False
    return cfg


def save_video(path: Path, frames: list, fps: int):
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps)
    print("video:", path)


def main():
    args = parse()
    run = load_run(args.policy) if args.policy else None
    cfg = eval_config(args, run.cfg if run else TowerConfig())
    settings = asdict(cfg)  # before the block sizes of each tower are written to it
    summary = {"source": run.model.as_posix() if run else "scripted", "commit": code_version(), "seed": args.seed,
               "noiseless": args.noiseless, "noise_scale": args.noise_scale, "wrist_camera": cfg.wrist_camera}

    if args.phases:
        if not run.curriculum:
            raise SystemExit("--phases is for policies trained with the start-state curriculum")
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
        if args.video:
            save_video(args.video, frames, env.metadata["render_fps"])
    print(json.dumps(summary, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**summary, "env": settings}, indent=2))


if __name__ == "__main__":
    main()
