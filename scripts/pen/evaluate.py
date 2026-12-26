"""Success rate of the scripted grasp or of a trained policy, per support type.

python scripts/pen/evaluate.py --scripted --episodes 200
python scripts/pen/evaluate.py --policy runs/residual --episodes 200 --video results/grasp.mp4
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ur7e_tower.checkpoints import code_version, load_run
from ur7e_tower.config import EnvConfig
from ur7e_tower.evaluation import EVAL_SEED, ScriptPolicy, run_episode
from ur7e_tower.pen.env import PenGraspEnv
from ur7e_tower.pen.scripted import ScriptedGrasp


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scripted", action="store_true")
    src.add_argument("--policy", type=Path, help="run folder, or a model file in one")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--noiseless", action="store_true", help="exact pen pose, no latency")
    ap.add_argument("--noise-scale", type=float, default=1.0, help="multiplies the pose estimate error")
    ap.add_argument("--seed", type=int, default=EVAL_SEED)
    ap.add_argument("--video", type=Path, help="mp4 of the first --video-episodes episodes")
    ap.add_argument("--video-episodes", type=int, default=4)
    ap.add_argument("--out", type=Path, help="json summary")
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

    results = defaultdict(list)
    frames = []
    for ep in range(args.episodes):
        film = args.video and ep < args.video_episodes
        obs, _ = env.reset(seed=args.seed + ep)
        info = run_episode(env, policy, obs, (lambda *_: frames.append(env.render())) if film else None)
        results[info["support"]].append((info["is_success"], info["dropped"], env.t))

    summary = {"source": run.model.as_posix() if run else "scripted", "commit": code_version(),
               "episodes": args.episodes, "noiseless": args.noiseless, "noise_scale": args.noise_scale}
    allres = [r for v in results.values() for r in v]
    summary["success"] = float(np.mean([r[0] for r in allres]))
    summary["dropped"] = float(np.mean([r[1] for r in allres]))
    summary["per_support"] = {k: {"n": len(v), "success": float(np.mean([r[0] for r in v]))}
                              for k, v in sorted(results.items())}
    print(json.dumps(summary, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))
    if args.video:
        import imageio.v2 as imageio

        args.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=env.metadata["render_fps"])
        print("video:", args.video)


if __name__ == "__main__":
    main()
