"""Grasp the pen (scripted or learned), turn it tip-down, draw a signature and score it.

python scripts/pen/draw_signature.py --video results/pen/signature.mp4
python scripts/pen/draw_signature.py --policy runs/residual --strokes examples/my_signature.json --out runs/mine
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ur7e_tower.checkpoints import load_run
from ur7e_tower.evaluation import ScriptPolicy, run_episode
from ur7e_tower.pen.draw import Drawer
from ur7e_tower.pen.env import PenGraspEnv
from ur7e_tower.pen.scripted import ScriptedGrasp
from ur7e_tower.pen.signature import compare, fit_to_box, load_strokes, to_page


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--policy", type=Path, help="run folder, or a model file in one; without it, the scripted grasp")
    ap.add_argument("--strokes", type=Path, default=Path("examples/signature_demo.json"),
                    help="from capture_signature.py")
    ap.add_argument("--width", type=float, default=0.08, help="signature width on paper, m")
    ap.add_argument("--paper", type=float, nargs=2, default=(0.42, -0.27), help="signature center x y, m")
    ap.add_argument("--force", type=float, default=1.5, help="pen force, N")
    ap.add_argument("--speed", type=float, default=0.03, help="drawing speed, m/s")
    ap.add_argument("--grip-force", type=float, default=40.0, help="gripper force while drawing, N")
    ap.add_argument("--pad-torsion", type=float, default=0.03, help="torsional friction of the pads, m")
    ap.add_argument("--noslip", type=int, default=10, help="MuJoCo noslip iterations while drawing")
    ap.add_argument("--seed", type=int, default=0, help="of the first grasp")
    ap.add_argument("--out", type=Path, default=Path("results/pen/signature"), help="writes <out>.json and <out>.png")
    ap.add_argument("--video", type=Path, help="mp4 file")
    return ap.parse_args()


def grasp(env, policy, seed: int, on_step, max_tries: int = 10) -> int:
    """Tries consecutive seeds until the pen is lifted; returns the number of tries."""
    for attempt in range(max_tries):
        obs, _ = env.reset(seed=seed + attempt)
        if run_episode(env, policy, obs, on_step)["is_success"]:
            return attempt + 1
    raise RuntimeError(f"no successful grasp in {max_tries} tries")


def prepare_drawing(env, args):
    """Contact settings for drawing, once the pen is in hand."""
    env.clear_supports()
    # Ballpoint on paper slides more easily than the rubber-like default.
    env.model.geom_friction[env.gid["pen"], 0] = 0.3
    env.model.geom_friction[env.gid["table"], 0] = 0.3
    # A firmer grip (the Hand-E goes up to 185 N) and grooved pads, so the pen does not pivot under the paper drag.
    env.model.actuator_forcerange[env.grip_act] = (-args.grip_force, args.grip_force)
    for pad in ("pad_left", "pad_right"):
        env.model.geom_friction[env.gid[pad], 1] = args.pad_torsion
    # MuJoCo friction is slightly elastic and lets a held pen creep under sustained drag; noslip removes it.
    env.model.opt.noslip_iterations = args.noslip
    for _ in range(4):
        env.servo(env.data.site_xpos[env.tcp_sid].copy(), env.data.site_xmat[env.tcp_sid].reshape(3, 3).copy(), -1.0)
    env.view_center = np.asarray(args.paper)


def plot(path: str, reference, ink, paper, score: dict):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for stroke in reference:
        page = to_page(stroke, paper) * 1e3
        ax.plot(page[:, 0], page[:, 1], color="0.75", lw=6, solid_capstyle="round", zorder=1)
    title = "no ink"
    if len(ink):
        page = to_page(ink, paper) * 1e3
        ax.scatter(page[:, 0], page[:, 1], s=4, color="#1f4fbf", zorder=2)
        title = (f"reference (grey) vs ink (blue): mean error {score['mean_error_mm']:.2f} mm, "
                 f"coverage {score['coverage']:.0%}")
    ax.set(aspect="equal", xlabel="mm", ylabel="mm", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("figure:", path)


def main():
    args = parse()
    render_mode = "rgb_array" if args.video else None
    run = load_run(args.policy) if args.policy else None
    env = run.make_env(render_mode=render_mode) if run else PenGraspEnv(render_mode=render_mode)
    policy = run.policy() if run else ScriptPolicy(ScriptedGrasp())
    frames = []
    film = (lambda *_: frames.append(env.render())) if args.video else None

    tries = grasp(env, policy, args.seed, film)
    prepare_drawing(env, args)
    reference = fit_to_box(load_strokes(args.strokes), args.width, args.paper)
    drawing = Drawer(env, force=args.force, speed=args.speed, on_step=film).run(reference)

    score = {**compare(drawing["ink"], reference), "grasp_tries": tries,
             "mean_force_N": float(drawing["forces"].mean()) if len(drawing["forces"]) else None,
             "protective_stop": drawing["stopped"]}
    print(json.dumps(score, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.json").write_text(json.dumps(score, indent=2))
    plot(f"{args.out}.png", reference, drawing["ink"], args.paper, score)
    if args.video:
        import imageio.v2 as imageio

        args.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=env.metadata["render_fps"])
        print("video:", args.video)


if __name__ == "__main__":
    main()
