"""Render full towers on consecutive seeds, not picked, side by side in one GIF.

python scripts/render_gif.py --scripted --out media/tower_script_measured.gif
python scripts/render_gif.py --policy runs/tower_v6 --out runs/tower_v6/towers.gif
python scripts/render_gif.py --policy runs/tower_sac/best --blocks random --out runs/tower_sac/towers_random.gif
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ur7e_tower.checkpoints import load_run
from ur7e_tower.evaluation import BLOCK_SETS, EVAL_SEED, ScriptPolicy, build_tower
from ur7e_tower.scripted_stack import ScriptedStack
from ur7e_tower.tower_env import BLOCKS, TowerEnv

GREEN, RED = (120, 230, 120), (240, 120, 120)  # label colours: tower built, failed


class WideView:
    """The whole arm, where TowerEnv.render shows only the blocks."""

    def __init__(self, env):
        self.env, self.renderer, self.cam = env, mujoco.Renderer(env.model, 480, 640), mujoco.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.45, 140, -24

    def __call__(self) -> np.ndarray:
        x, y, _ = self.env.data.xpos[self.env.bid["green"]]
        self.cam.lookat[:] = 0.5 * (x + 0.2), 0.5 * y, 0.30
        self.renderer.update_scene(self.env.data, self.cam)
        return self.renderer.render()


def play(env, policy, view, seed: int, sizes: dict, every: int) -> tuple[list, str]:
    """One full tower: a frame every `every` control steps, and the outcome ("tower" when built)."""
    frames, steps = [], 0

    def film(*_):
        nonlocal steps
        steps += 1
        if steps % every == 0:
            frames.append(view())

    tower = build_tower(env, policy, seed, sizes, film)
    frames.append(view())
    return frames, "tower" if tower["built"] else tower["outcomes"][-1]


def tile(frame: np.ndarray, scale: float, text: str = "", color=GREEN) -> np.ndarray:
    """A frame shrunk by `scale`, with a label bar at the top."""
    height, width = frame.shape[:2]
    img = Image.fromarray(frame).resize((round(width / scale), round(height / scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, img.width, 22), fill=(20, 20, 20))
    draw.text((6, 3), text, fill=color, font=ImageFont.load_default(size=16))
    return np.asarray(img)


def make_grid(runs: list, cols: int, scale: float, hold: int) -> list[np.ndarray]:
    """The episodes side by side; the shorter ones stay on their last, labelled frame."""
    n = max(len(frames) for frames, _ in runs) + hold
    clips = []
    for frames, outcome in runs:
        text, color = ("tower built", GREEN) if outcome == "tower" else (f"failed: {outcome}", RED)
        clip = [tile(f, scale) for f in frames[:-1]] + [tile(frames[-1], scale, text, color)]
        clips.append(clip + [clip[-1]] * (n - len(clip)))
    rows = [clips[i:i + cols] for i in range(0, len(clips), cols)]
    return [np.vstack([np.hstack([clip[k] for clip in row]) for row in rows]) for k in range(n)]


def save_gif(path: Path, grid: list[np.ndarray], fps: int, colors):
    """One palette for every frame, so nothing flickers: from a few spread frames, plus swatches of `colors`,
    which cover too few pixels to survive the median cut."""
    width = grid[0].shape[1]
    swatches = [np.full((40, width, 3), np.clip(np.asarray(c) * k, 0, 255), np.uint8)
                for c in colors for k in (0.35, 0.55, 0.75, 1.0)]
    sample = np.concatenate([*grid[::max(1, len(grid) // 6)], *swatches])
    palette = Image.fromarray(sample).quantize(128, Image.Quantize.MEDIANCUT)
    frames = [Image.fromarray(g).quantize(palette=palette, dither=Image.Dither.NONE) for g in grid]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0, optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scripted", action="store_true", help="the scripted stack")
    src.add_argument("--policy", type=Path, help="run folder, or a model file in one")
    ap.add_argument("--out", type=Path, required=True, help="gif file")
    ap.add_argument("--blocks", choices=BLOCK_SETS, default="measured", help="block sizes")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--seed", type=int, default=EVAL_SEED, help="first seed; the next ones follow")
    ap.add_argument("--every", type=int, default=2, help="keep one frame every this many control steps")
    ap.add_argument("--scale", type=float, default=1.6, help="shrink each 640x480 view by this factor")
    ap.add_argument("--hold", type=int, default=15, help="frames to hold the end before the GIF loops")
    args = ap.parse_args()

    run = load_run(args.policy) if args.policy else None
    env = run.make_env() if run else TowerEnv()
    policy = run.policy() if run else ScriptPolicy(ScriptedStack())
    view = WideView(env)
    sizes = BLOCK_SETS[args.blocks]
    rng = np.random.default_rng(args.seed)

    runs = []
    for seed in range(args.seed, args.seed + args.rows * args.cols):
        frames, outcome = play(env, policy, view, seed, sizes(rng) if callable(sizes) else sizes, args.every)
        runs.append((frames, outcome))
        print(f"seed {seed}: {outcome}, {len(frames)} frames", flush=True)

    grid = make_grid(runs, args.cols, args.scale, args.hold)
    block_colors = [env.model.geom_rgba[env.gid[b]][:3] * 255 for b in BLOCKS]
    save_gif(args.out, grid, round(1 / (env.cfg.control_dt * args.every)), [*block_colors, GREEN, RED])
    built = sum(outcome == "tower" for _, outcome in runs)
    print(f"{args.out}: {built}/{len(runs)} towers, {len(grid)} frames, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
