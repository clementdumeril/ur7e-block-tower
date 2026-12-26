"""Environment settings, block sizes, and the --config files of the training scripts.

Units are m, rad, s, kg and N. A (low, high) pair is a range drawn from uniformly at every reset. Positions are in
the world frame: the table top is z = 0 and the robot base stands above the origin.
"""

import argparse
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np


@dataclass
class EnvConfig:
    """Pen task (ur7e_tower/pen/env.py)."""

    control_dt: float = 0.05
    sim_dt: float = 0.002
    episode_steps: int = 160

    # One action moves the TCP target by at most max_dpos per axis and turns it by at most max_dyaw.
    max_dpos: float = 0.015
    max_dyaw: float = 0.15
    target_lo: tuple = (0.25, -0.35, 0.03)
    target_hi: tuple = (0.75, 0.35, 0.45)

    pen_xy_lo: tuple = (0.40, -0.15)
    pen_xy_hi: tuple = (0.58, 0.15)
    pen_radius: tuple = (0.0035, 0.0060)
    pen_length: tuple = (0.12, 0.16)
    pen_mass: tuple = (0.006, 0.025)

    support_probs: dict = field(default_factory=lambda: {"post": 0.45, "bridge": 0.35, "bottle": 0.20})
    support_height: tuple = (0.04, 0.12)
    post_width: tuple = (0.020, 0.030)
    post_depth: tuple = (0.020, 0.050)
    bridge_half_span: tuple = (0.035, 0.050)
    bottle_radius: tuple = (0.030, 0.045)
    finger_clearance: float = 0.012  # between the post and the inner edge of the fingers

    start_above: tuple = (0.10, 0.20)  # TCP start height over the pen
    start_xy_spread: float = 0.10

    # Standard deviation of the camera estimate's error, drawn once per episode.
    pos_noise: float = 0.003
    yaw_noise: float = float(np.deg2rad(4.0))
    size_noise: float = 0.0005

    grip_force: tuple = (8.0, 20.0)
    pen_friction: tuple = (0.4, 1.0)
    pad_friction: tuple = (0.6, 1.2)
    latency_prob: float = 0.3  # share of episodes where actions arrive one step late

    stop_force: float = 25.0  # contact force that triggers a protective stop

    lift_height: float = 0.08
    hold_steps: int = 3

    def noiseless(self) -> "EnvConfig":
        """A copy with exact estimates and no latency."""
        return replace(self, pos_noise=0.0, yaw_noise=0.0, size_noise=0.0, latency_prob=0.0)


@dataclass
class TowerConfig:
    """Tower task (ur7e_tower/tower_env.py)."""

    control_dt: float = 0.05
    sim_dt: float = 0.002
    episode_steps: int = 160

    # One action moves the TCP target by at most max_dpos per axis and turns it by at most max_dyaw.
    max_dpos: float = 0.015
    max_dyaw: float = 0.15
    target_lo: tuple = (0.25, -0.35, 0.02)
    target_hi: tuple = (0.75, 0.35, 0.45)

    # Blocks, bottom to top: (width, height) with a square footprint. These defaults were estimated from a photo;
    # MEASURED_BLOCKS below are the real ones. The base is as wide as the 50 mm Hand-E stroke, so it never moves.
    base_size: tuple = (0.050, 0.050)
    mid_size: tuple = (0.040, 0.050)
    top_size: tuple = (0.035, 0.040)
    size_jitter: float = 0.003
    block_mass: tuple = (0.015, 0.060)
    block_friction: tuple = (0.4, 0.9)

    # Where the blocks stand on the table, and the least distance between two centers.
    xy_lo: tuple = (0.38, -0.18)
    xy_hi: tuple = (0.60, 0.18)
    min_gap: float = 0.10

    # Stage 0 puts the middle block on the base, stage 1 the top block on the middle one. In stage 1 the
    # middle block starts where an imperfect first placement would have left it.
    stage_probs: tuple = (0.5, 0.5)
    stack_offset: float = 0.004  # largest offset
    stack_yaw: float = float(np.deg2rad(5.0))  # standard deviation

    # Start of the TCP: around the held block, start_above over the tallest block...
    start_above: tuple = (0.08, 0.16)
    start_xy_spread: float = 0.10
    # ... or, with this probability, over the target, where the arm is when stage 1 follows its own stage 0.
    start_over_target: float = 0.5
    start_over_target_above: tuple = (0.02, 0.16)

    # Grasp height: the fingertips stay this far above the bottom of the block...
    finger_above_bottom: float = 0.015
    # ... or higher, so that the palm stays this far above the top of a block taller than the fingers (None: off).
    palm_above_top: float | None = 0.012

    # First camera estimate, drawn once per block and stage: standard deviations.
    pos_noise: float = 0.003
    yaw_noise: float = float(np.deg2rad(4.0))
    size_noise: float = 0.0005
    force_noise: float = 0.3
    # Wrist camera: a closer estimate that replaces the first one when the TCP comes within wrist_radius of it
    # horizontally and at most wrist_max_height above it. Also drawn once per block and stage.
    wrist_camera: bool = True
    wrist_radius: float = 0.01
    wrist_max_height: float = 0.25
    wrist_pos_noise: float = 0.001
    wrist_yaw_noise: float = float(np.deg2rad(1.5))

    # obs[27], one of: the carry flag (tower_env.carry_latch), the elapsed fraction of the episode, or 0.
    # Without the flag, the open gripper over the tower looks the same before the pick and after the placement.
    # The clock is off because a policy can time its actions on it instead of looking at the block.
    time_in_obs: bool = False
    carry_in_obs: bool = True

    grip_force: tuple = (10.0, 20.0)
    pad_friction: tuple = (0.6, 1.2)
    latency_prob: float = 0.3  # share of episodes where actions arrive one step late

    stop_force: float = 25.0  # contact force that triggers a protective stop
    noslip_iterations: int = 5  # MuJoCo solver passes against slow slip in the grasp

    # Success: placed within these tolerances, released and cleared by clear_height, for hold_steps steps.
    place_tol: float = 0.008
    place_yaw_tol: float = float(np.deg2rad(10.0))
    clear_height: float = 0.01
    hold_steps: int = 3

    # Reward: the discount in the shaping term, equal to the learner's gamma, and the cost of running out of time.
    # The defaults are those of the residual policies. The end-to-end scripts set both: with a short horizon and a
    # free timeout, hovering until the end is worth as much as trying a grasp.
    shaping_gamma: float = 0.98
    timeout_penalty: float = 0.0

    def noiseless(self) -> "TowerConfig":
        """A copy with exact estimates and no latency."""
        return replace(self, pos_noise=0.0, yaw_noise=0.0, size_noise=0.0, force_noise=0.0, wrist_pos_noise=0.0,
                       wrist_yaw_noise=0.0, latency_prob=0.0)


# The lab blocks as measured: (width, height).
MEASURED_BLOCKS = {"base_size": (0.05, 0.05), "mid_size": (0.04, 0.08), "top_size": (0.035, 0.03)}


def random_blocks(rng: np.random.Generator) -> dict:
    """TowerConfig sizes for one random tower: the held blocks stay within the 50 mm Hand-E stroke."""
    return {"base_size": (rng.uniform(0.040, 0.060), rng.uniform(0.025, 0.080)),
            "mid_size": (rng.uniform(0.025, 0.044), rng.uniform(0.025, 0.080)),
            "top_size": (rng.uniform(0.025, 0.044), rng.uniform(0.025, 0.060))}


def block_sizes(values) -> dict:
    """TowerConfig sizes from six numbers: width and height of the base, middle and top blocks."""
    return {"base_size": tuple(values[0:2]), "mid_size": tuple(values[2:4]), "top_size": tuple(values[4:6])}


def from_dict(cls: type, values: dict):
    """A config from JSON or YAML values, where tuples come back as lists. Unknown fields raise TypeError."""
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})


def parse_args(ap: argparse.ArgumentParser) -> argparse.Namespace:
    """Command line on top of an optional --config YAML file with two blocks: `train`, the script's own flags,
    and `env`, config fields (returned as args.env)."""
    ap.add_argument("--config", type=Path, help="yaml file, see configs/; flags override it")
    path = ap.parse_known_args()[0].config
    doc = {}
    if path:
        import yaml

        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        train = doc.get("train", {})
        unknown = (set(doc) - {"train", "env"}) | (set(train) - {a.dest for a in ap._actions})
        if unknown:
            ap.error(f"unknown keys in {path}: {', '.join(sorted(unknown))}")
        ap.set_defaults(**train)
    args = ap.parse_args()
    args.env = doc.get("env", {})
    return args
