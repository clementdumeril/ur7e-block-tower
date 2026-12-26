"""Tower rollouts and success metrics, shared by the training, evaluation and rendering scripts.

A policy is a callable policy(env, obs) -> action with a reset() method: ScriptPolicy, or checkpoints.Policy.
"""

import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ur7e_tower.checkpoints import load_run
from ur7e_tower.config import MEASURED_BLOCKS, TowerConfig, random_blocks
from ur7e_tower.curriculum import PLAIN_RESET, ScriptStart
from ur7e_tower.scripted_stack import N_PHASES
from ur7e_tower.tower_env import TowerEnv, outcome

# First episode seeds of the evaluations: towers, and episodes started partway.
EVAL_SEED = 10_000
PHASE_SEED = 20_000

# Block sizes for evaluation: a dict of TowerConfig fields, or a function that draws one per tower.
BLOCK_SETS = {"measured": MEASURED_BLOCKS, "random": random_blocks,
              "photo": {k: getattr(TowerConfig(), k) for k in MEASURED_BLOCKS}}


class ScriptPolicy:
    """A scripted controller with the interface of a learned policy."""

    def __init__(self, script):
        self.script = script

    def reset(self):
        self.script.reset()

    def __call__(self, env, obs: np.ndarray) -> np.ndarray:
        return self.script(env)


def run_episode(env, policy, obs: np.ndarray, on_step: Callable | None = None) -> dict:
    """Plays one episode from obs and returns its last info. on_step(obs, action, reward, next_obs) after each step."""
    policy.reset()
    done = False
    while not done:
        action = policy(env, obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        if on_step is not None:
            on_step(obs, action, reward, next_obs)
        obs, done = next_obs, terminated or truncated
    return info


def build_tower(env, policy, seed: int | None = None, sizes: dict | None = None,
                on_step: Callable | None = None) -> dict:
    """One full tower from the plain reset: black on green, then red on black from where the first ended.

    outcomes: tower_env.outcome() of each placement tried. place_err: horizontal error of the successful ones, m.
    height: of the highest block top at the end, m."""
    for k, v in (sizes or {}).items():
        setattr(env.unwrapped.cfg, k, v)
    obs, _ = env.reset(seed=seed, options={"stage": 0})
    outcomes, place_err = [], []
    for stage in (0, 1):
        if stage == 1:
            obs, _ = env.next_stage()
        outcomes.append(outcome(run_episode(env, policy, obs, on_step)))
        if outcomes[-1] != "success":
            break
        place_err.append(env.unwrapped.place_err)
    return {"seed": seed, "built": len(place_err) == 2, "outcomes": outcomes, "place_err": place_err,
            "height": env.unwrapped.tower_height()}


def evaluate_towers(env, policy, towers: int, seed: int = EVAL_SEED, sizes: dict | Callable | None = None,
                    frames: list | None = None, film: int = 0) -> list[dict]:
    """Consecutive seeds from `seed`. sizes: a BLOCK_SETS value, or None for the sizes in env.cfg.
    The images of the first `film` towers go to `frames`."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(towers):
        on_step = (lambda *_: frames.append(env.render())) if k < film else None
        out.append(build_tower(env, policy, seed + k, sizes(rng) if callable(sizes) else sizes, on_step))
    return out


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval of a success rate p measured on n episodes."""
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize(towers: list[dict]) -> dict:
    """Success of the full tower and of each placement (the second counts only after a first success)."""
    built = float(np.mean([t["built"] for t in towers]))
    out = {"towers": len(towers), "full_tower": built,
           "full_tower_ci95": [round(x, 3) for x in wilson(built, len(towers))]}
    place_err = []
    for stage in (0, 1):
        played = sum(len(t["outcomes"]) > stage for t in towers)
        placed = [t["place_err"][stage] for t in towers if len(t["place_err"]) > stage]
        out[f"stage{stage}_success"] = len(placed) / played if played else None
        place_err.append(round(1000 * float(np.mean(placed)), 2) if placed else None)
    out["place_err_mm"] = place_err
    out["mean_height_cm"] = round(100 * float(np.mean([t["height"] for t in towers])), 2)
    out["failures"] = dict(Counter(f"stage{len(t['outcomes']) - 1}:{t['outcomes'][-1]}"
                                   for t in towers if not t["built"]).most_common())
    return out


def evaluate_run(path: str | Path, towers: int) -> dict:
    """The final check of a training script: full towers on the measured and on random blocks."""
    run = load_run(path)
    env, policy, out = run.make_env(), run.policy(), {}
    for blocks in ("measured", "random"):
        out[blocks] = summarize(evaluate_towers(env, policy, towers, sizes=BLOCK_SETS[blocks]))
        print(f"{blocks} blocks: {out[blocks]}", flush=True)
    return out


def play_phase(env: ScriptStart, policy, phase: int, episodes: int, seed: int | None = None) -> tuple[Counter, float]:
    """Outcomes and mean steps of episodes that the script hands over at `phase`."""
    env.fixed_phase = phase
    outcomes, steps = Counter(), 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        outcomes[outcome(run_episode(env, policy, obs))] += 1
        steps += env.unwrapped.t
    env.fixed_phase = None
    return outcomes, steps / episodes


def evaluate_phases(cfg: TowerConfig, policy, episodes: int, seed: int = PHASE_SEED) -> dict:
    """Success from each start phase in turn, random blocks: where does a policy fail?"""
    env, out = ScriptStart(TowerEnv(cfg), seed=seed), {}
    for phase in range(N_PHASES - 1, PLAIN_RESET - 1, -1):
        outcomes, steps = play_phase(env, policy, phase, episodes, seed)
        out["plain reset" if phase == PLAIN_RESET else f"phase {phase}"] = {
            "success": outcomes["success"] / episodes, "outcomes": dict(outcomes.most_common()),
            "mean_steps": round(steps)}
        print(f"start {phase}: {dict(outcomes.most_common())}, {steps:.0f} steps", flush=True)
    return out
