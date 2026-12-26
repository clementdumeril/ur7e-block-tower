"""Reverse curriculum for the end-to-end policy: episodes start partway through the task and move back to its start.

From the plain reset a new policy never completes a placement, so it has no success to learn from. Here the script
plays the first part of an episode and hands over at one of its phases. At level 0 the policy only has to back up
after the release (phase 7); each level adds one earlier phase; from level 8 some episodes start from the plain
reset, as at run time. The script is not used at run time.

Start states from demonstrations: Nair et al. 2018, Salimans and Chen 2018. Reverse curriculum: Florensa et al. 2017.
"""

import copy
import json
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from ur7e_tower.config import TowerConfig, random_blocks
from ur7e_tower.scripted_stack import N_PHASES, ScriptedStack
from ur7e_tower.tower_env import GRIP, TowerEnv, outcome

PLAIN_RESET = -1  # start phase of an episode that the script does not begin
MAX_LEVEL = N_PHASES + 1  # level 8: the plain reset joins; level 9: at least half of the episodes start from it

# The state of a TowerEnv: what a reset changes in the model (TowerEnv._draw_physics, and what mj_setConst derives
# from the masses), what the simulation changes in the data, and every attribute of the env not in STATIC.
MODEL_FIELDS = ("geom_size", "geom_aabb", "geom_rbound", "geom_friction", "body_mass", "body_inertia", "body_ipos",
                "body_iquat", "actuator_forcerange", "body_subtreemass", "body_invweight0", "dof_invweight0", "dof_M0")
DATA_FIELDS = ("qpos", "qvel", "act", "ctrl", "qacc_warmstart")
STATIC = {"model", "data", "ik", "render_mode", "n_sub", "finger_qadr", "qadr", "dadr", "arm_act", "grip_act",
          "tcp_sid", "ft_adr", "gid", "bid", "gripper_geoms", "pad_geoms", "action_space", "observation_space",
          "_renderer", "_camera", "_np_random", "_np_random_seed"}


def snapshot(e: TowerEnv) -> dict:
    """A copy of the env's state, except its random generator."""
    return {"model": {f: getattr(e.model, f).copy() for f in MODEL_FIELDS},
            "data": {f: getattr(e.data, f).copy() for f in DATA_FIELDS}, "time": e.data.time,
            "attrs": {k: copy.deepcopy(v) for k, v in vars(e).items() if k not in STATIC}}


def restore(e: TowerEnv, s: dict):
    """Puts the env back in a snapshot(), config included. Clears MuJoCo's warning counters: the env reads them to
    detect a diverged simulation, and a warning of the previous episode would end this one at its first step."""
    for f, v in s["model"].items():
        getattr(e.model, f)[:] = v
    for f, v in s["data"].items():
        getattr(e.data, f)[:] = v
    e.data.time = s["time"]
    for k, v in s["attrs"].items():
        setattr(e, k, copy.deepcopy(v))
    e.data.warning.number[:] = 0
    mujoco.mj_forward(e.model, e.data)


def binary_grip(env: gym.Env, action: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """The action with an open/closed gripper, as on the lab arm: closed at full speed below -threshold, open above
    +threshold, unchanged in between. With a graded command, exploration gives weak grips that slip, and the policy
    learns that closing on a block fails. The last applied command (TowerEnv.prev_action) holds the state, so
    restored episodes keep theirs."""
    a = np.clip(np.array(action, dtype=np.float64), -1.0, 1.0)
    closed = env.unwrapped.prev_action[GRIP] < 0
    if a[GRIP] < -threshold:
        closed = True
    elif a[GRIP] > threshold:
        closed = False
    a[GRIP] = -1.0 if closed else 1.0
    return a


def frontier(level: int) -> int:
    """The earliest start phase at this level."""
    return N_PHASES - 1 - level if level < N_PHASES else PLAIN_RESET


@dataclass
class SavedState:
    """A state to start episodes from."""

    uses: int  # resets left
    env: dict  # snapshot()
    script: dict  # attributes of the ScriptedStack, to let it go on from there


class ScriptStart(gym.Wrapper):
    """TowerEnv with an open/closed gripper, whose episodes start where the script hands over.

    info["start_phase"] is the phase, or PLAIN_RESET. Block sizes are drawn at every reset unless `sizes` is given.

    Replaying the script at every reset would stall the parallel environments of SubprocVecEnv behind the one that
    replays. So a replay runs the script to the end and saves states along the way, and later resets restore them.

    noise: standard deviations of the script's action noise, one drawn per replay. save_prob: chance to save the
    state at a step, besides the first step of each phase. uses: resets per saved state. pool: saved states kept
    per phase. chain: chance that a stage 0 success of the policy is followed by stage 1 from that very state, as at
    run time; otherwise stage 1 is only seen on towers that the reset has built.
    """

    def __init__(self, env: TowerEnv, sizes: dict | None = None, noise: tuple = (0.0, 0.1), save_prob: float = 0.25,
                 uses: int = 6, pool: int = 40, seed: int = 0, chain: float = 0.5):
        super().__init__(env)
        self.sizes = sizes
        self.noise = noise
        self.save_prob = save_prob
        self.uses = uses
        self.pool_size = pool
        self.chain = chain
        self.rng = np.random.default_rng(seed)
        if env.unwrapped._np_random is None:  # never seeded: without this, a run cannot be repeated
            env.unwrapped.np_random = np.random.default_rng([seed, 1])
        self.script = ScriptedStack()
        self.pool: dict[int, list[SavedState]] = defaultdict(list)  # per phase
        self.level = 0
        self.fixed_phase = None  # set: every episode starts at this phase (evaluation)
        self.weights = None  # of the start phases -1..7, to start more episodes where the policy fails
        self.start_phase = PLAIN_RESET
        self._chain_ready = False

    def set_level(self, level: int):
        self.level = int(level)

    def set_weights(self, weights):
        self.weights = None if weights is None else np.asarray(weights, float)

    def new_sizes(self):
        """Block sizes for the next plain reset."""
        for k, v in (self.sizes or random_blocks(self.rng)).items():
            setattr(self.env.unwrapped.cfg, k, v)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.pool.clear()
            self._chain_ready = False
        chain, self._chain_ready = self._chain_ready, False
        if chain and self.fixed_phase is None and self.rng.random() < self.chain:
            obs, info = self.env.unwrapped.next_stage()
            self.start_phase = PLAIN_RESET
            info["chained"] = True
        else:
            phase = self._sample_phase()
            for _ in range(10):  # a replay that fails early does not reach every phase
                if phase == PLAIN_RESET or self.pool[phase]:
                    break
                self._replay(seed, options)
                seed = None
            if phase != PLAIN_RESET and self.pool[phase]:
                obs, info = self._start_from_pool(phase)
            else:
                self.new_sizes()
                obs, info = self.env.reset(seed=seed, options=options)
                self.start_phase = PLAIN_RESET
        info["start_phase"] = self.start_phase
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        obs, reward, terminated, truncated, info = self.env.step(binary_grip(self.env, action))
        info["start_phase"] = self.start_phase
        self._chain_ready = bool(info["is_success"]) and self.env.unwrapped.stage == 0
        return obs, reward, terminated, truncated, info

    def _sample_phase(self) -> int:
        if self.fixed_phase is not None:
            return self.fixed_phase
        if self.level >= MAX_LEVEL and self.rng.random() < 0.5:
            return PLAIN_RESET
        lo = frontier(min(self.level, N_PHASES))
        if self.weights is None:
            return int(self.rng.integers(lo, N_PHASES))
        w = self.weights[lo + 1:]
        return int(lo + self.rng.choice(len(w), p=w / w.sum()))

    def _start_from_pool(self, phase: int) -> tuple[np.ndarray, dict]:
        e = self.env.unwrapped
        k = int(self.rng.integers(len(self.pool[phase])))
        saved = self.pool[phase][k]
        restore(e, saved.env)
        vars(self.script).update(copy.deepcopy(saved.script))  # only for checks that let the script go on
        saved.uses -= 1
        if saved.uses <= 0:
            self.pool[phase].pop(k)
        self.start_phase = phase
        e.t = 0  # the policy gets the full step budget from the handover
        return e._obs(), e._info(False)

    def _replay(self, seed: int | None, options: dict | None):
        """One episode driven by the script, saving states along the way into the pool."""
        e = self.env.unwrapped
        self.new_sizes()
        self.env.reset(seed=seed, options=options)
        self.script.reset()
        noise = self.rng.choice(self.noise)
        last = None
        for _ in range(e.cfg.episode_steps):
            a = self.script(e)  # updates the phase from the current state
            phase = self.script.phase
            if phase != last or self.rng.random() < self.save_prob:
                states = self.pool[phase]
                if len(states) >= self.pool_size:
                    states.pop(int(self.rng.integers(len(states))))
                states.append(SavedState(self.uses, snapshot(e), copy.deepcopy(vars(self.script))))
                last = phase
            _, _, terminated, truncated, _ = self.env.step(self._perturb(a, noise))
            if terminated or truncated:
                return

    def _perturb(self, action: np.ndarray, noise: float) -> np.ndarray:
        """The action with noise on the motion, not on the gripper."""
        out = action.copy()
        out[:GRIP] = np.clip(out[:GRIP] + noise * self.rng.standard_normal(GRIP), -1, 1)
        return out

    def script_episodes(self, n: int) -> tuple[dict, int]:
        """n demonstrations by the script from the plain reset, and how many succeeded.

        Arrays of transitions: "obs", "act", "rew", "next", "done" (terminated or out of time), and "clean", the
        script's action before the noise. The noise spreads the states while the label to clone stays the script's
        (DART, Laskey et al. 2017)."""
        out = {k: [] for k in ("obs", "act", "rew", "next", "done", "clean")}
        wins = 0
        for _ in range(n):
            self.new_sizes()
            obs, _ = self.env.reset()
            self.script.reset()
            noise = self.rng.choice(self.noise)
            done = False
            while not done:
                clean = binary_grip(self.env, self.script(self.env))
                action = self._perturb(clean, noise)
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                for k, v in zip(out, (obs, action, reward, next_obs, done, clean)):
                    out[k].append(v)
                obs = next_obs
            wins += bool(info["is_success"])
        return {k: np.asarray(v, np.float32) for k, v in out.items()}, wins


def make_script_start(cfg: TowerConfig, level: int, seed: int) -> Callable[[], ScriptStart]:
    """For SubprocVecEnv: a function that builds one seeded ScriptStart at a curriculum level."""
    def thunk():
        env = ScriptStart(TowerEnv(cfg), seed=seed)
        env.set_level(level)
        env.reset(seed=seed)
        return env
    return thunk


class CurriculumCallback(BaseCallback):
    """Counts how episodes end per start phase, over the last `window` ones, and logs it to curriculum.json.

    The training scripts decide in a subclass when to call level_up(), and send weights() to the environments."""

    def __init__(self, out: Path, level: int, window: int, max_minutes: float | None = None):
        super().__init__()
        self.out, self.level, self.max_minutes = out, level, max_minutes
        self.phase = {p: deque(maxlen=window) for p in range(PLAIN_RESET, N_PHASES)}  # successes, per start phase
        self.outcomes = {p: deque(maxlen=window) for p in range(PLAIN_RESET, N_PHASES)}  # tower_env.outcome()
        self.all = deque(maxlen=1000)  # successes, all start phases
        self.history, self.t0 = [], time.time()

    def active(self) -> range:
        """Start phases in use at this level."""
        return range(frontier(min(self.level, MAX_LEVEL - 1)), N_PHASES)

    def count_episodes(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                phase, result = info["start_phase"], outcome(info)
                self.all.append(result == "success")
                self.phase[phase].append(result == "success")
                self.outcomes[phase].append(result)

    def level_up(self):
        self.level += 1
        self.phase[frontier(min(self.level, MAX_LEVEL - 1))].clear()
        self.training_env.env_method("set_level", self.level)
        self.report(f"level up -> {self.level}")

    def weights(self) -> list[float]:
        """For start phases -1..7: 0.2 + failure rate, unknown phases as if always failed."""
        return [0.2 + 1.0 - (float(np.mean(s)) if s else 0.0) for s in self.phase.values()]

    def time_left(self) -> bool:
        return not self.max_minutes or time.time() - self.t0 < 60 * self.max_minutes

    def extra(self) -> dict:
        """What the learner adds to a log entry."""
        return {}

    def report(self, what: str = ""):
        """Prints a log entry and adds it to curriculum.json."""
        def mean(q):
            return round(float(np.mean(q)), 2) if q else None

        entry = {"steps": self.num_timesteps, "level": self.level, "all_success": mean(self.all),
                 "success_by_start": {p: mean(self.phase[p]) for p in self.active()},
                 "outcomes_by_start": {p: {k: self.outcomes[p].count(k) for k in sorted(set(self.outcomes[p]))}
                                       for p in self.active()},
                 **self.extra(), "minutes": round((time.time() - self.t0) / 60, 1)}
        self.history.append(entry)
        print(json.dumps(entry), what, flush=True)
        (self.out / "curriculum.json").write_text(json.dumps(self.history, indent=1))
