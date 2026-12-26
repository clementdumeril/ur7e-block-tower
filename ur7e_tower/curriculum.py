"""Tower episodes that start partway through the task, for an end-to-end policy (no script under it at run time).

PPO from the start of the task never finds a placement, so it never sees a success to learn from. Here the
scripted stack plays the first part of the episode and hands over at a given phase: at level 0 the policy only
has to let go and lift (phase 7), each level adds one earlier phase, and from level 8 some episodes start from
the plain reset, as at run time. Start states from demonstrations: Nair et al. 2018, Salimans and Chen 2018;
the curriculum on start states: Florensa et al. 2017.

Block sizes are drawn at every reset, so one policy has to handle any block within the gripper stroke.

Replaying the script at every reset stalled the 32 lockstep environments of SubprocVecEnv behind whichever was
replaying (43 steps/s on Savio instead of ~1300). One replay now runs the script to the end, saves about
twenty states along the way, and later resets restore them, each a few times.
"""

import copy
import json
import time
from collections import defaultdict, deque
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from ur7e_tower.config import TowerConfig, random_blocks
from ur7e_tower.scripted_stack import ScriptedStack
from ur7e_tower.tower_env import TowerEnv, outcome

N_PHASES = 8  # ScriptedStack phases 0..7
MAX_LEVEL = N_PHASES + 1  # 8: full starts join, 9: half of the starts are full starts


# What a reset changes in the model (TowerEnv._randomize) and in the data, plus the env's own state.
MODEL_FIELDS = ("geom_size", "geom_aabb", "geom_rbound", "geom_friction", "body_mass", "body_inertia", "body_ipos",
                "body_iquat", "actuator_forcerange",
                # derived from the masses by mj_setConst at reset (TowerEnv._randomize)
                "body_subtreemass", "body_invweight0", "dof_invweight0", "dof_M0")
DATA_FIELDS = ("qpos", "qvel", "act", "ctrl", "qacc_warmstart")
STATIC = {"model", "data", "ik", "render_mode", "n_sub", "finger_qadr", "qadr", "dadr", "arm_act", "grip_act",
          "tcp_sid", "ft_adr", "gid", "bid", "gripper_geoms", "pad_geoms", "action_space", "observation_space",
          "_renderer", "_camera", "_np_random", "_np_random_seed"}


def snapshot(e) -> dict:
    return {"model": {f: getattr(e.model, f).copy() for f in MODEL_FIELDS},
            "data": {f: getattr(e.data, f).copy() for f in DATA_FIELDS}, "time": e.data.time,
            "attrs": {k: copy.deepcopy(v) for k, v in vars(e).items() if k not in STATIC}}


def restore(e, s: dict):
    for f, v in s["model"].items():
        getattr(e.model, f)[:] = v
    for f, v in s["data"].items():
        getattr(e.data, f)[:] = v
    e.data.time = s["time"]
    for k, v in s["attrs"].items():
        setattr(e, k, copy.deepcopy(v))
    mujoco.mj_forward(e.model, e.data)


def binary_grip(env, action, threshold: float = 0.5) -> np.ndarray:
    """The gripper as on the lab arm (/toggle_gripper, tower_ros.policy.GripperModel): closed at full speed once the
    command goes below -threshold, open above +threshold, unchanged in between. With the sim's finger speed taken
    as is, PPO exploring around -0.3 got weak grips that slipped, and learned that closing on a block fails.
    Stateless: the last applied command (TowerEnv.prev_action) holds the state, so restored states keep theirs."""
    a = np.clip(np.array(action, dtype=np.float64), -1.0, 1.0)
    closed = env.unwrapped.prev_action[4] < 0
    if a[4] < -threshold:
        closed = True
    elif a[4] > threshold:
        closed = False
    a[4] = -1.0 if closed else 1.0
    return a


def frontier(level: int) -> int:
    """The earliest start phase at this level, -1 for the plain reset."""
    return N_PHASES - 1 - level if level < N_PHASES else -1


class ScriptStart(gym.Wrapper):
    """TowerEnv whose episodes start where the script hands over. info["start_phase"]: -1 for the plain reset."""

    def __init__(self, env, sizes: dict | None = None, noise=(0.0, 0.1), save_prob: float = 0.25, uses: int = 6,
                 pool: int = 40, seed: int = 0, chain: float = 0.5):
        super().__init__(env)
        self.sizes = sizes  # None: random sizes at every reset
        self.noise = noise
        self.save_prob = save_prob  # chance to save the state at a step, besides the first step of each phase
        self.uses = uses  # resets per saved state
        self.rng = np.random.default_rng(seed)
        if env.unwrapped._np_random is None:  # never seeded: without this, a run cannot be repeated
            env.unwrapped.np_random = np.random.default_rng([seed, 1])
        self.script = ScriptedStack()
        self.pool = defaultdict(list)  # phase -> [[uses left, env state, script state]]
        self.pool_size = pool
        self.level = 0
        self.fixed_phase = None  # set: every episode starts at this phase (evaluation)
        self.weights = None  # per start phase -1..7: more episodes where the policy fails more
        self.start_phase = -1
        # After the policy's own stage 0 success, the next episode is often stage 1 from that state, as at run
        # time: tower_sac_41037952 placed the first block 79 % of the time and the second 1 %, having only seen
        # stage 1 start on a tower the reset had built, with the gripper away from it.
        self.chain = chain
        self._chain_ready = False

    def set_level(self, level: int):
        self.level = int(level)

    def set_weights(self, weights):
        self.weights = None if weights is None else np.asarray(weights, float)

    def _sample_phase(self) -> int:
        if self.fixed_phase is not None:
            return self.fixed_phase
        if self.level >= MAX_LEVEL and self.rng.random() < 0.5:
            return -1
        lo = frontier(min(self.level, N_PHASES))  # lo = -1 includes the plain reset
        if self.weights is None:
            return int(self.rng.integers(lo, N_PHASES))
        w = self.weights[lo + 1:]
        return int(lo + self.rng.choice(len(w), p=w / w.sum()))

    def new_sizes(self):
        for k, v in (self.sizes or random_blocks(self.rng)).items():
            setattr(self.env.unwrapped.cfg, k, v)

    def reset(self, *, seed=None, options=None):
        e = self.env.unwrapped
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.pool.clear()
            self._chain_ready = False
        chain, self._chain_ready = self._chain_ready, False
        if chain and self.fixed_phase is None and self.rng.random() < self.chain:
            obs, info = e.next_stage()
            self.start_phase = -1
            info["start_phase"] = -1
            info["chained"] = True
            return obs, info
        p = self._sample_phase()
        for _ in range(10):
            if p < 0 or self.pool[p]:
                break
            self._replay(seed, options)
            seed = None
        if p >= 0 and self.pool[p]:
            k = int(self.rng.integers(len(self.pool[p])))
            entry = self.pool[p][k]
            restore(e, entry[1])
            vars(self.script).update(copy.deepcopy(entry[2]))  # only for checks that let the script go on
            entry[0] -= 1
            if entry[0] <= 0:
                self.pool[p].pop(k)
            self.start_phase = p
            e.t = 0  # the policy gets the full step budget from the handover
            obs, info = e._obs(), e._info(False)
        else:
            self.new_sizes()
            obs, info = self.env.reset(seed=seed, options=options)
            self.start_phase = -1
        info["start_phase"] = self.start_phase
        return obs, info

    def _replay(self, seed, options):
        """One episode driven by the script, saving states along the way into the pool."""
        e = self.env.unwrapped
        self.new_sizes()
        self.env.reset(seed=seed, options=options)
        self.script.reset()
        noise = self.rng.choice(self.noise)
        last = -1
        for _ in range(e.cfg.episode_steps):
            a = self.script(e)  # updates the phase from the current state
            ph = self.script.phase
            if ph != last or self.rng.random() < self.save_prob:
                if len(self.pool[ph]) >= self.pool_size:
                    self.pool[ph].pop(int(self.rng.integers(len(self.pool[ph]))))
                self.pool[ph].append([self.uses, snapshot(e), copy.deepcopy(vars(self.script))])
                last = ph
            a[:4] = np.clip(a[:4] + noise * self.rng.standard_normal(4), -1, 1)
            _, _, term, trunc, _ = self.env.step(a)
            if term or trunc:
                return

    def script_episodes(self, n: int) -> tuple[dict, int]:
        """n episodes driven by the script from the plain reset, random sizes, as replay transitions (obs, act,
        rew, next, done: terminated or out of time) plus "clean", the script's action before the noise, to clone
        (the noise spreads the states, the label stays the script's: DART, Laskey et al. 2017).
        Returns them and the number of successes."""
        e = self.env.unwrapped
        out = {k: [] for k in ("obs", "act", "rew", "next", "done", "clean")}
        wins = 0
        for _ in range(n):
            self.new_sizes()
            obs, _ = self.env.reset()
            self.script.reset()
            noise = self.rng.choice(self.noise)
            done = False
            while not done:
                a = binary_grip(self.env, self.script(e))
                clean = a.copy()
                a[:4] = np.clip(a[:4] + noise * self.rng.standard_normal(4), -1, 1)
                nxt, r, term, trunc, info = self.env.step(a)
                done = term or trunc
                for k, v in zip(out, (obs, a, r, nxt, done, clean)):
                    out[k].append(v)
                obs = nxt
            wins += bool(info["is_success"])
        return {k: np.asarray(v, np.float32) for k, v in out.items()}, wins

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(binary_grip(self.env, action))
        info["start_phase"] = self.start_phase
        self._chain_ready = bool(info["is_success"]) and self.env.unwrapped.stage == 0
        return obs, r, term, trunc, info


def make_script_start(cfg: TowerConfig, level: int, seed: int):
    """For SubprocVecEnv: a function that builds one seeded ScriptStart at a curriculum level."""
    def thunk():
        env = ScriptStart(TowerEnv(cfg), seed=seed)
        env.set_level(level)
        env.reset(seed=seed)
        return env
    return thunk


class CurriculumCallback(BaseCallback):
    """Counts outcomes per start phase over the last `window` episodes, starts more episodes where the policy
    fails, and logs to curriculum.json. The training scripts decide in a subclass when the level goes up."""

    def __init__(self, out: Path, level: int, window: int, max_minutes: float | None = None):
        super().__init__()
        self.out, self.level, self.max_minutes = out, level, max_minutes
        self.phase = {p: deque(maxlen=window) for p in range(-1, N_PHASES)}  # successes per start phase
        self.why = {p: deque(maxlen=window) for p in range(-1, N_PHASES)}  # outcomes per start phase
        self.all, self.history, self.t0 = deque(maxlen=1000), [], time.time()

    def active(self):
        """Start phases in use at this level."""
        return range(frontier(min(self.level, MAX_LEVEL - 1)), N_PHASES)

    def count_episodes(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                p, result = info["start_phase"], outcome(info)
                self.all.append(result == "success")
                self.phase[p].append(result == "success")
                self.why[p].append(result)

    def level_up(self):
        self.level += 1
        self.phase[frontier(min(self.level, MAX_LEVEL - 1))].clear()
        self.training_env.env_method("set_level", self.level)
        self.report(f"level up -> {self.level}")

    def weights(self) -> list:
        """Start phases -1..7: weight 0.2 + failure rate, unknown phases as if always failed."""
        return [0.2 + 1.0 - (float(np.mean(self.phase[p])) if self.phase[p] else 0.0) for p in range(-1, N_PHASES)]

    def time_left(self) -> bool:
        return not self.max_minutes or time.time() - self.t0 < 60 * self.max_minutes

    def extra(self) -> dict:
        """What the learner adds to a log entry."""
        return {}

    def report(self, what: str = ""):
        def mean(q):
            return round(float(np.mean(q)), 2) if q else None

        entry = {"steps": self.num_timesteps, "level": self.level, "all_success": mean(self.all),
                 "success_by_start": {p: mean(self.phase[p]) for p in self.active()},
                 "outcomes_by_start": {p: {k: self.why[p].count(k) for k in sorted(set(self.why[p]))}
                                       for p in self.active()},
                 **self.extra(), "minutes": round((time.time() - self.t0) / 60, 1)}
        self.history.append(entry)
        print(json.dumps(entry), what, flush=True)
        (self.out / "curriculum.json").write_text(json.dumps(self.history, indent=1))
