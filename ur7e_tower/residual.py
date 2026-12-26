"""Residual RL: the policy learns a bounded correction added to a scripted controller.

It starts from the success rate of the script instead of from scratch, where PPO settles on hovering next to the
object: closing the gripper rarely pays off until the alignment is already good. Residual policies: Silver et al.
2018, "Residual Policy Learning"; Johannink et al. 2019, "Residual Reinforcement Learning for Robot Control".
"""

import gymnasium as gym
import numpy as np

from ur7e_tower.config import EnvConfig, TowerConfig
from ur7e_tower.pen.env import PenGraspEnv
from ur7e_tower.pen.scripted import ScriptedGrasp
from ur7e_tower.scripted_stack import N_PHASES, ScriptedStack
from ur7e_tower.tower_env import TowerEnv


class _Residual:
    """Mixin over a task env. The env plays clip(script action + scale * policy action, -1, 1).

    The observation is the task's, then the action the script is about to play (5) and its phase as a one-hot
    vector (n_phases)."""

    scripted_cls = None
    n_phases = 0

    def __init__(self, cfg=None, render_mode: str | None = None, scale: tuple = (0.5, 0.5, 0.5, 0.5, 1.0)):
        super().__init__(cfg, render_mode)
        self.base = self.scripted_cls()
        self.scale = np.asarray(scale, float)
        n = self.observation_space.shape[0] + 5 + self.n_phases
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        obs, info = super().reset(seed=seed, options=options)
        self.base.reset()
        self.base_action = self.base(self)
        return self._augment(obs), info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        total = np.clip(self.base_action + self.scale * np.asarray(action, float), -1.0, 1.0)
        obs, reward, terminated, truncated, info = super().step(total)
        self.base_action = self.base(self)
        return self._augment(obs), reward, terminated, truncated, info

    def _augment(self, obs: np.ndarray) -> np.ndarray:
        phase = np.zeros(self.n_phases)
        phase[min(self.base.phase, self.n_phases - 1)] = 1.0
        return np.concatenate([obs, self.base_action, phase]).astype(np.float32)


class ResidualGraspEnv(_Residual, PenGraspEnv):
    """Pen task, 30 observations: 21 + 5 + 4."""

    scripted_cls = ScriptedGrasp
    n_phases = 4


class ResidualTowerEnv(_Residual, TowerEnv):
    """Tower task, 42 observations: 29 + 5 + 8."""

    scripted_cls = ScriptedStack
    n_phases = N_PHASES

    # The gripper correction is small: exploring over the full range opens the fingers and drops the block.
    def __init__(self, cfg: TowerConfig | None = None, render_mode: str | None = None,
                 scale: tuple = (0.5, 0.5, 0.5, 0.5, 0.3)):
        super().__init__(cfg, render_mode, scale)

    def next_stage(self) -> tuple[np.ndarray, dict]:
        obs, info = super().next_stage()
        self.base.reset()
        self.base_action = self.base(self)
        return self._augment(obs), info


# task -> (config, end-to-end env, residual env)
TASKS = {"tower": (TowerConfig, TowerEnv, ResidualTowerEnv), "pen": (EnvConfig, PenGraspEnv, ResidualGraspEnv)}
