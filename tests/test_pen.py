import numpy as np
import pytest

from ur7e_tower.config import EnvConfig
from ur7e_tower.evaluation import ScriptPolicy, run_episode
from ur7e_tower.pen.env import PenGraspEnv
from ur7e_tower.pen.scripted import ScriptedGrasp


@pytest.fixture(scope="module")
def pen_env():
    return PenGraspEnv(EnvConfig().noiseless())


def test_pen_rests_on_its_support(pen_env):
    for seed in range(15):
        pen_env.reset(seed=seed)
        z0 = pen_env.pen_pose()[0][2]
        for _ in range(20):
            pen_env.step(np.zeros(5))
        pos, axis = pen_env.pen_pose()
        assert abs(pos[2] - z0) < 0.003, pen_env.kind
        assert abs(axis[2]) < 0.1, pen_env.kind


def test_step_api(pen_env):
    obs, _ = pen_env.reset(seed=1)
    assert obs.shape == pen_env.observation_space.shape
    obs, reward, _, _, info = pen_env.step(np.full(5, 0.5))
    assert np.all(np.isfinite(obs)) and np.isfinite(reward)
    assert {"is_success", "dropped", "support"} <= info.keys()


def test_scripted_grasp_with_the_exact_pose(pen_env):
    policy = ScriptPolicy(ScriptedGrasp())
    wins = sum(run_episode(pen_env, policy, pen_env.reset(seed=100 + s)[0])["is_success"] for s in range(20))
    assert wins >= 16
