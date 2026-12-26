import numpy as np
import pytest

from ur7e_tower.config import TowerConfig
from ur7e_tower.scene import FINGER_LEN
from ur7e_tower.scripted_stack import ScriptedStack
from ur7e_tower.tower_env import BLOCKS, TowerEnv, finger_above_bottom


def test_blocks_rest_on_the_table(env):
    for seed in range(10):
        env.reset(seed=seed)
        before = {b: env.block_pose(b)[0] for b in BLOCKS}
        for _ in range(20):
            env.step(np.zeros(5))
        for b in BLOCKS:
            assert np.linalg.norm(env.block_pose(b)[0] - before[b]) < 0.003, (env.stage, b)
            assert env.upright(b)


@pytest.mark.parametrize("stage", [0, 1])
def test_step_api(env, stage):
    obs, _ = env.reset(seed=1, options={"stage": stage})
    assert obs.shape == env.observation_space.shape
    obs, reward, _, _, info = env.step(np.full(5, 0.5))
    assert np.all(np.isfinite(obs)) and np.isfinite(reward)
    assert {"is_success", "dropped", "stopped", "stage"} <= info.keys()


def test_same_seed_same_episode():
    def play(env):
        rng = np.random.default_rng(0)
        obs = [env.reset(seed=5)[0]]
        obs += [env.step(rng.uniform(-1, 1, 5))[0] for _ in range(30)]
        return np.array(obs)

    first = TowerEnv(TowerConfig())
    trajectory = play(first)
    np.testing.assert_array_equal(trajectory, play(first))
    np.testing.assert_array_equal(trajectory, play(TowerEnv(TowerConfig())))


def test_no_clock_in_the_observation():
    env = TowerEnv(TowerConfig())
    env.reset(seed=2)
    for _ in range(10):
        obs, *_ = env.step(np.zeros(5))
    assert obs[27] == 0.0


def test_carry_flag_in_the_observation(env):
    """obs[27]: 0 until the script closes on the block, then 1, still 1 once the gripper opens over the tower.
    Closing high above the block does not set it."""
    env.reset(seed=3, options={"stage": 0})
    script, seen = ScriptedStack(), []
    for _ in range(env.cfg.episode_steps):
        obs, _, terminated, truncated, _ = env.step(script(env))
        seen.append((script.phase, obs[27]))
        if terminated or truncated:
            break
    assert all(flag == 0.0 for phase, flag in seen if phase < 2)
    assert all(flag == 1.0 for phase, flag in seen if phase >= 3)
    env.reset(seed=3, options={"stage": 0})
    for _ in range(5):
        obs, *_ = env.step(np.array([0, 0, 0, 0, -1.0]))
    assert obs[27] == 0.0


def test_grasp_height():
    """A block taller than the fingers is grasped higher, so that the palm clears its top."""
    cfg = TowerConfig()
    assert finger_above_bottom(cfg, 0.04) == cfg.finger_above_bottom
    assert finger_above_bottom(cfg, 0.08) == pytest.approx(0.08 - FINGER_LEN + cfg.palm_above_top)
