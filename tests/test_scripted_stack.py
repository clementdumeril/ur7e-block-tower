import numpy as np

from ur7e_tower.config import MEASURED_BLOCKS, TowerConfig
from ur7e_tower.evaluation import ScriptPolicy, evaluate_towers
from ur7e_tower.scripted_stack import ScriptedStack
from ur7e_tower.tower_env import TowerEnv


def test_builds_towers_with_exact_poses(env):
    towers = evaluate_towers(env, ScriptPolicy(ScriptedStack()), 4, seed=100)
    assert sum(t["built"] for t in towers) >= 3, [t["outcomes"] for t in towers]


def test_builds_towers_with_the_measured_blocks():
    """The black block (80 mm) is taller than the fingers: no protective stop with the palm on its top."""
    towers = evaluate_towers(TowerEnv(TowerConfig()), ScriptPolicy(ScriptedStack()), 3, sizes=MEASURED_BLOCKS)
    assert all(t["built"] for t in towers), [t["outcomes"] for t in towers]


def test_wrist_estimate_before_the_descent():
    env, script = TowerEnv(TowerConfig()), ScriptedStack()
    for seed in range(3):
        env.reset(seed=seed, options={"stage": 0})
        script.reset()
        assert not env.wrist_held
        while script.phase < 1:
            env.step(script(env))
        assert env.wrist_held
        assert np.linalg.norm(env.est_held[:2] - env.block_pose(env.held)[0][:2]) < 0.005
