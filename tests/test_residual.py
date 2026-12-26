import numpy as np

from ur7e_tower.config import TowerConfig
from ur7e_tower.residual import ResidualTowerEnv
from ur7e_tower.scripted_stack import ScriptedStack
from ur7e_tower.tower_env import TowerEnv


def test_zero_correction_plays_the_script():
    residual, plain, script = ResidualTowerEnv(TowerConfig()), TowerEnv(TowerConfig()), ScriptedStack()
    obs, _ = residual.reset(seed=0)
    raw, _ = plain.reset(seed=0)
    assert obs.shape == residual.observation_space.shape == (42,)
    for _ in range(40):
        obs, *_ = residual.step(np.zeros(5))
        raw, *_ = plain.step(script(plain))
        np.testing.assert_array_equal(obs[:29], raw)
