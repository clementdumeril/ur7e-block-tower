import pytest
import torch

from ur7e_tower.config import TowerConfig
from ur7e_tower.tower_env import TowerEnv

torch.set_num_threads(1)  # small networks: more threads only slow the tests down


@pytest.fixture(scope="session")
def env():
    """The tower environment with exact block poses."""
    return TowerEnv(TowerConfig().noiseless())
