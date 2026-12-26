import numpy as np
import pytest
import torch
from stable_baselines3 import SAC
from torch import nn

from ur7e_tower.config import TowerConfig
from ur7e_tower.curriculum import ScriptStart
from ur7e_tower.demo_sac import DemoMixBuffer, DemoSAC, LNSACPolicy
from ur7e_tower.tower_env import TowerEnv


@pytest.fixture(scope="module")
def start():
    return ScriptStart(TowerEnv(TowerConfig()), seed=5)


@pytest.fixture(scope="module")
def demo(start):
    return start.script_episodes(2)[0]


def make_model(cls, start, demo, demo_ratio=0.5, **kwargs):
    model = cls(LNSACPolicy, start, buffer_size=1000, batch_size=32, learning_starts=0, seed=0, device="cpu",
                replay_buffer_class=DemoMixBuffer, replay_buffer_kwargs=dict(demo_ratio=demo_ratio), **kwargs)
    model.replay_buffer.set_demos(*(demo[k] for k in ("obs", "act", "rew", "next", "done", "clean")))
    return model


def test_demonstrations(demo):
    assert len(demo["obs"]) > 10 and demo["done"][-1] == 1
    assert set(np.unique(demo["act"][:, 4])) <= {-1.0, 1.0}
    assert np.array_equal(demo["clean"][:, 4], demo["act"][:, 4])  # the noise is only on the motion


def test_plain_sac_trains_on_mixed_batches(start, demo):
    model = make_model(SAC, start, demo)
    assert any(isinstance(m, nn.LayerNorm) for m in model.critic.modules())
    model.learn(8)
    batch = model.replay_buffer.sample(8)
    assert batch.observations.shape == (8, 29) and batch.rewards.shape == (8, 1)


def test_clones_the_script_then_trains_with_the_cloning_term(start, demo):
    model = make_model(DemoSAC, start, demo, bc_weight=1.0, q_filter=True)
    obs, act = (torch.as_tensor(demo[k]) for k in ("obs", "clean"))
    before = model.bc_term(obs, act)[0].item()
    model.pretrain_bc(300, 64)
    assert model.bc_term(obs, act)[0].item() < 0.5 * before
    model.learn(8)
    stats = model.pop_bc_stats()
    assert stats["bc"] is not None and 0.0 <= stats["kept"] <= 1.0
    assert model.replay_buffer.last_n_demo == 16


def test_critic_target_leaves_the_entropy_out_without_backup(start, demo):
    """The target depends on alpha only with entropy_backup (plain SAC)."""
    def targets(backup):
        model = make_model(DemoSAC, start, demo, demo_ratio=1.0, entropy_backup=backup)
        data = model.replay_buffer.sample(32)
        for alpha in (0.0, 10.0):
            torch.manual_seed(0)
            yield model.target_q(data, torch.tensor(alpha), model.gamma)

    assert torch.allclose(*targets(False))
    assert not torch.allclose(*targets(True))
