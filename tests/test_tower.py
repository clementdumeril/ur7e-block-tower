import numpy as np
import pytest

from ur7e_tower.config import TowerConfig
from ur7e_tower.evaluation import ScriptPolicy, evaluate_towers, run_episode
from ur7e_tower.residual import ResidualTowerEnv
from ur7e_tower.scripted_stack import ScriptedStack
from ur7e_tower.tower_env import BLOCKS, TowerEnv


@pytest.fixture(scope="module")
def env():
    return TowerEnv(TowerConfig().noiseless())


def test_blocks_rest_on_table(env):
    for seed in range(10):
        env.reset(seed=seed)
        before = {b: env.block_pose(b)[0] for b in BLOCKS}
        for _ in range(20):
            env.step(np.zeros(5))
        for b in BLOCKS:
            assert np.linalg.norm(env.block_pose(b)[0] - before[b]) < 0.003, (env.stage, b)
            assert env.upright(b)


def test_step_api(env):
    for stage in (0, 1):
        obs, _ = env.reset(seed=1, options={"stage": stage})
        assert obs.shape == env.observation_space.shape
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert np.all(np.isfinite(obs)) and np.isfinite(r)
        assert {"is_success", "dropped", "stopped", "stage"} <= info.keys()


def test_no_clock_in_the_observation():
    e = TowerEnv(TowerConfig())
    e.reset(seed=2)
    for _ in range(10):
        obs, *_ = e.step(np.zeros(5))
    assert obs[27] == 0.0


def test_carry_flag_in_the_observation():
    """obs[27]: 0 until the script closes on the block, then 1, still 1 once the gripper opens over the tower.
    Closing high above the block does not set it."""
    e = TowerEnv(TowerConfig().noiseless())
    e.reset(seed=3, options={"stage": 0})
    script, seen = ScriptedStack(), []
    for _ in range(e.cfg.episode_steps):
        obs, _, term, trunc, _ = e.step(script(e))
        seen.append((script.phase, obs[27]))
        if term or trunc:
            break
    assert all(f == 0.0 for ph, f in seen if ph < 2)
    assert all(f == 1.0 for ph, f in seen if ph >= 3)
    e.reset(seed=3, options={"stage": 0})
    for _ in range(5):
        obs, *_ = e.step(np.array([0, 0, 0, 0, -1.0]))
    assert obs[27] == 0.0


def test_residual_obs_shape():
    env = ResidualTowerEnv(TowerConfig())
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    obs, *_ = env.step(np.zeros(5))
    assert obs.shape == env.observation_space.shape


def test_scripted_tower_without_noise(env):
    towers = evaluate_towers(env, ScriptPolicy(ScriptedStack()), 10, seed=100)
    assert sum(t["built"] for t in towers) >= 8


def test_wrist_estimate_before_descent():
    env = TowerEnv(TowerConfig())
    policy = ScriptedStack()
    for seed in range(3):
        env.reset(seed=seed, options={"stage": 0})
        policy.reset()
        assert not env.wrist_held
        while policy.phase < 1:
            env.step(policy(env))
        assert env.wrist_held
        assert np.linalg.norm(env.est_held[:2] - env.block_pose(env.held)[0][:2]) < 0.005


def test_script_start_hands_over_at_phase():
    from ur7e_tower.curriculum import ScriptStart, frontier

    assert [frontier(k) for k in (0, 7, 8, 9)] == [7, 0, -1, -1]
    w = ScriptStart(TowerEnv(TowerConfig()), seed=3)
    w.set_level(3)
    obs, info = w.reset(seed=3)
    assert obs.shape == (29,) and w.unwrapped.t == 0
    assert 4 <= info["start_phase"] <= 7
    _, _, _, _, info = w.step(np.zeros(5))
    assert "start_phase" in info


def test_script_start_seeds_the_env_it_wraps():
    """The same seed gives the same episodes, seeded by the constructor or by reset, whatever was played before."""
    from ur7e_tower.curriculum import ScriptStart

    def episodes(w, seed=None):
        w.set_level(9)
        obs = [w.reset(seed=seed)[0]] + [w.reset()[0] for _ in range(4)]
        return np.array(obs)

    w = ScriptStart(TowerEnv(TowerConfig()), seed=7)
    np.testing.assert_array_equal(episodes(w), episodes(ScriptStart(TowerEnv(TowerConfig()), seed=7)))
    np.testing.assert_array_equal(episodes(w, seed=8), episodes(w, seed=8))


def test_stage_one_follows_the_policys_own_stage_zero():
    from ur7e_tower.curriculum import ScriptStart

    w = ScriptStart(TowerEnv(TowerConfig()), seed=4, chain=1.0)
    w.fixed_phase = 6  # the script opens and lifts: success within a few steps
    w.reset(seed=4, options={"stage": 0})
    e = w.unwrapped
    assert e.stage == 0
    done = False
    while not done:
        _, _, term, trunc, info = w.step(w.script(e))
        done = term or trunc
    assert info["is_success"]
    w.fixed_phase = None
    obs, info = w.reset()
    assert info.get("chained") and e.stage == 1 and e.t == 0 and info["start_phase"] == -1
    _, info = w.reset()
    assert not info.get("chained")  # only right after a stage 0 success


def test_demo_buffer_mixes_batches_and_critic_has_layernorm():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import SAC
    from torch import nn

    from ur7e_tower.curriculum import ScriptStart
    from ur7e_tower.demo_sac import DemoMixBuffer, LNSACPolicy

    w = ScriptStart(TowerEnv(TowerConfig()), seed=5)
    demo, wins = w.script_episodes(1)
    n = len(demo["obs"])
    assert n > 10 and demo["done"][-1] == 1 and set(np.unique(demo["act"][:, 4])) <= {-1.0, 1.0}
    model = SAC(LNSACPolicy, w, buffer_size=1000, batch_size=8, learning_starts=0,
                replay_buffer_class=DemoMixBuffer, replay_buffer_kwargs=dict(demo_ratio=0.5), device="cpu")
    assert any(isinstance(m, nn.LayerNorm) for m in model.critic.modules())
    model.replay_buffer.set_demos(demo["obs"], demo["act"], demo["rew"], demo["next"], demo["done"])
    model.learn(16)
    batch = model.replay_buffer.sample(8)
    assert batch.observations.shape == (8, 29) and batch.rewards.shape == (8, 1)


def test_demo_sac_clones_the_script_and_trains_with_the_bc_term():
    pytest.importorskip("stable_baselines3")
    import torch

    from ur7e_tower.curriculum import ScriptStart
    from ur7e_tower.demo_sac import DemoMixBuffer, DemoSAC, LNSACPolicy

    torch.manual_seed(0)
    w = ScriptStart(TowerEnv(TowerConfig()), seed=5)
    demo, _ = w.script_episodes(2)
    model = DemoSAC(LNSACPolicy, w, buffer_size=1000, batch_size=32, learning_starts=0,
                    replay_buffer_class=DemoMixBuffer, replay_buffer_kwargs=dict(demo_ratio=0.5), device="cpu",
                    bc_weight=1.0, q_filter=True)
    assert np.array_equal(demo["clean"][:, 4], demo["act"][:, 4])  # the noise is only on the motion
    model.replay_buffer.set_demos(demo["obs"], demo["act"], demo["rew"], demo["next"], demo["done"], demo["clean"])
    obs, act = (torch.as_tensor(demo[k]) for k in ("obs", "clean"))
    before = float(model.bc_term(obs, act)[0])
    model.pretrain_bc(300, 64)
    after = float(model.bc_term(obs, act)[0])
    assert after < 0.5 * before
    model.learn(16)
    stats = model.pop_bc_stats()
    assert stats["bc"] is not None and 0.0 <= stats["kept"] <= 1.0
    assert model.replay_buffer.last_n_demo == 16


def test_critic_target_leaves_the_entropy_out_without_backup():
    """SAC-Lite: with entropy_backup off the critic's target does not depend on alpha; with it on it does."""
    pytest.importorskip("stable_baselines3")
    import torch

    from ur7e_tower.curriculum import ScriptStart
    from ur7e_tower.demo_sac import DemoMixBuffer, DemoSAC, LNSACPolicy

    w = ScriptStart(TowerEnv(TowerConfig()), seed=5)
    demo, _ = w.script_episodes(1)
    targets = {}
    for backup in (True, False):
        model = DemoSAC(LNSACPolicy, w, buffer_size=1000, batch_size=32, learning_starts=0, seed=0,
                        replay_buffer_class=DemoMixBuffer, replay_buffer_kwargs=dict(demo_ratio=1.0), device="cpu",
                        entropy_backup=backup)
        model.replay_buffer.set_demos(demo["obs"], demo["act"], demo["rew"], demo["next"], demo["done"], demo["clean"])
        data = model.replay_buffer.sample(32)
        for alpha in (0.0, 10.0):
            torch.manual_seed(0)
            targets[backup, alpha] = model.target_q(data, torch.tensor(alpha), model.gamma)
    assert torch.allclose(targets[False, 0.0], targets[False, 10.0])
    assert not torch.allclose(targets[True, 0.0], targets[True, 10.0])


def test_grasp_clears_the_palm_on_a_tall_block():
    """The measured black block (80 mm) is taller than the fingers (60 mm): the grasp rises so the palm stays
    palm_above_top over it, and the script builds the tower without a protective stop."""
    from ur7e_tower.scene import FINGER_LEN
    from ur7e_tower.tower_env import TIP_BELOW_TCP, finger_above_bottom

    cfg = TowerConfig()
    assert finger_above_bottom(cfg, 0.04) == cfg.finger_above_bottom
    assert finger_above_bottom(cfg, 0.08) == pytest.approx(0.08 - FINGER_LEN + cfg.palm_above_top)
    cfg.mid_size = (0.04, 0.08)
    env = TowerEnv(cfg)
    for seed in range(3):
        obs, _ = env.reset(seed=seed, options={"stage": 0})
        assert env.grasp_z_off == pytest.approx(TIP_BELOW_TCP + finger_above_bottom(cfg, env.est_size[1]))
        info = run_episode(env, ScriptPolicy(ScriptedStack()), obs)
        assert info["is_success"], info
