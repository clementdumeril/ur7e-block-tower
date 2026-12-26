import mujoco
import numpy as np

from ur7e_tower.config import TowerConfig
from ur7e_tower.curriculum import ScriptStart, frontier, restore, snapshot
from ur7e_tower.tower_env import TowerEnv


def test_frontier():
    assert [frontier(level) for level in (0, 7, 8, 9)] == [7, 0, -1, -1]


def test_script_hands_over_at_a_phase_in_use():
    w = ScriptStart(TowerEnv(TowerConfig()), seed=3)
    w.set_level(3)
    obs, info = w.reset(seed=3)
    assert obs.shape == (29,) and w.unwrapped.t == 0
    assert 4 <= info["start_phase"] <= 7
    *_, info = w.step(np.zeros(5))
    assert "start_phase" in info


def test_seeds_the_env_it_wraps():
    """The same seed gives the same episodes, set in the constructor or by reset, whatever was played before."""
    def episodes(w, seed=None):
        w.set_level(9)
        return np.array([w.reset(seed=seed)[0]] + [w.reset()[0] for _ in range(4)])

    w = ScriptStart(TowerEnv(TowerConfig()), seed=7)
    np.testing.assert_array_equal(episodes(w), episodes(ScriptStart(TowerEnv(TowerConfig()), seed=7)))
    np.testing.assert_array_equal(episodes(w, seed=8), episodes(w, seed=8))


def test_restored_state_continues_the_same_way(env):
    actions = np.random.default_rng(0).uniform(-1, 1, (20, 5))
    env.reset(seed=6)
    env.step(actions[0])
    state = snapshot(env)
    first = [env.step(a)[0] for a in actions]
    env.reset(seed=7)
    restore(env, state)
    np.testing.assert_allclose([env.step(a)[0] for a in actions], first, atol=1e-6)


def test_restore_forgets_a_diverged_episode(env):
    env.reset(seed=6)
    state = snapshot(env)
    env.data.warning.number[mujoco.mjtWarning.mjWARN_BADQACC] = 1
    assert env.step(np.zeros(5))[4].get("unstable")
    restore(env, state)
    assert not env.step(np.zeros(5))[4].get("unstable")


def test_stage_one_follows_the_policys_own_stage_zero():
    w = ScriptStart(TowerEnv(TowerConfig()), seed=4, chain=1.0)
    w.fixed_phase = 6  # the script opens and lifts: success within a few steps
    w.reset(seed=4, options={"stage": 0})
    e = w.unwrapped
    assert e.stage == 0
    done = False
    while not done:
        _, _, terminated, truncated, info = w.step(w.script(e))
        done = terminated or truncated
    assert info["is_success"]
    w.fixed_phase = None
    _, info = w.reset()
    assert info.get("chained") and e.stage == 1 and e.t == 0 and info["start_phase"] == -1
    _, info = w.reset()
    assert not info.get("chained")  # only right after a stage 0 success
