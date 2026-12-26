import json
import pickle
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from ur7e_tower.checkpoints import load_run, model_file, save_config, stats_file
from ur7e_tower.config import MEASURED_BLOCKS, TowerConfig
from ur7e_tower.evaluation import evaluate_towers, summarize

ROOT = Path(__file__).resolve().parents[1]
TOWER_V6 = ROOT / "runs" / "tower_v6"


def test_released_policy_builds_towers():
    """tower_v6 from the files in the repository, in the environment of its own config.json."""
    run = load_run(TOWER_V6 / "policy.npz")
    assert run.residual and not run.curriculum and run.cfg.mid_size == (0.04, 0.08)
    towers = evaluate_towers(run.make_env(), run.policy(), 4, sizes=MEASURED_BLOCKS)
    assert summarize(towers)["full_tower"] >= 0.75, [t["outcomes"] for t in towers]


def test_older_config_gets_its_legacy_values():
    """tower_v6 predates both observation flags. With today's defaults instead it builds no tower."""
    saved = json.loads((TOWER_V6 / "config.json").read_text())["env"]
    assert not {"time_in_obs", "carry_in_obs", "palm_above_top"} & saved.keys()
    cfg = load_run(TOWER_V6 / "policy.npz").cfg
    assert cfg.time_in_obs and not cfg.carry_in_obs
    assert cfg.palm_above_top == TowerConfig().palm_above_top


def test_config_round_trip(tmp_path):
    cfg = TowerConfig(shaping_gamma=0.99, timeout_penalty=3.0, mid_size=(0.03, 0.06))
    save_config(tmp_path, cfg, Namespace(seed=0, out=tmp_path), "sac", curriculum=True)
    (tmp_path / "best").mkdir()
    (tmp_path / "best" / "best_model.zip").touch()
    run = load_run(tmp_path / "best")
    assert run.cfg == cfg and run.folder == tmp_path
    assert (run.algo, run.task, run.residual, run.curriculum) == ("sac", "tower", False, True)


def test_unknown_config_field_is_an_error(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"env": {"no_such_field": 1}, "args": {}}))
    (tmp_path / "final_model.zip").touch()
    with pytest.raises(TypeError):
        load_run(tmp_path)


def test_model_and_statistics_files(tmp_path):
    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    for n in (900, 1000):
        (ckpt / f"ppo_{n}_steps.zip").touch()
    newest = model_file(tmp_path)
    assert newest.name == "ppo_1000_steps.zip"
    with pytest.raises(FileNotFoundError):  # never evaluate without the observation statistics
        stats_file(newest)
    (ckpt / "ppo_vecnormalize_1000_steps.pkl").touch()
    assert stats_file(newest).name == "ppo_vecnormalize_1000_steps.pkl"


def test_pickles_with_the_old_module_name_load():
    from ur7e_tower.demo_sac import LNSACPolicy

    old = pickle.dumps(LNSACPolicy, protocol=0).replace(b"ur7e_tower.demo_sac", b"pensig.rlpd")
    assert b"pensig.rlpd" in old and pickle.loads(old) is LNSACPolicy


def test_top_package_imports_without_mujoco():
    """The robot computer imports ur7e_tower.scripted_stack and has no MuJoCo."""
    code = "import sys, ur7e_tower; assert 'mujoco' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
