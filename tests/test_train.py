import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ur7e_tower.checkpoints import load_run

ROOT = Path(__file__).resolve().parents[1]


def test_train_ppo_writes_a_run_that_loads(tmp_path):
    """The shortest training that updates the network once."""
    subprocess.run([sys.executable, "scripts/train_ppo.py", "--residual", "--timesteps", "512", "--n-envs", "1",
                    "--out", str(tmp_path)], cwd=ROOT, check=True, capture_output=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"})
    run = load_run(tmp_path)
    env, policy = run.make_env(), run.policy()
    assert run.residual and run.cfg.carry_in_obs
    action = policy(env, env.reset(seed=0)[0])
    assert action.shape == (5,) and np.all(np.abs(action) <= 1)
