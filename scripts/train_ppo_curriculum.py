"""Train an end-to-end tower policy with PPO, on episodes that the script starts partway.

python scripts/train_ppo_curriculum.py --config configs/ppo_curriculum.yaml --out runs/tower_cur
python scripts/train_ppo_curriculum.py --resume runs/tower_cur --out runs/tower_cur2  # newest model, its level

The start moves one phase earlier once training episodes succeed often enough from every start phase in use
(ur7e_tower/curriculum.py). Block sizes are random at every reset. The last step builds full towers, without the
script, on the measured and on random blocks (summary.json).
"""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from ur7e_tower.checkpoints import load_run, run_level, save_config, stats_file
from ur7e_tower.config import TowerConfig, from_dict, parse_args
from ur7e_tower.curriculum import MAX_LEVEL, CurriculumCallback, make_script_start
from ur7e_tower.evaluation import evaluate_run

N_STEPS = 512  # per environment and rollout


class SuccessGate(CurriculumCallback):
    """Level up once training episodes succeed often enough from every start phase in use, not only the earliest:
    a policy can forget the later ones."""

    def __init__(self, threshold: float, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold

    def _on_step(self) -> bool:
        self.count_episodes()
        phases = [self.phase[p] for p in self.active()]
        if (self.level < MAX_LEVEL and all(len(q) == q.maxlen for q in phases)
                and min(np.mean(q) for q in phases) >= self.threshold):
            self.level_up()
        return self.time_left()

    def _on_rollout_end(self) -> None:
        self.training_env.env_method("set_weights", self.weights())
        if self.n_calls % (20 * N_STEPS) < N_STEPS:  # every 20 rollouts
            self.report()

    def extra(self) -> dict:
        return {"action_std": [round(float(x), 2) for x in self.model.policy.log_std.exp().detach().numpy()]}


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/tower_cur"), help="run folder")
    ap.add_argument("--timesteps", type=int, default=20_000_000, help="environment steps, over all environments")
    ap.add_argument("--max-minutes", type=float, help="stop training after this long, then save and evaluate")
    ap.add_argument("--n-envs", type=int, default=os.cpu_count(), help="parallel environments")
    ap.add_argument("--resume", type=Path, help="run folder or model zip to continue from")
    ap.add_argument("--level", type=int, help="curriculum level to start at; by default 0, or the resumed folder's")
    ap.add_argument("--threshold", type=float, default=0.5, help="success from every start phase in use to level up")
    ap.add_argument("--window", type=int, default=200, help="episodes per start phase that count")
    ap.add_argument("--log-std-init", type=float, default=-1.2, help="initial log std of the actions, new models only")
    ap.add_argument("--gamma", type=float, default=0.995, help="discount, also of the reward shaping")
    ap.add_argument("--timeout-penalty", type=float, default=3.0, help="reward lost when the steps run out")
    ap.add_argument("--eval-towers", type=int, default=100, help="towers per block set in the final evaluation")
    ap.add_argument("--seed", type=int, default=0, help="to compare seeds, space them by at least --n-envs")
    return parse_args(ap)


def make_model(args, venv, run):
    """A new model, or the one of `run` with its observation statistics."""
    if run:
        print(f"resuming from {run.model} at level {args.level}", flush=True)
        venv = VecNormalize.load(str(stats_file(run.model)), venv)
        venv.gamma = args.gamma
        return PPO.load(run.model, env=venv, device="cpu", gamma=args.gamma, seed=args.seed,
                        tensorboard_log=str(args.out))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=args.gamma)
    return PPO("MlpPolicy", venv, n_steps=N_STEPS, batch_size=1024, n_epochs=8, learning_rate=3e-4, gamma=args.gamma,
               gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=args.seed, device="cpu", verbose=0,
               tensorboard_log=str(args.out),
               policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=args.log_std_init))


def main():
    args = parse()
    run = load_run(args.resume) if args.resume else None
    if args.level is None:
        args.level = run_level(run) if run and args.resume.is_dir() else 0
    cfg = from_dict(TowerConfig, {**(asdict(run.cfg) if run else {}), **args.env, "shaping_gamma": args.gamma,
                                  "timeout_penalty": args.timeout_penalty})
    save_config(args.out, cfg, args, "ppo", curriculum=True)

    venv = SubprocVecEnv([make_script_start(cfg, args.level, args.seed + 1000 * i) for i in range(args.n_envs)])
    model = make_model(args, venv, run)
    curriculum = SuccessGate(args.threshold, out=args.out, level=args.level, window=args.window,
                             max_minutes=args.max_minutes)
    checkpoints = CheckpointCallback(save_freq=max(1_000_000 // args.n_envs, 1),
                                     save_path=str(args.out / "checkpoints"), name_prefix="ppo",
                                     save_vecnormalize=True)
    model.learn(total_timesteps=args.timesteps, callback=[checkpoints, curriculum], reset_num_timesteps=not run)
    curriculum.report("end of training")
    model.save(args.out / "final_model")
    model.get_vec_normalize_env().save(str(args.out / "vecnormalize.pkl"))
    model.get_env().close()

    result = {"curriculum": curriculum.history[-1],
              "eval": evaluate_run(args.out / "final_model.zip", args.eval_towers)}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
