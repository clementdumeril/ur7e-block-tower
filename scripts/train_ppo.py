"""Train a residual or end-to-end policy with PPO.

python scripts/train_ppo.py --config configs/residual_photo.yaml --out runs/tower_v5
python scripts/train_ppo.py --config configs/residual_measured.yaml --out runs/tower_v6_new
python scripts/train_ppo.py --task pen --residual --timesteps 4000000 --out runs/residual

The run folder gets config.json (settings, seed, git commit), checkpoints, TensorBoard logs and the final model.
"""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from ur7e_tower.checkpoints import load_run, save_config, stats_file
from ur7e_tower.config import from_dict, parse_args
from ur7e_tower.residual import TASKS

GAMMA = 0.98  # also TowerConfig.shaping_gamma


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/tower_ppo"), help="run folder")
    ap.add_argument("--task", choices=TASKS, default="tower", help="environment")
    ap.add_argument("--residual", action="store_true", help="learn a correction on top of the scripted controller")
    ap.add_argument("--timesteps", type=int, default=8_000_000, help="environment steps, over all environments")
    ap.add_argument("--n-envs", type=int, default=os.cpu_count(), help="parallel environments")
    ap.add_argument("--resume", type=Path, help="run folder or model zip to continue from, in its environment")
    ap.add_argument("--log-std-init", type=float,
                    help="initial log std of the actions; by default -0.7, residual: -2.3 (tower), -1.2 (pen)")
    ap.add_argument("--seed", type=int, default=0, help="to compare seeds, space them by at least --n-envs")
    args = parse_args(ap)
    if args.resume and args.log_std_init is not None:
        ap.error("--log-std-init is for new models; a resumed one keeps its own std")
    if not args.resume and args.log_std_init is None:
        # The tower leaves 5 mm per side around the black block: more noise breaks the script's placements.
        args.log_std_init = -0.7 if not args.residual else {"tower": -2.3, "pen": -1.2}[args.task]
    return args


def make_env(env_cls, cfg, seed: int):
    def thunk():
        env = env_cls(cfg)
        env.reset(seed=seed)
        return env
    return thunk


def make_model(args, venv, run):
    """A new model, or the one of `run` with its observation statistics."""
    if run:
        venv = VecNormalize.load(str(stats_file(run.model)), venv)
        return PPO.load(run.model, env=venv, device="cpu", seed=args.seed, tensorboard_log=str(args.out))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=GAMMA)
    return PPO("MlpPolicy", venv, n_steps=512, batch_size=1024, n_epochs=8, learning_rate=3e-4, gamma=GAMMA,
               gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, seed=args.seed, device="cpu", verbose=1,
               tensorboard_log=str(args.out),
               policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=args.log_std_init))


def main():
    args = parse()
    run = load_run(args.resume) if args.resume else None
    if run and (run.task, run.residual) != (args.task, args.residual):
        raise SystemExit(f"{args.resume} was trained with --task {run.task}{' --residual' if run.residual else ''}")
    config_cls, env_cls, residual_cls = TASKS[args.task]
    cfg = from_dict(config_cls, {**(asdict(run.cfg) if run else {}), **args.env})
    save_config(args.out, cfg, args, "ppo", args.task, args.residual)

    env_cls = residual_cls if args.residual else env_cls
    venv = SubprocVecEnv([make_env(env_cls, cfg, args.seed + 1000 * i) for i in range(args.n_envs)])
    model = make_model(args, VecMonitor(venv, info_keywords=("is_success", "dropped", "stopped")), run)
    checkpoints = CheckpointCallback(save_freq=max(500_000 // args.n_envs, 1), save_path=str(args.out / "checkpoints"),
                                     name_prefix="ppo", save_vecnormalize=True)
    model.learn(total_timesteps=args.timesteps, callback=checkpoints, reset_num_timesteps=not run)
    model.save(args.out / "final_model")
    model.get_vec_normalize_env().save(str(args.out / "vecnormalize.pkl"))
    model.get_env().close()


if __name__ == "__main__":
    main()
