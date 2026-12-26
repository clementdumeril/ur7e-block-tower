"""Train a residual or end-to-end policy with PPO on parallel MuJoCo environments.

python scripts/train_ppo.py --config configs/residual_photo.yaml --out runs/tower_v5
python scripts/train_ppo.py --config configs/residual_measured.yaml --out runs/tower_v6
python scripts/train_ppo.py --task pen --residual --timesteps 4000000 --out runs/residual
tensorboard --logdir runs
"""

import argparse
import os
from dataclasses import asdict
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from ur7e_tower.checkpoints import load_run, save_config, stats_file
from ur7e_tower.config import block_sizes, from_dict, parse_args
from ur7e_tower.residual import TASKS


def make_env(task: str, residual: bool, cfg, seed: int):
    def thunk():
        env = TASKS[task][2 if residual else 1](cfg)
        env.reset(seed=seed)
        return env
    return thunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=8_000_000)
    ap.add_argument("--n-envs", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=Path("runs/tower_ppo"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", choices=TASKS, default="tower")
    ap.add_argument("--residual", action="store_true", help="learn a correction on top of the scripted controller")
    ap.add_argument("--resume", type=Path, help="run folder or model zip to continue from, in its environment")
    ap.add_argument("--log-std-init", type=float, help="initial exploration (log std of the actions)")
    ap.add_argument("--block-sizes", type=float, nargs=6, metavar="M",
                    help="tower only: width and height of the base, middle and top blocks, instead of TowerConfig's")
    args = parse_args(ap)
    if args.block_sizes and args.task != "tower":
        ap.error("--block-sizes is for --task tower")
    run = load_run(args.resume) if args.resume else None
    if run and (run.task, run.residual) != (args.task, args.residual):
        ap.error(f"{args.resume} was trained with --task {run.task}{' --residual' if run.residual else ''}")
    env_cfg = {**(asdict(run.cfg) if run else {}), **args.env}
    if args.block_sizes:
        env_cfg |= block_sizes(args.block_sizes)
    cfg = from_dict(TASKS[args.task][0], env_cfg)
    if args.log_std_init is None:
        # The tower leaves 5 mm per side around the black block: an initial std of 0.3 (a 2 mm random step per
        # period) took the scripted stack from 50 % to 20 % of placements, and PPO never recovered from there.
        args.log_std_init = -0.7 if not args.residual else (-2.3 if args.task == "tower" else -1.2)

    save_config(args.out, cfg, args, "ppo", args.task, args.residual)
    venv = SubprocVecEnv([make_env(args.task, args.residual, cfg, args.seed + 1000 * i) for i in range(args.n_envs)])
    venv = VecMonitor(venv, info_keywords=("is_success", "dropped", "stopped"))
    if run:
        venv = VecNormalize.load(str(stats_file(run.model)), venv)
        model = PPO.load(run.model, env=venv, device="cpu")
        model.tensorboard_log = str(args.out)  # not the run it was loaded from, maybe a Windows path
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.98)
        model = PPO(
            "MlpPolicy", venv,
            n_steps=512, batch_size=1024, n_epochs=8,
            learning_rate=3e-4, gamma=0.98, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=args.log_std_init),
            tensorboard_log=str(args.out), seed=args.seed, device="cpu", verbose=1,
        )

    class SaveNormalize(BaseCallback):
        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            venv.save(str(args.out / "vecnormalize.pkl"))

    checkpoints = CheckpointCallback(save_freq=max(500_000 // args.n_envs, 1), save_path=str(args.out / "checkpoints"),
                                     name_prefix="ppo", save_vecnormalize=True)
    model.learn(total_timesteps=args.timesteps, callback=[checkpoints, SaveNormalize()],
                reset_num_timesteps=not run)
    model.save(args.out / "final_model")
    venv.save(str(args.out / "vecnormalize.pkl"))
    venv.close()


if __name__ == "__main__":
    main()
