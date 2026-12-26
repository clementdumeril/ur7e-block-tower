"""Train an end-to-end tower policy with SAC and scripted demonstrations (SAC-Lite).

python scripts/train_sac.py --config configs/sac.yaml --out runs/tower_sac
python scripts/train_sac.py --config configs/sac.yaml --resume runs/tower_sac --out runs/tower_sac2

1. The workers play --demos episodes of the scripted stack; half of every batch is drawn from them.
2. The actor is pre-trained as a behaviour-cloned copy of the script (ur7e_tower/demo_sac.py).
3. SAC trains on episodes that the script starts partway; the start moves one phase earlier once the deterministic
   policy succeeds often enough from every start phase in use (ur7e_tower/curriculum.py). Block sizes are random at
   every reset. best/ keeps the checkpoint that builds the most full towers.
4. The final and the best model build full towers on the measured and on random blocks (summary.json).

Timeouts end the episode without bootstrapping and cost --timeout-penalty, although the policy does not see the clock.
"""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from ur7e_tower.checkpoints import Policy, load_run, run_level, save_config, stats_file
from ur7e_tower.config import TowerConfig, from_dict, parse_args
from ur7e_tower.curriculum import MAX_LEVEL, CurriculumCallback, ScriptStart, make_script_start
from ur7e_tower.demo_sac import DemoMixBuffer, DemoSAC, LNSACPolicy
from ur7e_tower.evaluation import build_tower, evaluate_run, play_phase
from ur7e_tower.tower_env import TowerEnv

LEARNING_STARTS = 20_000  # online steps in the buffer before the first gradient step


class DeterministicGate(CurriculumCallback):
    """Every `gate_every` steps, plays the deterministic policy, the one the arm runs, from each start phase in use.

    The level goes up when it succeeds often enough from all of them; the training episodes, with sampled actions,
    say little about it. From level 8 the gate also builds full towers, to keep the best model."""

    def __init__(self, cfg: TowerConfig, threshold: float, gate_every: int, gate_episodes: int, seed: int, **kwargs):
        super().__init__(**kwargs)
        self.threshold, self.gate_every, self.gate_episodes = threshold, gate_every, gate_episodes
        self.success = {}  # of the last gate, per start phase and for full towers
        self.towers, self.best = [], -1.0
        # One saved state per script replay, used once, so that gate episodes are independent.
        self.env = ScriptStart(TowerEnv(cfg), seed=seed, save_prob=0.0, uses=1)

    def _on_training_start(self) -> None:
        self.next_report = self.model.num_timesteps
        self.next_gate = self.model.num_timesteps + self.gate_every

    def _on_step(self) -> bool:
        self.count_episodes()
        if self.num_timesteps >= self.next_gate:
            self.next_gate = self.num_timesteps + self.gate_every
            self.success = self.gate()
            if "tower" in self.success:
                self.keep_best(self.success["tower"])
            phases = [v for k, v in self.success.items() if k != "tower"]
            if self.level < MAX_LEVEL and min(phases) >= self.threshold:
                self.level_up()
        if self.n_calls % 200 == 0:
            self.training_env.env_method("set_weights", self.weights())
        if self.num_timesteps >= self.next_report:
            self.next_report += 200_000
            self.report()
        return self.time_left()

    def gate(self) -> dict:
        """Success rate per start phase, and of full towers once the plain reset is in use."""
        policy = Policy(self.model.predict, self.training_env.normalize_obs, open_close=True)
        n = self.gate_episodes
        out = {p: round(play_phase(self.env, policy, p, n)[0]["success"] / n, 2) for p in self.active()}
        if -1 in out:
            built = 0
            for _ in range(n):
                self.env.new_sizes()
                built += build_tower(self.env.unwrapped, policy)["built"]
            out["tower"] = round(built / n, 2)
        return out

    def keep_best(self, towers: float):
        """Saves the model with the most full towers over the last three gates in best/: success can drop later."""
        self.towers.append(towers)
        score = float(np.mean(self.towers[-3:]))
        if len(self.towers) >= 3 and score > self.best:
            self.best = score
            best = self.out / "best"
            best.mkdir(exist_ok=True)
            self.model.save(best / "best_model")
            self.training_env.save(str(best / "vecnormalize.pkl"))
            (best / "info.json").write_text(json.dumps(
                {"steps": self.num_timesteps, "towers_last_3_gates": self.towers[-3:]}))

    def extra(self) -> dict:
        model, std = self.model, None
        if model.replay_buffer.size() > 0:
            with torch.no_grad():
                obs = model.replay_buffer.sample(1024, self.training_env).observations
                std = model.actor.get_action_dist_params(obs)[1].exp().mean(0)
            std = [round(float(x), 2) for x in std]
        return {"deterministic_by_start": self.success, "action_std": std,
                "alpha": round(float(model.log_ent_coef.detach().exp()), 4), **model.pop_bc_stats()}


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/tower_sac"), help="run folder")
    ap.add_argument("--timesteps", type=int, default=20_000_000, help="environment steps, over all environments")
    ap.add_argument("--max-minutes", type=float, help="stop training after this long, then save and evaluate")
    ap.add_argument("--n-envs", type=int, default=os.cpu_count(), help="parallel environments")
    ap.add_argument("--threads", type=int, default=8, help="torch threads for the gradient steps")
    ap.add_argument("--resume", type=Path,
                    help="run folder or model zip to continue from; the other flags apply as for a new run")
    ap.add_argument("--seed", type=int, default=0, help="to compare seeds, space them by at least --n-envs")
    ap.add_argument("--eval-towers", type=int, default=100, help="towers per block set in the final evaluation")

    sac = ap.add_argument_group("SAC")
    sac.add_argument("--gamma", type=float, default=0.99, help="discount, also of the reward shaping")
    sac.add_argument("--timeout-penalty", type=float, default=3.0, help="reward lost when the steps run out")
    sac.add_argument("--buffer", type=int, default=3_000_000, help="replay buffer size")
    sac.add_argument("--batch", type=int, default=256, help="batch size, demonstrations included")
    sac.add_argument("--utd", type=float, default=0.25, help="gradient steps per environment step")
    sac.add_argument("--net", type=int, nargs="+", default=[256, 256], help="hidden layers, actor and critics")
    sac.add_argument("--entropy-backup", action="store_true",
                     help="keep the entropy term in the critic's target (plain SAC instead of SAC-Lite)")

    demo = ap.add_argument_group("demonstrations")
    demo.add_argument("--demos", type=int, default=2000, help="script episodes for the demonstration buffer")
    demo.add_argument("--demo-ratio", type=float, default=0.5, help="share of every batch from the demonstrations")
    demo.add_argument("--bc-pretrain", type=int, default=50_000, help="actor-only cloning steps, new models only")
    demo.add_argument("--bc", type=float, default=0.4, help="weight of the cloning term, 0: none")
    demo.add_argument("--bc-grip", type=float, default=0.0, help="gripper weight in it after pre-training")
    demo.add_argument("--q-filter", action="store_true", help="clone only where the critic prefers the script")
    demo.add_argument("--det", type=float, default=0.0, help="weight of -Q at the mean action in the actor loss")

    cur = ap.add_argument_group("curriculum")
    cur.add_argument("--level", type=int, help="level to start at; by default 0, or the resumed folder's")
    cur.add_argument("--threshold", type=float, default=0.5, help="success from every start phase in use to level up")
    cur.add_argument("--gate-every", type=int, default=200_000, help="steps between deterministic gate checks")
    cur.add_argument("--gate-episodes", type=int, default=20, help="deterministic episodes per start phase")
    cur.add_argument("--window", type=int, default=200, help="training episodes per start phase in the log")
    return parse_args(ap)


def collect_demos(venv, episodes: int) -> dict:
    """At least `episodes` script episodes from the workers, as arrays of transitions."""
    t0 = time.time()
    per_env = -(-episodes // venv.num_envs)
    data, wins = zip(*venv.env_method("script_episodes", per_env))
    demo = {k: np.concatenate([d[k] for d in data]) for k in data[0]}
    n = per_env * venv.num_envs
    print(f"demonstrations: {n} script episodes, {sum(wins) / n:.2f} success, {len(demo['obs'])} transitions, "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    return demo


def make_model(args, venv, run, demo: dict) -> DemoSAC:
    """A new model, or the one of `run` with its observation statistics, and the demonstrations in its buffer."""
    settings = dict(
        learning_rate=3e-4, gamma=args.gamma, tau=0.005, buffer_size=args.buffer, batch_size=args.batch, train_freq=1,
        gradient_steps=max(1, round(args.utd * args.n_envs)), entropy_backup=args.entropy_backup,
        replay_buffer_kwargs=dict(demo_ratio=args.demo_ratio, handle_timeout_termination=False),
        policy_kwargs=dict(net_arch=args.net, use_sde=False), bc_weight=args.bc, bc_grip=args.bc_grip,
        q_filter=args.q_filter, det_weight=args.det, seed=args.seed, device="cpu", tensorboard_log=str(args.out))
    if run:
        print(f"resuming from {run.model} at level {args.level}", flush=True)
        venv = VecNormalize.load(str(stats_file(run.model)), venv)
        model = DemoSAC.load(run.model, env=venv, **settings)
        model.learning_starts = model.num_timesteps + LEARNING_STARTS  # the online buffer is not saved
        model.pop_bc_stats()
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=args.gamma)
        venv.obs_rms.update(demo["obs"])
        model = DemoSAC(LNSACPolicy, venv, learning_starts=LEARNING_STARTS, ent_coef="auto",
                        replay_buffer_class=DemoMixBuffer, **settings)
    model.replay_buffer.set_demos(demo["obs"], demo["act"], demo["rew"], demo["next"], demo["done"], demo["clean"])
    return model


def pretrain(args, model: DemoSAC):
    t0 = time.time()
    loss = model.pretrain_bc(args.bc_pretrain, args.batch)
    print(f"behaviour cloning: {args.bc_pretrain} steps, loss {loss:.4f}, {(time.time() - t0) / 60:.1f} min",
          flush=True)
    model.save(args.out / "bc_model")
    model.get_vec_normalize_env().save(str(args.out / "bc_vecnormalize.pkl"))


def main():
    args = parse()
    torch.set_num_threads(args.threads)
    run = load_run(args.resume) if args.resume else None
    if args.level is None:
        args.level = run_level(run) if run and args.resume.is_dir() else 0
    cfg = from_dict(TowerConfig, {**(asdict(run.cfg) if run else {}), **args.env, "shaping_gamma": args.gamma,
                                  "timeout_penalty": args.timeout_penalty})
    save_config(args.out, cfg, args, "sac", curriculum=True)

    venv = SubprocVecEnv([make_script_start(cfg, args.level, args.seed + 1000 * i) for i in range(args.n_envs)])
    model = make_model(args, venv, run, collect_demos(venv, args.demos))
    if args.bc_pretrain and not run:
        pretrain(args, model)

    curriculum = DeterministicGate(cfg, args.threshold, args.gate_every, args.gate_episodes,
                                   seed=args.seed + 99_000, out=args.out, level=args.level, window=args.window,
                                   max_minutes=args.max_minutes)
    checkpoints = CheckpointCallback(save_freq=max(1_000_000 // args.n_envs, 1),
                                     save_path=str(args.out / "checkpoints"), name_prefix="sac",
                                     save_vecnormalize=True)
    model.learn(total_timesteps=args.timesteps, callback=[checkpoints, curriculum], reset_num_timesteps=not run)
    curriculum.report("end of training")
    model.save(args.out / "final_model")
    model.get_vec_normalize_env().save(str(args.out / "vecnormalize.pkl"))
    model.get_env().close()

    result = {"curriculum": curriculum.history[-1],
              "eval": evaluate_run(args.out / "final_model.zip", args.eval_towers)}
    if (args.out / "best").exists():
        result["best"] = json.loads((args.out / "best" / "info.json").read_text())
        result["eval_best"] = evaluate_run(args.out / "best", args.eval_towers)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
