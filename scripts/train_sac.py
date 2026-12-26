"""End-to-end tower policy with SAC and the scripted stack's episodes in the replay buffer (ur7e_tower.demo_sac).

Same environment as scripts/train_ppo_curriculum.py: TowerEnv alone at run time, episodes started partway by
the script with the same level gate, random block sizes, open/closed gripper. What changes is the learner: PPO
lost the grasp phases at level 5 in four runs, with its action std down to 0.07. Before training, the workers
play `--demos` script episodes from the plain reset; half of every SAC batch is drawn from them.
Timeouts end the episode without bootstrapping: the step count is in the observation.
Gradient steps are the cost on CPU (about 40/s here for a 256x256 SAC, batch 256), hence UTD 0.25 by default.
With demonstrations in the buffer only, the grasp phases were lost again (tower_sac_41035915); the actor now
starts as a behaviour-cloned copy of the script (`--bc-pretrain`) and keeps a cloning term on the demonstration
half of every batch (`--bc`, ur7e_tower.demo_sac.DemoSAC).

python scripts/train_sac.py --config configs/sac.yaml --out runs/tower_sac
python scripts/train_sac.py --resume runs/tower_sac/checkpoints/sac_5000000_steps.zip --level 4 --out runs/s2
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

from ur7e_tower.checkpoints import Policy, load_run, save_config, stats_file
from ur7e_tower.config import TowerConfig, from_dict, parse_args
from ur7e_tower.curriculum import MAX_LEVEL, CurriculumCallback, ScriptStart, make_script_start
from ur7e_tower.demo_sac import DemoMixBuffer, DemoSAC, LNSACPolicy
from ur7e_tower.evaluation import build_tower, evaluate_run, play_phase
from ur7e_tower.tower_env import TowerEnv


class DeterministicGate(CurriculumCallback):
    """Every `gate_every` steps, plays the deterministic policy, the one the arm runs, from each start phase in use.

    The level goes up when it succeeds often enough from all of them. The training episodes use sampled actions: in
    tower_sac_41037952 they succeeded 5-44 % from the grasp phases while the deterministic policy built the first
    block 79 % of the time from the plain reset, and the gate on them held the curriculum at level 6 for 12 hours."""

    def __init__(self, cfg: TowerConfig, threshold: float, gate_every: int, gate_episodes: int, seed: int, **kwargs):
        super().__init__(**kwargs)
        self.threshold, self.gate_every, self.gate_episodes = threshold, gate_every, gate_episodes
        self.next_print, self.next_gate = 0, gate_every
        self.det = {}
        self.tower_hist, self.best = [], -1.0
        # Every gate episode from its own script replay: one saved state per phase, used once. With the
        # training settings 20 episodes came from one or two replays, the same blocks, and the gate jumped
        # by 50 points between checks (tower_sac_41067442).
        self.env = ScriptStart(TowerEnv(cfg), seed=seed, save_prob=0.0, uses=1)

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

    def _on_step(self) -> bool:
        self.count_episodes()
        # At the last level the gate goes on, for the log only: tower_sac_41150365 reached it after 136 min
        # and printed the same numbers for the next 4 hours.
        if self.num_timesteps >= self.next_gate:
            self.next_gate = self.num_timesteps + self.gate_every
            self.det = self.gate()
            if "tower" in self.det:
                self.keep_best(self.det["tower"])
            if self.level < MAX_LEVEL and min(v for k, v in self.det.items() if k != "tower") >= self.threshold:
                self.level_up()
        if self.n_calls % 200 == 0:
            self.training_env.env_method("set_weights", self.weights())
        if self.num_timesteps >= self.next_print:
            self.next_print += 200_000
            self.report()
        return self.time_left()

    def keep_best(self, towers: float):
        """The model with the most full towers over the last three gates, in best/. tower_sac_41216771 built
        45-60 % of its towers at 3-4M steps and 5-10 % at 7M: the final model is not the one to keep."""
        self.tower_hist.append(towers)
        score = float(np.mean(self.tower_hist[-3:]))
        if len(self.tower_hist) >= 3 and score > self.best:
            self.best = score
            best = self.out / "best"
            best.mkdir(exist_ok=True)
            self.model.save(best / "best_model")
            self.training_env.save(str(best / "vecnormalize.pkl"))
            (best / "info.json").write_text(json.dumps(
                {"steps": self.num_timesteps, "towers_last_3_gates": self.tower_hist[-3:]}))

    def extra(self) -> dict:
        model, std = self.model, None
        if model.replay_buffer.size() > 0:
            with torch.no_grad():
                obs = model.replay_buffer.sample(1024, self.training_env).observations
                std = model.actor.get_action_dist_params(obs)[1].exp().mean(0)
            std = [round(float(x), 2) for x in std]
        return {"deterministic_by_start": self.det, "action_std": std,
                "alpha": round(float(model.log_ent_coef.detach().exp()), 4), **model.pop_bc_stats()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/tower_sac"))
    ap.add_argument("--timesteps", type=int, default=20_000_000)
    ap.add_argument("--n-envs", type=int, default=os.cpu_count())
    ap.add_argument("--level", type=int, default=0, help="curriculum level to start at")
    ap.add_argument("--resume", type=Path, help="run folder or model zip to continue from")
    ap.add_argument("--demos", type=int, default=2000, help="script episodes for the demonstration buffer")
    ap.add_argument("--demo-ratio", type=float, default=0.5, help="share of every batch from the demonstrations")
    ap.add_argument("--bc", type=float, default=0.4, help="weight of the cloning term (TD3+BC: 0.4), 0: plain SAC")
    ap.add_argument("--bc-grip", type=float, default=0.0, help="gripper weight in the cloning term after pre-training")
    ap.add_argument("--det", type=float, default=0.0, help="weight of -Q at the mean action in the actor loss")
    ap.add_argument("--q-filter", action="store_true", help="clone only where the critic prefers the script")
    ap.add_argument("--entropy-backup", action="store_true",
                    help="keep -alpha * log pi in the critic's target (plain SAC); off: SAC-Lite, see demo_sac.py")
    ap.add_argument("--bc-pretrain", type=int, default=50_000, help="actor-only cloning steps before training")
    ap.add_argument("--utd", type=float, default=0.25, help="gradient steps per environment step")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--net", type=int, nargs="+", default=[256, 256], help="hidden layers, actor and critics")
    ap.add_argument("--buffer", type=int, default=3_000_000)
    ap.add_argument("--threads", type=int, default=8, help="torch threads for the gradient steps")
    ap.add_argument("--threshold", type=float, default=0.5, help="success from every start phase in use to level up")
    ap.add_argument("--gate-every", type=int, default=200_000, help="steps between deterministic gate checks")
    ap.add_argument("--gate-episodes", type=int, default=20, help="deterministic episodes per start phase")
    ap.add_argument("--window", type=int, default=200, help="episodes per start phase that count")
    ap.add_argument("--gamma", type=float, default=0.99, help="SAC discount, also the reward shaping one")
    ap.add_argument("--timeout-penalty", type=float, default=3.0, help="reward lost when the steps run out")
    ap.add_argument("--max-minutes", type=float, help="stop training after this long, then save and evaluate")
    ap.add_argument("--eval-towers", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = parse_args(ap)
    torch.set_num_threads(args.threads)
    run = load_run(args.resume) if args.resume else None
    cfg = from_dict(TowerConfig, {**(asdict(run.cfg) if run else {}), **args.env, "shaping_gamma": args.gamma,
                                  "timeout_penalty": args.timeout_penalty})
    save_config(args.out, cfg, args, "sac", curriculum=True)
    venv = SubprocVecEnv([make_script_start(cfg, args.level, args.seed + 1000 * i) for i in range(args.n_envs)])

    t0 = time.time()
    per = -(-args.demos // args.n_envs)
    parts = venv.env_method("script_episodes", per)
    demo = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    wins = sum(p[1] for p in parts)
    print(f"demonstrations: {per * args.n_envs} script episodes, {wins / (per * args.n_envs):.2f} success, "
          f"{len(demo['obs'])} transitions, {(time.time() - t0) / 60:.1f} min", flush=True)

    if run:
        venv = VecNormalize.load(str(stats_file(run.model)), venv)
        venv.norm_reward = False
        model = DemoSAC.load(run.model, env=venv, device="cpu")
        model.learning_starts = model.num_timesteps + 20_000  # refill the online buffer first
        model.tensorboard_log = str(args.out)
        model.bc_weight, model.q_filter, model.bc_stats = args.bc, args.q_filter, {"bc": [], "kept": []}
        model.bc_grip, model.det_weight, model.entropy_backup = args.bc_grip, args.det, args.entropy_backup
        print(f"resuming from {run.model} at level {args.level}", flush=True)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=args.gamma)
        venv.obs_rms.update(demo["obs"])
        model = DemoSAC(LNSACPolicy, venv, buffer_size=args.buffer, batch_size=args.batch, learning_rate=3e-4,
                        gamma=args.gamma, tau=0.005, learning_starts=20_000, train_freq=1,
                        gradient_steps=max(1, round(args.utd * args.n_envs)), ent_coef="auto",
                        replay_buffer_class=DemoMixBuffer,
                        replay_buffer_kwargs=dict(demo_ratio=args.demo_ratio, handle_timeout_termination=False),
                        policy_kwargs=dict(net_arch=args.net), seed=args.seed, device="cpu", verbose=0,
                        tensorboard_log=str(args.out), bc_weight=args.bc, q_filter=args.q_filter,
                        bc_grip=args.bc_grip, det_weight=args.det, entropy_backup=args.entropy_backup)
    model.replay_buffer.set_demos(demo["obs"], demo["act"], demo["rew"], demo["next"], demo["done"], demo["clean"])
    if args.bc_pretrain and not run:
        t0 = time.time()
        loss = model.pretrain_bc(args.bc_pretrain, args.batch)
        print(f"behaviour cloning: {args.bc_pretrain} steps, loss {loss:.4f}, {(time.time() - t0) / 60:.1f} min",
              flush=True)
        model.save(args.out / "bc_model")
        venv.save(str(args.out / "bc_vecnormalize.pkl"))

    curriculum = DeterministicGate(cfg, args.threshold, args.gate_every, args.gate_episodes,
                                   seed=args.seed + 99_000, out=args.out, level=args.level, window=args.window,
                                   max_minutes=args.max_minutes)
    checkpoints = CheckpointCallback(save_freq=max(1_000_000 // args.n_envs, 1),
                                     save_path=str(args.out / "checkpoints"), name_prefix="sac",
                                     save_vecnormalize=True)
    model.learn(total_timesteps=args.timesteps, callback=[checkpoints, curriculum], reset_num_timesteps=not run)
    curriculum.report("end of training")
    model.save(args.out / "final_model")
    venv.save(str(args.out / "vecnormalize.pkl"))
    venv.close()

    result = {"curriculum": curriculum.history[-1],
              "eval": evaluate_run(args.out / "final_model.zip", args.eval_towers)}
    if (args.out / "best").exists():
        result["best"] = json.loads((args.out / "best" / "info.json").read_text())
        result["eval_best"] = evaluate_run(args.out / "best", args.eval_towers)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
