"""Build towers by planning in a learned world model, without a policy network (as in PETS and V-JEPA 2-AC).

python scripts/world_model.py --out runs/tower_wm
python scripts/world_model.py --workers 8 --towers 64 --rounds 1 --round-towers 8 --eval-towers 8  # quick try

1. Data: towers with random blocks, driven by the scripted stack plus action noise. The script only explores.
2. World model: an ensemble of MLPs predicts the next observation and the reward from (observation, action).
3. Control: at every step the cross-entropy method samples action sequences, rolls them out in the model and refits
   to the best ones; the first action of the plan is executed.
4. Rounds: the planner's own towers join the data and the model is refitted, so it learns where it is wrong.

The run folder gets config.json, world_model.pt and summary.json, with full towers on the measured and random blocks.
"""

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ur7e_tower.checkpoints import save_config
from ur7e_tower.config import TowerConfig, parse_args
from ur7e_tower.evaluation import BLOCK_SETS, build_tower
from ur7e_tower.scripted_stack import ScriptedStack
from ur7e_tower.tower_env import TowerEnv

OBS, ACT = 29, 5  # TowerEnv's observation and action sizes
GAMMA = 0.98
SCRIPT_NOISE = (0.0, 0.1, 0.3)  # action noise of the exploring script, one level per tower


class Ensemble(nn.Module):
    """`members` MLPs run as one batched matmul: (members, batch, n_in) -> (members, batch, n_out)."""

    def __init__(self, n_in: int, n_out: int, members: int, width: int):
        super().__init__()
        dims = [n_in, width, width, width, n_out]
        self.w, self.b = nn.ParameterList(), nn.ParameterList()
        for a, b in zip(dims[:-1], dims[1:]):
            self.w.append(nn.Parameter(torch.randn(members, a, b) * (1.0 / a) ** 0.5))
            self.b.append(nn.Parameter(torch.zeros(members, 1, b)))

    def forward(self, x):
        for k, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if k < len(self.w) - 1:
                x = nn.functional.silu(x)
        return x


class WorldModel:
    """Normalized (observation, action) -> normalized (observation change, reward)."""

    def __init__(self, stats: dict, members: int = 5, width: int = 256):
        self.stats = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in stats.items()}
        self.members, self.width = members, width
        self.net = Ensemble(OBS + ACT, OBS + 1, members, width)

    @classmethod
    def load(cls, path: Path) -> "WorldModel":
        saved = torch.load(path, weights_only=True)
        model = cls(saved["stats"], saved["members"], saved["width"])
        model.net.load_state_dict(saved["net"])
        return model

    def save(self, path: Path):
        torch.save({"net": self.net.state_dict(), "members": self.members, "width": self.width,
                    "stats": self.stats}, path)

    def step(self, obs, act):
        """obs (members, batch, OBS), act (members, batch, ACT) -> next obs, reward (members, batch)."""
        s = self.stats
        y = self.net(torch.cat([(obs - s["obs_mean"]) / s["obs_std"], act], -1)) * s["out_std"] + s["out_mean"]
        return obs + y[..., :OBS], y[..., OBS]


def model_targets(data: dict) -> np.ndarray:
    return np.concatenate([data["next"] - data["obs"], data["rew"][:, None]], 1)


def fit(data: dict, steps: int) -> WorldModel:
    """A new model trained on all the transitions, 5 % of them held out."""
    obs, out = data["obs"], model_targets(data)
    model = WorldModel({"obs_mean": obs.mean(0), "obs_std": obs.std(0) + 1e-3,
                        "out_mean": out.mean(0), "out_std": out.std(0) + 1e-3})
    s, members = model.stats, model.members
    x = torch.cat([(torch.as_tensor(obs) - s["obs_mean"]) / s["obs_std"], torch.as_tensor(data["act"])], 1)
    y = (torch.as_tensor(out) - s["out_mean"]) / s["out_std"]
    perm = torch.randperm(len(x))
    n_val = max(1, len(x) // 20)
    val, train = perm[:n_val], perm[n_val:]
    opt = torch.optim.Adam(model.net.parameters(), lr=1e-3, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for k in range(steps):
        idx = train[torch.randint(0, len(train), (members, 512))]  # a bootstrap batch per member
        loss = ((model.net(x[idx]) - y[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if (k + 1) % max(1, steps // 5) == 0:
            with torch.no_grad():
                err = ((model.net(x[val].expand(members, -1, -1)) - y[val]) ** 2).mean(1)
            print(f"  fit step {k + 1}/{steps}: train {loss.item():.4f}, validation per output: "
                  f"observation {err[:, :OBS].mean().item():.4f}, reward {err[:, OBS].mean().item():.4f}", flush=True)
    return model


class Planner:
    """The cross-entropy method over action sequences, warm-started from the last plan, as a policy.

    One ensemble member rolls out each candidate, so plans that only work in one model lose out."""

    def __init__(self, model: WorldModel, rng, horizon: int, pop: int, iters: int, elites: int = 40):
        self.model, self.rng, self.horizon, self.iters, self.elites = model, rng, horizon, iters, elites
        self.pop = pop - pop % model.members
        self.reset()

    def reset(self):
        self.mean = np.zeros((self.horizon, ACT))

    @torch.no_grad()
    def __call__(self, env, obs) -> np.ndarray:
        members, batch = self.model.members, self.pop // self.model.members
        start = torch.as_tensor(obs, dtype=torch.float32).expand(members, batch, OBS)
        mean, std = self.mean, np.full((self.horizon, ACT), 0.5)
        for _ in range(self.iters):
            plans = np.clip(mean + std * self.rng.standard_normal((self.pop, self.horizon, ACT)), -1, 1)
            actions = torch.as_tensor(plans, dtype=torch.float32).reshape(members, batch, self.horizon, ACT)
            o, ret = start, torch.zeros(members, batch)
            for t in range(self.horizon):
                o, reward = self.model.step(o, actions[:, :, t])
                ret += GAMMA ** t * reward
            best = np.argsort(-ret.reshape(-1).numpy())[:self.elites]
            mean, std = plans[best].mean(0), plans[best].std(0) + 0.05
        self.mean = np.concatenate([mean[1:], np.zeros((1, ACT))])
        return mean[0]


class NoisyScript:
    """The scripted stack plus action noise, to explore."""

    def __init__(self, rng):
        self.script, self.rng, self.noise = ScriptedStack(), rng, 0.0

    def reset(self):
        self.script.reset()

    def __call__(self, env, obs) -> np.ndarray:
        return np.clip(self.script(env) + self.noise * self.rng.standard_normal(ACT), -1, 1)


def run_towers(seed: int, towers: int, model_path: Path | None, blocks: str, plan: dict) -> tuple[dict, list]:
    """One worker: towers built by the planner, or by the noisy script without a model. Returns the transitions and
    the towers."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    env = TowerEnv(TowerConfig())
    policy = Planner(WorldModel.load(model_path), rng, **plan) if model_path else NoisyScript(rng)
    sizes = BLOCK_SETS[blocks]
    data = {k: [] for k in ("obs", "act", "rew", "next")}

    def record(*transition):
        for values, value in zip(data.values(), transition):
            values.append(value)

    built = []
    for i in range(towers):
        drawn = sizes(rng) if callable(sizes) else sizes
        policy.noise = rng.choice(SCRIPT_NOISE)
        built.append(build_tower(env, policy, seed * 1000 + i, drawn, record))
    return {k: np.array(v, np.float32) for k, v in data.items()}, built


def play(pool, args, towers: int, seed: int, model_path: Path | None = None, blocks: str = "random"):
    """At least `towers` towers over the workers. Returns the transitions and the success rates."""
    t0 = time.time()
    per_worker = -(-towers // args.workers)
    plan = dict(horizon=args.horizon, pop=args.pop, iters=args.iters)
    data, built = zip(*pool.starmap(run_towers, [(seed + w, per_worker, model_path, blocks, plan)
                                                 for w in range(args.workers)]))
    built = [t for worker in built for t in worker]
    rates = {"towers": len(built), "full_tower": float(np.mean([t["built"] for t in built])),
             "stage0_success": float(np.mean([t["outcomes"][0] == "success" for t in built]))}
    print(f"{'planner' if model_path else 'noisy script'}, {blocks} blocks: {rates} ({time.time() - t0:.0f} s)",
          flush=True)
    return {k: np.concatenate([d[k] for d in data]) for k in data[0]}, rates


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/tower_wm"), help="run folder")
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel environments")
    ap.add_argument("--towers", type=int, default=3000, help="noisy-script towers for the first model")
    ap.add_argument("--rounds", type=int, default=3, help="planner rounds added to the data after the first fit")
    ap.add_argument("--round-towers", type=int, default=128, help="planner towers per round")
    ap.add_argument("--fit-steps", type=int, default=30_000, help="gradient steps of each fit")
    ap.add_argument("--horizon", type=int, default=12, help="planned steps")
    ap.add_argument("--pop", type=int, default=400, help="candidate plans per iteration")
    ap.add_argument("--iters", type=int, default=6, help="refits per control step")
    ap.add_argument("--eval-towers", type=int, default=100, help="towers per block set in the final evaluation")
    ap.add_argument("--seed", type=int, default=0, help="of the exploration data and the model")
    args = parse_args(ap)
    save_config(args.out, TowerConfig(), args, "world_model")
    torch.manual_seed(args.seed)
    model_path = args.out / "world_model.pt"
    summary = {}

    with get_context("spawn").Pool(args.workers) as pool:
        data, summary["noisy_script"] = play(pool, args, args.towers, args.seed * 10_000)
        fit(data, args.fit_steps).save(model_path)
        for k in range(args.rounds):
            new, summary[f"round_{k}"] = play(pool, args, args.round_towers, (k + 1) * 100_000, model_path)
            data = {key: np.concatenate([data[key], new[key]]) for key in data}
            fit(data, args.fit_steps).save(model_path)
        for blocks in ("measured", "random"):
            _, summary[f"eval_{blocks}"] = play(pool, args, args.eval_towers, 9_000_000, model_path, blocks)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
