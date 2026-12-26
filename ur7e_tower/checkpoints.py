"""Save and load training runs: the policy, its observation statistics and the environment it was trained in.

load_run("runs/tower_v6") reads the run's config.json, so a policy always gets the observations it was trained on.
Model zips and .pkl files are pickles: only load ones you trust. policy.npz holds plain arrays.
"""

import json
import pickle
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

import ur7e_tower
from ur7e_tower import demo_sac
from ur7e_tower.config import EnvConfig, TowerConfig, from_dict
from ur7e_tower.curriculum import binary_grip
from ur7e_tower.residual import TASKS

# Models saved before the package was renamed refer to these modules.
sys.modules.setdefault("pensig", ur7e_tower)
sys.modules.setdefault("pensig.rlpd", demo_sac)

# TowerConfig fields added after some runs were trained, with the value those runs had. They define the policy's
# observations. The other missing fields keep today's defaults on purpose, so that every policy is evaluated on the
# same task: start_over_target (was 0) and palm_above_top (was None, with which tower_v6 builds far fewer towers in
# the current simulator).
LEGACY = {"time_in_obs": True, "carry_in_obs": False}

ALGOS = {"ppo": PPO, "sac": demo_sac.DemoSAC}


def code_version() -> str:
    """The git commit of this checkout, with -dirty when files were changed."""
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], cwd=Path(__file__).parent, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_config(out: Path, cfg: TowerConfig | EnvConfig, args, algo: str, task: str = "tower", residual: bool = False,
                curriculum: bool = False):
    """Writes config.json of a run: what load_run needs, and the command line (the parsed `args`)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        {"algo": algo, "task": task, "residual": residual, "curriculum": curriculum, "commit": code_version(),
         "env": asdict(cfg), "args": vars(args)}, indent=2, default=str))


@dataclass
class Run:
    """A trained model and what it was trained in."""

    folder: Path  # with config.json
    model: Path
    algo: str
    task: str
    residual: bool  # the policy corrects the scripted controller
    curriculum: bool  # trained in ScriptStart: open/closed gripper, block sizes random at every reset
    cfg: TowerConfig | EnvConfig

    def make_env(self, cfg: TowerConfig | EnvConfig | None = None, render_mode: str | None = None):
        """The env the policy acts in, by default with the config of the run."""
        return TASKS[self.task][2 if self.residual else 1](cfg or self.cfg, render_mode)

    def policy(self) -> "Policy":
        if self.model.suffix == ".npz":
            return Policy(*load_numpy(self.model), self.curriculum)
        model = ALGOS[self.algo].load(self.model, device="cpu")
        with open(stats_file(self.model), "rb") as f:
            return Policy(model.predict, pickle.load(f).normalize_obs, self.curriculum)


class Policy:
    """policy(env, obs) -> the deterministic action of a trained network.

    predict: like BaseAlgorithm.predict. normalize: like VecNormalize.normalize_obs. open_close: the policy was
    trained with an open/closed gripper (curriculum.binary_grip)."""

    def __init__(self, predict: Callable, normalize: Callable, open_close: bool = False):
        self.predict, self.normalize, self.open_close = predict, normalize, open_close

    def reset(self):
        """Nothing to forget between episodes; scripted controllers have a state."""

    def __call__(self, env, obs: np.ndarray) -> np.ndarray:
        action = self.predict(self.normalize(obs), deterministic=True)[0]
        return binary_grip(env, action) if self.open_close else action


def model_file(path: Path) -> Path:
    """A model file, or the one to use in a run folder: final, best, newest checkpoint, then the numpy export."""
    if path.is_file():
        return path
    for name in ("final_model.zip", "best_model.zip"):
        if (path / name).exists():
            return path / name
    checkpoints = [*path.glob("checkpoints/*_steps.zip")]
    if checkpoints:
        return max(checkpoints, key=lambda f: int(f.stem.split("_")[1]))
    if (path / "policy.npz").exists():
        return path / "policy.npz"
    raise FileNotFoundError(f"no model in {path}")


def stats_file(model: Path) -> Path:
    """The VecNormalize statistics saved with a model."""
    parts = model.stem.split("_")
    if parts[-1] == "steps":  # sac_1000000_steps.zip
        name = f"{parts[0]}_vecnormalize_{parts[1]}_steps.pkl"
    else:
        name = "bc_vecnormalize.pkl" if model.stem == "bc_model" else "vecnormalize.pkl"
    if not (model.parent / name).exists():
        raise FileNotFoundError(f"{model} needs its observation statistics, {name}, in the same folder")
    return model.parent / name


def load_run(path: str | Path) -> Run:
    """A run from its folder or one of its model files. config.json is next to the model or one folder up."""
    model = model_file(Path(path))
    folder = next((d for d in (model.parent, model.parent.parent) if (d / "config.json").exists()), None)
    if folder is None:
        raise FileNotFoundError(f"no config.json next to {model} or one folder up")
    saved = json.loads((folder / "config.json").read_text())
    env, args = saved["env"], saved["args"]
    # Older runs do not name their algorithm and task, and keep the arguments as strings.
    algo = saved.get("algo", "sac" if "demos" in args else "ppo")
    task = saved.get("task", "pen" if "pen_radius" in env else "tower")
    residual = saved.get("residual", args.get("residual") == "True")
    curriculum = saved.get("curriculum", "timeout_penalty" in args)
    if task == "tower":
        missing = {k: v for k, v in LEGACY.items() if k not in env}
        if missing:
            print(f"{folder}: older than these settings, using {missing}", file=sys.stderr)
        env = {**missing, **env}
        if "algo" not in saved and curriculum:  # they recorded the defaults instead of the reward they used
            env |= {"shaping_gamma": float(args["gamma"]), "timeout_penalty": float(args["timeout_penalty"])}
    return Run(folder, model, algo, task, residual, curriculum, from_dict(TASKS[task][0], env))


def run_level(run: Run) -> int:
    """The curriculum level a run had reached."""
    log = run.folder / "curriculum.json"
    return json.loads(log.read_text())[-1]["level"] if log.exists() else 0


def export_numpy(run: Run, out: Path):
    """A PPO policy and its observation statistics as plain arrays, for a robot computer without torch."""
    import torch.nn as nn

    policy = PPO.load(run.model, device="cpu").policy
    if policy.squash_output or not isinstance(policy.activation_fn(), nn.Tanh):
        raise ValueError("expected an unsquashed tanh MLP, as scripts/train_ppo.py builds")
    linears = [m for m in policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)] + [policy.action_net]
    arrays = {f"w{k}": m.weight.detach().numpy().astype(np.float64) for k, m in enumerate(linears)}
    arrays |= {f"b{k}": m.bias.detach().numpy().astype(np.float64) for k, m in enumerate(linears)}
    with open(stats_file(run.model), "rb") as f:
        norm = pickle.load(f)
    np.savez(out, n_layers=len(linears), obs_mean=norm.obs_rms.mean, obs_var=norm.obs_rms.var,
             epsilon=norm.epsilon, clip_obs=norm.clip_obs, norm_obs=norm.norm_obs, **arrays)
    print(f"{out}: {len(linears)} layers, {linears[0].in_features} inputs, {linears[-1].out_features} outputs")


def load_numpy(path: Path) -> tuple[Callable, Callable]:
    """(predict, normalize) from policy.npz, like the SB3 model and VecNormalize it came from."""
    with np.load(path) as f:
        d = dict(f)
    n = int(d["n_layers"])

    def normalize(obs):
        return np.clip((obs - d["obs_mean"]) / np.sqrt(d["obs_var"] + d["epsilon"]), -d["clip_obs"], d["clip_obs"])

    def predict(obs, deterministic=True):
        for k in range(n):
            obs = d[f"w{k}"] @ obs + d[f"b{k}"]
            if k < n - 1:
                obs = np.tanh(obs)
        return np.clip(obs, -1.0, 1.0), None

    return predict, normalize
