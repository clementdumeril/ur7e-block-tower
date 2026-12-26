"""SAC with scripted demonstrations, for the end-to-end tower policy.

- Half of every batch comes from the script's episodes, and the critics have LayerNorm, which keeps their values
  bounded on actions the data does not cover: RLPD (Ball et al. 2023, "Efficient Online Reinforcement Learning with
  Offline Data").
- A behaviour cloning term on the demonstration rows keeps the actor near the script while the critic is still wrong
  (DDPGfD, Vecerik et al. 2017; Nair et al. 2018), with the Q scaling of TD3+BC (Fujimoto and Gu 2021). Optionally
  only where the critic prefers the script (the Q filter of Nair et al.).
- The entropy can be left out of the critic's target: SAC-Lite (Yu et al. 2022, "Do You Need the Entropy Reward (in
  Practice)?"). A binary gripper makes log pi large, and its cost over an episode can exceed the penalty of a
  protective stop, so that stopping early looks cheap.
- The gripper has a capped standard deviation, and no cloning term after the pre-training. Otherwise the mean action
  can stay closed over the tower while the sampled ones open by chance, and the loss barely depends on the mean.

Shapes below: B is the batch size, 29 the observation, 5 the action.
"""

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.sac.policies import Actor, SACPolicy
from torch import nn

from ur7e_tower.tower_env import GRIP

GRIP_LOG_STD_MAX = 0.0  # std 1 before tanh for the gripper; SB3's cap (2, so std 7.4) for the motion
GRIP_TARGET = 0.9  # largest gripper command to clone: 1 would saturate tanh, and binary_grip switches at 0.5


def _mlp_layernorm(n_in: int, hidden: list[int]) -> nn.Sequential:
    layers, width = [], n_in
    for h in hidden:
        layers += [nn.Linear(width, h), nn.LayerNorm(h), nn.ReLU()]
        width = h
    return nn.Sequential(*layers, nn.Linear(width, 1))


def _min_q(critic: nn.Module, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """The smallest value over the critics, (B, 1)."""
    return torch.min(torch.cat(critic(obs, actions), dim=1), dim=1, keepdim=True)[0]


class GripActor(Actor):
    """SB3's SAC actor, with the gripper's log std capped at GRIP_LOG_STD_MAX."""

    def get_action_dist_params(self, obs):
        mean, log_std, kwargs = super().get_action_dist_params(obs)
        cap = torch.full_like(log_std[:1], float("inf"))
        cap[:, GRIP] = GRIP_LOG_STD_MAX
        return mean, torch.minimum(log_std, cap), kwargs


class LNSACPolicy(SACPolicy):
    """SACPolicy whose Q networks have LayerNorm after every hidden layer, and whose actor is a GripActor."""

    def make_actor(self, features_extractor=None):
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return GripActor(**actor_kwargs).to(self.device)

    def make_critic(self, features_extractor=None):
        critic = super().make_critic(features_extractor)
        n_in = critic.q_networks[0][0].in_features  # features + action
        for i in range(critic.n_critics):
            q = _mlp_layernorm(n_in, self.critic_kwargs["net_arch"])
            critic.q_networks[i] = q
            critic.add_module(f"qf{i}", q)
        return critic.to(self.device)


class DemoMixBuffer(ReplayBuffer):
    """The online replay buffer, plus a fixed demonstration buffer that supplies `demo_ratio` of every batch.

    sample() puts the demonstration rows last and leaves their number in last_n_demo and their actions to clone in
    last_clean, for DemoSAC."""

    def __init__(self, *args, demo_ratio: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.demo_ratio = demo_ratio
        self.demo = None
        self.last_n_demo = 0

    def set_demos(self, obs: np.ndarray, actions: np.ndarray, rewards: np.ndarray, next_obs: np.ndarray,
                  dones: np.ndarray, clean: np.ndarray | None = None):
        """Transitions as ScriptStart.script_episodes returns them. `clean`: the actions to clone, by default the
        ones played."""
        n = len(obs)
        self.demo_clean = torch.as_tensor(actions if clean is None else clean, dtype=torch.float32)
        self.demo = ReplayBuffer(n, self.observation_space, self.action_space, device=self.device, n_envs=1,
                                 handle_timeout_termination=False)
        self.demo.observations[:, 0] = obs
        self.demo.next_observations[:, 0] = next_obs
        self.demo.actions[:, 0] = actions
        self.demo.rewards[:, 0] = rewards
        self.demo.dones[:, 0] = dones
        self.demo.full, self.demo.pos = True, 0

    def sample(self, batch_size: int, env=None) -> ReplayBufferSamples:
        n_demo = int(batch_size * self.demo_ratio) if self.demo is not None else 0
        own = super().sample(batch_size - n_demo, env)
        self.last_n_demo = n_demo
        if n_demo == 0:
            return own
        demo = self.sample_demos(n_demo, env)
        return type(own)(*[None if a is None else torch.cat([a, b]) for a, b in zip(own, demo)])

    def sample_demos(self, n: int, env=None) -> ReplayBufferSamples:
        """n demonstration transitions."""
        idx = np.random.randint(0, self.demo.buffer_size, size=n)
        self.last_clean = self.demo_clean[idx].to(self.device)
        return self.demo._get_samples(idx, env)


class DemoSAC(SAC):
    """SAC with a behaviour cloning term on the demonstration rows of each batch. Needs a DemoMixBuffer.

    bc_weight: weight of the cloning term, against a SAC loss divided by the batch's mean |Q| as in TD3+BC, so that
    it means the same whatever the scale of the returns. q_filter: clone only where the critic prefers the script.
    bc_grip: weight of the gripper in the cloning term during training (1 in the pre-training). det_weight: weight
    of -Q at the mean action in the actor loss, an ablation. entropy_backup: False for SAC-Lite."""

    def __init__(self, *args, bc_weight: float = 1.0, q_filter: bool = False, bc_grip: float = 0.0,
                 det_weight: float = 0.0, entropy_backup: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.bc_weight = bc_weight
        self.q_filter = q_filter
        self.bc_grip = bc_grip
        self.det_weight = det_weight
        self.entropy_backup = entropy_backup
        self.bc_stats = {"bc": [], "kept": []}

    def bc_term(self, obs: torch.Tensor, actions: torch.Tensor, grip: float = 1.0) -> tuple[torch.Tensor, float]:
        """Mean squared distance from the actor's mean action to the demonstrated one, with weight `grip` on the
        gripper, and the share of rows kept by the Q filter. obs: (B, 29), actions: (B, 5)."""
        target = actions.clone()
        target[:, GRIP] = target[:, GRIP].clamp(-GRIP_TARGET, GRIP_TARGET)
        mean_action = self.actor(obs, deterministic=True)
        weights = torch.ones(mean_action.shape[1], device=mean_action.device)
        weights[GRIP] = grip
        err = ((mean_action - target) ** 2 * weights).sum(dim=1, keepdim=True)
        if self.q_filter:
            with torch.no_grad():
                keep = (_min_q(self.critic, obs, actions) > _min_q(self.critic, obs, mean_action)).float()
        else:
            keep = torch.ones_like(err)
        return (err * keep).mean(), float(keep.mean())

    def pretrain_bc(self, steps: int, batch_size: int = 256) -> float:
        """Behaviour cloning of the actor alone on the demonstrations, before any environment step. Returns the mean
        loss of the last 100 steps."""
        self.policy.set_training_mode(True)
        losses = []
        for _ in range(steps):
            data = self.replay_buffer.sample_demos(batch_size, env=self._vec_normalize_env)
            loss, _ = self.bc_term(data.observations, self.replay_buffer.last_clean)
            self.actor.optimizer.zero_grad()
            loss.backward()
            self.actor.optimizer.step()
            losses.append(loss.item())
        return float(np.mean(losses[-100:])) if losses else float("nan")

    @torch.no_grad()
    def target_q(self, data: ReplayBufferSamples, ent_coef: torch.Tensor, discounts) -> torch.Tensor:
        """The critic's target, (B, 1): reward plus the discounted value of the next state, from which
        entropy_backup takes alpha * log pi (plain SAC)."""
        next_actions, next_log_prob = self.actor.action_log_prob(data.next_observations)
        next_q = _min_q(self.critic_target, data.next_observations, next_actions)
        if self.entropy_backup:
            next_q = next_q - ent_coef * next_log_prob.reshape(-1, 1)
        return data.rewards + (1 - data.dones) * discounts * next_q

    def actor_loss(self, data: ReplayBufferSamples, actions_pi: torch.Tensor, log_prob: torch.Tensor,
                   ent_coef: torch.Tensor) -> torch.Tensor:
        """The SAC actor loss on the whole batch, plus the cloning term on its demonstration rows."""
        obs, n_demo = data.observations, self.replay_buffer.last_n_demo
        q_pi = _min_q(self.critic, obs, actions_pi)
        loss = (ent_coef * log_prob - q_pi).mean()
        if self.det_weight > 0:
            loss = loss - self.det_weight * _min_q(self.critic, obs, self.actor(obs, deterministic=True)).mean()
        if self.bc_weight > 0 and n_demo > 0:
            bc, kept = self.bc_term(obs[-n_demo:], self.replay_buffer.last_clean, self.bc_grip)
            loss = loss / q_pi.abs().mean().detach().clamp(min=1.0) + self.bc_weight * bc
            self.bc_stats["bc"].append(bc.item())
            self.bc_stats["kept"].append(kept)
        return loss

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        """SAC.train of Stable-Baselines3 2.9 without gSDE; only target_q() and actor_loss() differ."""
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)
        ent_coefs, actor_losses, critic_losses = [], [], []

        for gradient_step in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            # Older SB3 versions have no per-sample discounts (n-step returns).
            discounts = data.discounts if getattr(data, "discounts", None) is not None else self.gamma

            actions_pi, log_prob = self.actor.action_log_prob(data.observations)  # (B, 5), (B,)
            log_prob = log_prob.reshape(-1, 1)
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = torch.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            target_q = self.target_q(data, ent_coef, discounts)
            current_q = self.critic(data.observations, data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(q, target_q) for q in current_q)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            actor_loss = self.actor_loss(data, actions_pi, log_prob, ent_coef)
            actor_losses.append(actor_loss.item())
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))

    def pop_bc_stats(self) -> dict:
        """Mean cloning loss and share kept by the Q filter since the last call."""
        out = {k: round(float(np.mean(v)), 3) if v else None for k, v in self.bc_stats.items()}
        self.bc_stats = {"bc": [], "kept": []}
        return out
