"""
REINFORCE policy-gradient agent for LabEnv.

Rather than trying to learn the full 18-action sequential policy (which
requires discovering the setup->run->finish sequence from scratch), this
agent decomposes the problem:

- **Learned part** — a small MLP policy that maps the current observation to
  a distribution over the 12 protocol presets.  Trained with REINFORCE.
- **Scripted part** — episode logic that executes setup(preset) -> run_assay,
  checks inventory, orders reagents when needed, and finishes after a
  configurable number of trials or when a success is achieved.

This decomposition makes training tractable in minutes on a CPU while still
demonstrating clear improvement over the random-preset naive baseline.

The policy network is pure PyTorch — directly compatible with Hugging Face TRL,
Lightning AI, or any custom training loop.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

import numpy as np

from lab_env.env import (
    ACTION_FINISH,
    ACTION_ORDER_BUFFER,
    ACTION_ORDER_POLYMERASE,
    ACTION_ORDER_TIPS,
    ACTION_RUN_ASSAY,
    ACTION_SETUP_START,
    NUM_PRESETS,
    OBS_DIM,
)
from lab_env.spec import ExperimentSpec


class PolicyNetwork(nn.Module):
    """Two-hidden-layer MLP: obs -> preset logits (12 outputs)."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        hidden: int = 64,
        n_presets: int = NUM_PRESETS,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, n_presets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ReinforceAgent:
    """REINFORCE agent that learns which preset to pick each trial.

    The episode loop (setup -> run -> order-if-needed -> maybe-finish) is
    scripted.  Only the preset selection is learned.

    Pass spec=... to train on a different protocol set (e.g. ELISA or a
    custom spec). Otherwise uses default PCR (12 presets, 14-dim obs).
    """

    def __init__(
        self,
        lr: float = 3e-3,
        gamma: float = 0.99,
        entropy_coef: float = 0.02,
        max_trials: int = 4,
        device: str = "cpu",
        spec: ExperimentSpec | None = None,
    ) -> None:
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.max_trials = max_trials
        self.device = torch.device(device)
        self.spec = spec

        obs_dim = (spec.obs_dim if spec else OBS_DIM)
        n_presets = (spec.num_presets if spec else NUM_PRESETS)
        self.policy = PolicyNetwork(obs_dim=obs_dim, n_presets=n_presets).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)

        self._log_probs: list[torch.Tensor] = []
        self._entropies: list[torch.Tensor] = []
        self._rewards: list[float] = []

        self._baseline: float = 0.0
        self._baseline_count: int = 0

    # ------------------------------------------------------------------
    # Preset selection (the learned part)
    # ------------------------------------------------------------------

    def _select_preset(
        self, obs: np.ndarray, *, deterministic: bool = False
    ) -> int:
        obs_t = torch.as_tensor(
            obs, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        logits = self.policy(obs_t)

        if deterministic:
            logits = logits * 5.0

        dist = Categorical(logits=logits)
        action = dist.sample()

        self._log_probs.append(dist.log_prob(action))
        self._entropies.append(dist.entropy())
        return int(action.item())

    # ------------------------------------------------------------------
    # Full episode runner (scripted loop + learned preset choice)
    # ------------------------------------------------------------------

    def run_episode(
        self,
        env: object,
        seed: int,
        *,
        train: bool = True,
    ) -> dict[str, object]:
        """Run a complete episode, returning metrics dict.

        *env* must be a :class:`LabEnv` (or anything with the same
        ``reset`` / ``step`` interface).
        """
        obs, info = env.reset(seed=seed)  # type: ignore[union-attr]
        total_reward = 0.0
        steps = 0
        trial_rewards: list[float] = []
        finish_action = getattr(env.spec, "action_finish", lambda: ACTION_FINISH)()

        for trial in range(self.max_trials):
            if self._episode_done(info):
                break

            if self._inventory_low(obs, env):
                obs, rew, info, steps = self._order_reagents(env, obs, info, steps)
                total_reward += rew
                if self._episode_done(info):
                    break

            preset = self._select_preset(obs, deterministic=not train)

            setup_start = getattr(env.spec, "action_setup_start", lambda: ACTION_SETUP_START)()
            obs, rew_setup, term, trunc, info = env.step(setup_start + preset)  # type: ignore[union-attr]
            total_reward += rew_setup
            steps += 1
            if term or trunc:
                trial_rewards.append(rew_setup)
                self._rewards.append(rew_setup)
                break

            run_assay = getattr(env.spec, "action_run_assay", lambda: ACTION_RUN_ASSAY)()
            obs, rew_run, done, truncated, info = env.step(run_assay)  # type: ignore[union-attr]
            total_reward += rew_run
            steps += 1
            trial_rewards.append(rew_run)
            self._rewards.append(rew_run)

            if done or truncated:
                break

            if info.get("best_result") == "success":
                obs, rew_finish, _, _, info = env.step(finish_action)  # type: ignore[union-attr]
                total_reward += rew_finish
                steps += 1
                self._rewards[-1] += rew_finish
                break

        else:
            if not self._episode_done(info):
                obs, rew_finish, _, _, info = env.step(finish_action)  # type: ignore[union-attr]
                total_reward += rew_finish
                steps += 1
                if self._rewards:
                    self._rewards[-1] += rew_finish

        loss = self.update() if train else 0.0

        return {
            "reward": total_reward,
            "success": info.get("best_result") == "success",
            "partial": info.get("best_result") == "partial",
            "minutes": info.get("elapsed_minutes", 0.0),
            "cost": 500.0 - info.get("remaining_budget", 500.0),
            "steps": steps,
            "loss": loss,
        }

    # ------------------------------------------------------------------
    # Helpers for the scripted loop
    # ------------------------------------------------------------------

    @staticmethod
    def _episode_done(info: dict) -> bool:
        return False

    @staticmethod
    def _inventory_low(obs: np.ndarray, env: object | None = None) -> bool:
        n_inv = 4
        if env is not None and getattr(env, "spec", None) is not None:
            n_inv = len(env.spec.inventory_items)
        inv_slice = obs[3 : 3 + n_inv]
        return float(min(inv_slice)) < 0.08 if len(inv_slice) else False

    @staticmethod
    def _order_reagents(
        env: object, obs: np.ndarray, info: dict, steps: int
    ) -> tuple[np.ndarray, float, dict, int]:
        total_rew = 0.0
        spec = getattr(env, "spec", None)
        if spec is not None:
            order_actions = range(spec.action_order_start(), spec.action_order_end())
        else:
            order_actions = (ACTION_ORDER_TIPS, ACTION_ORDER_BUFFER, ACTION_ORDER_POLYMERASE)
        for action in order_actions:
            obs, rew, done, truncated, info = env.step(action)  # type: ignore[union-attr]
            total_rew += rew
            steps += 1
            if done or truncated:
                break
        return obs, total_rew, info, steps

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self._log_probs.clear()
        self._entropies.clear()
        self._rewards.clear()

    def update(self) -> float:
        """REINFORCE update over the collected episode. Returns loss."""
        if not self._rewards or not self._log_probs:
            return 0.0

        n = min(len(self._rewards), len(self._log_probs))
        rewards = self._rewards[:n]
        log_probs = self._log_probs[:n]
        entropies = self._entropies[:n]

        returns = self._compute_returns(rewards)
        self._update_baseline(returns)

        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        advantages = returns_t - self._baseline

        policy_loss = torch.zeros(1, device=self.device)
        entropy_bonus = torch.zeros(1, device=self.device)

        for lp, adv, ent in zip(log_probs, advantages, entropies):
            policy_loss -= lp * adv.detach()
            entropy_bonus += ent

        loss = policy_loss - self.entropy_coef * entropy_bonus

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.reset()
        return float(loss.item())

    def _compute_returns(self, rewards: list[float]) -> list[float]:
        returns: list[float] = []
        g = 0.0
        for r in reversed(rewards):
            g = r + self.gamma * g
            returns.insert(0, g)
        return returns

    def _update_baseline(self, returns: list[float]) -> None:
        episode_return = returns[0] if returns else 0.0
        self._baseline_count += 1
        self._baseline += (episode_return - self._baseline) / self._baseline_count

    def save(self, path: str) -> None:
        torch.save(
            {
                "policy_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "baseline": self._baseline,
                "baseline_count": self._baseline_count,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self._baseline = checkpoint["baseline"]
        self._baseline_count = checkpoint["baseline_count"]
