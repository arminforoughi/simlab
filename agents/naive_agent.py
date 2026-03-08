"""
Naive baseline agent for LabEnv.

Follows a fixed strategy:
  1. Pick a random protocol preset.
  2. Run the assay.
  3. Repeat for a fixed number of trials.
  4. Finish.
If inventory is low, order reagents before running.
"""

from __future__ import annotations

import numpy as np

from lab_env.env import (
    ACTION_FINISH,
    ACTION_ORDER_BUFFER,
    ACTION_ORDER_POLYMERASE,
    ACTION_ORDER_TIPS,
    ACTION_RUN_ASSAY,
    ACTION_SETUP_START,
    NUM_PRESETS,
)


class NaiveAgent:
    """Baseline agent: random preset selection, fixed trial count, no learning."""

    def __init__(self, num_trials: int = 3, seed: int | None = None) -> None:
        self.num_trials = num_trials
        self._rng = np.random.default_rng(seed)
        self._trial: int = 0
        self._phase: str = "setup"

    def reset(self) -> None:
        self._trial = 0
        self._phase = "setup"

    def select_action(self, obs: np.ndarray) -> int:
        """Choose the next action based on a scripted strategy."""
        tips = obs[3]
        buffer = obs[4]
        poly = obs[5]
        samples = obs[6]
        inventory_low = min(tips, buffer, poly, samples) < 0.05  # ~1 unit

        if self._trial >= self.num_trials:
            return ACTION_FINISH

        if self._phase == "setup":
            if inventory_low:
                return self._order_cheapest(obs)
            preset = int(self._rng.integers(0, NUM_PRESETS))
            self._phase = "run"
            return ACTION_SETUP_START + preset

        if self._phase == "run":
            self._phase = "setup"
            self._trial += 1
            return ACTION_RUN_ASSAY

        return ACTION_FINISH

    def update(self, *_args: object, **_kwargs: object) -> None:
        """No-op — the naive agent does not learn."""

    @staticmethod
    def _order_cheapest(obs: np.ndarray) -> int:
        tips, buffer, poly = obs[3], obs[4], obs[5]
        if tips <= buffer and tips <= poly:
            return ACTION_ORDER_TIPS
        if buffer <= poly:
            return ACTION_ORDER_BUFFER
        return ACTION_ORDER_POLYMERASE
