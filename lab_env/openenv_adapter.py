"""
OpenEnv adapter for LabEnv.

Wraps :class:`LabEnv` in the OpenEnv Environment interface so it can be
served over HTTP/WebSocket via openenv-core and deployed to the OpenEnv hub
on Hugging Face.

Usage:
    # Run the OpenEnv HTTP server (POST /reset, POST /step, GET /state, WebSocket /ws)
    uvicorn lab_env.openenv_adapter:app --host 0.0.0.0 --port 8000

    # Or from Python
    from lab_env.openenv_adapter import app
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
"""

from __future__ import annotations

from typing import Any, Optional
from uuid import uuid4

from openenv.core.env_server import create_app
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import (
    Action,
    EnvironmentMetadata,
    Observation,
    State,
)
from pydantic import Field

from lab_env.env import LabEnv
from lab_env.spec import ExperimentSpec, pcr_experiment_spec


# ---------------------------------------------------------------------------
# OpenEnv types (Pydantic models for action, observation, state)
# ---------------------------------------------------------------------------


class LabAction(Action):
    """Discrete action index for LabEnv (range depends on experiment spec)."""

    action: int = Field(..., ge=0, description="Action index (0 to num_actions-1)")


class LabObservation(Observation):
    """Observation returned after reset / step. Vector and info live in metadata."""

    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Contains obs_vector, terminated, truncated, info",
    )


class LabState(State):
    """Full environment state snapshot for LabEnv."""

    model_config = {"extra": "allow"}

    episode_id: Optional[str] = Field(default=None, description="Episode identifier")
    step_count: int = Field(default=0, ge=0, description="Steps taken")
    elapsed_minutes: float = Field(default=0.0, description="Elapsed time (min)")
    remaining_budget: float = Field(default=0.0, description="Remaining budget")
    inventory: dict[str, int] = Field(default_factory=dict, description="Inventory counts")
    last_result: str = Field(default="none", description="Last assay result")
    best_result: str = Field(default="none", description="Best result so far")


# ---------------------------------------------------------------------------
# OpenEnv Environment implementation
# ---------------------------------------------------------------------------


class LabEnvironment(Environment[LabAction, LabObservation, LabState]):
    """OpenEnv Environment that wraps a single LabEnv instance.

    Each session gets its own LabEnv. Compatible with OpenEnv HTTP server
    and WebSocket endpoints.
    """

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self, spec: Optional[ExperimentSpec] = None) -> None:
        super().__init__()
        self._env = LabEnv(spec=spec)
        self._episode_id: Optional[str] = None

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> LabObservation:
        obs, info = self._env.reset(seed=seed)
        self._episode_id = episode_id or str(uuid4())
        return LabObservation(
            done=False,
            reward=0.0,
            metadata={
                "obs_vector": obs.tolist(),
                "terminated": False,
                "truncated": False,
                "info": info,
            },
        )

    def step(
        self,
        action: LabAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> LabObservation:
        obs, reward, terminated, truncated, info = self._env.step(action.action)
        return LabObservation(
            done=terminated or truncated,
            reward=float(reward),
            metadata={
                "obs_vector": obs.tolist(),
                "terminated": terminated,
                "truncated": truncated,
                "info": info,
            },
        )

    @property
    def state(self) -> LabState:
        e = self._env
        return LabState(
            episode_id=self._episode_id,
            step_count=e._step_index,
            elapsed_minutes=e._elapsed_minutes,
            remaining_budget=e._remaining_budget,
            inventory=dict(e._inventory),
            last_result=e._last_result,
            best_result=e._best_result,
        )

    def get_metadata(self) -> EnvironmentMetadata:
        exp_name = getattr(self._env.spec, "name", "pcr")
        return EnvironmentMetadata(
            name="SimLab",
            description=f"Gymnasium-style simulated wet-lab for protocol discovery ({exp_name})",
            version="0.1.0",
            documentation_url="https://github.com/openrl/simlab",
        )

    def close(self) -> None:
        self._env.close()


# ---------------------------------------------------------------------------
# FastAPI app for OpenEnv HTTP/WebSocket server
# ---------------------------------------------------------------------------

app = create_app(
    LabEnvironment,
    LabAction,
    LabObservation,
    env_name="simlab",
    max_concurrent_envs=4,
)


# ---------------------------------------------------------------------------
# Legacy session-based adapter (for direct use without HTTP server)
# ---------------------------------------------------------------------------


class LabEnvOpenEnvAdapter:
    """Manages multiple concurrent LabEnv sessions keyed by env_id.

    Use this when you need to drive LabEnv by env_id (e.g. from another
    service) without going through the OpenEnv HTTP server. For standard
    OpenEnv deployment, use LabEnvironment + the `app` above instead.
    """

    def __init__(self) -> None:
        self._envs: dict[str, LabEnv] = {}

    def env_reset(
        self,
        env_id: str,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """Create or reset an environment instance; return initial observation."""
        env = self._envs.get(env_id)
        if env is None:
            env = LabEnv()
            self._envs[env_id] = env
        obs, info = env.reset(seed=seed)
        return {
            "observation": obs.tolist(),
            "info": info,
        }

    def env_step(
        self,
        env_id: str,
        action: int,
    ) -> dict[str, Any]:
        """Advance the environment by one action; return transition."""
        env = self._envs[env_id]
        obs, reward, terminated, truncated, info = env.step(action)
        return {
            "observation": obs.tolist(),
            "reward": float(reward),
            "terminated": terminated,
            "truncated": truncated,
            "info": info,
        }

    def env_state(self, env_id: str) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the current state."""
        env = self._envs[env_id]
        return {
            "episode_id": env_id,
            "step_index": env._step_index,
            "elapsed_minutes": env._elapsed_minutes,
            "remaining_budget": env._remaining_budget,
            "inventory": dict(env._inventory),
            "last_result": env._last_result,
            "best_result": env._best_result,
        }

    def env_close(self, env_id: str) -> None:
        """Tear down an environment instance."""
        env = self._envs.pop(env_id, None)
        if env is not None:
            env.close()
