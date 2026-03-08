"""
Research & Generate agent: research → generate protocol (any params) → run → learn from feedback.

Uses the spec's protocol_param_schema so it works for any experiment type (PCR, ELISA, etc.).
Generates arbitrary protocol dicts (not limited to presets), runs them via
env.run_assay_with_protocol(), and learns from (protocol, result, reward) history.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[misc, assignment]

from lab_env.env import LabEnv
from lab_env.spec import ExperimentSpec


# ---------------------------------------------------------------------------
# Knowledge base (per-experiment)
# ---------------------------------------------------------------------------

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"


def load_protocols_knowledge(experiment_name: str) -> list[dict[str, Any]]:
    """Load literature/knowledge for an experiment. Tries {name}_protocols.json then pcr_protocols.json."""
    for name in (experiment_name, "pcr"):
        path = KNOWLEDGE_DIR / f"{name}_protocols.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return []


def web_search(query: str, experiment_name: str = "pcr", top_k: int = 4) -> str:
    """Search literature for the given experiment type; return relevant snippets."""
    papers = load_protocols_knowledge(experiment_name)
    query_lower = query.lower()
    scored = []
    for p in papers:
        text = (
            f"{p.get('title','')} {p.get('abstract','')} "
            f"{p.get('keywords','')} {p.get('recommendations','')}"
        ).lower()
        score = sum(1 for w in query_lower.split() if len(w) > 2 and w in text)
        if score > 0:
            scored.append((score, p))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return (
            "No relevant literature found. Try general terms for this experiment type, "
            "e.g. temperature, cycles, protocol parameters."
        )
    out = []
    for _, p in scored[:top_k]:
        out.append(f"[{p.get('title','')}] {p.get('recommendations','')}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Build tool schemas from spec (any protocol)
# ---------------------------------------------------------------------------

def build_tool_schemas(spec: ExperimentSpec) -> list[dict[str, Any]]:
    """Build OpenAI tool schemas from spec: web_search + run_experiment with protocol_param_schema."""
    schema = spec.protocol_param_schema
    if not schema:
        # Fallback for specs without protocol_param_schema (e.g. custom)
        run_params = {
            "type": "object",
            "properties": {"protocol": {"type": "object", "description": "Protocol parameters as key-value dict"}},
            "required": ["protocol"],
        }
    else:
        run_params = {
            "type": "object",
            "properties": {
                k: {
                    "type": v.get("type", "string"),
                    "description": v.get("description", ""),
                }
                | ({"enum": v["enum"]} if "enum" in v else {})
                for k, v in schema.items()
            },
            "required": list(schema.keys()),
        }

    return [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": f"Search scientific literature for {spec.name} protocols and parameter recommendations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query, e.g. 'optimal temperature and cycles'",
                        },
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_experiment",
                "description": (
                    f"Run one {spec.name} experiment with the given protocol parameters. "
                    "You can use any valid values (not limited to presets). The lab returns success/partial/fail."
                ),
                "parameters": run_params,
            },
        },
    ]


# ---------------------------------------------------------------------------
# Research & Generate Agent
# ---------------------------------------------------------------------------

class ResearchGenerateAgent:
    """
    Agentic flow: research → generate protocol (any params) → run in env → get feedback → learn.

    Works with any ExperimentSpec that has evaluate_custom_protocol and protocol_param_schema.
    Maintains history of (protocol, result, reward) so the LLM learns from feedback.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_trials: int = 6,
    ) -> None:
        if OpenAI is None:
            raise ImportError("Optional dependency 'openai' is required. Install with: pip install openai")
        self.model = model
        self.max_trials = max_trials
        self._client: OpenAI | None = None
        self.feedback_history: list[dict[str, Any]] = []

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY environment variable is required for ResearchGenerateAgent"
                )
            self._client = OpenAI(api_key=api_key)
        return self._client

    def _run_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        env: LabEnv,
    ) -> tuple[str, float | None]:
        """Execute one tool. Returns (result_string, reward_if_run_experiment else None)."""
        spec = env.spec
        if name == "web_search":
            q = arguments.get("query", "")
            result = web_search(q, experiment_name=spec.name)
            return result, None

        if name == "run_experiment":
            # Protocol dict: use protocol_param_schema keys (e.g. temp, cycles, ratio for PCR)
            protocol = dict(arguments)
            if "protocol" in protocol and isinstance(protocol["protocol"], dict):
                protocol = protocol["protocol"]
            try:
                obs, reward, term, trunc, info = env.run_assay_with_protocol(protocol)
            except ValueError as e:
                return f"Error: {e}", None
            result = info.get("last_result", "fail")
            return (
                f"Ran protocol {protocol}. Result: {result}. Reward: {reward:.1f}. "
                f"Best so far: {info.get('best_result', 'none')}.",
                reward,
            )
        return "Unknown tool.", None

    def _order_reagents_if_low(self, env: LabEnv, obs: Any, info: dict) -> tuple[Any, dict, float]:
        """Order reagents when inventory is low; return (obs, info, total_reward)."""
        spec = env.spec
        inv = info.get("inventory", {})
        budget = info.get("remaining_budget", 0)
        order_start = spec.action_order_start()
        order_actions = list(range(order_start, spec.action_order_end()))
        total_rew = 0.0
        for idx, item in enumerate(spec.orderable_items):
            if inv.get(item, 0) < 2:
                cost = spec.order_costs.get(item, (0, float("inf")))[1]
                if budget >= cost:
                    action = order_start + idx
                    obs, rew, term, trunc, info = env.step(action)
                    total_rew += rew
                    inv = info.get("inventory", inv)
                    budget = info.get("remaining_budget", budget)
                    if term or trunc:
                        break
        return env._obs(), env._info(), total_rew

    def run_episode(
        self,
        env: LabEnv,
        seed: int,
        *,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """
        Run one episode: each trial = research (optional) → generate protocol → run → record feedback.
        Feedback history is passed into the next trial so the agent learns.
        """
        if env.spec.evaluate_custom_protocol is None:
            raise ValueError(
                "This environment spec does not support custom protocols. "
                "Use a spec with evaluate_custom_protocol (e.g. PCR, ELISA)."
            )
        obs, info = env.reset(seed=seed)
        spec = env.spec
        tools = build_tool_schemas(spec)
        self.feedback_history = []
        total_reward = 0.0
        steps = 0

        for trial in range(self.max_trials):
            if info.get("best_result") == "success":
                obs, rew, _, _, info = env.step(spec.action_finish())
                total_reward += rew
                steps += 1
                break

            # Order reagents if needed
            obs, info, order_rew = self._order_reagents_if_low(env, obs, info)
            total_reward += order_rew
            if getattr(env, "_terminated", False) or getattr(env, "_truncated", False):
                break

            # Build prompt with feedback from previous runs (learning)
            feedback_text = ""
            if self.feedback_history:
                feedback_text = "Previous runs this episode (learn from these):\n"
                for i, entry in enumerate(self.feedback_history[-6:], 1):
                    feedback_text += (
                        f"  {i}. Protocol: {entry['protocol']} → "
                        f"Result: {entry['result']}, Reward: {entry['reward']:.1f}\n"
                    )
                feedback_text += "\n"

            param_desc = json.dumps(spec.protocol_param_schema, indent=2) if spec.protocol_param_schema else "protocol params (key-value dict)"

            system_msg = (
                f"You are a lab scientist running a {spec.name} experiment. "
                "You have tools: web_search (research literature), run_experiment (run one assay with your chosen protocol). "
                "Generate a protocol using the parameter schema below. You can use ANY valid values (not just presets). "
                "Use research and feedback from previous runs to improve. Output exactly one run_experiment call per turn.\n\n"
                f"Parameter schema for run_experiment:\n{param_desc}"
            )
            user_msg = (
                f"{feedback_text}"
                f"Current state: best_result={info.get('best_result')}, last_result={info.get('last_result')}, "
                f"inventory={info.get('inventory')}, remaining_budget=${info.get('remaining_budget', 0):.0f}. "
                f"Trial {trial + 1}/{self.max_trials}. Call run_experiment with your next protocol (one call only)."
            )

            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="required",
            )
            choice = response.choices[0]
            if not choice.message.tool_calls:
                break
            tc = choice.message.tool_calls[0]
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            result_str, run_reward = self._run_tool(name, args, env)
            if run_reward is not None:
                total_reward += run_reward
                steps += 1
                protocol = dict(args)
                if "protocol" in protocol and isinstance(protocol["protocol"], dict):
                    protocol = protocol["protocol"]
                self.feedback_history.append({
                    "protocol": protocol,
                    "result": env._info().get("last_result", "fail"),
                    "reward": run_reward,
                })
                if verbose:
                    print(f"  Trial {trial + 1}: {protocol} → {self.feedback_history[-1]['result']} (reward {run_reward:.1f})")

            if getattr(env, "_terminated", False) or getattr(env, "_truncated", False):
                break

        if not (getattr(env, "_terminated", False) or getattr(env, "_truncated", False)) and info.get("best_result") != "success":
            obs, rew, _, _, info = env.step(spec.action_finish())
            total_reward += rew
            steps += 1

        return {
            "reward": total_reward,
            "success": info.get("best_result") == "success",
            "partial": info.get("best_result") == "partial",
            "minutes": info.get("elapsed_minutes", 0.0),
            "cost": spec.initial_budget - info.get("remaining_budget", spec.initial_budget),
            "steps": steps,
            "num_protocols_tried": len(self.feedback_history),
        }
