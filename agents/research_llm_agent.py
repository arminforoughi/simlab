"""
Research LLM agent for LabEnv.

ReAct-style agent that: researches protocols (web_search), hypothesizes params,
runs experiments in LabEnv (run_experiment), and learns from results (analyze + update_knowledge).
Uses the same LabEnv action space; continuous hypotheses are mapped to nearest preset.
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

from lab_env.env import (
    ACTION_FINISH,
    ACTION_ORDER_BUFFER,
    ACTION_ORDER_POLYMERASE,
    ACTION_ORDER_TIPS,
    ACTION_RUN_ASSAY,
    ACTION_SETUP_START,
    INITIAL_BUDGET,
)


# ---------------------------------------------------------------------------
# Knowledge base (web_search tool)
# ---------------------------------------------------------------------------

def _load_protocols_knowledge() -> list[dict[str, Any]]:
    path = Path(__file__).resolve().parent.parent / "knowledge" / "pcr_protocols.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _web_search_impl(query: str, top_k: int = 3) -> str:
    """Search fake literature; return top_k relevant snippets."""
    papers = _load_protocols_knowledge()
    query_lower = query.lower()
    scored = []
    for p in papers:
        text = f"{p.get('title','')} {p.get('abstract','')} {p.get('keywords','')} {p.get('recommendations','')}".lower()
        score = sum(1 for w in query_lower.split() if len(w) > 2 and w in text)
        if score > 0:
            scored.append((score, p))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return "No relevant literature found. Try general terms: annealing temperature, cycles, PCR protocol."
    out = []
    for _, p in scored[:top_k]:
        out.append(f"[{p.get('title','')}] {p.get('recommendations','')}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Preset mapping: continuous (temp, cycles, ratio) -> nearest preset index
# ---------------------------------------------------------------------------

def _params_to_preset_index(
    presets: list[dict[str, Any]],
    temp: float,
    cycles: int,
    ratio: str,
) -> int:
    """Map (temp, cycles, ratio) to nearest preset index."""
    ratio_clean = ratio.strip().lower()
    if "conservative" in ratio_clean or ratio_clean == "conservative":
        ratio_clean = "conservative"
    else:
        ratio_clean = "aggressive"

    best_idx = 0
    best_dist = float("inf")
    for i, p in enumerate(presets):
        dt = abs(float(p["temp"]) - temp)
        dc = abs(int(p["cycles"]) - cycles)
        dr = 0 if str(p.get("ratio", "")).lower() == ratio_clean else 10
        dist = dt + dc * 0.1 + dr
        if dist < best_dist:
            best_dist = dist
            best_idx = i
    return best_idx


# ---------------------------------------------------------------------------
# Tool schemas (OpenEnv-style JSON for LLM)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search scientific literature for PCR protocols, annealing temperature, cycle number, or reagent ratio recommendations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query, e.g. 'optimal annealing temp for AT-rich primers'",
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
            "description": "Run a PCR experiment with the given parameters. Temperature will be mapped to nearest preset (55, 65, or 72°C); cycles to 25 or 35; ratio to conservative or aggressive.",
            "parameters": {
                "type": "object",
                "properties": {
                    "temp": {"type": "number", "description": "Annealing temperature in °C (e.g. 57.5)"},
                    "cycles": {"type": "integer", "description": "Number of PCR cycles (e.g. 32)"},
                    "ratio": {"type": "string", "description": "Reagent ratio: 'conservative' or 'aggressive'"},
                },
                "required": ["temp", "cycles", "ratio"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_result",
            "description": "Compare the current result to previous experiments and summarize what we learned.",
            "parameters": {
                "type": "object",
                "properties": {
                    "current_result": {"type": "string", "description": "Last assay result: success, partial, or fail"},
                    "summary": {"type": "string", "description": "Brief analysis: what this result suggests for next parameters"},
                },
                "required": ["current_result", "summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_knowledge",
            "description": "Record what we learned about optimal parameters (temperature range, cycle range, or notes).",
            "parameters": {
                "type": "object",
                "properties": {
                    "temp_range": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Optional [low, high] °C range for optimal annealing",
                    },
                    "cycle_range": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Optional [low, high] cycle range",
                    },
                    "notes": {"type": "string", "description": "Optional text note about what we learned"},
                },
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Research LLM Agent
# ---------------------------------------------------------------------------

class ResearchLLMAgent:
    """LLM agent that researches, hypothesizes, runs experiments, and learns."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_trials: int = 5,
        knowledge_path: str | None = None,
    ) -> None:
        if OpenAI is None:
            raise ImportError("Optional dependency 'openai' is required. Install with: pip install openai")
        self.model = model
        self.max_trials = max_trials
        self._client: OpenAI | None = None
        self.knowledge_path = knowledge_path

        self.knowledge: dict[str, Any] = {
            "temp_range": [50.0, 70.0],
            "cycle_range": [20, 40],
            "past_experiments": [],
            "notes": "",
        }
        self._episode_buffer: list[dict[str, Any]] = []  # last 5 episodes for context
        self._last_research: str = ""
        self._last_hypothesis: dict[str, Any] = {}
        self._last_result: str = ""
        self._last_params: dict[str, Any] = {}
        self._last_run_reward: float = 0.0

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY environment variable is required for ResearchLLMAgent")
            self._client = OpenAI(api_key=api_key)
        return self._client

    def _run_tool(self, name: str, arguments: dict[str, Any], env: Any) -> str:
        """Execute one tool and return result string."""
        if name == "web_search":
            q = arguments.get("query", "")
            result = _web_search_impl(q)
            self._last_research = result
            return result

        if name == "run_experiment":
            temp = float(arguments.get("temp", 60))
            cycles = int(arguments.get("cycles", 30))
            ratio = str(arguments.get("ratio", "conservative"))
            presets = env.spec.presets
            idx = _params_to_preset_index(presets, temp, cycles, ratio)
            preset = presets[idx]
            self._last_params = {"temp": preset["temp"], "cycles": preset["cycles"], "ratio": preset["ratio"]}
            self._last_hypothesis = {"temp": temp, "cycles": cycles, "ratio": ratio}

            setup_action = ACTION_SETUP_START + idx
            obs, r1, term, trunc, info = env.step(setup_action)
            if term or trunc:
                self._last_run_reward = r1
                return f"Environment ended after setup. Result: {info.get('last_result', 'none')}"
            obs, r2, term, trunc, info = env.step(ACTION_RUN_ASSAY)
            result = info.get("last_result", "fail")
            self._last_result = result
            self._last_run_reward = r1 + r2
            return f"Ran preset {preset}. Result: {result}. Reward: {r1 + r2:.1f}"

        if name == "analyze_result":
            current = arguments.get("current_result", "")
            summary = arguments.get("summary", "")
            return f"Analysis: {summary}"

        if name == "update_knowledge":
            if "temp_range" in arguments:
                self.knowledge["temp_range"] = arguments["temp_range"]
            if "cycle_range" in arguments:
                self.knowledge["cycle_range"] = arguments["cycle_range"]
            if "notes" in arguments:
                self.knowledge["notes"] = arguments["notes"]
            return "Knowledge updated."

        return "Unknown tool."

    def _inventory_low(self, obs: Any) -> bool:
        return float(min(obs[3], obs[4], obs[5], obs[6])) < 0.08

    def _order_reagents(self, env: Any, obs: Any, info: dict, steps: int) -> tuple[Any, float, dict, int]:
        total_rew = 0.0
        for action in (ACTION_ORDER_TIPS, ACTION_ORDER_BUFFER, ACTION_ORDER_POLYMERASE):
            obs, rew, term, trunc, info = env.step(action)
            total_rew += rew
            steps += 1
            if term or trunc:
                break
        return obs, total_rew, info, steps

    def run_episode(
        self,
        env: Any,
        seed: int,
        *,
        verbose: bool = False,
        episode_callback: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run one episode: Research -> Hypothesize -> Execute -> Learn per trial."""
        obs, info = env.reset(seed=seed)
        total_reward = 0.0
        steps = 0
        presets = env.spec.presets
        last_params_used: dict[str, Any] = {}

        for trial in range(self.max_trials):
            if info.get("best_result") == "success":
                obs, rew, _, _, info = env.step(ACTION_FINISH)
                total_reward += rew
                steps += 1
                break

            if self._inventory_low(obs):
                obs, rew, info, steps = self._order_reagents(env, obs, info, steps)
                total_reward += rew
                if getattr(env, "_terminated", False) or getattr(env, "_truncated", False):
                    break

            # Stage 1: Research
            research_query = (
                "optimal annealing temperature and cycle number for PCR"
                if trial == 0
                else f"PCR protocol improvement: last result was {info.get('last_result','none')} with params {last_params_used}"
            )
            research_text = _web_search_impl(research_query)
            self._last_research = research_text

            # Stage 2: Hypothesize (LLM chooses temp, cycles, ratio)
            state_desc = (
                f"Last result: {info.get('last_result','none')}. "
                f"Best so far: {info.get('best_result','none')}. "
                f"Inventory: {info.get('inventory',{})}. "
                f"Budget: ${info.get('remaining_budget',0):.0f}. "
                f"Knowledge: temp_range={self.knowledge['temp_range']}, cycle_range={self.knowledge['cycle_range']}. "
                f"Past experiments this episode: {self.knowledge['past_experiments'][-5:]}."
            )
            if last_params_used:
                state_desc += f" Last params used: {last_params_used}."

            sys_msg = (
                "You are a lab scientist optimizing a PCR protocol. You have access to tools: "
                "web_search (already done: use the research below), run_experiment (use this to try one protocol). "
                "Output exactly one run_experiment call with temp (number °C), cycles (integer), ratio ('conservative' or 'aggressive'). "
                "Use the research and past results to pick the best next parameters. "
                "Available presets in the lab are temp in [55, 65, 72], cycles in [25, 35], ratio conservative or aggressive; "
                "your values will be mapped to the nearest preset."
            )
            user_msg = (
                f"Research:\n{research_text}\n\n"
                f"Current state: {state_desc}\n\n"
                "Call run_experiment with your chosen temp, cycles, and ratio (one call only)."
            )

            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ]
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice={"type": "function", "function": {"name": "run_experiment"}},
            )
            choice = response.choices[0]
            if choice.message.tool_calls:
                tc = choice.message.tool_calls[0]
                name = tc.function.name
                args = json.loads(tc.function.arguments or "{}")
                result_str = self._run_tool(name, args, env)
                total_reward += getattr(self, "_last_run_reward", 0.0)
                last_params_used = dict(self._last_params)
                steps += 2  # setup + run_assay
                obs = env._obs()
                info = env._info()

                if verbose:
                    print(f"  Trial {trial+1}: hypothesis {self._last_hypothesis} -> preset {self._last_params} -> {self._last_result}")

                # Stage 4: Learn (update knowledge from this result)
                self.knowledge["past_experiments"].append(
                    (dict(self._last_params), self._last_result, 1.0 if self._last_result == "success" else (0.5 if self._last_result == "partial" else 0.0))
                )
                if len(self.knowledge["past_experiments"]) > 20:
                    self.knowledge["past_experiments"] = self.knowledge["past_experiments"][-20:]

                # Narrow knowledge range by heuristic
                if self._last_result == "success":
                    t = self._last_params.get("temp", 60)
                    self.knowledge["temp_range"] = [t - 2, t + 2]
                    c = self._last_params.get("cycles", 30)
                    self.knowledge["cycle_range"] = [max(20, c - 2), min(40, c + 2)]
                elif self._last_result == "partial":
                    t = self._last_params.get("temp", 60)
                    self.knowledge["temp_range"] = [
                        min(self.knowledge["temp_range"][0], t - 1),
                        max(self.knowledge["temp_range"][1], t + 1),
                    ]

                if episode_callback is not None:
                    episode_callback.append({
                        "trial": trial + 1,
                        "research": self._last_research,
                        "hypothesis": self._last_hypothesis,
                        "params_used": self._last_params,
                        "result": self._last_result,
                    })
            else:
                break

            if getattr(env, "_terminated", False) or getattr(env, "_truncated", False):
                break

        if not (getattr(env, "_terminated", False) or getattr(env, "_truncated", False)) and info.get("best_result") != "success":
            obs, rew, _, _, info = env.step(ACTION_FINISH)
            total_reward += rew
            steps += 1

        return {
            "reward": total_reward,
            "success": info.get("best_result") == "success",
            "partial": info.get("best_result") == "partial",
            "minutes": info.get("elapsed_minutes", 0.0),
            "cost": INITIAL_BUDGET - info.get("remaining_budget", 500.0),
            "steps": steps,
        }
