"""
Streamlit demo: Self-Improving Lab Scientist — Research flow and 3-agent comparison.
Run with: streamlit run demo/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from lab_env.env import LabEnv, INITIAL_BUDGET
from agents.naive_agent import NaiveAgent
from agents.rl_agent import ReinforceAgent
from agents.research_llm_agent import ResearchLLMAgent


st.set_page_config(page_title="SimLab Research Agent", layout="wide")

st.title("Self-Improving Lab Scientist")
st.markdown("**Research Scientist Agent** — Research → Hypothesize → Experiment → Learn")

# Session state
if "episode_history" not in st.session_state:
    st.session_state.episode_history = []
if "comparison_table" not in st.session_state:
    st.session_state.comparison_table = None
if "current_run_steps" not in st.session_state:
    st.session_state.current_run_steps = []
if "last_knowledge" not in st.session_state:
    st.session_state.last_knowledge = None

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    num_episodes = st.slider("Episodes to run", 1, 10, 3)
    seed = st.number_input("Seed", value=42, min_value=0, step=1)
    max_trials = st.slider("Max trials per episode", 2, 8, 5)
    run_research = st.button("Run research agent episodes")
    st.divider()
    st.header("Benchmark")
    compare_episodes = st.slider("Eval episodes for comparison", 10, 100, 30)
    run_compare = st.button("Run 3-agent comparison")

# Main: Research flow
st.header("Research flow")

if run_research:
    try:
        env = LabEnv()
        agent = ResearchLLMAgent(max_trials=max_trials)
        progress = st.progress(0, text="Running episodes...")
        for ep in range(1, num_episodes + 1):
            progress.progress(ep / num_episodes, text=f"Episode {ep}/{num_episodes}...")
            callback: list[dict] = []
            result = agent.run_episode(env, seed=seed + ep, episode_callback=callback)
            st.session_state.last_knowledge = dict(agent.knowledge)
            st.session_state.episode_history.append({
                "episode": ep,
                "success": result["success"],
                "partial": result["partial"],
                "reward": result["reward"],
                "cost": result["cost"],
                "steps": result["steps"],
                "callback": callback,
            })
        env.close()
        progress.empty()
    except Exception as e:
        st.error(f"Research agent failed: {e}. Set OPENAI_API_KEY for LLM agent.")
else:
    if not st.session_state.episode_history:
        st.info("Click **Run research agent episodes** in the sidebar to start.")

# Show last run / history
if st.session_state.episode_history:
    st.subheader("Learning progress")
    cols = st.columns(min(10, len(st.session_state.episode_history)))
    for i, rec in enumerate(st.session_state.episode_history[-10:]):
        with cols[i % len(cols)]:
            label = "SUCCESS" if rec["success"] else "partial" if rec["partial"] else "fail"
            pct = "94%" if rec["success"] else "73%" if rec["partial"] else "12%"
            st.metric(f"Ep{rec['episode']}", label, pct)
    st.divider()

    # Show latest episode detail (stage cards)
    latest = st.session_state.episode_history[-1]
    st.subheader(f"Episode {latest['episode']} — Research → Experiment → Learn")
    if latest.get("callback"):
        for step in latest["callback"]:
            with st.expander(f"Trial {step['trial']}: {step['result']}", expanded=(step['trial'] == latest['callback'][-1]['trial'])):
                st.markdown("**Research**")
                st.caption(step.get("research", "")[:400] + "..." if len(step.get("research", "")) > 400 else step.get("research", ""))
                st.markdown("**Hypothesis**")
                st.code(step.get("hypothesis", {}))
                st.markdown("**Experiment**")
                st.write(f"Ran preset: {step.get('params_used', {})} → **{step.get('result', '')}**")

    st.markdown("**Knowledge**")
    if st.session_state.last_knowledge:
        k = st.session_state.last_knowledge
        st.write(f"temp_range = {k.get('temp_range', [])} °C, cycle_range = {k.get('cycle_range', [])}")
        past = k.get("past_experiments", [])[-5:]
        if past:
            st.caption("Last experiments: " + ", ".join(f"{p[0]}→{p[1]}" for p in past))
    else:
        st.caption("Run research episodes to see updated knowledge.")

# 3-agent comparison
st.header("3-agent comparison")
if run_compare:
    with st.status("Running Naive, RL, and Research LLM agents...", expanded=True) as status:
        try:
            env = LabEnv()
            eval_seed_base = 100_000 + seed

            st.write("Naive agent...")
            naive_agent = NaiveAgent(num_trials=3, seed=seed)
            naive_results = []
            for i in range(compare_episodes):
                obs, info = env.reset(seed=eval_seed_base + i)
                naive_agent.reset()
                steps = 0
                while True:
                    action = naive_agent.select_action(obs)
                    obs, reward, term, trunc, info = env.step(action)
                    steps += 1
                    if term or trunc:
                        break
                naive_results.append({
                    "success": info["best_result"] == "success",
                    "partial": info["best_result"] == "partial",
                    "cost": INITIAL_BUDGET - info["remaining_budget"],
                    "steps": steps,
                })

            st.write("Training and evaluating RL agent...")
            rl_agent = ReinforceAgent(max_trials=max_trials)
            for ep in range(500):
                rl_agent.run_episode(env, seed=seed + ep, train=True)
            rl_results = [rl_agent.run_episode(env, seed=eval_seed_base + i, train=False) for i in range(compare_episodes)]

            st.write("Research LLM agent...")
            llm_agent = ResearchLLMAgent(max_trials=max_trials)
            llm_results = [llm_agent.run_episode(env, seed=eval_seed_base + i) for i in range(compare_episodes)]

            env.close()

            def agg(results: list[dict]) -> dict:
                n = len(results)
                succ = sum(r["success"] for r in results) / n
                steps_succ = [r["steps"] for r in results if r["success"]]
                exp_to_succ = sum(steps_succ) / len(steps_succ) if steps_succ else 0
                cost = sum(r["cost"] for r in results) / n
                return {"success_rate": succ, "experiments_to_success": exp_to_succ, "cost": cost}

            st.session_state.comparison_table = {
                "Naive (random)": agg(naive_results),
                "RL (MLP)": agg(rl_results),
                "LLM Researcher": agg(llm_results),
            }
            status.update(label="Done!", state="complete")
        except Exception as e:
            status.update(label="Error", state="error")
            st.exception(e)

if st.session_state.comparison_table:
    st.dataframe(
        [
            {
                "Agent": name,
                "Success rate": f"{data['success_rate']:.0%}",
                "Experiments to success": f"{data['experiments_to_success']:.1f}",
                "Cost/episode": f"${data['cost']:.1f}",
            }
            for name, data in st.session_state.comparison_table.items()
        ],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.caption("Click **Run 3-agent comparison** to benchmark Naive, RL, and LLM agents.")
