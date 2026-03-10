"""
analytics.py — End-of-simulation analysis and reporting.

Produces:
  - Belief drift report per agent
  - Most polarized / most consensual topics
  - Echo chamber composition
  - Cascade event timeline
  - Influence leader identification
"""

from __future__ import annotations
import math
from typing import List, Dict, Tuple
from agent import Agent
from beliefs import BeliefGraph
from dynamics import detect_echo_chambers, compute_polarization
from config import BELIEF_TOPICS


def topic_polarization_ranking(agents: List[Agent]) -> List[Tuple[str, float]]:
    """Return topics sorted by variance (most polarized first)."""
    results = []
    for topic in BELIEF_TOPICS:
        stances = [a.beliefs.stance(topic) for a in agents]
        mean = sum(stances) / len(stances)
        variance = sum((s - mean) ** 2 for s in stances) / len(stances)
        results.append((topic, variance))
    return sorted(results, key=lambda x: x[1], reverse=True)


def most_extreme_agents(agents: List[Agent], n: int = 5) -> List[Tuple[Agent, float]]:
    """Agents with highest average |stance| — the ideological outliers."""
    scored = []
    for a in agents:
        extremism = sum(abs(a.beliefs.stance(t)) for t in BELIEF_TOPICS) / len(BELIEF_TOPICS)
        scored.append((a, extremism))
    return sorted(scored, key=lambda x: x[1], reverse=True)[:n]


def most_moderate_agents(agents: List[Agent], n: int = 5) -> List[Tuple[Agent, float]]:
    """Agents with lowest average |stance| — the moderates."""
    scored = []
    for a in agents:
        extremism = sum(abs(a.beliefs.stance(t)) for t in BELIEF_TOPICS) / len(BELIEF_TOPICS)
        scored.append((a, extremism))
    return sorted(scored, key=lambda x: x[1])[:n]


def influence_leaders(agents: List[Agent], n: int = 5) -> List[Tuple[Agent, float]]:
    """Top agents by raw influence score."""
    return sorted(
        [(a, a.influence) for a in agents],
        key=lambda x: x[1],
        reverse=True
    )[:n]


def cascade_timeline(agents: List[Agent]) -> List[Tuple[int, str, str, float]]:
    """All cascade events across all agents, sorted by step."""
    events = []
    for a in agents:
        for step, topic, delta in a.cascade_events:
            events.append((step, a.name, topic, delta))
    return sorted(events, key=lambda x: x[0])


def generate_report(agents: List[Agent], metrics_history: list) -> str:
    """Full text report of the simulation's final state."""
    lines = []
    lines.append("=" * 70)
    lines.append("  THE BELIEF ENGINE — POST-SIMULATION ANALYSIS")
    lines.append("=" * 70)
    lines.append("")

    # Final polarization
    final_pol = compute_polarization(agents)
    initial_pol = metrics_history[0].polarization if metrics_history else 0.0
    lines.append(f"Population:        {len(agents)} agents")
    lines.append(f"Initial Polarity:  {initial_pol:.3f}")
    lines.append(f"Final Polarity:    {final_pol:.3f}  ({'+' if final_pol >= initial_pol else ''}{final_pol - initial_pol:.3f})")
    lines.append("")

    # Topic polarization
    lines.append("TOPIC POLARIZATION RANKING (most divided → least):")
    for topic, variance in topic_polarization_ranking(agents):
        bar_len = int(variance / 0.35 * 30)
        bar = "#" * min(bar_len, 30)
        lines.append(f"  {topic:<14}  [{bar:<30}]  var={variance:.3f}")
    lines.append("")

    # Echo chambers
    chambers = detect_echo_chambers(agents)
    lines.append(f"ECHO CHAMBERS DETECTED: {len(chambers)}")
    for i, chamber in enumerate(chambers):
        personalities = {}
        for a in chamber:
            personalities[a.personality] = personalities.get(a.personality, 0) + 1
        pers_str = ", ".join(f"{k[:4]}:{v}" for k, v in personalities.items())
        names = ", ".join(a.name for a in chamber[:6])
        if len(chamber) > 6:
            names += f" +{len(chamber)-6} more"
        lines.append(f"  Chamber {i+1} ({len(chamber)} agents): {names}")
        lines.append(f"    Personalities: {pers_str}")
    lines.append("")

    # Influence leaders
    lines.append("TOP INFLUENCE LEADERS:")
    for agent, score in influence_leaders(agents):
        lines.append(
            f"  {agent.name:<10} [{agent.personality:<13}]  "
            f"influence={score:.3f}  encounters={agent.encounter_count}"
        )
    lines.append("")

    # Most extreme
    lines.append("MOST EXTREME AGENTS (ideological outliers):")
    for agent, score in most_extreme_agents(agents):
        lines.append(
            f"  {agent.name:<10} [{agent.personality:<13}]  "
            f"extremism={score:.3f}  core={agent.core_topic}"
        )
    lines.append("")

    # Most moderate
    lines.append("MOST MODERATE AGENTS:")
    for agent, score in most_moderate_agents(agents):
        lines.append(
            f"  {agent.name:<10} [{agent.personality:<13}]  "
            f"extremism={score:.3f}"
        )
    lines.append("")

    # Cascades
    cascades = cascade_timeline(agents)
    lines.append(f"BELIEF CASCADE EVENTS: {len(cascades)} total")
    if cascades:
        lines.append("  (first 10 shown)")
        for step, name, topic, delta in cascades[:10]:
            dir_arrow = ">>>" if delta > 0 else "<<<"
            lines.append(f"  step {step:3d}  {name:<10}  {topic:<14}  {dir_arrow}  {delta:+.3f}")
    lines.append("")

    # Final stance summary per topic
    lines.append("FINAL POPULATION STANCE BY TOPIC (mean ± std):")
    for topic in BELIEF_TOPICS:
        stances = [a.beliefs.stance(topic) for a in agents]
        mean = sum(stances) / len(stances)
        std = math.sqrt(sum((s - mean) ** 2 for s in stances) / len(stances))
        bar_pos = int((mean + 1.0) / 2.0 * 40)
        bar = ["-"] * 41
        bar[20] = "|"  # center
        bar[max(0, min(40, bar_pos))] = "O"
        lines.append(f"  {topic:<14}  {''.join(bar)}  {mean:+.2f} ±{std:.2f}")
    lines.append("")

    lines.append("=" * 70)
    return "\n".join(lines)
