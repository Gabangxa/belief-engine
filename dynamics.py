"""
dynamics.py — Social encounter scheduler and population-level dynamics.

Handles:
  - Which agents meet each tick
  - Topic selection for encounters
  - Social influence network effects (opinion leaders)
  - Tracking of population-level metrics
"""

from __future__ import annotations
import random
import math
from typing import List, Tuple, Dict, Optional
from agent import Agent
from beliefs import BeliefGraph
from config import (
    BELIEF_TOPICS,
    ENCOUNTERS_PER_STEP,
    ECHO_CHAMBER_SIMILARITY_THRESHOLD,
    MIN_ECHO_CHAMBER_SIZE,
)


# Event record for the log
class Event:
    def __init__(self, step: int, agent_a: str, agent_b: str, topic: str, outcome: str):
        self.step = step
        self.agent_a = agent_a
        self.agent_b = agent_b
        self.topic = topic
        self.outcome = outcome

    def __str__(self) -> str:
        topic_short = self.topic[:5]
        return f"[{self.step:3d}] {self.agent_a[:6]:<6} ↔ {self.agent_b[:6]:<6}  {topic_short:<5} → {self.outcome}"


class PopulationMetrics:
    """Snapshot of population-level belief statistics at a given step."""

    def __init__(
        self,
        step: int,
        polarization: float,
        mean_confidence: float,
        mean_dissonance: float,
        echo_chambers: int,
        cascade_count: int,
    ):
        self.step = step
        self.polarization = polarization
        self.mean_confidence = mean_confidence
        self.mean_dissonance = mean_dissonance
        self.echo_chambers = echo_chambers
        self.cascade_count = cascade_count


def schedule_encounters(agents: List[Agent]) -> List[Tuple[Agent, Agent]]:
    """
    Select ENCOUNTERS_PER_STEP pairs for this tick.

    Mix of strategies:
    - 60%: proximity-weighted (similar beliefs → more likely to meet — homophily)
    - 25%: random (bridges, chance encounters)
    - 15%: influence-weighted (high-influence agents seek out diverse opinions)
    """
    pairs = []
    n = len(agents)
    if n < 2:
        return pairs

    num_proximity = int(ENCOUNTERS_PER_STEP * 0.60)
    num_random = int(ENCOUNTERS_PER_STEP * 0.25)
    num_influence = ENCOUNTERS_PER_STEP - num_proximity - num_random

    # Proximity encounters (homophily)
    attempts = 0
    while len(pairs) < num_proximity and attempts < ENCOUNTERS_PER_STEP * 10:
        attempts += 1
        a, b = random.sample(agents, 2)
        sim = BeliefGraph.cosine_similarity(a.beliefs, b.beliefs)
        # Accept with probability proportional to similarity
        if random.random() < (sim + 1.0) / 2.0:
            pairs.append((a, b))

    # Random encounters
    for _ in range(num_random):
        a, b = random.sample(agents, 2)
        pairs.append((a, b))

    # Influence-weighted: high-influence agents meet dissimilar others
    sorted_by_influence = sorted(agents, key=lambda ag: ag.influence, reverse=True)
    top_influencers = sorted_by_influence[:max(1, n // 5)]
    for _ in range(num_influence):
        influencer = random.choice(top_influencers)
        other = random.choice(agents)
        if other is not influencer:
            pairs.append((influencer, other))

    return pairs


def select_topic(a: Agent, b: Agent) -> str:
    """
    Pick the topic for an encounter.
    Weight toward topics where the two agents disagree most (salient conflict).
    Also weight toward each agent's core topic.
    """
    weights = []
    for topic in BELIEF_TOPICS:
        disagreement = abs(a.beliefs.stance(topic) - b.beliefs.stance(topic))
        # Core topic bonus
        core_bonus = 0.4 if topic in (a.core_topic, b.core_topic) else 0.0
        # High confidence on both sides makes topic more likely to arise
        conf_factor = (a.beliefs.confidence(topic) + b.beliefs.confidence(topic)) / 2.0
        weights.append(disagreement * conf_factor + core_bonus + 0.05)

    total = sum(weights)
    r = random.random() * total
    cumulative = 0.0
    for topic, w in zip(BELIEF_TOPICS, weights):
        cumulative += w
        if r <= cumulative:
            return topic
    return BELIEF_TOPICS[-1]


def compute_polarization(agents: List[Agent]) -> float:
    """
    Polarization index: mean variance of stances across all topics.
    Range [0, 1]. Higher = more polarized society.
    """
    if not agents:
        return 0.0
    total_variance = 0.0
    for topic in BELIEF_TOPICS:
        stances = [a.beliefs.stance(topic) for a in agents]
        mean = sum(stances) / len(stances)
        variance = sum((s - mean) ** 2 for s in stances) / len(stances)
        total_variance += variance
    # Max possible variance for [-1,1] uniform is ~0.33
    return min(1.0, (total_variance / len(BELIEF_TOPICS)) / 0.5)


def detect_echo_chambers(agents: List[Agent]) -> List[List[Agent]]:
    """
    Simple greedy clustering: agents with cosine similarity above threshold
    form echo chambers. Returns list of clusters.
    """
    unassigned = list(agents)
    chambers = []

    while unassigned:
        seed = unassigned.pop(0)
        cluster = [seed]
        remaining = []
        for agent in unassigned:
            sim = BeliefGraph.cosine_similarity(seed.beliefs, agent.beliefs)
            if sim >= ECHO_CHAMBER_SIMILARITY_THRESHOLD:
                cluster.append(agent)
            else:
                remaining.append(agent)
        unassigned = remaining
        if len(cluster) >= MIN_ECHO_CHAMBER_SIZE:
            chambers.append(cluster)

    return chambers


def compute_metrics(agents: List[Agent], step: int, recent_events: List[Event]) -> PopulationMetrics:
    polarization = compute_polarization(agents)
    mean_conf = sum(
        sum(a.beliefs.confidence(t) for t in BELIEF_TOPICS) / len(BELIEF_TOPICS)
        for a in agents
    ) / len(agents)
    mean_dissonance = sum(a.beliefs.internal_dissonance() for a in agents) / len(agents)
    echo_chambers = detect_echo_chambers(agents)

    # Cascade count in recent events
    cascade_count = sum(
        1 for ev in recent_events if ev.outcome in ("persuaded", "rebelled")
    )

    return PopulationMetrics(
        step=step,
        polarization=polarization,
        mean_confidence=mean_conf,
        mean_dissonance=mean_dissonance,
        echo_chambers=len(echo_chambers),
        cascade_count=cascade_count,
    )
