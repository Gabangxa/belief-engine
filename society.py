"""
society.py — Society: the container for all agents, the simulation loop.

Manages:
  - Agent construction and initialization
  - Step execution (scheduling → encounters → metric collection)
  - Projection updates for visualization
  - Full simulation run
"""

from __future__ import annotations
import random
import math
from typing import List, Optional, Callable
from agent import Agent, FIRST_NAMES
from beliefs import BeliefGraph
from dynamics import (
    schedule_encounters, select_topic, compute_metrics,
    Event, PopulationMetrics
)
from config import (
    NUM_AGENTS, SIMULATION_STEPS, ENCOUNTERS_PER_STEP,
    PERSONALITY_WEIGHTS, BELIEF_TOPICS, RANDOM_SEED,
)


def _weighted_choice(weights_dict: dict) -> str:
    keys = list(weights_dict.keys())
    weights = list(weights_dict.values())
    total = sum(weights)
    r = random.random() * total
    cumulative = 0.0
    for k, w in zip(keys, weights):
        cumulative += w
        if r <= cumulative:
            return k
    return keys[-1]


class Society:
    """The simulation container."""

    def __init__(self):
        if RANDOM_SEED is not None:
            random.seed(RANDOM_SEED)

        # Reset agent ID counter
        Agent._id_counter = 0

        self.agents: List[Agent] = self._create_population()
        self.step: int = 0
        self.events: List[Event] = []
        self.metrics_history: List[PopulationMetrics] = []
        self.current_metrics: Optional[PopulationMetrics] = None

        # Compute initial metrics
        self._update_metrics()
        self._update_projections()

    def _create_population(self) -> List[Agent]:
        """Build a diverse initial population."""
        names = random.sample(FIRST_NAMES, min(NUM_AGENTS, len(FIRST_NAMES)))

        # If we need more agents than names, append numbers
        while len(names) < NUM_AGENTS:
            names.append(f"Anon{len(names)}")

        agents = []
        for i in range(NUM_AGENTS):
            personality = _weighted_choice(PERSONALITY_WEIGHTS)

            # Seed with slight bias based on personality to create natural clustering
            beliefs = BeliefGraph()
            if personality == "dogmatic":
                # Dogmatics start more extreme
                for topic in BELIEF_TOPICS:
                    s, c = beliefs.stance(topic), beliefs.confidence(topic)
                    beliefs.update(topic, math.copysign(min(1.0, abs(s) * 1.5), s), min(1.0, c * 1.3))
            elif personality == "open_minded":
                # Open-minded agents start with lower confidence
                for topic in BELIEF_TOPICS:
                    s, c = beliefs.stance(topic), beliefs.confidence(topic)
                    beliefs.update(topic, s * 0.7, c * 0.7)

            agents.append(Agent(names[i], personality, beliefs))

        return agents

    def _update_projections(self) -> None:
        """Update 2D positions for all agents (for renderer)."""
        from renderer import _project_agent, _to_map_coords
        for agent in self.agents:
            x, y = _project_agent(agent)
            agent.x, agent.y = x, y

    def _update_metrics(self) -> None:
        recent_events = self.events[-50:] if self.events else []
        metrics = compute_metrics(self.agents, self.step, recent_events)
        self.metrics_history.append(metrics)
        self.current_metrics = metrics

    def tick(self) -> List[Event]:
        """Execute one simulation step. Returns events generated this tick."""
        self.step += 1
        tick_events = []

        pairs = schedule_encounters(self.agents)
        for agent_a, agent_b in pairs:
            topic = select_topic(agent_a, agent_b)

            # Both agents exchange — A encounters B, then B encounters A
            # (asymmetric: A is the "listener" first, then B)
            outcome_a = agent_a.encounter(agent_b, topic, self.step)
            outcome_b = agent_b.encounter(agent_a, topic, self.step)

            # Log the primary event (agent_a's experience)
            ev = Event(self.step, agent_a.name, agent_b.name, topic, outcome_a)
            tick_events.append(ev)
            self.events.append(ev)

        # Update metrics every 5 steps
        if self.step % 5 == 0:
            self._update_metrics()

        self._update_projections()
        return tick_events

    def run(
        self,
        on_step: Optional[Callable] = None,
        total_steps: int = SIMULATION_STEPS,
    ) -> None:
        """
        Run the full simulation.
        on_step(society) is called after each tick if provided.
        """
        for _ in range(total_steps):
            self.tick()
            if on_step:
                on_step(self)

    def snapshot_polarization_curve(self) -> List[float]:
        """Return the polarization value at each metric snapshot."""
        return [m.polarization for m in self.metrics_history]
