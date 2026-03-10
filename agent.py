"""
agent.py — Agent model for The Belief Engine.

Each agent has:
  - A BeliefGraph (their ideological state)
  - A personality type (determines how they respond to dissonance)
  - An identity: name, age, a "core topic" they care most about
  - History of encounters and belief drift
"""

from __future__ import annotations
import random
import math
from typing import List, Tuple, Optional
from beliefs import BeliefGraph
from config import (
    BELIEF_TOPICS,
    BASE_UPDATE_RATE,
    CONFIDENCE_TRANSFER_RATE,
    DISSONANCE_THRESHOLD,
    CORE_BELIEF_PROTECTION,
    RATIONALIZATION_SPREAD,
)

# Name pools for agent identity generation
FIRST_NAMES = [
    "Asel", "Bodhi", "Clio", "Dante", "Ezra", "Fern", "Gael", "Hana",
    "Idris", "Juno", "Kael", "Lira", "Milo", "Noa", "Ori", "Petra",
    "Quinn", "Ravi", "Sage", "Tavi", "Uma", "Vesper", "Wren", "Xan",
    "Yael", "Zuri", "Arlo", "Bex", "Cass", "Dex", "Elin", "Fionn",
    "Gray", "Hiro", "Ines", "Jax", "Kit", "Leif", "Maren", "Nyx",
]

PERSONALITY_DESCRIPTIONS = {
    "open_minded":   "open-minded",
    "dogmatic":      "dogmatic",
    "contrarian":    "contrarian",
    "pragmatist":    "pragmatist",
    "social_mirror": "social mirror",
}


class Agent:
    """A mind in the simulation — holds beliefs, encounters others, drifts."""

    _id_counter = 0

    def __init__(self, name: str, personality: str, beliefs: Optional[BeliefGraph] = None):
        Agent._id_counter += 1
        self.id = Agent._id_counter
        self.name = name
        self.personality = personality
        self.beliefs = beliefs if beliefs is not None else BeliefGraph()

        # The topic this agent cares most about (affects resistance to change on it)
        self.core_topic = random.choice(BELIEF_TOPICS)

        # Influence radius — how persuasive this agent is
        self.influence = random.betavariate(1.8, 1.8)

        # History
        self.encounter_count = 0
        self.belief_history: List[dict] = []   # snapshots at each encounter
        self.cascade_events: List[Tuple[int, str, float]] = []  # (step, topic, delta)

        # For visualization: 2D projected position (updated by society)
        self.x: float = 0.0
        self.y: float = 0.0

        # Track last interaction partner name (for event log)
        self.last_partner: Optional[str] = None
        self.last_topic: Optional[str] = None
        self.last_outcome: Optional[str] = None

    # ------------------------------------------------------------------
    # Encounter logic — the heart of the simulation
    # ------------------------------------------------------------------

    def encounter(self, other: "Agent", topic: str, step: int) -> str:
        """
        Exchange beliefs on `topic` with `other`.
        Applies cognitive dissonance dynamics.
        Returns a human-readable description of what happened.
        """
        self.encounter_count += 1
        self.last_partner = other.name
        self.last_topic = topic

        my_stance, my_conf = self.beliefs.stance(topic), self.beliefs.confidence(topic)
        their_stance, their_conf = other.beliefs.stance(topic), other.beliefs.confidence(topic)

        delta = their_stance - my_stance
        dissonance = abs(delta)

        # Record pre-encounter snapshot every 5 encounters
        if self.encounter_count % 5 == 0:
            self.belief_history.append(self.beliefs.snapshot())

        outcome = self._resolve_dissonance(
            topic, delta, dissonance, my_stance, my_conf,
            their_stance, their_conf, other.influence, step
        )

        self.last_outcome = outcome
        return outcome

    def _resolve_dissonance(
        self,
        topic: str,
        delta: float,
        dissonance: float,
        my_stance: float,
        my_conf: float,
        their_stance: float,
        their_conf: float,
        their_influence: float,
        step: int,
    ) -> str:
        """
        Select and apply a dissonance resolution strategy based on personality.
        Returns outcome label.
        """

        # Core belief protection: high-confidence core beliefs resist change
        is_core = (topic == self.core_topic)
        protection = my_conf if is_core else (my_conf * CORE_BELIEF_PROTECTION)

        # Base susceptibility — modified by personality
        susceptibility = self._susceptibility(protection, their_conf, their_influence)

        if dissonance < DISSONANCE_THRESHOLD * 0.5:
            # Low dissonance: smooth assimilation regardless of personality
            return self._assimilate(topic, delta, susceptibility, step)

        # High dissonance: personality determines strategy
        if self.personality == "open_minded":
            return self._assimilate(topic, delta, susceptibility * 1.4, step)

        elif self.personality == "dogmatic":
            if dissonance > DISSONANCE_THRESHOLD:
                return self._entrench(topic, dissonance, step)
            return self._assimilate(topic, delta, susceptibility * 0.4, step)

        elif self.personality == "contrarian":
            if dissonance > DISSONANCE_THRESHOLD:
                # Pressure causes mild inversion
                return self._invert(topic, delta, susceptibility * 0.3, step)
            return self._assimilate(topic, delta, susceptibility * 0.5, step)

        elif self.personality == "pragmatist":
            # Update proportional to confidence gap (learn from the more certain)
            conf_gap = their_conf - my_conf
            if conf_gap > 0:
                return self._assimilate(topic, delta, susceptibility * (0.5 + conf_gap), step)
            return self._assimilate(topic, delta, susceptibility * 0.3, step)

        elif self.personality == "social_mirror":
            # Strongly mirrors high-influence agents
            return self._assimilate(topic, delta, susceptibility * (0.6 + their_influence * 0.8), step)

        return self._assimilate(topic, delta, susceptibility, step)

    def _susceptibility(self, protection: float, their_conf: float, their_influence: float) -> float:
        """How susceptible am I to change right now?"""
        base = BASE_UPDATE_RATE
        # Resistance from my protection, pull from their confidence + influence
        return base * (1.0 - protection * 0.6) * (0.5 + their_conf * 0.3 + their_influence * 0.2)

    def _assimilate(self, topic: str, delta: float, rate: float, step: int) -> str:
        """Move my belief toward theirs."""
        old_stance = self.beliefs.stance(topic)
        stance_shift = delta * rate
        conf_shift = CONFIDENCE_TRANSFER_RATE * random.uniform(0.5, 1.5) * (1 if abs(delta) < 0.5 else -0.1)
        self.beliefs.nudge(topic, stance_shift, conf_shift)
        self._check_cascade(topic, stance_shift, step)
        if abs(stance_shift) > 0.15:
            return "persuaded"
        return "nudged"

    def _entrench(self, topic: str, dissonance: float, step: int) -> str:
        """Dig in — increase confidence in current position, rationalize periphery."""
        # Boost core confidence
        self.beliefs.nudge(topic, 0.0, dissonance * 0.15)

        # Rationalization: push peripheral beliefs to reduce overall dissonance
        periphery = [t for t in BELIEF_TOPICS if t != topic]
        num_affected = max(1, int(len(periphery) * RATIONALIZATION_SPREAD))
        for t in random.sample(periphery, num_affected):
            # Nudge peripheral beliefs slightly toward current core direction
            core_dir = math.copysign(1, self.beliefs.stance(topic))
            self.beliefs.nudge(t, core_dir * 0.03 * random.random(), 0.01)

        return "entrenched"

    def _invert(self, topic: str, delta: float, rate: float, step: int) -> str:
        """Contrarian response: move slightly away from pressure."""
        stance_shift = -delta * rate
        self.beliefs.nudge(topic, stance_shift, -0.02)
        self._check_cascade(topic, stance_shift, step)
        return "rebelled"

    def _check_cascade(self, topic: str, shift: float, step: int) -> None:
        """Record if this belief shift is large enough to count as a cascade."""
        from config import CASCADE_TOPIC_SHIFT
        if abs(shift) >= CASCADE_TOPIC_SHIFT:
            self.cascade_events.append((step, topic, shift))

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def summary(self) -> str:
        extremism = sum(abs(self.beliefs.stance(t)) for t in BELIEF_TOPICS) / len(BELIEF_TOPICS)
        certainty = sum(self.beliefs.confidence(t) for t in BELIEF_TOPICS) / len(BELIEF_TOPICS)
        return (
            f"{self.name} [{self.personality[:4]}] "
            f"ext={extremism:.2f} cert={certainty:.2f} "
            f"core={self.core_topic[:4]} enc={self.encounter_count}"
        )

    def __repr__(self) -> str:
        return f"Agent({self.name}, {self.personality})"
