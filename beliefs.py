"""
beliefs.py — BeliefGraph data structure.

A belief is a (stance, confidence) pair:
  stance:     float in [-1.0, 1.0]  — position on a topic axis
  confidence: float in [ 0.0, 1.0]  — certainty / weight of the belief

The BeliefGraph for an agent is a dict of topic -> (stance, confidence).
"""

from __future__ import annotations
import math
import random
from typing import Dict, Tuple, List
from config import BELIEF_TOPICS


BeliefState = Tuple[float, float]  # (stance, confidence)


class BeliefGraph:
    """Weighted belief vector over a fixed topic space."""

    def __init__(self, beliefs: Dict[str, BeliefState] | None = None):
        if beliefs is not None:
            self._b: Dict[str, BeliefState] = dict(beliefs)
        else:
            # Random initialisation: stance uniform, confidence skewed high
            self._b = {
                topic: (
                    random.uniform(-1.0, 1.0),
                    random.betavariate(2.0, 1.5),  # skew toward confidence
                )
                for topic in BELIEF_TOPICS
            }

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def stance(self, topic: str) -> float:
        return self._b[topic][0]

    def confidence(self, topic: str) -> float:
        return self._b[topic][1]

    def topics(self) -> List[str]:
        return list(self._b.keys())

    def vector(self) -> List[float]:
        """Flat stance vector for distance calculations."""
        return [self._b[t][0] for t in BELIEF_TOPICS]

    def weighted_vector(self) -> List[float]:
        """Stance weighted by confidence — reflects salience."""
        return [self._b[t][0] * self._b[t][1] for t in BELIEF_TOPICS]

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def update(self, topic: str, new_stance: float, new_confidence: float) -> None:
        new_stance = max(-1.0, min(1.0, new_stance))
        new_confidence = max(0.0, min(1.0, new_confidence))
        self._b[topic] = (new_stance, new_confidence)

    def nudge(self, topic: str, delta_stance: float, delta_confidence: float) -> None:
        s, c = self._b[topic]
        self.update(topic, s + delta_stance, c + delta_confidence)

    # ------------------------------------------------------------------
    # Distance & similarity
    # ------------------------------------------------------------------

    @staticmethod
    def cosine_similarity(a: "BeliefGraph", b: "BeliefGraph") -> float:
        va = a.weighted_vector()
        vb = b.weighted_vector()
        dot = sum(x * y for x, y in zip(va, vb))
        mag_a = math.sqrt(sum(x * x for x in va))
        mag_b = math.sqrt(sum(x * x for x in vb))
        if mag_a < 1e-9 or mag_b < 1e-9:
            return 0.0
        return dot / (mag_a * mag_b)

    @staticmethod
    def euclidean_distance(a: "BeliefGraph", b: "BeliefGraph") -> float:
        va = a.vector()
        vb = b.vector()
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(va, vb)))

    # ------------------------------------------------------------------
    # Dissonance
    # ------------------------------------------------------------------

    def internal_dissonance(self) -> float:
        """
        Measure of internal inconsistency.
        Beliefs that are high-confidence but point in opposite directions
        on correlated axes contribute to dissonance.
        We use variance of weighted stances as a proxy.
        """
        wv = self.weighted_vector()
        mean = sum(wv) / len(wv)
        variance = sum((x - mean) ** 2 for x in wv) / len(wv)
        return min(1.0, variance)

    # ------------------------------------------------------------------
    # Serialisation (for analytics snapshots)
    # ------------------------------------------------------------------

    def snapshot(self) -> Dict[str, BeliefState]:
        return dict(self._b)

    def clone(self) -> "BeliefGraph":
        return BeliefGraph(dict(self._b))

    def __repr__(self) -> str:
        parts = [f"{t[:4]}:{s:+.2f}({c:.2f})" for t, (s, c) in self._b.items()]
        return f"BeliefGraph[{', '.join(parts)}]"
