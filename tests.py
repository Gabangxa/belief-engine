"""
tests.py — Self-contained test suite for The Belief Engine.

Run with: python tests.py

Tests cover:
  - BeliefGraph construction and mutation
  - Agent encounter mechanics
  - Cognitive dissonance resolution strategies
  - Population metrics (polarization, echo chambers)
  - Society initialization and tick execution
  - Analytics correctness
"""

import sys
import os
import random
import math

sys.path.insert(0, os.path.dirname(__file__))

# Override config for deterministic testing
import config as cfg
cfg.NUM_AGENTS = 20
cfg.SIMULATION_STEPS = 30
cfg.RANDOM_SEED = 12345
cfg.ENCOUNTERS_PER_STEP = 4

from beliefs import BeliefGraph, BELIEF_TOPICS
from agent import Agent
from dynamics import (
    compute_polarization, detect_echo_chambers, compute_metrics,
    select_topic, schedule_encounters, Event
)
from society import Society
from analytics import (
    topic_polarization_ranking, most_extreme_agents,
    most_moderate_agents, influence_leaders, cascade_timeline
)


# -----------------------------------------------------------------------
# Test helpers
# -----------------------------------------------------------------------

class TestFailure(Exception):
    pass

_passed = 0
_failed = 0

def test(name: str, condition: bool, detail: str = "") -> None:
    global _passed, _failed
    if condition:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        msg = f"  FAIL  {name}"
        if detail:
            msg += f"  ({detail})"
        print(msg)

def approx(a: float, b: float, tol: float = 0.01) -> bool:
    return abs(a - b) <= tol


# -----------------------------------------------------------------------
# BeliefGraph tests
# -----------------------------------------------------------------------

def test_belief_graph() -> None:
    print("\n--- BeliefGraph ---")
    random.seed(1)

    bg = BeliefGraph()
    test("all topics present", set(bg.topics()) == set(BELIEF_TOPICS))

    for t in BELIEF_TOPICS:
        test(f"stance in [-1,1] for {t}", -1.0 <= bg.stance(t) <= 1.0)
        test(f"confidence in [0,1] for {t}", 0.0 <= bg.confidence(t) <= 1.0)

    # Vector length
    v = bg.vector()
    test("vector length", len(v) == len(BELIEF_TOPICS))

    # Update clamping
    topic = BELIEF_TOPICS[0]
    bg.update(topic, 5.0, 10.0)
    test("stance clamped to 1.0", approx(bg.stance(topic), 1.0))
    test("confidence clamped to 1.0", approx(bg.confidence(topic), 1.0))

    bg.update(topic, -5.0, -5.0)
    test("stance clamped to -1.0", approx(bg.stance(topic), -1.0))
    test("confidence clamped to 0.0", approx(bg.confidence(topic), 0.0))

    # Cosine similarity: identical beliefs → 1.0
    random.seed(2)
    bg1 = BeliefGraph()
    bg2 = bg1.clone()
    sim = BeliefGraph.cosine_similarity(bg1, bg2)
    test("cosine similarity of clone is ~1.0", approx(sim, 1.0, 0.001))

    # Cosine similarity: inverted beliefs → ~-1.0
    bg3 = BeliefGraph()
    bg4 = BeliefGraph()
    for t in BELIEF_TOPICS:
        s = bg3.stance(t)
        bg4.update(t, -s, bg3.confidence(t))
    sim_inv = BeliefGraph.cosine_similarity(bg3, bg4)
    test("cosine similarity of inverted is negative", sim_inv < 0)

    # Euclidean distance
    bg5 = BeliefGraph()
    dist_self = BeliefGraph.euclidean_distance(bg5, bg5.clone())
    test("euclidean distance to self is 0", approx(dist_self, 0.0, 0.001))

    # Nudge
    random.seed(3)
    bg6 = BeliefGraph()
    t0 = BELIEF_TOPICS[0]
    old_s = bg6.stance(t0)
    bg6.nudge(t0, 0.1, 0.05)
    test("nudge changes stance", not approx(bg6.stance(t0), old_s, 0.001))

    # Internal dissonance
    dis = bg6.internal_dissonance()
    test("internal dissonance in [0,1]", 0.0 <= dis <= 1.0)

    # Clone independence
    bg7 = BeliefGraph()
    bg8 = bg7.clone()
    t1 = BELIEF_TOPICS[1]
    original = bg7.stance(t1)
    bg8.update(t1, 0.999, 0.999)
    test("clone is independent", approx(bg7.stance(t1), original, 0.001))


# -----------------------------------------------------------------------
# Agent tests
# -----------------------------------------------------------------------

def test_agent() -> None:
    print("\n--- Agent ---")
    random.seed(42)

    a = Agent("TestA", "open_minded")
    b = Agent("TestB", "dogmatic")
    topic = BELIEF_TOPICS[0]

    # Encounter produces a valid outcome
    outcome = a.encounter(b, topic, step=1)
    test("encounter returns valid outcome", outcome in ("persuaded", "nudged", "entrenched", "rebelled"))
    test("encounter count incremented", a.encounter_count == 1)
    test("last_partner set", a.last_partner == "TestB")

    # Open-minded agent should update beliefs when encountering big disagreement
    random.seed(7)
    open_agent = Agent("Open", "open_minded")
    dogmatic_agent = Agent("Dog", "dogmatic")
    # Force a strong disagreement on first topic
    open_agent.beliefs.update(topic, -0.9, 0.5)
    dogmatic_agent.beliefs.update(topic, 0.9, 0.95)

    old_stance = open_agent.beliefs.stance(topic)
    for _ in range(10):
        open_agent.encounter(dogmatic_agent, topic, step=1)
    new_stance = open_agent.beliefs.stance(topic)
    test("open_minded agent shifts toward strong disagreement", new_stance > old_stance)

    # Dogmatic agent entrenches against pressure
    random.seed(8)
    dogmatic2 = Agent("Dog2", "dogmatic")
    dogmatic2.beliefs.update(topic, 0.9, 0.95)
    open2 = Agent("Open2", "open_minded")
    open2.beliefs.update(topic, -0.9, 0.95)

    old_conf = dogmatic2.beliefs.confidence(topic)
    outcomes = [dogmatic2.encounter(open2, topic, step=1) for _ in range(10)]
    # Dogmatic should have at least some "entrenched" outcomes
    test("dogmatic agent entrencies sometimes", "entrenched" in outcomes)

    # Contrarian agent
    random.seed(9)
    contra = Agent("Contra", "contrarian")
    contra.beliefs.update(topic, 0.5, 0.6)
    pusher = Agent("Pusher", "open_minded")
    pusher.beliefs.update(topic, -0.9, 0.9)

    outcomes_c = [contra.encounter(pusher, topic, step=1) for _ in range(10)]
    test("contrarian sometimes rebels", "rebelled" in outcomes_c)

    # Summary
    summary = a.summary()
    test("summary is a non-empty string", isinstance(summary, str) and len(summary) > 0)


# -----------------------------------------------------------------------
# Dynamics tests
# -----------------------------------------------------------------------

def test_dynamics() -> None:
    print("\n--- Dynamics ---")
    random.seed(42)

    agents = [Agent(f"A{i}", list(cfg.PERSONALITY_WEIGHTS.keys())[i % 5])
              for i in range(10)]

    # Polarization in [0, 1]
    pol = compute_polarization(agents)
    test("polarization in [0,1]", 0.0 <= pol <= 1.0)

    # All-same beliefs → low polarization
    for a in agents:
        for t in BELIEF_TOPICS:
            a.beliefs.update(t, 0.5, 0.8)
    pol_same = compute_polarization(agents)
    test("identical beliefs → low polarization", pol_same < 0.1)

    # Maximally opposed beliefs → high polarization
    for i, a in enumerate(agents):
        direction = 1.0 if i < 5 else -1.0
        for t in BELIEF_TOPICS:
            a.beliefs.update(t, direction, 0.9)
    pol_max = compute_polarization(agents)
    test("opposed beliefs → high polarization", pol_max > 0.5)

    # Echo chamber detection
    # Make first 5 identical, last 5 identical but opposite
    chambers = detect_echo_chambers(agents)
    test("echo chambers detected when beliefs cluster", len(chambers) >= 1)

    # Schedule encounters returns valid pairs
    random.seed(1)
    agents2 = [Agent(f"B{i}", "open_minded") for i in range(10)]
    pairs = schedule_encounters(agents2)
    test("schedule_encounters returns list", isinstance(pairs, list))
    for a, b in pairs:
        test("pair members are agents", isinstance(a, Agent) and isinstance(b, Agent))
        test("pair members are distinct", a is not b)

    # Select topic
    random.seed(2)
    a1 = Agent("X", "open_minded")
    a2 = Agent("Y", "dogmatic")
    topic = select_topic(a1, a2)
    test("select_topic returns valid topic", topic in BELIEF_TOPICS)

    # Compute metrics
    events = [Event(1, "X", "Y", BELIEF_TOPICS[0], "nudged")]
    metrics = compute_metrics(agents2, step=1, recent_events=events)
    test("metrics.polarization in [0,1]", 0.0 <= metrics.polarization <= 1.0)
    test("metrics.mean_confidence in [0,1]", 0.0 <= metrics.mean_confidence <= 1.0)
    test("metrics.echo_chambers >= 0", metrics.echo_chambers >= 0)


# -----------------------------------------------------------------------
# Society tests
# -----------------------------------------------------------------------

def test_society() -> None:
    print("\n--- Society ---")
    random.seed(42)

    society = Society()
    test("society created with agents", len(society.agents) == cfg.NUM_AGENTS)
    test("initial step is 0", society.step == 0)
    test("has initial metrics", len(society.metrics_history) > 0)

    # Tick
    events = society.tick()
    test("tick increments step", society.step == 1)
    test("tick produces events", len(events) > 0)
    test("all events have valid outcomes",
         all(e.outcome in ("persuaded", "nudged", "entrenched", "rebelled") for e in events))

    # Run multiple ticks
    for _ in range(10):
        society.tick()
    test("multiple ticks run without error", society.step == 11)

    # Polarization curve
    curve = society.snapshot_polarization_curve()
    test("polarization curve is non-empty", len(curve) > 0)
    test("all polarization values in [0,1]", all(0.0 <= p <= 1.0 for p in curve))

    # Agents have accumulated encounters
    total_enc = sum(a.encounter_count for a in society.agents)
    test("agents accumulate encounters", total_enc > 0)


# -----------------------------------------------------------------------
# Analytics tests
# -----------------------------------------------------------------------

def test_analytics() -> None:
    print("\n--- Analytics ---")
    random.seed(42)

    society = Society()
    for _ in range(20):
        society.tick()

    agents = society.agents

    # Topic polarization ranking
    ranking = topic_polarization_ranking(agents)
    test("ranking has all topics", len(ranking) == len(BELIEF_TOPICS))
    variances = [v for _, v in ranking]
    test("ranking is sorted descending", all(variances[i] >= variances[i+1] for i in range(len(variances)-1)))

    # Extreme agents
    extremes = most_extreme_agents(agents, n=3)
    test("returns 3 extreme agents", len(extremes) == 3)
    scores = [s for _, s in extremes]
    test("extreme agents sorted descending", scores[0] >= scores[1] >= scores[2])
    for a, s in extremes:
        test(f"extremism score in [0,1] for {a.name}", 0.0 <= s <= 1.0)

    # Moderate agents
    moderates = most_moderate_agents(agents, n=3)
    test("returns 3 moderate agents", len(moderates) == 3)
    mod_scores = [s for _, s in moderates]
    test("moderate agents sorted ascending", mod_scores[0] <= mod_scores[1] <= mod_scores[2])

    # Influence leaders
    leaders = influence_leaders(agents, n=3)
    test("returns 3 leaders", len(leaders) == 3)
    inf_scores = [s for _, s in leaders]
    test("leaders sorted descending", inf_scores[0] >= inf_scores[1] >= inf_scores[2])

    # Cascade timeline
    timeline = cascade_timeline(agents)
    test("cascade timeline is a list", isinstance(timeline, list))
    if timeline:
        steps = [s for s, _, _, _ in timeline]
        test("cascade timeline sorted by step", steps == sorted(steps))


# -----------------------------------------------------------------------
# Integration test
# -----------------------------------------------------------------------

def test_integration() -> None:
    print("\n--- Integration ---")
    random.seed(99)

    society = Society()
    initial_pol = society.metrics_history[0].polarization

    # Run full simulation
    society.run(total_steps=30)

    test("simulation ran to completion", society.step == 30)
    test("final metrics available", society.current_metrics is not None)

    # Beliefs have actually changed (simulation did something)
    total_cascades = sum(len(a.cascade_events) for a in society.agents)
    total_encounters = sum(a.encounter_count for a in society.agents)
    test("encounters occurred", total_encounters > 0)

    # Report generation
    from analytics import generate_report
    report = generate_report(society.agents, society.metrics_history)
    test("report is a string", isinstance(report, str))
    test("report mentions echo chambers", "ECHO CHAMBER" in report.upper())
    test("report mentions polarization", "POLARIZATION" in report.upper())
    test("report has content", len(report) > 500)

    print(f"\n  Sim stats: {total_encounters} encounters, {total_cascades} cascades")
    print(f"  Polarization: {initial_pol:.3f} -> {society.current_metrics.polarization:.3f}")


# -----------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("  THE BELIEF ENGINE — TEST SUITE")
    print("=" * 60)

    test_belief_graph()
    test_agent()
    test_dynamics()
    test_society()
    test_analytics()
    test_integration()

    print("\n" + "=" * 60)
    print(f"  Results: {_passed} passed, {_failed} failed")
    print("=" * 60)

    if _failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
