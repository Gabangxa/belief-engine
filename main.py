"""
main.py — Entry point for The Belief Engine.

Usage:
  python main.py                    # run with defaults (live visualization)
  python main.py --steps 200        # custom step count
  python main.py --agents 60        # custom population size
  python main.py --seed 42          # reproducible run
  python main.py --no-viz           # headless run, analysis report only
  python main.py --speed fast       # faster rendering (no delay)
  python main.py --speed slow       # slower rendering (200ms delay)
  python main.py --preset polarized # start with extreme beliefs
  python main.py --preset consensus # start with moderate beliefs
"""

from __future__ import annotations
import sys
import os
import time
import signal
import argparse
import random

# Add project dir to path
sys.path.insert(0, os.path.dirname(__file__))

import config as cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="The Belief Engine — A cognitive dissonance society simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--steps",   type=int, default=cfg.SIMULATION_STEPS,
                        help=f"Simulation steps (default: {cfg.SIMULATION_STEPS})")
    parser.add_argument("--agents",  type=int, default=cfg.NUM_AGENTS,
                        help=f"Number of agents (default: {cfg.NUM_AGENTS})")
    parser.add_argument("--seed",    type=int, default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--no-viz",  action="store_true",
                        help="Disable live visualization (headless mode)")
    parser.add_argument("--speed",   choices=["slow", "normal", "fast", "instant"],
                        default="normal",
                        help="Rendering speed (default: normal)")
    parser.add_argument("--preset",  choices=["random", "polarized", "consensus"],
                        default="random",
                        help="Initial belief distribution preset")
    parser.add_argument("--report",  action="store_true",
                        help="Print full analysis report at end (always on in --no-viz)")
    return parser.parse_args()


def apply_args(args: argparse.Namespace) -> None:
    """Patch config module with CLI args."""
    cfg.SIMULATION_STEPS = args.steps
    cfg.NUM_AGENTS       = args.agents
    if args.seed is not None:
        cfg.RANDOM_SEED = args.seed

    speed_map = {"slow": 220, "normal": 120, "fast": 40, "instant": 0}
    cfg.REFRESH_DELAY_MS = speed_map[args.speed]


def apply_preset(preset: str, agents: list) -> None:
    """Modify initial agent beliefs according to preset."""
    import math
    from config import BELIEF_TOPICS

    if preset == "polarized":
        # Split population into two opposing camps
        midpoint = len(agents) // 2
        for i, agent in enumerate(agents):
            direction = 1.0 if i < midpoint else -1.0
            for topic in BELIEF_TOPICS:
                # Push toward extreme in assigned direction
                agent.beliefs.update(
                    topic,
                    direction * random.uniform(0.55, 0.95),
                    random.uniform(0.7, 0.98)
                )

    elif preset == "consensus":
        # Everyone starts near center with low confidence
        for agent in agents:
            for topic in BELIEF_TOPICS:
                agent.beliefs.update(
                    topic,
                    random.gauss(0, 0.25),
                    random.uniform(0.2, 0.5)
                )

    # "random" needs no adjustment — BeliefGraph default is already random


def run_with_visualization(society, total_steps: int) -> None:
    """Run the simulation with live terminal rendering."""
    from renderer import (
        render_frame, clear_screen, move_to_top,
        hide_cursor, show_cursor
    )

    hide_cursor()

    def handle_interrupt(sig, frame):
        show_cursor()
        print("\n\nSimulation interrupted.")
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_interrupt)

    clear_screen()
    delay = cfg.REFRESH_DELAY_MS / 1000.0

    try:
        for step_num in range(total_steps):
            society.tick()

            # Render every step (or every 2 steps for large populations)
            if cfg.NUM_AGENTS > 80 and step_num % 2 != 0:
                continue

            metrics = society.current_metrics or society.metrics_history[-1]
            frame = render_frame(
                agents=society.agents,
                metrics=metrics,
                events=society.events,
                step=society.step,
                total_steps=total_steps,
            )

            move_to_top()
            sys.stdout.write(frame + "\n")
            sys.stdout.flush()

            if delay > 0:
                time.sleep(delay)

    finally:
        show_cursor()


def run_headless(society, total_steps: int) -> None:
    """Run without visualization — just print progress dots."""
    dots_per_line = 50
    print(f"Running {total_steps} steps with {cfg.NUM_AGENTS} agents...")
    for i in range(total_steps):
        society.tick()
        if i % (total_steps // dots_per_line or 1) == 0:
            sys.stdout.write(".")
            sys.stdout.flush()
    print(" done.")


def main() -> None:
    args = parse_args()
    apply_args(args)

    print(f"\n  THE BELIEF ENGINE")
    print(f"  A cognitive dissonance society simulator\n")
    print(f"  Agents: {cfg.NUM_AGENTS}  |  Steps: {cfg.SIMULATION_STEPS}  |  Preset: {args.preset}")
    if cfg.RANDOM_SEED is not None:
        print(f"  Seed: {cfg.RANDOM_SEED}")
    print()

    if not args.no_viz:
        print("  Starting in 2 seconds... (Ctrl+C to interrupt)")
        print("  Tip: resize your terminal to at least 110 columns x 40 rows\n")
        time.sleep(2)

    from society import Society
    society = Society()

    if args.preset != "random":
        apply_preset(args.preset, society.agents)

    total_steps = cfg.SIMULATION_STEPS

    if args.no_viz:
        run_headless(society, total_steps)
    else:
        run_with_visualization(society, total_steps)

    # Final report
    if args.no_viz or args.report:
        from analytics import generate_report
        print("\n")
        print(generate_report(society.agents, society.metrics_history))

        # Print polarization curve
        curve = society.snapshot_polarization_curve()
        if curve:
            print("POLARIZATION OVER TIME:")
            max_pol = max(curve) if max(curve) > 0 else 1
            for i, p in enumerate(curve):
                bar = "#" * int(p / max_pol * 50)
                if i % max(1, len(curve) // 20) == 0:
                    print(f"  step {i * 5:4d}  [{bar:<50}]  {p:.3f}")
    else:
        # Even without --report flag, show summary after live sim ends
        from renderer import show_cursor
        show_cursor()
        print("\n\n  Simulation complete.\n")
        print(f"  Final polarization: {society.current_metrics.polarization:.3f}")

        from dynamics import detect_echo_chambers
        chambers = detect_echo_chambers(society.agents)
        print(f"  Echo chambers formed: {len(chambers)}")

        total_cascades = sum(len(a.cascade_events) for a in society.agents)
        print(f"  Belief cascade events: {total_cascades}")

        print("\n  Run with --report for full analysis.\n")


if __name__ == "__main__":
    main()
