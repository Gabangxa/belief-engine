"""
config.py — Simulation parameters for The Belief Engine.

Tune these to explore different social dynamics:
- Raise DOGMATISM_WEIGHT to create more polarized societies
- Raise OPEN_MINDEDNESS_WEIGHT to watch consensus form
- Adjust ENCOUNTER_RATE to speed up or slow down dynamics
"""

# Population
NUM_AGENTS = 40
SIMULATION_STEPS = 300
ENCOUNTERS_PER_STEP = 8  # agent pairs that interact each tick

# Personality trait distribution (must sum to 1.0)
PERSONALITY_WEIGHTS = {
    "open_minded":       0.25,   # readily updates beliefs
    "dogmatic":          0.25,   # strongly resists updating
    "contrarian":        0.10,   # pressure causes entrenchment or inversion
    "pragmatist":        0.20,   # updates beliefs proportional to confidence gap
    "social_mirror":     0.20,   # strongly mimics high-confidence agents
}

# Belief dimensions: the axes of the ideological space
BELIEF_TOPICS = [
    "authority",        # deference to hierarchy vs. flat structures
    "tradition",        # preservation of past vs. innovation
    "fairness",         # equality of outcome vs. equality of opportunity
    "harm_aversion",    # safety/protection vs. liberty/risk
    "purity",           # sacred/profane distinctions vs. pragmatic ethics
    "loyalty",          # in-group solidarity vs. universalism
    "progress",         # techno-optimism vs. precautionary principle
    "autonomy",         # individual agency vs. collective coordination
    "scarcity",         # zero-sum vs. positive-sum worldview
    "truth",            # objective reality vs. constructed/perspectival truth
]

# Cognitive dissonance parameters
BASE_UPDATE_RATE = 0.12          # how much a belief moves per encounter
CONFIDENCE_TRANSFER_RATE = 0.08  # how much confidence spreads
DISSONANCE_THRESHOLD = 0.35      # |delta| above which dissonance triggers
CORE_BELIEF_PROTECTION = 0.6     # confidence above which beliefs resist change
RATIONALIZATION_SPREAD = 0.5     # fraction of dissonance displaced to periphery

# Echo chamber detection
ECHO_CHAMBER_SIMILARITY_THRESHOLD = 0.75   # cosine similarity for grouping
MIN_ECHO_CHAMBER_SIZE = 4

# Cascade event detection
CASCADE_TOPIC_SHIFT = 0.4        # belief shift magnitude that counts as cascade
CASCADE_WINDOW = 3               # ticks in which shift must occur

# Visualization
DISPLAY_WIDTH = 100
DISPLAY_HEIGHT = 36
REFRESH_DELAY_MS = 120           # milliseconds between frames
MAP_WIDTH = 60
MAP_HEIGHT = 28
LOG_WIDTH = 38
LOG_MAX_LINES = 22

# Random seed (None = random each run, int = reproducible)
RANDOM_SEED = None
