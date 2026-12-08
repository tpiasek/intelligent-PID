"""
Shared configuration of the RL PID tuner: paths, simulation horizon, gain
bounds, cost/reward weights and operating-condition ranges.

Importing this module also puts the project root first on sys.path, so that
`sim`, `pid`, `process`, ... resolve to the project-level modules. Every agent module imports config before any
project-level module.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

AGENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(AGENT_DIR)
if ROOT_DIR not in sys.path[:1]:
    sys.path.insert(0, ROOT_DIR)

import numpy as np

from parameters import TS, TAU_MAX, R_LIST, UMAX_LIST
from zn import zn_from_step


# --------------------------------- Paths ----------------------------------

DATASET_PATH = os.path.join(ROOT_DIR, "dataset.csv")
RESULTS_DIR = os.path.join(AGENT_DIR, "results")
IMG_DIR = os.path.join(AGENT_DIR, "img")


# ------------------------------- Simulation -------------------------------

DT = TS                  # Sampling time of the project's PID/plant (0.05 s)
HORIZON_SECONDS = 40.0   # Same horizon as optimize.T_END used to build dataset.csv
N_STEPS = int(round(HORIZON_SECONDS / DT))


# ------------------------------- PID gains --------------------------------

# Gain bounds. Upper bound equals optimize.MAX_GAIN used to build dataset.csv
# (not imported, because optimize.py pulls in scipy). The lower bound is > 0
# because gains are changed multiplicatively (in log space); a gain can still
# become negligible, but it can never get stuck at exactly 0.
MAX_GAIN = 15.0
MIN_GAIN = 0.05
GAIN_LOW = np.array([MIN_GAIN, MIN_GAIN, MIN_GAIN], dtype=np.float32)
GAIN_HIGH = np.array([MAX_GAIN, MAX_GAIN, MAX_GAIN], dtype=np.float32)
LOG_GAIN_LOW, LOG_GAIN_HIGH = np.log(GAIN_LOW), np.log(GAIN_HIGH)

# Max gain change per tuning trial, as a factor: gain *= MAX_STEP_FACTOR**action.
# Relative steps work the same for Ki = 0.4 and Kp = 15 (dataset spans 0.4..15).
MAX_STEP_FACTOR = 1.5
LOG_STEP = np.log(MAX_STEP_FACTOR)

# Ziegler-Nichols gains of the plant; used as the reference starting point.
_ZN = zn_from_step()
ZN_GAINS = np.array([_ZN["Kp"], _ZN["Ki"], _ZN["Kd"]], dtype=np.float32)


# ----------------------------- Cost and reward ----------------------------

# Cost weights (all signals normalised by setpoint / umax).
COST_W = {
    "ise": 0.5,
    "itae": 0.25,
    "control_energy": 0.01,
    "overshoot": 4.0,     # linear: 25% overshoot -> +1.0 (was 2*os^2 -> +0.125)
    "final_error": 4.0,
    "oscillation": 4.0,
    "u_variation": 0.5,
}
LATE_FRACTION = 0.25   # last 25% of the horizon (10 s) used for settled-state checks

# Reward = -W_ABS * log(1 + cost) + W_IMPROVEMENT * (log-cost decrease).
REWARD_W_ABS = 0.5
REWARD_W_IMPROVEMENT = 1.0


# ------------------------- Operating conditions ---------------------------

# Same ranges as in dataset generation.
TAU_RANGE = (0, TAU_MAX)                  # transport delay [samples]
REF_RANGE = (min(R_LIST), max(R_LIST))    # setpoint
UMAX_RANGE = (min(UMAX_LIST), max(UMAX_LIST))


# --------------------------- Disturbance test -----------------------------

# Default valve outflow as a fraction of the setpoint. 10% is within the
# actuator's reach for every (r, umax) pair in dataset.csv: in steady state
# tank 1 must hold y1 = r + q, which needs u = sqrt(r + q) <= umax.
DISTURBANCE_FRACTION = 0.10
