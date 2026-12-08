"""
PID controller used by the agent: construction of the project's PID (pid.PID)
from a gain vector, and the bounded, multiplicative gain updates applied by
the RL agent.
"""

from __future__ import annotations

import numpy as np

# config must be imported first: it puts the project root on sys.path.
from config import DT, GAIN_LOW, GAIN_HIGH, LOG_GAIN_LOW, LOG_GAIN_HIGH, LOG_STEP
from parameters import UMIN
from pid import PID


def make_pid(gains, umax: float, dt: float = DT) -> PID:
    """
    Project PID (pid.PID, conditional-integration anti-windup, output limits
    [UMIN, umax]) with the gains [Kp, Ki, Kd].
    """
    kp, ki, kd = np.asarray(gains, dtype=float)
    return PID(kp, ki, kd, Ts=dt, umin=UMIN, umax=umax)


def clip_gains(gains) -> np.ndarray:
    """Clip [Kp, Ki, Kd] to [GAIN_LOW, GAIN_HIGH]."""
    return np.clip(np.asarray(gains, dtype=np.float32), GAIN_LOW, GAIN_HIGH)


def apply_gain_action(gains, action) -> np.ndarray:
    """
    Relative change of each gain: gain *= MAX_STEP_FACTOR ** action, with the
    action in [-1, 1], i.e. at most x/÷ MAX_STEP_FACTOR per tuning trial.
    The result stays within the gain bounds.
    """
    return np.exp(np.clip(
        np.log(gains) + np.asarray(action, dtype=float) * LOG_STEP,
        LOG_GAIN_LOW, LOG_GAIN_HIGH,
    )).astype(np.float32)
