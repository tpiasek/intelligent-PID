"""
Gymnasium environment in which the RL agent tunes the PID gains between
complete step-response experiments.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# config must be imported first: it puts the project root on sys.path.
from config import (
    LOG_GAIN_HIGH, LOG_GAIN_LOW, REF_RANGE, REWARD_W_ABS, REWARD_W_IMPROVEMENT,
    TAU_RANGE, UMAX_RANGE, ZN_GAINS,
)
from parameters import TAU_MAX, UMAX_LIST

from controller import apply_gain_action, clip_gains
from simulation import simulate_closed_loop


class PIDTuningEnv(gym.Env):
    """
    Each action adjusts the PID gains, then the environment runs a full
    step-response experiment. The observation contains gains and metrics from
    the last trial, plus the last action and the cost change it caused (so the
    agent can tell whether its previous move helped and reverse it if not).
    The reward favours lower cost and improvement over the previous trial,
    both measured on log(1 + cost), so the reward scale is similar for easy
    (small delay) and hard (large delay, high setpoint) plants.
    """

    metadata = {"render_modes": []}

    def __init__(self, max_trials: int = 12):
        super().__init__()
        self.max_trials = max_trials

        # Actions are relative (multiplicative) gain changes in [-1, 1]:
        # gain *= MAX_STEP_FACTOR ** action.
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        # [log-normalized Kp, Ki, Kd,
        #  ISE, overshoot, final error, oscillation, log(1 + ITAE), u variation,
        #  normalized tau, reference, umax,
        #  log(1 + cost), last log-cost change, last action (3)]
        obs_low = np.array(
            [0, 0, 0,
             0, 0, 0, 0, 0, 0,
             0, REF_RANGE[0], UMAX_RANGE[0],
             0, -3, -1, -1, -1],
            dtype=np.float32,
        )
        obs_high = np.array(
            [1, 1, 1,
             10, 5, 5, 5, 8, 5,
             1, REF_RANGE[1], UMAX_RANGE[1],
             6, 3, 1, 1, 1],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=obs_low, high=obs_high, dtype=np.float32
        )

        self.rng = np.random.default_rng()
        self.gains = ZN_GAINS.copy()
        self.tau = 0
        self.reference = 1.0
        self.umax = 2.0
        self.trial = 0
        self.previous_cost = None
        self.last_metrics = None
        self.last_action = np.zeros(3, dtype=np.float32)
        self.last_log_cost_change = 0.0

    def set_gains(self, gains):
        """Set gains, run one experiment and reset the per-trial history."""
        self.gains = clip_gains(gains)
        _, _, _, _, metrics = simulate_closed_loop(
            self.gains, self.tau, self.reference, self.umax
        )
        self.last_metrics = metrics
        self.previous_cost = metrics["cost"]
        self.last_action = np.zeros(3, dtype=np.float32)
        self.last_log_cost_change = 0.0
        return metrics

    def observation(self):
        """Observation built from the current gains and the last experiment."""
        m = self.last_metrics
        log_gains = (np.log(self.gains) - LOG_GAIN_LOW) / (LOG_GAIN_HIGH - LOG_GAIN_LOW)
        return np.array([
            *np.clip(log_gains, 0, 1),
            np.clip(m["ise"], 0, 10),
            np.clip(m["overshoot"], 0, 5),
            np.clip(m["final_error"], 0, 5),
            np.clip(m["oscillation"], 0, 5),
            np.clip(np.log1p(m["itae_n"]), 0, 8),
            np.clip(m["u_variation"], 0, 5),
            self.tau / TAU_MAX,
            self.reference,
            self.umax,
            np.clip(np.log1p(m["cost"]), 0, 6),
            np.clip(self.last_log_cost_change, -3, 3),
            *self.last_action,
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.tau = int(self.rng.integers(TAU_RANGE[0], TAU_RANGE[1] + 1))
        self.reference = float(self.rng.uniform(*REF_RANGE))
        self.umax = float(self.rng.choice(UMAX_LIST))
        self.trial = 0

        # Randomise starting gains around Ziegler-Nichols gains (log-uniform
        # factor 0.2..3), so the policy sees sluggish as well as oscillating
        # starting points and learns to recover from both.
        factors = np.exp(self.rng.uniform(np.log(0.2), np.log(3.0), size=3))
        self.set_gains(ZN_GAINS * factors)
        return self.observation(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.gains = apply_gain_action(self.gains, action)

        _, _, _, _, metrics = simulate_closed_loop(
            self.gains, self.tau, self.reference, self.umax
        )

        # Reward combines absolute performance and improvement, on log scale.
        # Improvement term makes it easier to learn which adjustments help.
        log_cost = float(np.log1p(metrics["cost"]))
        improvement = float(np.log1p(self.previous_cost)) - log_cost
        reward = -REWARD_W_ABS * log_cost + REWARD_W_IMPROVEMENT * improvement
        reward = float(np.clip(reward, -10.0, 10.0))

        self.previous_cost = metrics["cost"]
        self.last_metrics = metrics
        self.last_action = action.astype(np.float32)
        self.last_log_cost_change = improvement
        self.trial += 1

        terminated = self.trial >= self.max_trials
        truncated = False
        info = {
            **metrics,
            "kp": float(self.gains[0]),
            "ki": float(self.gains[1]),
            "kd": float(self.gains[2]),
            "trial": self.trial,
        }
        return self.observation(), reward, terminated, truncated, info
