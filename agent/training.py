"""
SAC agent: creation, training (with episode logging) and saving.
"""

from __future__ import annotations

import os

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from config import RESULTS_DIR
from environment import PIDTuningEnv


class EpisodeLogger(BaseCallback):
    """Collect episode rewards and per-trial tuning history for plots."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.gain_history = []
        self.cost_history = []
        self.reward_history = []
        self._current_episode_reward = 0.0

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")
        infos = self.locals.get("infos", [])

        if rewards is not None:
            self._current_episode_reward += float(rewards[0])

        if infos:
            info = infos[0]
            if all(k in info for k in ("kp", "ki", "kd", "cost")):
                self.gain_history.append([info["kp"], info["ki"], info["kd"]])
                self.cost_history.append(info["cost"])
                self.reward_history.append(float(rewards[0]) if rewards is not None else 0.0)

        if dones is not None and bool(dones[0]):
            self.episode_rewards.append(self._current_episode_reward)
            self._current_episode_reward = 0.0

        return True


def build_agent(max_trials: int = 12, seed: int = 7) -> SAC:
    """SAC agent on a monitored PIDTuningEnv. CPU is sufficient for this small model."""
    env = Monitor(PIDTuningEnv(max_trials=max_trials))
    return SAC(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=100_000,
        learning_starts=1_000,
        batch_size=256,
        tau=0.01,
        gamma=0.9,
        train_freq=1,
        gradient_steps=1,
        policy_kwargs={"net_arch": [128, 128]},
        verbose=1,
        device="cpu",
        seed=seed,
    )


def train_agent(total_timesteps: int = 15_000, max_trials: int = 12, seed: int = 7):
    """
    Build and train the SAC agent.

    The plant family (tau, r, umax) is wide, so many tuning steps are needed;
    15 000 steps take ~8 min on CPU.

    :return: (trained model, EpisodeLogger with the training history)
    """
    np.random.seed(seed)
    model = build_agent(max_trials=max_trials, seed=seed)
    logger = EpisodeLogger()
    print(f"Training SAC for {total_timesteps:,} tuning steps...")
    model.learn(total_timesteps=total_timesteps, callback=logger)
    return model, logger


def save_agent(model: SAC, name: str = "sac_pid_tuner") -> str:
    """Save the trained policy to agent/results/<name>.zip."""
    path = os.path.join(RESULTS_DIR, name)
    model.save(path)
    print(f"Saved trained policy to {name}.zip")
    return path + ".zip"
