"""
RL-based PID tuning on the project's nonlinear two-tank plant.

The SAC agent changes PID gains between complete step-response experiments.
The PID controller, plant and simulation loop come from the project root
(pid.py, process.py, sim.py, parameters.py). The plant is two nonlinear
tanks in series with transport delay tau and input saturation [UMIN, umax]:
    Ta*dy1/dt = K*u(t - tau) - 2*sqrt(y0*y1)
    Tb*dy2/dt = y1 - y2,        y = y2

The environment randomizes the delay tau, the setpoint r and the saturation
limit umax across episodes, over the same ranges used to build dataset.csv.
At each tuning step, the agent sees the current gains and performance metrics
from the previous experiment, then proposes bounded gain changes.

Modules (agent directory):
    config.py       paths, constants, cost/reward weights
    controller.py   PID construction and the agent's gain updates
    plant.py        two-tank plant with an outlet valve (disturbance)
    simulation.py   closed-loop and disturbance simulation loops
    environment.py  Gymnasium tuning environment
    training.py     SAC agent: build, train, save
    evaluation.py   policy evaluation and comparisons
    plotting.py     figures

Run (from the repository root or the agent directory):
    pip install numpy pandas matplotlib gymnasium stable-baselines3
    python agent/main.py [--timesteps N] [--no-show]
"""

from __future__ import annotations

import argparse
import os

import config  # noqa: F401  (must come first: sets up sys.path)
import matplotlib.pyplot as plt

from config import IMG_DIR, ZN_GAINS
from evaluation import (
    compare_disturbance_rejection, compare_on_plant, compare_with_dataset, dataset_gains,
)
from plotting import plot_disturbance_response, plot_training_results
from training import save_agent, train_agent

# Test plant (one of the cases from dataset.csv).
TAU_TEST = 10          # transport delay [samples] = 0.5 s
REFERENCE_TEST = 1.0
UMAX_TEST = 2.0


def main(total_timesteps: int = 15_000, show: bool = True):
    # 1. Train the agent.
    model, logger = train_agent(total_timesteps)
    save_agent(model)

    # 2. Initial (Ziegler-Nichols) vs RL-tuned gains on the test plant.
    comparison = compare_on_plant(model, TAU_TEST, REFERENCE_TEST, UMAX_TEST,
                                  initial_gains=ZN_GAINS)

    # 3. RL-tuned vs ITAE-optimal gains on every dataset.csv case.
    compare_with_dataset(model)

    # 4. Training / tuning summary figure.
    plot_training_results(logger.episode_rewards, comparison,
                          path=os.path.join(IMG_DIR, "rl_pid_tuning_results.png"))

    # 5. Disturbance (outlet valve opened after the response settles).
    controllers = {"Initial PID": comparison["initial_gains"],
                   "RL-tuned PID": comparison["tuned_gains"]}
    data_gains = dataset_gains(TAU_TEST, REFERENCE_TEST, UMAX_TEST)
    if data_gains is not None:
        controllers["Dataset (ITAE-optimal)"] = data_gains
    runs = compare_disturbance_rejection(controllers, TAU_TEST, REFERENCE_TEST, UMAX_TEST)
    plot_disturbance_response(runs, TAU_TEST, REFERENCE_TEST, UMAX_TEST,
                              path=os.path.join(IMG_DIR, "rl_pid_disturbance_response.png"))

    if show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate the SAC PID tuner.")
    parser.add_argument("--timesteps", type=int, default=15_000,
                        help="number of SAC training (tuning) steps")
    parser.add_argument("--no-show", action="store_true",
                        help="save the figures without opening plot windows")
    args = parser.parse_args()
    main(total_timesteps=args.timesteps, show=not args.no_show)
