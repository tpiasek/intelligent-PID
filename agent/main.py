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

Run (from the repository root or the agent directory):
    pip install numpy pandas matplotlib gymnasium stable-baselines3
    python agent/main.py
"""

from __future__ import annotations

import os
import sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

AGENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(AGENT_DIR)
# Put the project root first so that `sim` resolves to the root sim.py
# and not to agent/sim.py (the old stand-alone demo).
sys.path.insert(0, ROOT_DIR)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

# Project-level PID, plant and simulation (repository root).
from parameters import TS, UMIN, TAU_MAX, R_LIST, UMAX_LIST
from pid import PID
from process import Process, N_SUB
from sim import run_episode
from zn import zn_from_step


# -------------------------- Plant and PID simulation --------------------------

DT = TS                  # Sampling time of the project's PID/plant (0.05 s)
HORIZON_SECONDS = 40.0   # Same horizon as optimize.T_END used to build dataset.csv
N_STEPS = int(round(HORIZON_SECONDS / DT))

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

# Operating-condition ranges (same as in dataset generation).
TAU_RANGE = (0, TAU_MAX)                  # transport delay [samples]
REF_RANGE = (min(R_LIST), max(R_LIST))    # setpoint
UMAX_RANGE = (min(UMAX_LIST), max(UMAX_LIST))

# Ziegler-Nichols gains of the plant; used as the reference starting point.
_ZN = zn_from_step()
ZN_GAINS = np.array([_ZN["Kp"], _ZN["Ki"], _ZN["Kd"]], dtype=np.float32)


def simulate_closed_loop(
    gains: np.ndarray,
    tau: int = 0,
    reference: float = 1.0,
    umax: float = 2.0,
    dt: float = DT,
    horizon: float = HORIZON_SECONDS,
):
    """
    Simulation of closed loop system with the project's PID controller (pid.PID,
    with conditional-integration anti-windup and output limits [UMIN, umax])
    and plant (process.Process, two-tank nonlinear plant with transport delay),
    using sim.run_episode.

    :param gains: Kp, Ki, Kd gains {np.ndarray([Kp, Ki, Kd])}
    :param tau: Transport delay in samples {int, 0..TAU_MAX}
    :param reference: Setpoint {float}
    :param umax: Upper control limit (saturation) {float}
    :param dt: Time step {float}
    :param horizon: Time of whole simulation {float}
    :return:
        t - Array from dt to horizon, n = horizon/dt elements
        y - Plant's output - process_variable
        u - Controller's output - output
        error - (Setpoint (reference) - plant output (y))
        metrics = {cost, ise, control_energy, overshoot, final_error,
                   itae, overshoot_pct, settling}
                cost - Calculated from all other metrics (summarizes all metrics)
                ise - Integral Squared Error (of error normalised by setpoint)
                control_energy - Cost of control (of u normalised by umax)
                overshoot - Relative overshoot of y above setpoint
                final_error - Relative final error of y
                itae, overshoot_pct, settling - metrics from sim.run_episode,
                    the same ones stored in dataset.csv
    """
    kp, ki, kd = np.asarray(gains, dtype=float)
    pid = PID(kp, ki, kd, Ts=dt, umin=UMIN, umax=umax)
    plant = Process(tau=int(tau), umin=UMIN, umax=umax, Ts=dt)
    res = run_episode(pid, plant, reference, t_end=horizon, ts=dt)

    t, y, u = res["t"], res["y"], res["u"]
    error = reference - y

    # Signals normalised by setpoint / control limit, so cost magnitudes are
    # comparable over the whole range of r and umax.
    e_n = error / reference
    y_n = y / reference
    u_n = u / umax

    ise = float(np.sum(e_n**2) * dt)
    control_energy = float(np.sum(u_n**2) * dt)
    overshoot = float(max(0.0, np.max(y_n) - 1.0))
    # Mean |error| over the last LATE_FRACTION of the horizon instead of the
    # single last sample (a sample can hit the setpoint during an oscillation).
    n_late = max(1, int(LATE_FRACTION * len(e_n)))
    late = e_n[-n_late:]
    final_error = float(np.mean(np.abs(late)))
    # Peak-to-peak of the error at the end of the experiment: >0 means the loop
    # is still oscillating (limit cycle) after 30 s.
    oscillation = float(np.max(late) - np.min(late))
    # Time-weighted absolute error (dataset objective), normalised by setpoint.
    # It punishes steady-state error (Ki -> 0) and persistent oscillation much
    # more than ISE, because late errors are multiplied by large t.
    itae_n = float(np.sum(t * np.abs(e_n)) * dt)
    # Mean normalised |du| per second: detects control-signal chattering
    # (typical for very high Kd with saturation).
    u_variation = float(np.sum(np.abs(np.diff(u_n))) / horizon)

    # Large penalty for trajectories far away from the setpoint.
    runaway_penalty = 20.0 if (not np.all(np.isfinite(y_n))
                               or np.max(np.abs(y_n)) >= 4.9) else 0.0
    cost = (
        COST_W["ise"] * ise
        + COST_W["itae"] * itae_n
        + COST_W["control_energy"] * control_energy
        + COST_W["overshoot"] * overshoot
        + COST_W["final_error"] * final_error
        + COST_W["oscillation"] * oscillation
        + COST_W["u_variation"] * u_variation
        + runaway_penalty
    )

    metrics = {
        "cost": cost,
        "ise": ise,
        "itae_n": itae_n,
        "control_energy": control_energy,
        "overshoot": overshoot,
        "final_error": final_error,
        "oscillation": oscillation,
        "u_variation": u_variation,
        # Metrics as defined in sim.run_episode / dataset.csv.
        "itae": res["itae"],
        "overshoot_pct": res["overshoot"],
        "settling": res["settling"],
    }
    return t, y, u, error, metrics


# ------------------------ Disturbance (valve) test ------------------------

# Default valve outflow as a fraction of the setpoint. 10% is within the
# actuator's reach for every (r, umax) pair in dataset.csv: in steady state
# tank 1 must hold y1 = r + q, which needs u = sqrt(r + q) <= umax.
DISTURBANCE_FRACTION = 0.10


class ValveProcess(Process):
    """
    process.Process with an outlet valve on the output tank (tank 2).

    Opening the valve (valve_open = True) adds a constant outflow q from
    tank 2, i.e. a load disturbance acting directly on the plant, after the
    actuator saturation and the transport delay:
        Tb*dy2/dt = y1 - y2 - q
    With the valve closed it behaves exactly like process.Process.
    """

    def __init__(self, *args, valve_flow: float = 0.0, **kwargs):
        self.valve_flow = float(valve_flow)
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self.valve_open = False

    def step(self, u):
        if not self.valve_open:
            return super().step(u)

        # Same as Process.step, plus the valve outflow in tank 2.
        u_real = min(max(u, self.umin), self.umax)
        if self.tau > 0:
            u_del = self.buffer[0]
            self.buffer.append(u_real)
        else:
            u_del = u_real

        h = self.Ts / N_SUB
        for _ in range(N_SUB):
            q = self.valve_flow if self.y2 > 0.0 else 0.0   # empty tank cannot drain
            dy1 = (self.K * u_del - 2.0 * np.sqrt(self.y0 * max(self.y1, 0.0))) / self.Ta
            dy2 = (self.y1 - self.y2 - q) / self.Tb
            self.y1 += h * dy1
            self.y2 += h * dy2
        return self.y2


def simulate_disturbance_response(
    gains: np.ndarray,
    tau: int = 0,
    reference: float = 1.0,
    umax: float = 2.0,
    valve_flow: float | None = None,
    band: float = 0.02,
    steady_band: float = 0.002,
    steady_u_band: float = 0.005,
    hold_time: float = 5.0,
    open_delay: float = 10.0,
    max_wait: float = 120.0,
    after_time: float = 25.0,
    dt: float = DT,
):
    """
    Step response followed by a step disturbance (a user opening an outlet
    valve) well after the response has fully stabilised.

    Steady state is detected when, for hold_time seconds without a break,
        |r - y| <= steady_band * r            (output at the setpoint)  and
        max(u) - min(u) <= steady_u_band * umax  (control signal is flat,
                                                  i.e. integral has settled)
    The valve then opens open_delay seconds later, so the step response is
    completely finished before the disturbance arrives. If steady state is
    never reached (e.g. a limit cycle), the valve opens at max_wait anyway and
    metrics["stabilized"] is False. The simulation then continues for
    after_time seconds.

    :param gains: Kp, Ki, Kd gains {np.ndarray([Kp, Ki, Kd])}
    :param tau: Transport delay in samples {int, 0..TAU_MAX}
    :param reference: Setpoint {float}
    :param umax: Upper control limit (saturation) {float}
    :param valve_flow: Valve outflow q; default DISTURBANCE_FRACTION * reference
    :param band: Relative band around setpoint used for "recovered" after
        the disturbance (same 2% band as settling time in sim.run_episode)
    :param steady_band: Relative output band for steady-state detection
    :param steady_u_band: Allowed control-signal spread (fraction of umax)
        over the hold window for steady-state detection
    :param hold_time: Time the steady-state conditions must hold [s]
    :param open_delay: Time between steady-state detection and opening [s]
    :param max_wait: Latest valve opening time [s]
    :param after_time: Simulated time after the valve opens [s]
    :param dt: Time step {float}
    :return:
        t, y, u - time, plant output, controller output
        metrics = {t_steady, t_open, stabilized, valve_flow, max_deviation_pct,
                   recovery_time, iae_after, final_error_pct, u_saturated}
                t_steady - Time steady state was confirmed [s] (nan if never)
                t_open - Time the valve was opened [s]
                stabilized - Whether steady state was reached before opening
                max_deviation_pct - Largest |r - y| after opening, % of r
                recovery_time - Time from opening until y re-enters the band
                    for good [s] (inf if it never does)
                iae_after - Integral of |e|/r after opening
                final_error_pct - Mean |r - y| over the last 2 s, % of r
                u_saturated - Controller at umax at the end (valve too large
                    for this actuator: setpoint cannot be held)
    """
    if valve_flow is None:
        valve_flow = DISTURBANCE_FRACTION * reference
    kp, ki, kd = np.asarray(gains, dtype=float)
    pid = PID(kp, ki, kd, Ts=dt, umin=UMIN, umax=umax)
    plant = ValveProcess(tau=int(tau), umin=UMIN, umax=umax, Ts=dt,
                         valve_flow=valve_flow)
    pid.reset()
    plant.reset()

    hold_steps = int(round(hold_time / dt))
    delay_steps = int(round(open_delay / dt))
    after_steps = int(round(after_time / dt))
    n_max = int(round((max_wait + after_time) / dt))

    t, y_arr, u_arr = [], [], []
    y = 0.0
    k_steady = None              # sample at which steady state was confirmed
    k_open = None                # sample after which the valve is open
    for k in range(n_max):
        u = pid.step(reference, y)
        y = plant.step(u)
        t.append((k + 1) * dt)
        y_arr.append(y)
        u_arr.append(u)

        if k_steady is None and k + 1 >= hold_steps:
            y_win = np.asarray(y_arr[-hold_steps:])
            u_win = np.asarray(u_arr[-hold_steps:])
            if (np.max(np.abs(reference - y_win)) <= steady_band * reference
                    and np.ptp(u_win) <= steady_u_band * umax):
                k_steady = k

        if k_open is None:
            steady_long_enough = k_steady is not None and k >= k_steady + delay_steps
            if steady_long_enough or t[-1] >= max_wait:
                plant.valve_open = True     # acts from the next sample on
                k_open = k
        elif k >= k_open + after_steps:
            break

    t, y_arr, u_arr = np.array(t), np.array(y_arr), np.array(u_arr)
    t_open = float(t[k_open])
    stabilized = k_steady is not None and k_steady < k_open

    after = slice(k_open + 1, None)
    e_after = (reference - y_arr[after]) / reference
    outside = np.where(np.abs(e_after) > band)[0]
    if len(outside) == 0:
        recovery_time = 0.0
    elif outside[-1] == len(e_after) - 1:
        recovery_time = float("inf")
    else:
        recovery_time = float(t[after][outside[-1] + 1] - t_open)

    n_tail = max(1, int(round(2.0 / dt)))
    metrics = {
        "t_steady": float(t[k_steady]) if stabilized else float("nan"),
        "t_open": t_open,
        "stabilized": bool(stabilized),
        "valve_flow": float(valve_flow),
        "max_deviation_pct": float(np.max(np.abs(e_after)) * 100.0),
        "recovery_time": recovery_time,
        "iae_after": float(np.sum(np.abs(e_after)) * dt),
        "final_error_pct": float(np.mean(np.abs(e_after[-n_tail:])) * 100.0),
        "u_saturated": bool(np.mean(u_arr[-n_tail:]) >= umax * 0.999),
    }
    return t, y_arr, u_arr, metrics


def plot_disturbance_response(
    controllers: dict,
    tau: int,
    reference: float,
    umax: float,
    valve_flow: float | None = None,
    path: str | None = None,
    **sim_kwargs,
):
    """
    Simulate and plot the valve-disturbance response for several controllers.

    :param controllers: {label: [Kp, Ki, Kd]} - e.g. initial, RL-tuned, dataset
    :param path: Where to save the figure (None = do not save)
    :return: (figure, {label: metrics})
    """
    if valve_flow is None:
        valve_flow = DISTURBANCE_FRACTION * reference
    band = sim_kwargs.get("band", 0.02)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # Left column: whole experiment. Right column: zoom aligned on the moment
    # the valve opens (t - t_open), so the recoveries can be compared directly
    # even though each controller stabilises (and opens the valve) at a different time.
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex="col")
    (ax_y, ax_yz), (ax_u, ax_uz) = axes
    fig.suptitle(
        f"Disturbance rejection: outlet valve opened after the response stabilises\n"
        f"(tau={tau} samples, r={reference}, umax={umax}, valve outflow q={valve_flow:.3g}"
        f" = {valve_flow / reference * 100:.0f}% of r)",
        fontsize=13,
    )

    results = {}
    run_ends = []                # (stabilized, end time) per controller
    zoom_y, zoom_u = [], []      # signals of stabilised controllers, for zoom limits
    pre = 5.0                    # seconds shown before the valve opens in the zoom
    for i, (label, gains) in enumerate(controllers.items()):
        color = colors[(i + 1) % len(colors)]   # colour 0 is kept for the setpoint, as in the main figure
        t, y, u, m = simulate_disturbance_response(
            gains, tau, reference, umax, valve_flow=valve_flow, **sim_kwargs
        )
        results[label] = m
        run_ends.append((m["stabilized"], t[-1]))
        if m["stabilized"]:
            note = f"steady at {m['t_steady']:.1f} s, valve at {m['t_open']:.1f} s"
        else:
            note = f"never steady, valve at {m['t_open']:.1f} s"
        ax_y.plot(t, y, color=color, lw=2, label=f"{label} ({note})")
        ax_u.plot(t, u, color=color, lw=2)
        for ax in (ax_y, ax_u):
            ax.axvline(m["t_open"], color=color, ls=":", lw=1.5)
        if m["stabilized"]:
            # Mark the moment steady state was confirmed on the output curve.
            k_s = int(np.argmin(np.abs(t - m["t_steady"])))
            ax_y.plot(t[k_s], y[k_s], "o", ms=8, color=color, mec="white", mew=2)

        # In the zoom, a controller that never settled is drawn faded: it is
        # off-scale anyway and would cover the curves being compared.
        t_rel = t - m["t_open"]
        zoom_style = dict(lw=2) if m["stabilized"] else dict(lw=1, alpha=0.3)
        ax_yz.plot(t_rel, y, color=color, **zoom_style)
        ax_uz.plot(t_rel, u, color=color, **zoom_style)
        if m["stabilized"]:
            win = t_rel >= -pre
            zoom_y.append(y[win])
            zoom_u.append(u[win])

    for ax in (ax_y, ax_yz):
        ax.axhline(reference, color=colors[0], ls="--", lw=1.5)
        ax.axhspan(reference * (1 - band), reference * (1 + band), color="0.5", alpha=0.12)
        ax.set_ylabel("Output y(t)")
        ax.grid(True, alpha=0.3)
    for ax in (ax_u, ax_uz):
        ax.axhline(umax, color="0.4", ls="--", lw=1)
        ax.set_ylabel("Control u(t)")
        ax.grid(True, alpha=0.3)
    for ax in (ax_yz, ax_uz):
        ax.axvline(0.0, color="0.3", ls=":", lw=1.5)

    ax_y.set_title("Whole experiment")
    ax_yz.set_title("Zoom: aligned on valve opening")
    ax_u.set_xlabel("Time (s)")
    ax_uz.set_xlabel("Time since valve opened (s)")
    # Time axis follows the controllers that reached steady state; one that
    # never settles runs until max_wait + after_time and would squash the plot
    # (its valve time is still given in the legend).
    stable_ends = [end for stab, end in run_ends if stab]
    ax_u.set_xlim(0, max(stable_ends) if stable_ends else max(end for _, end in run_ends))
    ax_uz.set_xlim(-pre, sim_kwargs.get("after_time", 25.0))

    # Zoom limits follow the stabilised controllers; a controller that never
    # settled (limit cycle) is still drawn but would otherwise hide the dips.
    if zoom_y:
        yz = np.concatenate(zoom_y)
        dev = max(np.max(np.abs(yz - reference)), band * reference)
        ax_yz.set_ylim(reference - 1.5 * dev, reference + 1.5 * dev)
        uz = np.concatenate(zoom_u)
        margin = 0.25 * max(np.ptp(uz), 0.05)
        ax_uz.set_ylim(uz.min() - margin, uz.max() + margin)

    # One legend for the figure: controllers + reference lines.
    handles, labels = ax_y.get_legend_handles_labels()
    handles += [
        plt.Line2D([], [], color=colors[0], ls="--", lw=1.5),
        plt.Rectangle((0, 0), 1, 1, color="0.5", alpha=0.12),
        plt.Line2D([], [], color="0.4", ls="--", lw=1),
        plt.Line2D([], [], color="0.3", ls=":", lw=1.5),
        plt.Line2D([], [], color="0.3", ls="", marker="o", ms=8, mec="white", mew=2),
    ]
    labels += ["Setpoint", f"±{band * 100:g}% band (recovery)", "umax",
               "Valve opens", "Steady state confirmed"]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    if path is not None:
        fig.savefig(path, dpi=160, bbox_inches="tight")

    print(f"\nDisturbance rejection (valve outflow q={valve_flow:.3g}, "
          f"{valve_flow / reference * 100:.0f}% of r)")
    for label, m in results.items():
        rec = f"{m['recovery_time']:.2f} s" if np.isfinite(m["recovery_time"]) else "never"
        steady = f"steady {m['t_steady']:5.2f} s" if m["stabilized"] else "never steady"
        print(f"  {label:<24} {steady:<14} opened at {m['t_open']:6.2f} s  "
              f"max dev {m['max_deviation_pct']:5.1f}%  recovery {rec:>8}  "
              f"IAE {m['iae_after']:.3f}  final err {m['final_error_pct']:.2f}%"
              f"{'  [u saturated]' if m['u_saturated'] else ''}")
    return fig, results


# ----------------------------- RL environment -----------------------------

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
        self.gains = np.clip(np.asarray(gains, dtype=np.float32), GAIN_LOW, GAIN_HIGH)
        _, _, _, _, metrics = simulate_closed_loop(
            self.gains, self.tau, self.reference, self.umax
        )
        self.last_metrics = metrics
        self.previous_cost = metrics["cost"]
        self.last_action = np.zeros(3, dtype=np.float32)
        self.last_log_cost_change = 0.0
        return metrics

    def _observation(self):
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
        return self._observation(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)

        # Relative change of each gain: at most x/÷ MAX_STEP_FACTOR per trial.
        self.gains = np.exp(np.clip(
            np.log(self.gains) + action * LOG_STEP, LOG_GAIN_LOW, LOG_GAIN_HIGH
        )).astype(np.float32)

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
        return self._observation(), reward, terminated, truncated, info


# ------------------------------- Logging ---------------------------------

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


# --------------------------- Policy evaluation ----------------------------

DATASET_PATH = os.path.join(ROOT_DIR, "dataset.csv")


def tune_with_policy(model, tau, reference, umax, initial_gains, max_trials=12):
    """
    Run the trained policy on a fixed plant (tau, reference, umax), starting
    from initial_gains. Returns the gain and cost history over tuning trials.
    """
    env = PIDTuningEnv(max_trials=max_trials)
    env.reset(seed=123)
    env.tau, env.reference, env.umax = int(tau), float(reference), float(umax)
    first_metrics = env.set_gains(initial_gains)
    obs = env._observation()

    gains_history = [env.gains.copy()]
    cost_history = [first_metrics["cost"]]
    for _ in range(max_trials):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        gains_history.append(env.gains.copy())
        cost_history.append(info["cost"])
        if terminated or truncated:
            break
    return gains_history, cost_history


def compare_with_dataset(model, path=DATASET_PATH):
    """
    Tune every case from dataset.csv with the policy (starting from ZN gains)
    and compare the result with the offline-optimised (ITAE) gains.
    """
    df = pd.read_csv(path)
    rows = []
    for _, row in df.iterrows():
        tau, r, umax = int(row["tau"]), float(row["r"]), float(row["umax"])
        gains_history, _ = tune_with_policy(model, tau, r, umax, ZN_GAINS)
        g = gains_history[-1]
        m_agent = simulate_closed_loop(g, tau, r, umax)[-1]
        m_data = simulate_closed_loop(
            [row["Kp"], row["Ki"], row["Kd"]], tau, r, umax
        )[-1]
        m_zn = simulate_closed_loop(ZN_GAINS, tau, r, umax)[-1]
        rows.append({
            "split": row["split"], "tau": tau, "r": r, "umax": umax,
            "Kp_agent": g[0], "Ki_agent": g[1], "Kd_agent": g[2],
            "Kp_data": row["Kp"], "Ki_data": row["Ki"], "Kd_data": row["Kd"],
            "itae_agent": m_agent["itae"], "itae_data": row["itae"],
            "itae_data_resim": m_data["itae"], "itae_zn": m_zn["itae"],
            "overshoot_agent": m_agent["overshoot_pct"], "overshoot_data": row["overshoot"],
            "settling_agent": m_agent["settling"], "settling_data": row["settling"],
            "cost_agent": m_agent["cost"], "cost_data": m_data["cost"],
            "cost_zn": m_zn["cost"],
        })
    res = pd.DataFrame(rows)
    res["itae_ratio"] = res["itae_agent"] / res["itae_data"]

    # Sanity check: the project simulation must reproduce dataset.csv metrics.
    resim_err = float(np.max(np.abs(res["itae_data_resim"] - res["itae_data"])))

    print("\nComparison with dataset.csv (offline ITAE-optimal gains)")
    print(f"Re-simulation of dataset gains, max |ITAE diff|: {resim_err:.2e}")
    print(f"Cases: {len(res)}, agent unstable/not settled: "
          f"{int(np.isinf(res['settling_agent']).sum())}")
    print(f"ITAE agent / ITAE dataset: median {res['itae_ratio'].median():.2f}, "
          f"mean {res['itae_ratio'].mean():.2f}, max {res['itae_ratio'].max():.2f}")
    print(f"Agent better than ZN start (ITAE): "
          f"{int((res['itae_agent'] < res['itae_zn']).sum())}/{len(res)}")
    print(f"Agent cost <= dataset gains cost: "
          f"{int((res['cost_agent'] <= res['cost_data']).sum())}/{len(res)}")
    summary = res.groupby("tau")[[
        "Kp_agent", "Kp_data", "Ki_agent", "Ki_data", "Kd_agent", "Kd_data",
        "itae_agent", "itae_data", "itae_zn", "settling_agent", "settling_data",
    ]].mean()
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print("\nMean per delay tau [samples]:")
        print(summary)
        print("\nMean per split:")
        print(res.groupby("split")[["itae_ratio", "itae_agent", "itae_data"]].mean())

    out_path = os.path.join(AGENT_DIR, "results", "dataset_comparison.csv")
    res.to_csv(out_path, index=False)
    print(f"Saved per-case comparison to {out_path}")
    return res


# -------------------------------- Main -----------------------------------

def main():
    np.random.seed(7)

    env = Monitor(PIDTuningEnv(max_trials=12))
    callback = EpisodeLogger()

    # CPU training is sufficient for this small model.
    model = SAC(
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
        seed=7,
    )

    # The plant family (tau, r, umax) is wide, so more steps are needed than
    # in the original single-plant demo. ~8 min on CPU.
    total_timesteps = 15_000
    print(f"Training SAC for {total_timesteps:,} tuning steps...")
    model.learn(total_timesteps=total_timesteps, callback=callback)
    model.save(os.path.join(AGENT_DIR, "results", "sac_pid_tuner"))
    print("Saved trained policy to sac_pid_tuner.zip")

    # Compare initial and learned tuning on the same nominal plant
    # (one of the cases from dataset.csv), starting from Ziegler-Nichols gains.
    tau_test = 10          # transport delay [samples] = 0.5 s
    reference_test = 1.0
    umax_test = 2.0
    initial_gains = ZN_GAINS.copy()

    # Evaluate policy in a fresh environment. At each trial, it sees the
    # current gains and previous trial's metrics, then proposes gain changes.
    eval_gains, eval_costs = tune_with_policy(
        model, tau_test, reference_test, umax_test, initial_gains, max_trials=12
    )
    tuned_gains = eval_gains[-1].copy()

    t, y_initial, u_initial, _, metrics_initial = simulate_closed_loop(
        initial_gains, tau_test, reference_test, umax_test
    )
    _, y_tuned, u_tuned, _, metrics_tuned = simulate_closed_loop(
        tuned_gains, tau_test, reference_test, umax_test
    )

    print("\nNominal plant comparison")
    print(f"Plant: tau={tau_test} samples, r={reference_test}, umax={umax_test}")
    print(f"Initial gains: Kp={initial_gains[0]:.3f}, "
          f"Ki={initial_gains[1]:.3f}, Kd={initial_gains[2]:.3f}")
    print(f"Tuned gains:   Kp={tuned_gains[0]:.3f}, "
          f"Ki={tuned_gains[1]:.3f}, Kd={tuned_gains[2]:.3f}")
    print(f"Initial cost: {metrics_initial['cost']:.4f}")
    print(f"Tuned cost:   {metrics_tuned['cost']:.4f}")
    print(f"Initial ITAE: {metrics_initial['itae']:.4f}")
    print(f"Tuned ITAE:   {metrics_tuned['itae']:.4f}")
    print("Note: RL is stochastic and this short training run is illustrative; "
          "it may not outperform the initial gains every run.")

    compare_with_dataset(model)

    # ----------------------------- Visualisation -----------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("SAC agent learning to tune a PID controller", fontsize=15)

    # 1. Training episode reward.
    ax = axes[0, 0]
    ep_rewards = np.asarray(callback.episode_rewards)
    ax.plot(np.arange(1, len(ep_rewards) + 1), ep_rewards, alpha=0.35, label="Episode reward")
    if len(ep_rewards) >= 10:
        window = min(20, max(3, len(ep_rewards) // 10))
        smooth = np.convolve(ep_rewards, np.ones(window) / window, mode="valid")
        ax.plot(np.arange(window, window + len(smooth)), smooth, label=f"{window}-episode mean")
    ax.set_title("Training reward")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative reward")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. Gain changes over sequential evaluation trials.
    ax = axes[0, 1]
    gh = np.asarray(eval_gains)
    ax.plot(range(len(gh)), gh[:, 0], marker="o", label="Kp")
    ax.plot(range(len(gh)), gh[:, 1], marker="o", label="Ki")
    ax.plot(range(len(gh)), gh[:, 2], marker="o", label="Kd")
    ax.set_title("Agent's gain adjustments (evaluation)")
    ax.set_xlabel("Tuning trial")
    ax.set_ylabel("Gain value")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. Response comparison.
    ax = axes[1, 0]
    ax.plot(t, np.full_like(t, reference_test), "--", label="Setpoint")
    ax.plot(t, y_initial, label="Initial PID")
    ax.plot(t, y_tuned, label="RL-tuned PID")
    ax.set_title("Step response on the same nonlinear plant")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Output y(t)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. Cost across evaluation tuning trials.
    ax = axes[1, 1]
    ax.plot(range(len(eval_costs)), eval_costs, marker="o")
    ax.set_title("Cost after each tuning experiment")
    ax.set_xlabel("Tuning trial")
    ax.set_ylabel("Cost (lower is better)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(AGENT_DIR, "img", "rl_pid_tuning_results.png"),
                dpi=160, bbox_inches="tight")
    print("\nSaved plot to rl_pid_tuning_results.png")

    # ------------------- Disturbance rejection (valve opening) -------------------
    controllers = {"Initial PID": initial_gains, "RL-tuned PID": tuned_gains}
    data = pd.read_csv(DATASET_PATH)
    match = data[(data["tau"] == tau_test) & np.isclose(data["r"], reference_test)
                 & np.isclose(data["umax"], umax_test)]
    if len(match):
        controllers["Dataset (ITAE-optimal)"] = match.iloc[0][["Kp", "Ki", "Kd"]].to_numpy(float)
    plot_disturbance_response(
        controllers, tau_test, reference_test, umax_test,
        path=os.path.join(AGENT_DIR, "img", "rl_pid_disturbance_response.png"),
    )
    print("Saved plot to rl_pid_disturbance_response.png")
    plt.show()


if __name__ == "__main__":
    main()
