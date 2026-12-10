"""
Simulation loops of the closed-loop system (project PID + two-tank plant):
  - simulate_closed_loop: step response with the cost used by the RL agent,
  - simulate_disturbance_response: step response followed by an outlet-valve
    load disturbance once the response has stabilised.
"""

from __future__ import annotations

import numpy as np

# config must be imported first: it puts the project root on sys.path.
from config import COST_W, DISTURBANCE_FRACTION, DT, HORIZON_SECONDS, LATE_FRACTION
from parameters import UMIN
from process import Process
from sim import run_episode

from controller import make_pid
from plant import ValveProcess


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
    pid = make_pid(gains, umax, dt)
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
    pid = make_pid(gains, umax, dt)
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
