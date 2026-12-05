"""
Evaluation of the trained policy and comparisons:
  - tuning a fixed plant with the policy,
  - initial vs RL-tuned gains on one plant,
  - RL-tuned gains vs the offline ITAE-optimal gains from dataset.csv,
  - disturbance (outlet valve) rejection of several controllers.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from config import DATASET_PATH, DISTURBANCE_FRACTION, RESULTS_DIR, ZN_GAINS
from environment import PIDTuningEnv
from simulation import simulate_closed_loop, simulate_disturbance_response


def tune_with_policy(model, tau, reference, umax, initial_gains, max_trials=12):
    """
    Run the trained policy on a fixed plant (tau, reference, umax), starting
    from initial_gains. Returns the gain and cost history over tuning trials.
    """
    env = PIDTuningEnv(max_trials=max_trials)
    env.reset(seed=123)
    env.tau, env.reference, env.umax = int(tau), float(reference), float(umax)
    first_metrics = env.set_gains(initial_gains)
    obs = env.observation()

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


def compare_on_plant(model, tau, reference, umax, initial_gains=ZN_GAINS, max_trials=12):
    """
    Tune one plant with the policy, starting from initial_gains (Ziegler-Nichols
    by default), and compare the step responses of initial and tuned gains.

    :return: dict with gain/cost histories of the tuning run, initial and tuned
        gains, and t, y, u, metrics of both step responses
    """
    initial_gains = np.asarray(initial_gains, dtype=np.float32).copy()
    gains_history, cost_history = tune_with_policy(
        model, tau, reference, umax, initial_gains, max_trials=max_trials
    )
    tuned_gains = gains_history[-1].copy()

    t, y_initial, u_initial, _, metrics_initial = simulate_closed_loop(
        initial_gains, tau, reference, umax
    )
    _, y_tuned, u_tuned, _, metrics_tuned = simulate_closed_loop(
        tuned_gains, tau, reference, umax
    )

    print("\nNominal plant comparison")
    print(f"Plant: tau={tau} samples, r={reference}, umax={umax}")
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

    return {
        "tau": tau, "reference": reference, "umax": umax,
        "gains_history": gains_history, "cost_history": cost_history,
        "initial_gains": initial_gains, "tuned_gains": tuned_gains,
        "t": t,
        "y_initial": y_initial, "u_initial": u_initial, "metrics_initial": metrics_initial,
        "y_tuned": y_tuned, "u_tuned": u_tuned, "metrics_tuned": metrics_tuned,
    }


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

    out_path = os.path.join(RESULTS_DIR, "dataset_comparison.csv")
    res.to_csv(out_path, index=False)
    print(f"Saved per-case comparison to {out_path}")
    return res


def dataset_gains(tau, reference, umax, path=DATASET_PATH):
    """Offline ITAE-optimal [Kp, Ki, Kd] for this plant from dataset.csv, or None."""
    data = pd.read_csv(path)
    match = data[(data["tau"] == tau) & np.isclose(data["r"], reference)
                 & np.isclose(data["umax"], umax)]
    if len(match) == 0:
        return None
    return match.iloc[0][["Kp", "Ki", "Kd"]].to_numpy(float)


def compare_disturbance_rejection(
    controllers: dict,
    tau: int,
    reference: float,
    umax: float,
    valve_flow: float | None = None,
    **sim_kwargs,
):
    """
    Simulate the valve-disturbance response for several controllers and print
    a summary.

    :param controllers: {label: [Kp, Ki, Kd]} - e.g. initial, RL-tuned, dataset
    :param sim_kwargs: Passed on to simulate_disturbance_response
    :return: {label: (t, y, u, metrics)}
    """
    if valve_flow is None:
        valve_flow = DISTURBANCE_FRACTION * reference
    runs = {
        label: simulate_disturbance_response(
            gains, tau, reference, umax, valve_flow=valve_flow, **sim_kwargs
        )
        for label, gains in controllers.items()
    }

    print(f"\nDisturbance rejection (valve outflow q={valve_flow:.3g}, "
          f"{valve_flow / reference * 100:.0f}% of r)")
    for label, (_, _, _, m) in runs.items():
        rec = f"{m['recovery_time']:.2f} s" if np.isfinite(m["recovery_time"]) else "never"
        steady = f"steady {m['t_steady']:5.2f} s" if m["stabilized"] else "never steady"
        print(f"  {label:<24} {steady:<14} opened at {m['t_open']:6.2f} s  "
              f"max dev {m['max_deviation_pct']:5.1f}%  recovery {rec:>8}  "
              f"IAE {m['iae_after']:.3f}  final err {m['final_error_pct']:.2f}%"
              f"{'  [u saturated]' if m['u_saturated'] else ''}")
    return runs
