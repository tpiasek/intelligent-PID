"""
Plots of the training run, the tuning result and the disturbance test.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def plot_training_results(episode_rewards, comparison: dict, path: str | None = None):
    """
    2x2 summary figure: training reward, gain adjustments and cost during the
    evaluation tuning run, and step responses of initial vs RL-tuned PID.

    :param episode_rewards: Cumulative reward of each training episode
    :param comparison: Result of evaluation.compare_on_plant
    :param path: Where to save the figure (None = do not save)
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("SAC agent learning to tune a PID controller", fontsize=15)

    # 1. Training episode reward.
    ax = axes[0, 0]
    ep_rewards = np.asarray(episode_rewards)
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
    gh = np.asarray(comparison["gains_history"])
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
    t = comparison["t"]
    ax.plot(t, np.full_like(t, comparison["reference"]), "--", label="Setpoint")
    ax.plot(t, comparison["y_initial"], label="Initial PID")
    ax.plot(t, comparison["y_tuned"], label="RL-tuned PID")
    ax.set_title("Step response on the same nonlinear plant")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Output y(t)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. Cost across evaluation tuning trials.
    ax = axes[1, 1]
    costs = comparison["cost_history"]
    ax.plot(range(len(costs)), costs, marker="o")
    ax.set_title("Cost after each tuning experiment")
    ax.set_xlabel("Tuning trial")
    ax.set_ylabel("Cost (lower is better)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=160, bbox_inches="tight")
        print(f"\nSaved plot to {path}")
    return fig


def plot_disturbance_response(
    runs: dict,
    tau: int,
    reference: float,
    umax: float,
    band: float = 0.02,
    after_time: float = 25.0,
    path: str | None = None,
):
    """
    Plot the valve-disturbance responses of several controllers.

    :param runs: {label: (t, y, u, metrics)} from
        evaluation.compare_disturbance_rejection
    :param band: Recovery band used in the simulation (drawn around setpoint)
    :param after_time: Simulated time after the valve opens (zoom x-limit)
    :param path: Where to save the figure (None = do not save)
    """
    valve_flow = next(iter(runs.values()))[3]["valve_flow"]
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

    run_ends = []                # (stabilized, end time) per controller
    zoom_y, zoom_u = [], []      # signals of stabilised controllers, for zoom limits
    pre = 5.0                    # seconds shown before the valve opens in the zoom
    for i, (label, (t, y, u, m)) in enumerate(runs.items()):
        color = colors[(i + 1) % len(colors)]   # colour 0 is kept for the setpoint, as in the main figure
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
    ax_uz.set_xlim(-pre, after_time)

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
        print(f"Saved plot to {path}")
    return fig
