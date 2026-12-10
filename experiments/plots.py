import os

from robustness import CASE, HERE, VARIANTS 

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from parameters import TS
from pid import PID
from process import Process
from sim import run_episode

RESULTS = os.path.join(HERE, "results")
STYLES = { 
    "ZN": ("Ziegler-Nichols", "#f47230", "--"),
    "SAC": ("SAC", "#257de0", "-"),
}


def save(fig, name):
    path = os.path.join(RESULTS, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved:", path)


def legend_below(fig, ax):
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False)


def plot_itae_vs_delay(comparison):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    median = comparison.groupby(["tau", "controller"])["itae"].median().unstack()
    for name, (label, color, ls) in STYLES.items():
        ax.plot(median.index * TS, median[name], color=color, ls=ls, lw=2,
                marker="o", ms=6, label=label)
        ax.annotate(f"{median[name].iloc[-1]:.1f}", (median.index[-1] * TS, median[name].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center")
    ax.set_yscale("log")
    ax.set_title("Mediana ITAE w funkcji opóźnienia (90 scenariuszy)")
    ax.set_xlabel("Opóźnienie transportowe [s]")
    ax.set_ylabel("ITAE (skala logarytmiczna)")
    ax.grid(True, which="both", alpha=0.25)
    legend_below(fig, ax)
    save(fig, "itae_vs_delay.png")


def plot_responses(comparison, taus=(0, 20), r=1.0, umax=2.0):
    fig, axes = plt.subplots(2, len(taus), figsize=(11, 6), sharex=True, sharey="row")
    for col, tau in enumerate(taus):
        case = comparison[(comparison["tau"] == tau) & np.isclose(comparison["r"], r)
                          & np.isclose(comparison["umax"], umax)].set_index("controller")
        ax_y, ax_u = axes[0, col], axes[1, col]
        ax_y.axhline(r, color="0.4", lw=1, ls=":", label="Wartość zadana")
        for name, (label, color, ls) in STYLES.items():
            g = case.loc[name]
            res = run_episode(PID(g.Kp, g.Ki, g.Kd, umax=umax),
                              Process(tau=tau, umax=umax), r, t_end=40.0)
            ax_y.plot(res["t"], res["y"], color=color, ls=ls, lw=2, label=label)
            ax_u.plot(res["t"], res["u"], color=color, ls=ls, lw=1.5)
        ax_y.set_title(f"Opóźnienie {tau * TS:g} s")
        ax_u.set_xlabel("Czas [s]")
        for ax in (ax_y, ax_u):
            ax.grid(True, alpha=0.25)
    axes[0, 0].set_ylabel("Wyjście y(t)")
    axes[1, 0].set_ylabel("Sterowanie u(t)")
    fig.suptitle(f"Odpowiedzi układu dla r = {r:g}, Umax = {umax:g}")
    legend_below(fig, axes[0, 0])
    fig.tight_layout()
    save(fig, "responses.png")


def plot_robustness(robustness):
    common = robustness[robustness.groupby(CASE)["reachable"].transform("all")]
    common = common.assign(not_settled=np.isinf(common["settling"]))
    groups = common.groupby(["variant", "controller"])
    panels = [
        (groups["itae"].median(), "Mediana ITAE", "%.1f"),
        (groups["not_settled"].sum(), "Liczba nieustalonych przebiegów", "%d"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    x = np.arange(len(VARIANTS))
    width = 0.38
    for ax, (values, ylabel, fmt) in zip(axes, panels):
        for i, (name, (label, color, _)) in enumerate(STYLES.items()):
            heights = [values[(variant, name)] for variant in VARIANTS]
            bars = ax.bar(x + (i - 0.5) * width, heights, width, color=color,
                          edgecolor="white", linewidth=1, label=label)
            ax.bar_label(bars, fmt=fmt, padding=2, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.margins(y=0.15)
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[1].set_xticks(x, ["nominalny" if v == "nominal" else v for v in VARIANTS])
    n_cases = len(common[CASE].drop_duplicates())
    axes[0].set_title(f"Odporność na zmianę parametrów obiektu (liczba scenariuszy: {n_cases})")
    legend_below(fig, axes[0])
    fig.tight_layout()
    save(fig, "robustness.png")


def main():
    comparison = pd.read_csv(os.path.join(RESULTS, "comparison.csv"))
    plot_itae_vs_delay(comparison)
    plot_responses(comparison)
    plot_robustness(pd.read_csv(os.path.join(RESULTS, "robustness.csv")))


if __name__ == "__main__":
    main()
