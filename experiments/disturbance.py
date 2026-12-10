import os

from compare import HERE, OUT_PATH as GAINS_PATH

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from parameters import TS
from simulation import simulate_disturbance_response

OUT_PATH = os.path.join(HERE, "results", "disturbance.csv")
PLOT_PATH = os.path.join(HERE, "results", "disturbance.png")
STYLES = {"ZN": ("Ziegler-Nichols", "#f47230", "--"), "SAC": ("SAC", "#257de0", "-")}
EXAMPLE = (5, 1.0, 2.0) 


def simulate(gains):
    rows, example = [], {}
    for g in gains.itertuples():
        t, y, u, m = simulate_disturbance_response((g.Kp, g.Ki, g.Kd), g.tau, g.r, g.umax)
        rows.append({"tau": g.tau, "r": g.r, "umax": g.umax, "controller": g.controller,
                     "stabilized": m["stabilized"], "max_deviation": m["max_deviation_pct"],
                     "recovery_time": m["recovery_time"], "iae_after": m["iae_after"]})
        if (g.tau, g.r, g.umax) == EXAMPLE:
            example[g.controller] = (t - m["t_open"], y, u)
    return pd.DataFrame(rows), example


def summarize(res):
    stabilized = res.groupby(["tau", "r", "umax"])["stabilized"].transform("all")
    common = res[stabilized]
    table = common.groupby("controller")[["max_deviation", "recovery_time", "iae_after"]].mean()
    table["never_stabilized"] = (~res["stabilized"]).groupby(res["controller"]).sum()
    print(table.to_string(float_format="{:.2f}".format))
    print(f"means: {len(common) // 2}/{len(res) // 2} cases stabilized by both controllers")


def plot(example):
    fig, (ax_y, ax_u) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    tau, r, umax = EXAMPLE
    ax_y.axhline(r, color="0.4", lw=1, ls=":", label="Wartość zadana")
    for name, (label, color, ls) in STYLES.items():
        t, y, u = example[name]
        ax_y.plot(t, y, color=color, ls=ls, lw=2, label=label)
        ax_u.plot(t, u, color=color, ls=ls, lw=2)
    for ax in (ax_y, ax_u):
        ax.axvline(0.0, color="0.3", lw=1)
        ax.grid(True, alpha=0.25)
    ax_u.set_xlim(-5, 25)
    ax_y.set_ylim(0.95 * r, 1.05 * r)
    ax_u.set_ylim(0.8, 1.4)
    ax_u.set_xlabel("Czas od otwarcia zaworu [s]")
    ax_y.set_ylabel("Wyjście y(t)")
    ax_u.set_ylabel("Sterowanie u(t)")
    ax_y.set_title(f"Zakłócenie: otwarcie zaworu (opóźnienie {tau * TS:g} s, "
                   f"r = {r:g}, Umax = {umax:g})")
    ax_y.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=200)


def main():
    res, example = simulate(pd.read_csv(GAINS_PATH))
    res.to_csv(OUT_PATH, index=False)
    summarize(res)
    plot(example)
    print("saved:", OUT_PATH, PLOT_PATH)


if __name__ == "__main__":
    main()
