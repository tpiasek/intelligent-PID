import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "intelligent"))

import numpy as np
import pandas as pd

from parameters import K, Y0
from pid import PID
from process import Process
from sim import run_episode

IN_PATH = os.path.join(HERE, "results", "comparison.csv")
OUT_PATH = os.path.join(HERE, "results", "robustness.csv")

VARIANTS = {
    "nominal": (K, Y0),
    "K -30%": (0.7 * K, Y0),
    "K +30%": (1.3 * K, Y0),
    "y0 -30%": (K, 0.7 * Y0),
    "y0 +30%": (K, 1.3 * Y0),
}
CASE = ["tau", "r", "umax"]


def simulate(gains):
    rows = []
    for variant, (k, y0) in VARIANTS.items():
        for g in gains.itertuples():
            m = run_episode(PID(g.Kp, g.Ki, g.Kd, umax=g.umax),
                            Process(tau=g.tau, umax=g.umax, K=k, y0=y0),
                            g.r, t_end=40.0)
            rows.append({"variant": variant, "tau": g.tau, "r": g.r, "umax": g.umax,
                         "controller": g.controller,
                         # steady state at u = umax must lie above the setpoint
                         "reachable": (k * g.umax) ** 2 / (4 * y0) > g.r,
                         "itae": m["itae"], "overshoot": m["overshoot"],
                         "settling": m["settling"]})
    return pd.DataFrame(rows)


def summarize(res):
    ok = res.groupby(CASE)["reachable"].transform("all")
    common = res[ok]
    table = common.assign(not_settled=np.isinf(common["settling"])).groupby(
        ["variant", "controller"], sort=False).agg(
        itae_median=("itae", "median"), overshoot_mean=("overshoot", "mean"),
        not_settled=("not_settled", "sum"))
    print(table.to_string(float_format="{:.2f}".format))
    print(f"cases reachable in all variants: {len(common[CASE].drop_duplicates())}"
          f"/{len(res[CASE].drop_duplicates())}")


def main():
    res = simulate(pd.read_csv(IN_PATH))
    res.to_csv(OUT_PATH, index=False)
    summarize(res)
    print("saved:", OUT_PATH)


if __name__ == "__main__":
    main()
