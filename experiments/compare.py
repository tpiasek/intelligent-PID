import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "intelligent", "agent"))

import config
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

from evaluation import tune_with_policy
from parameters import R_LIST, UMAX_LIST
from pid import PID
from process import Process
from sim import run_episode

MODEL_PATH = os.path.join(config.RESULTS_DIR, "sac_pid_tuner.zip")
OUT_PATH = os.path.join(HERE, "results", "comparison.csv")
TAU_LIST = [0, 2, 5, 10, 15, 20]


def compare(model, cases):
    rows = []
    for tau, r, umax in cases:
        controllers = {
            "ZN": config.ZN_GAINS,
            "SAC": tune_with_policy(model, tau, r, umax, config.ZN_GAINS)[0][-1],
        }
        for name, (Kp, Ki, Kd) in controllers.items():
            m = run_episode(PID(Kp, Ki, Kd, umax=umax), Process(tau=tau, umax=umax),
                            r, t_end=40.0)
            rows.append({"tau": tau, "r": r, "umax": umax, "controller": name,
                         "Kp": Kp, "Ki": Ki, "Kd": Kd, "itae": m["itae"],
                         "overshoot": m["overshoot"], "settling": m["settling"]})
    return pd.DataFrame(rows)


def summarize(res):
    settling = res.pivot(index=["tau", "r", "umax"], columns="controller", values="settling")
    common = settling[np.isfinite(settling).all(axis=1)]
    table = res.groupby("controller").agg(
        itae_mean=("itae", "mean"), itae_median=("itae", "median"),
        overshoot_mean=("overshoot", "mean"))
    table["not_settled"] = np.isinf(settling).sum()
    table["settling_mean"] = common.mean()
    print(table.to_string(float_format="{:.2f}".format))
    print(f"settling_mean: {len(common)}/{len(settling)} cases settled by all controllers")


def main():
    model = SAC.load(MODEL_PATH, device="cpu")
    res = compare(model, itertools.product(TAU_LIST, R_LIST, UMAX_LIST))
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    res.to_csv(OUT_PATH, index=False)
    summarize(res)
    print("saved:", OUT_PATH)


if __name__ == "__main__":
    main()
