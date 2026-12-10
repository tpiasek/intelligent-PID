import itertools
import os

from compare import HERE, MODEL_PATH, compare, summarize

from stable_baselines3 import SAC

TAU_LIST = [3, 8, 17]
R_LIST = [0.45, 1.25, 1.75]
UMAX_LIST = [1.75, 2.5]
OUT_PATH = os.path.join(HERE, "results", "offgrid.csv")


def main():
    model = SAC.load(MODEL_PATH, device="cpu")
    res = compare(model, itertools.product(TAU_LIST, R_LIST, UMAX_LIST))
    res.to_csv(OUT_PATH, index=False)
    summarize(res)
    print("saved:", OUT_PATH)


if __name__ == "__main__":
    main()
