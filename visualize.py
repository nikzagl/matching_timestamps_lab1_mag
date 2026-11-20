import time

import matplotlib.pyplot as plt
import numpy as np


from methods import *


FPS1 = 30
FPS2 = 24





def make_data(duration, seed=0):
    np.random.seed(seed)
    timestamps1 = make_timestamps(FPS1, 0.0, float(duration))
    timestamps2 = make_timestamps(FPS2, 0.0, float(duration))
    return timestamps1, timestamps2


def measure(func, timestamps1, timestamps2, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        func(timestamps1, timestamps2)
        best = min(best, time.perf_counter() - start)
    return best


def plot_timings(functions, durations, title, filename):
    plt.figure(figsize=(8, 5))
    datasets = [make_data(d) for d in durations]
    sizes = [len(t1) for t1, _ in datasets]
    for name, func in functions.items():
        times = [measure(func, t1, t2) for t1, t2 in datasets]
        plt.plot(sizes, times, marker="o", label=name)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("len(timestamps1)")
    plt.ylabel("time, s")
    plt.title(title)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()


if __name__ == "__main__":
    # JIT warm-up
    warm1, warm2 = make_data(10)
    match_timestamps_linear_jit(warm1, warm2)
    match_timestamps__jit(warm1, warm2)

    plot_timings(
        {
            "brute_force": match_timestamps_brute_force,
            "linear": match_timestamps_linear,
            "numpy": match_timestamps_numpy,
            "linear_jit": match_timestamps_linear_jit,
            "numpy_jit": match_timestamps_numpy_jit,
        },
        durations=[1, 3, 10, 30, 100],
        title="All implementations",
        filename="timings_all.png",
    )

    plot_timings(
        {
            "linear": match_timestamps_linear,
            "numpy": match_timestamps_numpy,
            "linear_jit": match_timestamps_linear_jit,
            "numpy_jit": match_timestamps_numpy_jit,
        },
        durations=[10 ** k for k in range(2, 7)],
        title="Fast implementations",
        filename="timings_fast.png",
    )