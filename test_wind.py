"""Test one or more training runs in exactly the same wind.

    python test_wind.py wind_blind_10M_s0
    python test_wind.py wind_blind_s0 wind_told_s0

1. Fly every checkpoint in 50 practice races and keep the best one.
2. Fly that one in 50 NEW races. Only these results count.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from wind_env import WindEnv

RACES = 50
STEPS = 3000                        # 30 s per race


def fly(job):
    """Fly 50 races with one model. Returns crashes, lap times and laps per race."""
    file, told, first_seed = job
    torch.set_num_threads(1)
    model = PPO.load(file, device="cpu")
    env = WindEnv(told=told)
    n = len(env.rings)
    crashes, lap_times, laps_done = 0, [], []
    for i in range(RACES):
        obs, _ = env.reset(seed=first_seed + i, options={"race": True})
        pass_times, passed = [], 0
        for step in range(STEPS):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, crashed, _, info = env.step(action)
            if info["passed"] > passed:
                passed = info["passed"]
                pass_times.append(step / 100)
            if crashed:
                crashes += 1
                break
        laps_done.append(passed / n)
        lap_times += [pass_times[j + n] - pass_times[j] for j in range(0, len(pass_times) - n, n)]
    return crashes, lap_times, laps_done


def steps_of(file):
    return int(file.stem.split("_")[-2])


def show(label, result):
    crashes, lap_times, laps_done = result
    lap = f"{np.mean(lap_times):.2f} s" if lap_times else "-"
    lap_1 = np.sum(np.array(laps_done) >= 1)
    print(f"{label:<20} {crashes:>2}/{RACES}     {lap_1:>2}/{RACES}        {lap:>7}     {np.mean(laps_done):.2f}")


HEADER = "crashed   finished lap 1   lap time   laps in 30 s"

if __name__ == "__main__":
    runs = sys.argv[1:]
    assert runs, "use: python test_wind.py wind_blind_10M_s0"
    final = {}
    with Pool() as pool:
        for run in runs:
            told = "told" in run
            files = sorted(Path("checkpoints").glob(f"{run}_*_steps.zip"), key=steps_of)
            assert files, f"no checkpoints found for {run}"
            results = pool.map(fly, [(f, told, 1000) for f in files], chunksize=1)
            print(f"\n{run}: practice races\n{'steps':<20} {HEADER}")
            for f, r in zip(files, results):
                show(f"{steps_of(f):,}", r)
            best = files[int(np.argmax([np.mean(r[2]) for r in results]))]
            final[run] = (best, fly((best, told, 5000)))

    print(f"\nFINAL: 50 new races, same wind for all\n{'run':<20} {HEADER}")
    for run, (best, result) in final.items():
        show(run, result)
    print("\nmodels used:", ", ".join(best.stem for best, _ in final.values()))