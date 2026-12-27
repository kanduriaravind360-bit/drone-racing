"""Test every checkpoint: how fast are the laps, and how often does it crash?"""
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from tracks import TRACK_B
from race_env import RaceEnv

NAME = "race_b_v2"
FLIGHTS = 50                # flights per model
STEPS = 3000                # 15 s per flight


def test(model, env):
    crashes, laps = 0, []
    for i in range(FLIGHTS):
        obs, _ = env.reset(seed=1000 + i, options={"race": True})
        pass_times, passed = [], 0
        for step in range(STEPS):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, crashed, _, info = env.step(action)
            if info["passed"] > passed:             # went through a ring: note the time
                passed = info["passed"]
                pass_times.append(step / 100)
            if crashed:
                crashes += 1
                break
        # one lap = from a ring back to the same ring
        n = len(env.rings)
        for j in range(0, len(pass_times) - n, n):
            laps.append(pass_times[j + n] - pass_times[j])
    return crashes, laps


if __name__ == "__main__":
    env = RaceEnv(TRACK_B)
    files = sorted(Path("checkpoints").glob(f"{NAME}_*_steps.zip"), key=lambda f: int(f.stem.split("_")[-2]))
    print("steps        crashed    laps flown   average lap   best lap")
    for file in files[1::2]:
        crashes, laps = test(PPO.load(file, device="cpu"), env)
        steps = int(file.stem.split("_")[-2])
        times = f"{np.mean(laps):.2f} s        {np.min(laps):.2f} s" if laps else "-             -"
        print(f"{steps:>9,}   {crashes:>2}/{FLIGHTS}      {len(laps):>4}         {times}")