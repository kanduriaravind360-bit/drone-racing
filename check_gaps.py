"""For one model: how close does it fly to each ring's edge, and where does it crash?"""
import sys

import numpy as np
from stable_baselines3 import PPO

from race_env import RaceEnv
from tracks import RING_RADIUS, TRACK_A, TRACK_B

MODEL = sys.argv[1]
TRACK = TRACK_A if "race_a" in MODEL else TRACK_B
LIMIT = RING_RADIUS - 0.05          # the drone's centre must pass within this of the ring's centre

model = PPO.load(MODEL, device="cpu")
env = RaceEnv(TRACK)
gaps = [[] for _ in TRACK]          # cm left before it would hit, for every pass
hits = [0] * len(TRACK)             # crashed into (or just missed) this ring
other = [0] * len(TRACK)            # crashed some other way while flying to this ring

for flight in range(50):
    obs, _ = env.reset(seed=2000 + flight)
    for _ in range(1500):
        i, before = env.next, env.drone.position
        action, _ = model.predict(obs, deterministic=True)
        obs, _, crashed, _, _ = env.step(action)
        after = env.drone.position

        start = (before - env.rings[i]) @ env.facing[i]
        end = (after - env.rings[i]) @ env.facing[i]
        crossed = start < 0 <= end
        if crossed:
            crossing = before - start / (end - start) * (after - before)
            off = np.linalg.norm(crossing - env.rings[i])
            if not crashed:
                gaps[i].append(100 * (LIMIT - off))
        if crashed:
            if crossed:
                hits[i] += 1
            else:
                other[i] += 1
            break

print(f"{MODEL}\nring   passes   average gap   smallest gap   hit ring   other crash")
for i, g in enumerate(gaps):
    text = f"{np.mean(g):6.1f} cm      {np.min(g):6.1f} cm" if g else "     -              -   "
    print(f"{i + 1:>3}    {len(g):>5}    {text}      {hits[i]:>4}        {other[i]:>4}")
print(f"crashed {sum(hits) + sum(other)}/50")