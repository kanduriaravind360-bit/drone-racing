import numpy as np
from stable_baselines3 import PPO

from hover_env import HoverEnv

MODEL = "hover_v1"
TESTS = 20                  # number of flights
STEPS = 6000                # 60 s at 100 steps per second
SETTLE = 1000               # first 10 s: time to reach the target, not judged
LIMIT = 0.05                # must stay within 5 cm

model = PPO.load(MODEL, device="cpu")
env = HoverEnv()
passed, crashes, averages, worsts = 0, 0, [], []

for i in range(TESTS):
    obs, _ = env.reset(seed=1000 + i)
    distances = []
    for _ in range(STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, crashed, _, _ = env.step(action)     # we ignore the 10 s time limit here
        distances.append(np.linalg.norm(env.target - env.drone.position))
        if crashed:
            break

    if crashed:
        crashes += 1
        print(f"flight {i + 1}: CRASHED after {len(distances) / 100:.1f} s")
        continue

    judged = distances[SETTLE:]
    averages.append(np.mean(judged))
    worsts.append(np.max(judged))
    passed += worsts[-1] < LIMIT
    print(f"flight {i + 1}: average {averages[-1] * 100:.1f} cm, worst {worsts[-1] * 100:.1f} cm")

print(f"\npassed {passed}/{TESTS}, crashed {crashes}")
if averages:
    print(f"average distance {np.mean(averages) * 100:.1f} cm, worst ever {np.max(worsts) * 100:.1f} cm")