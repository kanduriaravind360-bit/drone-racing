import gymnasium as gym
import numpy as np
from race_env import RaceEnv
from tracks import TRACK_B

CLUMPS = 3                          # windy clumps per race
RADIUS = 1.5                        # each clump is 3 m wide [m]
PUSH = (0.2, 0.4)                   # weakest and strongest push, as a share of the drone's weight
AHEAD = [0.0, 0.5, 1.0, 2.0]        # how far ahead the told drone knows the wind [m]


class WindEnv(RaceEnv):
    """The same race as RaceEnv, plus hidden clumps of wind."""

    def __init__(self, track=TRACK_B, crash_penalty=10, told=False):
        super().__init__(track, crash_penalty)
        self.told = told
        inputs = 32 + 2 * len(AHEAD)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(inputs,), dtype=np.float32)
        self.centres = np.zeros((CLUMPS, 3))              # where each clump is
        self.pushes = np.zeros((CLUMPS, 3))               # how hard each clump pushes, in x, y, z

    def place_clumps(self):
        """Put the clumps at random places along the track, without overlapping."""
        ends = np.roll(self.rings, -1, axis=0)            # the ring after each ring
        lengths = np.linalg.norm(ends - self.rings, axis=1)
        while True:
            for k in range(CLUMPS):
                i = self.np_random.choice(len(self.rings), p=lengths / lengths.sum())   # which sector
                share = self.np_random.uniform()                                        # how far along it
                self.centres[k] = self.rings[i] + share * (ends[i] - self.rings[i])
            gaps = [np.linalg.norm(self.centres[j] - self.centres[k]) for j in range(CLUMPS) for k in range(j)]
            if min(gaps) > 2 * RADIUS:
                break
        for k in range(CLUMPS):
            angle = self.np_random.uniform(0, 2 * np.pi)
            self.pushes[k] = self.np_random.uniform(*PUSH) * np.array([np.cos(angle), np.sin(angle), 0])

    def wind_at(self, point):
        """The push at any point. Zero if it isn't inside a clump."""
        inside = np.linalg.norm(self.centres - point, axis=1) < RADIUS
        return self.pushes[inside].sum(axis=0)

    def point_ahead(self, distance):
        """A point on the way to the next ring, or past it towards the ring after."""
        here = self.drone.position
        a = self.rings[self.next]
        b = self.rings[(self.next + 1) % len(self.rings)]
        to_a = np.linalg.norm(a - here)
        if distance < to_a:
            return here + distance * (a - here) / to_a
        return a + (distance - to_a) * (b - a) / np.linalg.norm(b - a)

    def get_obs(self):
        answers = np.zeros(2 * len(AHEAD), dtype=np.float32)        # blind sees only zeros here
        if self.told:
            answers[:] = np.concatenate([self.wind_at(self.point_ahead(d))[:2] for d in AHEAD])
        return np.concatenate([super().get_obs(), answers])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.place_clumps()
        return self.get_obs(), {}

    def step(self, action):
        self.drone.wind = self.wind_at(self.drone.position) * self.drone.weight
        return super().step(action)


if __name__ == "__main__":
    blind, told = WindEnv(told=False), WindEnv(told=True)
    obs_blind, _ = blind.reset(seed=0)
    obs_told, _ = told.reset(seed=0)
    print("same wind for both:", np.allclose(blind.pushes, told.pushes) and np.allclose(blind.centres, told.centres))
    print("inputs:", obs_blind.shape[0])
    print("blind sees:", obs_blind[32:])
    print("told sees: ", obs_told[32:].round(2))

    lengths, rings = [], []
    for _ in range(100):
        blind.reset()
        done = False
        while not done:
            _, _, terminated, truncated, info = blind.step(blind.action_space.sample())
            done = terminated or truncated
        lengths.append(blind.steps)
        rings.append(info["passed"])
    print("average steps:", np.mean(lengths), " average rings:", np.mean(rings))