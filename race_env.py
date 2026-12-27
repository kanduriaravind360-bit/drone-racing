import gymnasium as gym
import numpy as np
from drone import Drone
from tracks import TRACK_A, RING_RADIUS

class RaceEnv(gym.Env):
    def __init__(self, track=TRACK_A, crash_penalty = 10):
        super().__init__()
        self.crash_penalty = crash_penalty
        self.action_space = gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(32,), dtype=np.float32)
        self.drone = Drone(motor_delay=0.07)
        track = np.array(track, dtype=float)
        self.rings = track[:, :3]
        angles = np.radians(track[:, 3])
        self.facing = np.stack([np.cos(angles), np.sin(angles), np.zeros(len(track))], axis=1)
        self.last_action = np.zeros(4)
        self.next = 0
        self.passed = 0
        self.steps = 0


    def get_obs(self):
        a = self.next
        b = (self.next + 1)%len(self.rings)
        velocity = self.drone.velocity
        dist_to_target = self.rings[a] - self.drone.position
        tilt = self.drone.data.body("cf2").xmat
        rpy_rates = self.drone.rates
        height = self.drone.position[2]
        return np.concatenate([
            velocity,
            dist_to_target,
            tilt,
            [height],
            rpy_rates,
            self.last_action,
            self.rings[b] - self.drone.position,
            self.facing[a],
            self.facing[b],
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.next = int(self.np_random.integers(len(self.rings)))
        back = self.np_random.uniform(0.5, 1.5)
        speed = self.np_random.uniform(0, 2)
        position = self.rings[self.next] - back * self.facing[self.next] + self.np_random.uniform(-0.2, 0.2, 3)
        roll, pitch = self.np_random.uniform(-0.2, 0.2, 2)
        if options and options.get("race"):
            self.next = 0
            speed = 0
            roll, pitch = 0, 0
            position = self.rings[0] - 1.0 * self.facing[0] + self.np_random.uniform(-0.05, 0.05, 3)
        self.last_action = np.zeros(4)
        self.steps = 0
        self.passed = 0
        self.drone.reset(position, roll, pitch, speed * self.facing[self.next])
        return self.get_obs(), {}

    def step(self, action):
        ring = self.rings[self.next]
        facing = self.facing[self.next]
        before = self.drone.position
        self.drone.step(action)
        self.steps += 1
        after = self.drone.position
        progress = np.linalg.norm(ring - before) - np.linalg.norm(ring - after)
        w = np.linalg.norm(self.drone.rates)
        c = np.linalg.norm(action - self.last_action)
        reward = 10 * progress - 0.005 * w - 0.02 * c
        hit = False
        start = (before - ring) @ facing
        end = (after - ring) @ facing
        if start < 0 and end >= 0:
            share = -start / (end - start)
            crossing = before + share * (after - before)
            off = np.linalg.norm(crossing - ring)
            if off < RING_RADIUS - 0.05:
                reward += 5
                self.passed += 1
                self.next = (self.next + 1) % len(self.rings)
            elif off < 1.0:
                hit = True
        height = after[2]
        too_far = np.linalg.norm(self.rings[self.next] - after) > 5
        upside_down = self.drone.data.body("cf2").xmat[8] < 0
        crashed = height < 0.05 or height > 3 or too_far or upside_down or hit
        if crashed:
            reward -= self.crash_penalty
        self.last_action = action.copy()
        out_of_time = self.steps >= 1000
        return self.get_obs(), float(reward), bool(crashed), out_of_time, {"passed": self.passed}

if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env
    env = RaceEnv()
    check_env(env, skip_render_check=True)

    lengths, rings = [], []
    for _ in range(100):
        env.reset()
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            done = terminated or truncated
        lengths.append(env.steps)
        rings.append(info["passed"])
    print("average steps:", np.mean(lengths), " average rings:", np.mean(rings))