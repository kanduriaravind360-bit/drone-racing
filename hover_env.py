import gymnasium as gym
import numpy as np
from drone import Drone

class HoverEnv(gym.Env):
    def __init__(self, sharpness=2.0):
        super().__init__()
        self.action_space = gym.spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(23,), dtype=np.float32)
        self.drone = Drone()
        self.target = np.array([0.0, 0.0, 1.0])
        self.last_action = np.zeros(4)
        self.sharpness = sharpness
        self.steps = 0

    def get_obs(self):
        velocity = self.drone.velocity
        dist_to_target = self.target - self.drone.position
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
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed = seed)
        position = self.target + self.np_random.uniform(-0.28,0.28, 3)
        roll, pitch = self.np_random.uniform(-0.2, 0.2, 2)
        self.last_action = np.zeros(4)
        self.steps = 0
        self.drone.reset(position, roll, pitch)
        return self.get_obs(), {}

    def step(self, action):
        self.drone.step(action)
        self.steps += 1
        d = np.linalg.norm(self.target - self.drone.position)
        w = np.linalg.norm(self.drone.rates)
        c = np.linalg.norm(action - self.last_action)
        reward = np.exp(-self.sharpness * d) - 0.02 * w - 0.05 * c
        height = self.drone.position[2]
        upright = self.drone.data.body("cf2").xmat[8]
        crashed = height < 0.05 or d > 2 or upright < 0
        if crashed:
            reward -= 10
        self.last_action = action.copy()
        out_of_time = self.steps >= 1000
        return self.get_obs(), float(reward), bool(crashed), out_of_time, {}
