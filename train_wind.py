"""Train one drone in the wind, starting from the no-wind racing model.

    python train_wind.py blind
    python train_wind.py told
"""
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from wind_env import WindEnv

OLD_MODEL = "race_b_v2_best"        # your no-wind model (3.6M steps, 32 inputs)
STEPS = 2_000_000
SEED = 0
ENVS = 8


def add_inputs(old, new):
    """Surgery: copy every weight. The wires from the new inputs start at zero."""
    old_weights = old.policy.state_dict()
    new_weights = new.policy.state_dict()
    for name, w in new_weights.items():
        o = old_weights[name]
        if o.shape == w.shape:
            new_weights[name] = o.clone()
        else:                                             # first layer: 32 inputs -> 40 inputs
            w = torch.zeros_like(w)
            w[:, :o.shape[1]] = o
            new_weights[name] = w
    new.policy.load_state_dict(new_weights)


def check(old, new):
    """Both networks must give the same action, whatever the new inputs say."""
    obs = np.random.normal(size=(100, new.observation_space.shape[0])).astype(np.float32)
    a, _ = old.predict(obs[:, :32], deterministic=True)
    b, _ = new.predict(obs, deterministic=True)
    assert np.allclose(a, b, atol=1e-5), "surgery went wrong"
    print("surgery ok")


if __name__ == "__main__":
    kind = sys.argv[1]
    assert kind in ("blind", "told"), "use: python train_wind.py blind   or   told"
    name = f"wind_{kind}_s{SEED}"

    env = make_vec_env(WindEnv, n_envs=ENVS, seed=SEED, env_kwargs={"told": kind == "told"}, vec_env_cls=SubprocVecEnv)
    old = PPO.load(OLD_MODEL, device="cpu")
    model = PPO("MlpPolicy", env, n_steps=512, batch_size=256, learning_rate=lambda left: 3e-4 * left,
                seed=SEED, device="cpu", verbose=1, tensorboard_log="tensorboard_logs")
    add_inputs(old, model)
    check(old, model)

    save = CheckpointCallback(save_freq=100_000 // ENVS, save_path="checkpoints", name_prefix=name)
    model.learn(STEPS, callback=save, tb_log_name=name)
    model.save(name)