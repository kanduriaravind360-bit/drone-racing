from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from tracks import TRACK_B
from race_env import RaceEnv

if __name__ == "__main__":
    env = make_vec_env(
        RaceEnv,
        n_envs=8,
        vec_env_cls=SubprocVecEnv,
        env_kwargs=dict(track=TRACK_B, crash_penalty=30),     # a crash costs 30
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=12500,
        save_path="./checkpoints/",
        name_prefix="race_b_v3",
    )
    model = PPO(
        "MlpPolicy",
        env,
        device="cpu",
        learning_rate=lambda left: 3e-4 * left,
        n_steps=512,
        batch_size=256,
        verbose=1,
        seed=0,
        tensorboard_log="./tensorboard_logs/",
    )
    model.learn(4_000_000, callback=checkpoint_callback, tb_log_name="race_b_v3")
    model.save("race_b_v3")