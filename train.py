from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from hover_env import HoverEnv

if __name__ == "__main__":
    env = make_vec_env(HoverEnv, n_envs=8, vec_env_cls=SubprocVecEnv)
    checkpoint_callback = CheckpointCallback(
        save_freq=12500,
        save_path="./checkpoints/",
        name_prefix="hover_v1",
    )
    model = PPO(
        "MlpPolicy",
        env,
        device="cpu",
        n_steps=512,
        batch_size=256,
        verbose=1,
        seed=0,
        tensorboard_log="./tensorboard_logs/",
    )
    model.learn(1_000_000, callback=checkpoint_callback, tb_log_name="hover_v1")
    model.save("hover_v1")