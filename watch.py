import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from hover_env import HoverEnv

SPIN_SPEED = 30                                  # how fast the blades look [rad/s]
BLADE_SIZE = [0.022, 0.003, 0.0005]              # half length, width, thickness [m]
MOTORS = 0.0325 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])   # x, y of each motor [m]
DIRECTION = np.array([-1, 1, -1, 1])             # neighbours spin opposite ways


def draw_blades(scene, drone, angles):
    # more thrust -> faster spin
    thrust = drone.forces_to_motors @ drone.data.ctrl
    speed = np.sqrt(np.maximum(thrust, 0) / 2.9e-8)  # real blade speed [rad/s]
    angles += DIRECTION * speed * 0.01

    tilt = drone.data.body("cf2").xmat.reshape(3, 3)
    for i in range(4):
        c, s = np.cos(angles[i]), np.sin(angles[i])
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        position = drone.position + tilt @ [*MOTORS[i], 0.013]
        mujoco.mjv_initGeom(scene.geoms[i], mujoco.mjtGeom.mjGEOM_BOX, BLADE_SIZE,
                            position, (tilt @ turn).flatten(), [0.8, 0.85, 1, 1])
    scene.ngeom = 4


model = PPO.load("hover_v1", device="cpu")
env = HoverEnv()
obs, _ = env.reset()
env.drone.model.geom_rgba[1] = [0, 0, 0, 0]      # hide the original, still blades
env.drone.model.geom_matid[1] = -1
angles = np.zeros(4)

with mujoco.viewer.launch_passive(env.drone.model, env.drone.data) as viewer:
    viewer.cam.lookat[:] = env.target            # look at the target
    viewer.cam.distance = 0.6

    while viewer.is_running():
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        with viewer.lock():
            draw_blades(viewer.user_scn, env.drone, angles)
        viewer.sync()
        time.sleep(0.01)

        if terminated or truncated:
            obs, _ = env.reset()