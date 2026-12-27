import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from race_env import RaceEnv
from tracks import RING_RADIUS, TRACK_B

MODEL = sys.argv[1] if len(sys.argv) > 1 else "race_b_v2_best"
SPEED = 1.0                 # 1 = real time, 0.5 = slow motion
DRAW_EVERY = 3              # draw 1 of every 3 steps (33 pictures per second)
PIECES = 16                 # short rods that make one ring
MOTORS = 0.0325 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
GREEN, ORANGE = [0.2, 0.9, 0.3, 1], [1, 0.5, 0.1, 1]


def make_rings(scene, env):
    """Draw the rings once. Later we only change their colour."""
    n = 0
    for centre, facing in zip(env.rings, env.facing):
        side = np.array([-facing[1], facing[0], 0])
        turn = np.linspace(0, 2 * np.pi, PIECES + 1)
        points = [centre + RING_RADIUS * (np.cos(t) * side + np.sin(t) * np.array([0, 0, 1])) for t in turn]
        for a, b in zip(points[:-1], points[1:]):
            mujoco.mjv_initGeom(scene.geoms[n], mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), ORANGE)
            mujoco.mjv_connector(scene.geoms[n], mujoco.mjtGeom.mjGEOM_CAPSULE, 0.02, a, b)
            scene.geoms[n].emission = 0.7
            n += 1
    scene.ngeom = n


def update(scene, env):
    # green = the next ring
    for i in range(len(env.rings)):
        for piece in range(PIECES):
            scene.geoms[i * PIECES + piece].rgba[:] = GREEN if i == env.next else ORANGE
    # blurred blades
    n = len(env.rings) * PIECES
    tilt = env.drone.data.body("cf2").xmat.reshape(3, 3)
    for motor in MOTORS:
        position = env.drone.position + tilt @ [*motor, 0.013]
        mujoco.mjv_initGeom(scene.geoms[n], mujoco.mjtGeom.mjGEOM_CYLINDER, [0.023, 0.0003, 0],
                            position, tilt.flatten(), [0.8, 0.85, 1, 0.35])
        n += 1
    scene.ngeom = n


model = PPO.load(MODEL, device="cpu")
env = RaceEnv(TRACK_B)
obs, _ = env.reset(options={"race": True})
env.drone.model.geom_rgba[1] = [0, 0, 0, 0]      # hide the original, still blades
env.drone.model.geom_matid[1] = -1
env.drone.model.stat.extent = 6                  # push the fog back, so the far rings are visible

with mujoco.viewer.launch_passive(env.drone.model, env.drone.data) as viewer:
    viewer.cam.lookat[:] = [*env.rings[:, :2].mean(axis=0), 1]
    viewer.cam.distance, viewer.cam.elevation = 9, -35
    with viewer.lock():
        viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0        # these two are slow to draw
        viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        make_rings(viewer.user_scn, env)

    next_picture = time.time()
    while viewer.is_running():
        for _ in range(DRAW_EVERY):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, crashed, _, info = env.step(action)     # we ignore the 10 s time limit
            if crashed:
                break
        with viewer.lock():
            update(viewer.user_scn, env)
        viewer.sync()

        next_picture = max(next_picture + DRAW_EVERY * 0.01 / SPEED, time.time() - 0.1)
        time.sleep(max(0, next_picture - time.time()))
        if crashed:
            print(f"CRASHED after {env.steps / 100:.1f} s, {info['passed']} rings")
            time.sleep(1)
            obs, _ = env.reset(options={"race": True})
            next_picture = time.time()
