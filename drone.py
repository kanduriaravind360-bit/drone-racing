"""
drone.py - the Crazyflie 2 and its small controller. No RL here.

    python drone.py          run the checks
    python drone.py --show   watch it fly a short test

The policy will later give 4 numbers between -1 and 1:
    [thrust, roll rate, pitch rate, yaw rate]
This file turns those 4 numbers into 4 motor thrusts.
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# ---------------- SETTINGS (change these and see what happens) ----------------
THRUST_TO_WEIGHT = 2.0                      # max thrust / weight
MAX_RATE = np.array([6.0, 6.0, 3.0])        # max roll, pitch, yaw rate [rad/s]
GAIN = np.array([25.0, 25.0, 10.0])         # how hard we correct each rate error [1/s]
CONTROL_HZ = 100                            # policy decisions per second

ARM = 0.046                                 # centre to motor [m]
YAW_PER_THRUST = 0.005964552                # yaw torque per newton of motor thrust [m]
GRAVITY = 9.81                              # [m/s^2]

MODEL_FILE = Path(__file__).parent / "bitcraze_crazyflie_2" / "scene.xml"


class Drone:
    def __init__(self, motor_delay=0.0):
        # 1) Load the drone. "model" = things that never change, "data" = the current state.
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_FILE))
        self.data = mujoco.MjData(self.model)
        self.motor_delay = motor_delay

        body = self.model.body("cf2").id
        self.mass = self.model.body_mass[body]            # [kg]
        self.inertia = self.model.body_inertia[body]      # how hard it is to rotate [kg m^2]
        self.weight = self.mass * GRAVITY                 # [N]
        self.max_motor = THRUST_TO_WEIGHT * self.weight / 4   # max thrust of one motor [N]

        # 2) Let us send real units to MuJoCo: [thrust in N, 3 torques in N m].
        #    The limits in the ready-made file are too weak, so we use our own (in mix_motors).
        self.model.actuator_gear[:] = 0
        self.model.actuator_gear[0, 2] = 1                # thrust along the drone's own "up"
        self.model.actuator_gear[1, 3] = 1                # roll torque
        self.model.actuator_gear[2, 4] = 1                # pitch torque
        self.model.actuator_gear[3, 5] = 1                # yaw torque
        self.model.actuator_ctrllimited[:] = 0

        # 3) How 4 motor thrusts add up to [total thrust, roll, pitch, yaw torque].
        #    Columns: front-left, back-left, back-right, front-right.
        a = ARM / np.sqrt(2)                              # sideways distance to each motor [m]
        k = YAW_PER_THRUST
        self.motors_to_forces = np.array([
            [ 1,  1,  1,  1],
            [ a,  a, -a, -a],                             # left motors push -> roll
            [-a,  a,  a, -a],                             # back motors push -> pitch
            [ k, -k,  k, -k],                             # spin directions -> yaw
        ])
        self.forces_to_motors = np.linalg.inv(self.motors_to_forces)

        # 4) Physics runs faster than the policy, so there are several physics steps per action.
        self.substeps = round(1 / (CONTROL_HZ * self.model.opt.timestep))
        self.reset()

    def reset(self, position=(0, 0, 1), roll=0.0, pitch=0.0, velocity=(0, 0, 0)):
        mujoco.mj_resetData(self.model, self.data)
        self.wind = np.zeros(3)                           # NEW: push in x, y, z [N]
        self.motors = np.full(4, self.weight / 4)  # start with motors already holding its weight
        self.data.qvel[:3] = velocity  # starting speed [m/s]
        self.data.qpos[:3] = position
        angles = np.array([roll, pitch, 0.0])
        mujoco.mju_euler2Quat(self.data.qpos[3:7], angles, "xyz")
        mujoco.mj_forward(self.model, self.data)

    # The state we read from the simulator
    @property
    def position(self):
        return self.data.qpos[:3].copy()                  # [m]

    @property
    def velocity(self):
        return self.data.qvel[:3].copy()                  # [m/s]

    @property
    def rates(self):
        return self.data.qvel[3:6].copy()                 # roll, pitch, yaw rate [rad/s]

    def step(self, action):
        """Apply one action (4 numbers in -1..1) for 1/CONTROL_HZ seconds."""
        action = np.clip(action, -1, 1)

        # -1 -> motors off, 0 -> thrust = weight, +1 -> max thrust
        if action[0] < 0:
            thrust = self.weight * (1 + action[0])
        else:
            thrust = self.weight * (1 + action[0] * (THRUST_TO_WEIGHT - 1))
        wanted_rates = action[1:] * MAX_RATE

        self.data.body("cf2").xfrc_applied[:3] = self.wind    # NEW: push the drone

        for _ in range(self.substeps):
            torque = self.rate_controller(wanted_rates)
            self.data.ctrl[:] = self.mix_motors(thrust, torque)
            mujoco.mj_step(self.model, self.data)

    def rate_controller(self, wanted_rates):
        """Turning too slowly? Add torque. Turning too fast? Take some away."""
        error = wanted_rates - self.rates  # [rad/s]
        if self.motor_delay > 0:  # slow motors: ease off early, or it overshoots
            turning_now = (self.motors_to_forces @ self.motors)[1:] / self.inertia
            error = error - self.motor_delay * turning_now
        return self.inertia * GAIN * error  # torque = inertia x angular acceleration

    def mix_motors(self, thrust, torque):
        """Split into 4 motors, limit each one, then see what we really get."""
        motors = self.forces_to_motors @ np.array([thrust, *torque])
        motors = np.clip(motors, 0, self.max_motor)  # a motor can't pull, or pass its max
        if self.motor_delay > 0:  # real motors move towards the new thrust, not jump
            share = 1 - np.exp(-self.model.opt.timestep / self.motor_delay)
            motors = self.motors + share * (motors - self.motors)
        self.motors = motors
        return self.motors_to_forces @ motors


def run_checks():
    drone = Drone()
    print(f"mass {drone.mass * 1000:.0f} g, weight {drone.weight:.3f} N, "
          f"{drone.substeps} physics steps per action\n")

    # Check 1: action 0 should hold its height
    drone.reset()
    for _ in range(2 * CONTROL_HZ):
        drone.step([0, 0, 0, 0])
    change = (drone.position[2] - 1) * 1000
    print(f"1) thrust 0 for 2 s:    height changed {change:+.2f} mm      (want about 0)")

    # Check 2: full thrust. thrust/weight = 1 + upward acceleration / g
    drone.reset()
    for _ in range(CONTROL_HZ // 10):
        drone.step([1, 0, 0, 0])
    ratio = 1 + drone.velocity[2] / 0.1 / GRAVITY
    print(f"2) full thrust:         {ratio:.2f} x its weight          (want {THRUST_TO_WEIGHT:.2f})")

    # Check 3: does it turn as fast as we ask?
    for axis, name in enumerate(["roll", "pitch", "yaw"]):
        drone.reset()
        action = np.zeros(4)
        action[1 + axis] = 2.0 / MAX_RATE[axis]           # ask for 2 rad/s
        for _ in range(CONTROL_HZ // 2):
            drone.step(action)
        print(f"3) ask 2 rad/s {name:5s}:   got {drone.rates[axis]:.2f} rad/s          (want 2.00)")


def show():
    """Hover 1 s, tilt right, hold the tilt, level out. Repeats until you close the window."""
    drone = Drone()
    plan = [(1.0, 0.0), (0.2, 0.4), (0.2, 0.0), (0.2, -0.4), (0.6, 0.0)]   # (seconds, roll action)
    with mujoco.viewer.launch_passive(drone.model, drone.data) as viewer:
        viewer.cam.lookat[:] = [0, 0, 1]
        viewer.cam.distance = 2.5
        viewer.cam.azimuth, viewer.cam.elevation = 0, -10   # look from behind
        while viewer.is_running():
            drone.reset()
            for seconds, roll in plan:
                for _ in range(round(seconds * CONTROL_HZ)):
                    if not viewer.is_running():
                        return
                    drone.step([0, roll, 0, 0])
                    viewer.sync()
                    time.sleep(1 / CONTROL_HZ)


if __name__ == "__main__":
    show() if "--show" in sys.argv else run_checks()