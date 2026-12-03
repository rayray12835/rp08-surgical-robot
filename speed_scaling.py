"""Speed-and-separation demo logic, shared by 03_distance_demo.py (live window) and 04_record_video.py.

A "hand" moves toward the arm while the arm sweeps over the phantom. Each step:
  distance > SLOW_AT  -> full speed
  STOP_AT..SLOW_AT    -> speed scaled down linearly
  distance < STOP_AT  -> stopped
SLOW_AT and STOP_AT are PLACEHOLDERS until the ISO/TS 15066 separation distances are calculated.
"""
import mujoco
import numpy as np

from rp08_utils import arm_geoms, min_distance, ik_tool_down

SLOW_AT = 0.25   # m, placeholder
STOP_AT = 0.10   # m, placeholder

BLUE, YELLOW, RED = [0.2, 0.6, 1, 0.8], [1, 0.8, 0.1, 0.8], [1, 0.1, 0.1, 0.8]


class SpeedScalingDemo:
    def __init__(self, m, d, verbose=True):
        self.m, self.d = m, d
        self.hand_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "hand")
        self.hand_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")]
        self.arm = arm_geoms(m)
        # Two hover points 12 cm above the ends of the phantom, tool pointing down
        self.qa, err_a = ik_tool_down(m, d, np.array([0.24, -0.06, 0.12]))
        self.qb, err_b = ik_tool_down(m, d, np.array([0.24, 0.06, 0.12]))
        if verbose:
            print(f"IK waypoints solved (position error {err_a*1000:.1f} / {err_b*1000:.1f} mm)")
        d.qpos[:5] = self.qa
        d.ctrl[:5] = self.qa
        self.phase = 0.0
        self.dist, self.scale, self.fromto = 1.0, 1.0, np.zeros(6)

    @staticmethod
    def hand_position(t):
        """Hand comes in from y=0.55 m to y=0.10 m over 6 s, holds 2 s, backs out, repeats every 16 s."""
        c = t % 16
        if c < 6:
            y = 0.55 - 0.45 * c / 6
        elif c < 8:
            y = 0.10
        elif c < 14:
            y = 0.10 + 0.45 * (c - 8) / 6
        else:
            y = 0.55
        return np.array([0.20, y, 0.12])

    @staticmethod
    def speed_scale(dist):
        if dist >= SLOW_AT:
            return 1.0
        if dist <= STOP_AT:
            return 0.0
        return (dist - STOP_AT) / (SLOW_AT - STOP_AT)

    def step(self):
        m, d = self.m, self.d
        d.mocap_pos[self.hand_mocap] = self.hand_position(d.time)
        mujoco.mj_forward(m, d)
        self.dist, self.fromto = min_distance(m, d, self.arm, self.hand_geom)
        self.scale = self.speed_scale(self.dist)
        self.phase += 0.6 * self.scale * m.opt.timestep     # trajectory only advances as fast as scale allows
        blend = 0.5 - 0.5 * np.cos(self.phase)              # smooth back-and-forth between the two waypoints
        d.ctrl[:5] = (1 - blend) * self.qa + blend * self.qb
        m.geom_rgba[self.hand_geom] = BLUE if self.scale == 1 else (YELLOW if self.scale > 0 else RED)
        mujoco.mj_step(m, d)

    @property
    def zone(self):
        return "NORMAL" if self.scale == 1 else ("SLOWING" if self.scale > 0 else "STOPPED")
