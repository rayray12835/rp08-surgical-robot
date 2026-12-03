"""Collision layer for the SO-101: distance in -> NORMAL / SLOW / STOP -> speed_scale out.

Two halves, matching the interface agreed with Muniba:

  SafetyMonitor  (Razan / Student B)  measures, every frame, how close the arm is to each
                 obstacle, and whether the motion it is about to make would bring it closer
                 or take it away. Pure geometry from MuJoCo.
  SafetyRule     (Muniba / Student A) turns one distance into a mode and a speed scale.
                 The class below is a STAND-IN that follows the agreed spec so everything can
                 be tested now. Muniba's version replaces it: same inputs, same outputs.

Agreed interface (units: metres internally, cm only for printing)
  in : distance_m (closest arm-to-obstacle gap), moving_away (bool: does the next step
       increase that gap?)
  out: mode in {"NORMAL", "SLOW", "STOP"}, speed_scale in {1.0, 0.3, 0.0}

Two rules from the spec that are easy to miss:
  * Hysteresis: a zone is entered at one distance and left at a slightly larger one
    (e.g. STOP below 2 cm, but only released above 3 cm). Without it, an arm sitting right on
    the line flickers between SLOW and STOP every frame.
  * Moving-away: in STOP, a motion that INCREASES the gap is still allowed (at SLOW speed).
    Without it the arm can freeze forever next to an obstacle, because every move, including
    the one that would back it out, is blocked.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from rp08_utils import arm_geoms

SPEED = {"NORMAL": 1.0, "SLOW": 0.3, "STOP": 0.0}


@dataclass(frozen=True)
class Zones:
    """Distances in metres. *_enter: go into the zone below this. *_exit: leave it above this."""
    slow_enter: float
    slow_exit: float
    stop_enter: float
    stop_exit: float


# Static objects (phantom, tray, light stand): agreed numbers.
STATIC = Zones(slow_enter=0.05, slow_exit=0.06, stop_enter=0.02, stop_exit=0.03)
# People: STOP ~30 cm comes from 1.6 m/s x (camera 0.033 + processing 0.05 + arm stop 0.1 s)
# plus the arm's stopping distance. SLOW and the exit margins are PLACEHOLDERS for Muniba.
PERSON = Zones(slow_enter=0.50, slow_exit=0.55, stop_enter=0.30, stop_exit=0.33)


class SafetyRule:
    """STAND-IN for Muniba's rule. One instance per obstacle, because each keeps its own state."""

    def __init__(self, zones: Zones):
        self.z = zones
        self.mode = "NORMAL"

    def update(self, distance_m: float, moving_away: bool):
        z, mode = self.z, self.mode
        if distance_m < z.stop_enter or (mode == "STOP" and distance_m <= z.stop_exit):
            mode = "STOP"
        elif distance_m < z.slow_enter or (mode in ("SLOW", "STOP") and distance_m <= z.slow_exit):
            mode = "SLOW"
        else:
            mode = "NORMAL"
        self.mode = mode
        scale = SPEED[mode]
        if mode == "STOP" and moving_away:
            scale = SPEED["SLOW"]     # backing away is allowed, slowly
        return mode, scale


class SafetyMonitor:
    """Measures arm-to-obstacle distances and combines every obstacle's rule into one speed scale.

    obstacles: list of (geom_name, kind, ignore_bodies). kind is "person" or "static".
    ignore_bodies: arm bodies that are ALLOWED to get close to this obstacle. Example: the
    gripper has to touch the phantom to do its job, so it is ignored for the phantom.
    """

    def __init__(self, m, obstacles, arm_qpos_adr):
        self.m = m
        self.qadr = list(arm_qpos_adr)
        self.d_pred = mujoco.MjData(m)        # scratch copy for "where would the arm be after this step"
        all_arm = arm_geoms(m)
        self.items = []
        for name, kind, ignore in obstacles:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            skip = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ignore}
            geoms = [g for g in all_arm if m.geom_bodyid[g] not in skip]
            rule = SafetyRule(PERSON if kind == "person" else STATIC)
            self.items.append({"name": name, "kind": kind, "gid": gid, "arm": geoms, "rule": rule,
                               "dist": 1.0, "mode": "NORMAL", "fromto": np.zeros(6)})

    def _gap(self, d, item, distmax=1.0):
        best, best_ft, ft = distmax, np.zeros(6), np.zeros(6)
        for g in item["arm"]:
            dist = mujoco.mj_geomDistance(self.m, d, g, item["gid"], distmax, ft)
            if dist < best:
                best, best_ft = dist, ft.copy()
        return best, best_ft

    def update(self, d, proposed_step):
        """d: live sim data (arm where it is now). proposed_step: the joint change the controller
        wants to make this frame, before any scaling. Returns the speed scale to apply (0..1)."""
        self.d_pred.qpos[:] = d.qpos
        self.d_pred.mocap_pos[:] = d.mocap_pos
        self.d_pred.qpos[self.qadr] += proposed_step
        mujoco.mj_kinematics(self.m, self.d_pred)
        scale = 1.0
        for it in self.items:
            it["dist"], it["fromto"] = self._gap(d, it)
            next_dist, _ = self._gap(self.d_pred, it)
            moving_away = next_dist > it["dist"] + 5e-5   # gap must grow by > 0.05 mm to count
            it["mode"], s = it["rule"].update(it["dist"], moving_away)
            scale = min(scale, s)      # the most cautious obstacle wins
        return scale

    def worst(self):
        """The obstacle currently forcing the lowest speed (for the status line)."""
        order = {"STOP": 0, "SLOW": 1, "NORMAL": 2}
        return min(self.items, key=lambda it: (order[it["mode"]], it["dist"]))
