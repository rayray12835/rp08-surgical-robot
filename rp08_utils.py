"""Shared helpers for the RP08 SO-101 simulation."""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "SO-ARM100" / "Simulation" / "SO101"
SCENE = MODEL_DIR / "rp08_scene.xml"

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TOOL_SITE = "gripperframe"  # point between the gripper jaws; its local x-axis points out of the gripper


def load(scene=SCENE):
    if not Path(scene).exists():
        raise FileNotFoundError(
            f"{scene} not found. Copy rp08_scene.xml into {MODEL_DIR} (see README step 3)."
        )
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    return m, d


def arm_geoms(m):
    """Collision geoms that belong to the robot (used for distance checks)."""
    return [
        g for g in range(m.ngeom)
        if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_bodyid[g] != 0
    ]


def min_distance(m, d, geoms_a, geom_b, distmax=1.0):
    """Smallest distance (m) between any geom in geoms_a and geom_b, plus the closest-point segment."""
    best, best_ft = distmax, np.zeros(6)
    ft = np.zeros(6)
    for g in geoms_a:
        dist = mujoco.mj_geomDistance(m, d, g, geom_b, distmax, ft)
        if dist < best:
            best, best_ft = dist, ft.copy()
    return best, best_ft


def ik_tool_down(m, d, target, tilt_tol_deg=15, iters=500, tol=1e-3, damping=1e-3):
    """Damped least-squares IK: put the tool tip at `target` (m) with the tool pointing down.

    The tool may lean up to `tilt_tol_deg` from vertical: the SO-101 wrist sits near its joint
    limit when the tool is exactly vertical, so demanding perfect vertical costs position accuracy.
    Works on a scratch copy of d and returns the 5 arm joint angles (rad) and the final position error (m).
    """
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ARM_JOINTS]
    dofs = [m.jnt_dofadr[j] for j in jids]
    qadr = [m.jnt_qposadr[j] for j in jids]
    down = np.array([0.0, 0.0, -1.0])
    cos_tol = np.cos(np.deg2rad(tilt_tol_deg))
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, d2)
        mujoco.mj_comPos(m, d2)
        pos = d2.site_xpos[sid]
        x_axis = d2.site_xmat[sid].reshape(3, 3)[:, 0]
        e_pos = target - pos
        e_rot = np.cross(x_axis, down) if x_axis @ down < cos_tol else np.zeros(3)
        if np.linalg.norm(e_pos) < tol and not e_rot.any():
            break
        mujoco.mj_jacSite(m, d2, jacp, jacr, sid)
        J = np.vstack([jacp[:, dofs], 0.3 * jacr[:, dofs]])
        err = np.concatenate([e_pos, 0.3 * e_rot])
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err)
        for k, (a, j) in enumerate(zip(qadr, jids)):
            lo, hi = m.jnt_range[j]
            d2.qpos[a] = np.clip(d2.qpos[a] + dq[k], lo, hi)
    mujoco.mj_kinematics(m, d2)
    return np.array([d2.qpos[a] for a in qadr]), float(np.linalg.norm(target - d2.site_xpos[sid]))
