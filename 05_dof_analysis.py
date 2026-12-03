"""Step 5: what can the SO-101's joints actually do?

Run:  python 05_dof_analysis.py           printed analysis + so101_workspace.png
      mjpython 05_dof_analysis.py --view  live demo: tool tip held still while the elbow moves

Tool = a straight probe mounted on the wrist-roll axis, tip level with the gripper tip.
"""
import sys
import time

import mujoco
import numpy as np

from rp08_utils import load, ARM_JOINTS, TOOL_SITE

m, d = load()
sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)
J = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
qadr = np.array([m.jnt_qposadr[j] for j in J])
dadr = np.array([m.jnt_dofadr[j] for j in J])
lo, hi = m.jnt_range[J, 0], m.jnt_range[J, 1]
ROLL = ARM_JOINTS.index("wrist_roll")
UP = np.array([0.0, 0.0, 1.0])
rng = np.random.default_rng(0)


RJ = J[ROLL]
RBODY = m.jnt_bodyid[RJ]
d.qpos[:] = 0; mujoco.mj_kinematics(m, d)
# Probe mounted on the wrist-roll axis, tip level with the gripper tip (about 9.8 cm out)
TOOL_LEN = float((d.site_xpos[sid] - d.xanchor[RJ]) @ -d.xaxis[RJ])


def fk(q):
    d.qpos[:] = 0
    d.qpos[qadr] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    ax = -d.xaxis[RJ] / np.linalg.norm(d.xaxis[RJ])
    return d.xanchor[RJ] + ax * TOOL_LEN, ax


def jacobians(q):
    """Position Jacobian (3x5), rotation Jacobian (3x5) and tool-axis Jacobian (3x5) at q."""
    tip, ax = fk(q)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jp, jr, tip, RBODY)
    jp, jr = jp[:, dadr], jr[:, dadr]
    jax = np.cross(jr.T, ax).T          # d(axis)/dq = omega x axis
    return jp, jr, jax, tip, ax


def rank(A, tol=1e-4):
    s = np.linalg.svd(A, compute_uv=False)
    return int((s > tol * max(s[0], 1e-12)).sum())


READY = np.array([0.0, -0.7, 0.3, 0.8, 0.0])

# ---------------------------------------------------------------- 1. joints
print("\n1) JOINTS (5 arm joints + gripper)")
fk(READY)
kinds = []
for n, j in zip(ARM_JOINTS, J):
    a = d.xaxis[j]
    if abs(a @ UP) > 0.9:
        kind = "yaw: turns the whole arm about vertical"
    elif n == "wrist_roll":
        kind = "roll: spins the tool about its own axis"
    else:
        kind = "pitch: tilts up/down in the arm's vertical plane"
    kinds.append(kind)
    print(f"   {n:14s} range {np.degrees(m.jnt_range[j][0]):6.0f}° to {np.degrees(m.jnt_range[j][1]):4.0f}°   {kind}")

anchors = [d.xanchor[j].copy() for j in J] + [fk(READY)[0]]
names = ["pan", "shoulder", "elbow", "wrist", "roll", "tool tip"]
print("\n   Link lengths (axis to axis):")
for i in range(1, 6):
    print(f"   {names[i-1]:>8s} → {names[i]:<8s} {np.linalg.norm(anchors[i] - anchors[i-1]) * 100:5.1f} cm")

# ---------------------------------------------------------------- 2. what the 5 joints can control
print("\n2) WHAT 5 JOINTS CAN CONTROL (checked at 2000 random poses)")
r6, r_drill, roll_col, plane_err = [], [], [], []
for q in rng.uniform(lo, hi, size=(2000, 5)):
    jp, jr, jax, tip, ax = jacobians(q)
    r6.append(rank(np.vstack([jp, jr])))
    r_drill.append(rank(np.vstack([jp, jax])))
    roll_col.append(np.linalg.norm(np.r_[jp[:, ROLL], jax[:, ROLL]]))
    # the arm's vertical plane contains the pan axis; its normal is horizontal, sideways to the arm
    normal = d.xaxis[J[1]] / np.linalg.norm(d.xaxis[J[1]])   # shoulder pitch axis = sideways to the arm
    plane_err.append(np.degrees(np.arcsin(min(1.0, abs(ax @ normal)))))
print(f"   Full pose (3 position + 3 rotation): rank {max(r6)} of 6 → one orientation is always out of reach")
print(f"   Drill task (tip position + where the tool points, 5 numbers): rank {max(r_drill)} of 5 → one of the 5 can't be set freely")
print(f"   Wrist roll's effect on that task: {max(roll_col):.1e} → zero: it only spins the tool, so 4 joints do all the work")
print(f"   Tool axis vs the arm's vertical plane: max {max(plane_err):.2f}° out of plane")
print("   → the tool can only point within the vertical plane through the base; it can't aim sideways")

# ---------------------------------------------------------------- 3. self-motion (spare DOF)
print("\n3) SPARE MOTION: can the elbow move while the tool tip stays still?")


def nonroll_null(A):
    """Null space of A with the pure wrist-roll direction removed."""
    _, s, vt = np.linalg.svd(A)
    r = int((s > 1e-4 * s[0]).sum())
    N = vt[r:].T
    if N.shape[1] == 0:
        return N
    e = np.zeros(5); e[ROLL] = 1
    N = N - np.outer(e, e @ N)
    u, s2, _ = np.linalg.svd(N, full_matrices=False)
    return u[:, s2 > 1e-6]


def ik_tip(q, tip0, iters=30):
    for _ in range(iters):
        tip, _ = fk(q)
        e = tip0 - tip
        if np.linalg.norm(e) < 1e-6:
            break
        jp, *_ = jacobians(q)
        q = q + jp.T @ np.linalg.solve(jp @ jp.T + 1e-9 * np.eye(3), e)
    return q


def walk_tip_fixed(q0, sign=1, step=0.01, n=300):
    """Move along the spare direction while holding the tip still. Returns the path."""
    tip0, ax0 = fk(q0)
    path, q, v_prev = [q0.copy()], q0.copy(), None
    for _ in range(n):
        jp, *_ = jacobians(q)
        N = nonroll_null(jp)
        if N.shape[1] == 0:
            break
        v = N[:, 0] / np.linalg.norm(N[:, 0])
        if v_prev is None:
            v = sign * v
        elif v @ v_prev < 0:
            v = -v
        v_prev = v
        qn = ik_tip(q + step * v, tip0)
        if np.any(qn < lo) or np.any(qn > hi):
            break
        q = qn
        path.append(q.copy())
    return path


q_work = np.array([0.0, 0.0, -0.3, 1.5, 0.0])      # tool roughly down over the phantom
tip0, ax0 = fk(q_work)
elbow = J[ARM_JOINTS.index("elbow_flex")]
fk(q_work); e0 = d.xanchor[elbow].copy()
best = (0, 0)
for sgn in (1, -1):
    for q in walk_tip_fixed(q_work, sgn):
        tip, ax = fk(q)
        de = np.linalg.norm(d.xanchor[elbow] - e0)
        if de > best[0]:
            best = (de, np.degrees(np.arccos(np.clip(ax @ ax0, -1, 1))))
jp, jr, jax, *_ = jacobians(q_work)
print(f"   Tip only (3 numbers):            {len(nonroll_null(jp).T)} spare direction besides spinning the tool")
print(f"     → elbow can move up to {best[0]*100:.1f} cm with the tip fixed, but the tool tilts {best[1]:.0f}° doing it")
print(f"   Tip + tool direction (5 numbers): {len(nonroll_null(np.vstack([jp, jax])).T)} spare directions")
print("     → once the tool's aim is fixed, the arm has exactly one posture: no elbow-only escape move")

# ---------------------------------------------------------------- 4. workspace picture
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pan0 = d.xanchor[J[0]].copy()
    pts, down = [], []
    for q in rng.uniform(lo, hi, size=(60000, 5)):
        q[0] = 0.0
        tip, ax = fk(q)
        if tip[2] < -0.005:
            continue
        pts.append(((tip[0] - pan0[0]) * 100, tip[2] * 100))
        down.append(-(ax @ UP) > np.cos(np.radians(20)))
    pts, down = np.array(pts), np.array(down)
    fig, axp = plt.subplots(figsize=(7.5, 5))
    axp.scatter(*pts[~down].T, s=1, c="#c7cdd4", label="reachable tip positions")
    axp.scatter(*pts[down].T, s=2, c="#1d5fd1", label="tool within 20° of straight down")
    axp.add_patch(plt.Rectangle(((0.24 - 0.05 - pan0[0]) * 100, 0), 10, 6, color="#e8c9a0", alpha=0.9, label="phantom block"))
    axp.axhline(0, color="#555", lw=1)
    axp.set_xlabel("distance in front of the pan axis (cm)")
    axp.set_ylabel("height above table (cm)")
    axp.set_title("SO-101 side view: where the tool tip can go")
    axp.set_aspect("equal"); axp.legend(loc="upper right", fontsize=8, markerscale=6)
    fig.tight_layout(); fig.savefig("so101_workspace.png", dpi=150)
    print("\n4) Saved so101_workspace.png (side view of the reachable workspace)")
except ImportError:
    print("\n4) Skipped the workspace picture: run `pip install matplotlib` to get so101_workspace.png")

# ---------------------------------------------------------------- 5. live demo
if "--view" in sys.argv:
    import mujoco.viewer
    path = walk_tip_fixed(q_work, -1)[::-1] + walk_tip_fixed(q_work, 1)
    path = path + path[::-1]
    print("\nLive demo: the red dot is the tool tip target. Watch the elbow move and the tool tilt.")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        i = 0
        while viewer.is_running():
            d.qpos[:] = 0; d.qpos[qadr] = path[i % len(path)]
            mujoco.mj_forward(m, d)
            viewer.user_scn.ngeom = 0
            mujoco.mjv_initGeom(viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.008, 0, 0]),
                                tip0, np.eye(3).flatten(), np.array([1, 0.1, 0.1, 1], dtype=np.float32))
            viewer.user_scn.ngeom = 1
            viewer.sync()
            i += 1
            time.sleep(0.03)
