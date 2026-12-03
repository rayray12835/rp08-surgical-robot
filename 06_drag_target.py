"""Step 6: drive the SO-101 yourself. Drag the red ball and the tool tip follows it.

Run on macOS:  mjpython 06_drag_target.py

In the window:
  - double-click the red ball to select it
  - Ctrl + right-drag: move it up/down and left/right on screen
  - Ctrl + Shift + right-drag: slide it along the table (horizontal plane)
  - press D to toggle "tool points down" (on by default) vs "tip position only"
  - press Space to pause, close the window to quit
The terminal shows a live status line: moving / reached / can't reach.

Change from the last version: "tool points down" mode now uses the exact IK (rp08_ik.py)
instead of the iterative one. Same ball position -> same answer every time, no getting
stuck, and "can't reach" now means the ball really is out of reach. When it is, the old
iterative IK is still used to lean the arm as close as it can get.
"""
import time

import mujoco
import mujoco.viewer
import numpy as np

from rp08_ik import ExactIK
from rp08_utils import SCENE, TOOL_SITE, ARM_JOINTS, ik_tool_down

# Load the RP08 scene and add a draggable target ball (a mocap body)
spec = mujoco.MjSpec.from_file(str(SCENE))
ball = spec.worldbody.add_body(name="target", mocap=True, pos=[0.24, 0.0, 0.10])
ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0], rgba=[1, 0.2, 0.2, 0.7],
              contype=0, conaffinity=0)
m = spec.compile()
d = mujoco.MjData(m)

sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)
mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")]
jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
qadr = [m.jnt_qposadr[j] for j in jids]
dadr = [m.jnt_dofadr[j] for j in jids]
lo, hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]

ik = ExactIK(m)   # measures the arm from the model once, then solves with geometry

# Start in a ready pose above the phantom
start, _ = ik.solve_tool_down(d.mocap_pos[mocap].copy())
d.qpos[qadr] = start
d.ctrl[:5] = start
mujoco.mj_forward(m, d)

state = {"down": True, "q_sol": start.copy()}
d_ik = mujoco.MjData(m)   # scratch copy for the iterative IK, so it never disturbs the real sim


def ik_tip_only(q0, target, iters=200):
    """Move the tip to target from q0 with the smallest joint change; ignore where the tool points."""
    q = q0.copy()
    jp = np.zeros((3, m.nv))
    for _ in range(iters):
        d_ik.qpos[qadr] = q
        mujoco.mj_kinematics(m, d_ik); mujoco.mj_comPos(m, d_ik)
        e = target - d_ik.site_xpos[sid]
        if np.linalg.norm(e) < 5e-4:
            break
        mujoco.mj_jacSite(m, d_ik, jp, None, sid)
        Jq = jp[:, dadr]
        q = np.clip(q + Jq.T @ np.linalg.solve(Jq @ Jq.T + 1e-4 * np.eye(3), e), lo, hi)
    return q


def on_key(keycode):
    if chr(keycode) in "Dd":
        state["down"] = not state["down"]
        print("\nMode:", "tool points down" if state["down"] else "tip position only (tool can tilt)")


FRAME = 1 / 60
MAX_SPEED = 2.0   # rad/s per joint (about 115 deg/s)
steps_per_frame = max(1, int(round(FRAME / m.opt.timestep)))
print("Double-click the red ball, then Ctrl + right-drag it (add Shift to slide it along the table). Press D to switch modes.")

with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
    while viewer.is_running():
        t0 = time.time()
        target = d.mocap_pos[mocap].copy()
        if state["down"]:
            # Exact IK: tool straight down if possible, leaning up to 15 deg if needed.
            # q_prev = last answer, so when two arm shapes both work it keeps the one it already has.
            q, pitch = ik.solve_tool_down(target, tilt_tol_deg=15, q_prev=state["q_sol"])
            if q is None:
                # Truly out of reach: let the iterative IK lean the arm as close as it can.
                d_ik.qpos[qadr] = state["q_sol"]
                q, _ = ik_tool_down(m, d_ik, target, tilt_tol_deg=15, iters=40)
        else:
            q = ik_tip_only(state["q_sol"], target)
        state["q_sol"] = q

        # move at most MAX_SPEED rad/s per joint so the arm glides instead of jumping
        scale = 0.3       # speed_scale: this is the number Muniba's safety rule will set (1.0 / 0.3 / 0.0)
        step = scale * np.clip(q - d.ctrl[:5], -MAX_SPEED * FRAME, MAX_SPEED * FRAME)
        d.ctrl[:5] = d.ctrl[:5] + step               # position servos chase this setpoint
        for _ in range(steps_per_frame):
            mujoco.mj_step(m, d)
        viewer.sync()

        miss = np.linalg.norm(d.site_xpos[sid] - target)
        if np.abs(step).max() > 0.0001:
            status = "moving"
        elif miss <= 0.01:
            status = "reached"
        else:
            status = "can't reach"

        out = np.linalg.norm(target[:2] - ik.pan_xy) * 100   # distance from the pan axis
        up = target[2] * 100
        print(f"\r{status:12s} miss {miss*100:5.1f} cm | ball {out:4.0f} cm out, {up:4.0f} cm up   ", end="", flush=True)
        time.sleep(max(0.0, FRAME - (time.time() - t0)))
