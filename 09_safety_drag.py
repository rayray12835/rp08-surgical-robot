"""Step 9: drag-the-ball (step 6) with the collision layer switched on.

Run on macOS:  mjpython 09_safety_drag.py           (window)
               python 09_safety_drag.py --headless  (no window: scripted test, prints a log)

What you'll see:
  - The tool follows the red ball like in step 6 (exact IK, tool pointing down).
  - The blue capsule is a staff member's hand/forearm. It walks in toward the arm, waits, and
    backs out, on a 16 s loop. It turns YELLOW when the arm slows for it and RED when the arm
    stops. Press H to freeze/unfreeze the hand where it is.
  - The phantom block works the same way for the arm's links (the gripper is allowed to touch it,
    that's its job). Drag the ball down INTO the phantom block: the wrist comes within 5 cm and
    the phantom turns yellow.
  - The terminal shows: mode, which obstacle is responsible, the gap, and the speed scale.

The speed_scale that used to be hard-coded (scale = 0.3) now comes from the safety layer.
"""
import sys
import time

import mujoco
import numpy as np

from rp08_ik import ExactIK
from rp08_safety import SafetyMonitor
from rp08_utils import SCENE, TOOL_SITE, ARM_JOINTS, ik_tool_down

HEADLESS = "--headless" in sys.argv

spec = mujoco.MjSpec.from_file(str(SCENE))
ball = spec.worldbody.add_body(name="target", mocap=True, pos=[0.24, 0.0, 0.12])
ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0], rgba=[1, 0.2, 0.2, 0.7],
              contype=0, conaffinity=0)
m = spec.compile()
d = mujoco.MjData(m)

sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)
target_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target")]
hand_mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")]
hand_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "hand")
phantom_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "phantom")
jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
qadr = [m.jnt_qposadr[j] for j in jids]

ik = ExactIK(m)
safety = SafetyMonitor(m, obstacles=[
    ("hand", "person", []),
    ("phantom", "static", ["gripper", "moving_jaw_so101_v1"]),
], arm_qpos_adr=qadr)

start, _ = ik.solve_tool_down(d.mocap_pos[target_mocap].copy())
d.qpos[qadr] = start
d.ctrl[:5] = start
mujoco.mj_forward(m, d)
d_ik = mujoco.MjData(m)
state = {"q_sol": start.copy(), "hand_frozen": False, "hand_t": 0.0}

COLORS = {"NORMAL": [0.2, 0.6, 1, 0.8], "SLOW": [1, 0.8, 0.1, 0.9], "STOP": [1, 0.1, 0.1, 0.9]}
PHANTOM_RGBA = m.geom_rgba[phantom_geom].copy()


def hand_position(t):
    """Hand comes in from the side over 6 s, holds 2 s, backs out over 6 s, waits 2 s.
    It stops about 10 cm short of the arm: a stopped arm can't dodge a hand that keeps coming
    (that needs an evasive move, a later step)."""
    c = t % 16
    far, near = 0.95, 0.30
    if c < 6:
        y = far - (far - near) * c / 6
    elif c < 8:
        y = near
    elif c < 14:
        y = near + (far - near) * (c - 8) / 6
    else:
        y = far
    return np.array([0.22, y, 0.14])


def on_key(keycode):
    if chr(keycode) in "Hh":
        state["hand_frozen"] = not state["hand_frozen"]
        print("\nHand", "frozen" if state["hand_frozen"] else "moving")


FRAME = 1 / 60
MAX_SPEED = 2.0   # rad/s per joint at full speed (speed_scale = 1.0)
steps_per_frame = max(1, int(round(FRAME / m.opt.timestep)))


def control_step():
    """One frame: IK -> proposed step -> safety scale -> apply -> simulate."""
    if not state["hand_frozen"]:
        state["hand_t"] += FRAME
    d.mocap_pos[hand_mocap] = hand_position(state["hand_t"])
    mujoco.mj_kinematics(m, d)                  # update geom positions so distances use this frame's hand

    target = d.mocap_pos[target_mocap].copy()
    q, _ = ik.solve_tool_down(target, q_prev=state["q_sol"])
    if q is None:
        d_ik.qpos[qadr] = state["q_sol"]
        q, _ = ik_tool_down(m, d_ik, target, iters=40)
    state["q_sol"] = q

    proposed = np.clip(q - d.ctrl[:5], -MAX_SPEED * FRAME, MAX_SPEED * FRAME)
    scale = safety.update(d, proposed)          # <- the collision layer decides how fast we may go
    d.ctrl[:5] = d.ctrl[:5] + scale * proposed
    for _ in range(steps_per_frame):
        mujoco.mj_step(m, d)

    hand, phantom = safety.items
    m.geom_rgba[hand_geom] = COLORS[hand["mode"]]
    m.geom_rgba[phantom_geom] = PHANTOM_RGBA if phantom["mode"] == "NORMAL" else COLORS[phantom["mode"]]
    return target, scale


def status_line(target, scale):
    w = safety.worst()
    miss = np.linalg.norm(d.site_xpos[sid] - target)
    return (f"{w['mode']:6s} ({w['name']:7s} {w['dist']*100:5.1f} cm)  speed x{scale:.1f}  "
            f"| tool miss {miss*100:4.1f} cm")


if HEADLESS:
    # Scripted test: ball parked over the phantom, hand runs one full loop, then the ball is
    # pushed down into the phantom so the wrist link (not the gripper) gets close to it.
    print("  t(s)  hand y | hand: mode  gap(cm) | phantom: mode  gap(cm) | speed")
    last = None
    for i in range(int(17 / FRAME)):
        if i == int(13 / FRAME):
            d.mocap_pos[target_mocap] = [0.22, -0.02, 0.0]     # pushed down into the phantom block
        target, scale = control_step()
        hand, phantom = safety.items
        key = (hand["mode"], phantom["mode"], round(scale, 1))
        if key != last or i % int(1 / FRAME) == 0:
            print(f"  {i*FRAME:5.2f}  {d.mocap_pos[hand_mocap][1]:.2f}  | {hand['mode']:6s} {hand['dist']*100:6.1f}  "
                  f"| {phantom['mode']:6s}   {phantom['dist']*100:6.1f}   | x{scale:.1f}")
            last = key
    sys.exit()

import mujoco.viewer  # noqa: E402  (only needed for the window)

print("Double-click the red ball, Ctrl + right-drag to move it. Press H to freeze/unfreeze the hand.")
with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
    while viewer.is_running():
        t0 = time.time()
        target, scale = control_step()
        viewer.sync()
        print("\r" + status_line(target, scale) + "   ", end="", flush=True)
        time.sleep(max(0.0, FRAME - (time.time() - t0)))
