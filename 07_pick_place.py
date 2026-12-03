"""Step 7: pick up and drop blocks with the SO-101, driven from the keyboard.

Run on macOS:  mjpython 07_pick_place.py
Then CLICK ON THE TERMINAL WINDOW (keys are read there, not in the 3D window):

   W / S   move forward / back          A / D   move left / right
   E / Q   move up / down               Z / C   turn the gripper
   Space   open / close the gripper     R       reset        X   quit

Goal: stack the coloured blocks on the green pad.
  1. Move the red dot over a block, then Q down until the dot is in the middle of the block
     (the dot is the spot between the jaws). Optional: Z / C to square the jaws to the block.
  2. Space to close, E to lift (about 5 cm), carry it over the pad, Q down a bit, Space to drop.
The gripper always points straight down, so the arm can't go high or right next to its base.
If a move isn't possible the terminal says why. Swing around the base instead of past it.
"""
import atexit
import sys
import termios
import threading
import time
import tty

import mujoco
import mujoco.viewer
import numpy as np

from rp08_utils import SCENE, TOOL_SITE, ARM_JOINTS, ik_tool_down

# ------------------------------------------------------------------ scene: RP08 table + blocks + drop pad
spec = mujoco.MjSpec.from_file(str(SCENE))
# Stiffer contacts than MuJoCo's default, so a light block isn't squashed into the jaws
STIFF = dict(solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
BLOCKS = {"block_red": ([0.20, 0.13, 0.0125], [0.85, 0.2, 0.2, 1]),
          "block_blue": ([0.25, -0.13, 0.0125], [0.2, 0.4, 0.9, 1]),
          "block_yellow": ([0.15, 0.10, 0.0125], [0.95, 0.8, 0.2, 1])}
for name, (pos, rgba) in BLOCKS.items():
    b = spec.worldbody.add_body(name=name, pos=pos)
    b.add_freejoint()
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0125] * 3, rgba=rgba, mass=0.02,
               friction=[1.5, 0.02, 0.001], condim=4, **STIFF)
pad = spec.worldbody.add_body(name="drop_pad", pos=[0.12, -0.15, 0.0005])
pad.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.04, 0.0005], rgba=[0.2, 0.75, 0.3, 0.6],
             contype=0, conaffinity=0)
cursor = spec.worldbody.add_body(name="cursor", mocap=True, pos=[0.20, 0.0, 0.06])
cursor.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.006, 0, 0], rgba=[1, 0.1, 0.1, 0.8],
                contype=0, conaffinity=0)
# The red dot = this point between the jaws, 2 cm in from the fixed jaw (gripper body frame).
# Centre it on a block, close, and the moving jaw pushes the block against the fixed jaw.
spec.body("gripper").add_site(name="grasp_point", pos=[0.012, -0.0002, -0.0981])
# Grip pads. The jaw meshes collide as tapered convex hulls, which squeeze a block out sideways,
# so the jaws get flat grippy pads on their inner tips and the jaw meshes stop colliding.
for g in spec.geoms:
    if g.meshname in ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1"):
        g.contype = g.conaffinity = 0
PAD = dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0015, 0.007, 0.014], friction=[2.0, 0.05, 0.001],
           condim=4, group=3, rgba=[0.2, 0.2, 0.2, 1], **STIFF)
spec.body("gripper").add_geom(name="pad_fixed", pos=[-0.010, -0.0002, -0.090], **PAD)
spec.body("moving_jaw_so101_v1").add_geom(name="pad_moving", pos=[-0.00983, -0.06591, 0.019],
                                          quat=[0.70594, -0.70594, 0.04064, -0.04064], **PAD)
spec.actuator("gripper").forcerange = [-1.0, 1.0]   # gentle squeeze (about 13 N at the jaw tips)
m = spec.compile()
d = mujoco.MjData(m)

sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)     # tool axis
gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_point")   # what the red dot controls
hand = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")]
cur = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cursor")]
jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
qadr = [m.jnt_qposadr[j] for j in jids]
dadr = [m.jnt_dofadr[j] for j in jids]
lo, hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]
GRIP = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
OPEN, CLOSED = 0.6, -0.17          # gripper joint angles (rad); 0.6 opens the jaws about 6 cm
STEP = 0.005                       # cursor moves 5 mm per key press
FRAME, MAX_SPEED = 1 / 60, 2.0     # 60 fps, joints limited to 2 rad/s
TIP_SPEED = 0.12                   # the gripper travels in straight lines at up to 12 cm/s
d_ik = mujoco.MjData(m)
DOWN = np.array([0.0, 0.0, -1.0])


def ik_grasp(q, target, roll, iters=40):
    """Put the grasp point on target with the tool pointing down; wrist roll is set separately."""
    q = q.copy(); q[4] = roll
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        d_ik.qpos[qadr] = q
        mujoco.mj_kinematics(m, d_ik); mujoco.mj_comPos(m, d_ik)
        e_pos = target - d_ik.site_xpos[gid]
        ax = d_ik.site_xmat[sid].reshape(3, 3)[:, 0]
        e_rot = np.cross(ax, DOWN)
        if np.linalg.norm(e_pos) < 3e-4 and np.linalg.norm(e_rot) < 0.02:
            break
        mujoco.mj_jacSite(m, d_ik, jp, None, gid)
        mujoco.mj_jacSite(m, d_ik, np.zeros((3, m.nv)), jr, sid)
        J = np.vstack([jp[:, dadr[:4]], 0.2 * jr[:, dadr[:4]]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.r_[e_pos, 0.2 * e_rot])
        q[:4] = np.clip(q[:4] + dq, lo[:4], hi[:4])
    return q


def reachable(p, roll):
    """Can the grasp point get to p with the gripper pointing straight down?"""
    q = ik_grasp(state["q_sol"], p, roll, iters=150)
    d_ik.qpos[qadr] = q
    mujoco.mj_kinematics(m, d_ik)
    tilt = np.degrees(np.arccos(np.clip(-d_ik.site_xmat[sid].reshape(3, 3)[2, 0], -1, 1)))
    return np.linalg.norm(d_ik.site_xpos[gid] - p) < 0.002 and tilt < 8


def reset():
    mujoco.mj_resetData(m, d)
    d.mocap_pos[cur] = [0.20, 0.0, 0.06]
    d.mocap_pos[hand] = [0.0, 3.0, -1.0]          # park the "hand" from the safety demo out of the way
    q0, _ = ik_tool_down(m, d, d.mocap_pos[cur].copy(), tilt_tol_deg=10)
    q = ik_grasp(q0, d.mocap_pos[cur].copy(), 0.0, iters=200)
    d.qpos[qadr] = q
    d.ctrl[:5] = q
    d.ctrl[GRIP] = OPEN
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")]] = OPEN
    mujoco.mj_forward(m, d)
    return {"q_sol": q.copy(), "grip": OPEN, "roll": 0.0, "p_cmd": d.mocap_pos[cur].copy()}


state = reset()
BASE = d.xanchor[jids[0]][:2].copy()      # the base's turning axis
keys, running = [], [True]


# ------------------------------------------------------------------ keyboard (read from the Terminal)
def read_keys():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    atexit.register(termios.tcsetattr, fd, termios.TCSADRAIN, old)
    tty.setcbreak(fd)
    while running[0]:
        ch = sys.stdin.read(1)
        keys.append(ch.lower())


def control_step():
    """Apply queued keys, solve IK for the cursor, step physics for one frame."""
    global state
    while keys:
        k = keys.pop(0)
        move = {"w": [STEP, 0, 0], "s": [-STEP, 0, 0], "a": [0, STEP, 0], "d": [0, -STEP, 0],
                "e": [0, 0, STEP], "q": [0, 0, -STEP]}.get(k)
        if move:
            p = d.mocap_pos[cur] + move
            p[2] = max(p[2], 0.008)
            if reachable(p, state["roll"]):
                d.mocap_pos[cur] = p
            elif time.time() - state.get("warned", 0) > 1.0:
                r = np.linalg.norm(p[:2] - BASE)
                why = ("too high here, the gripper can't point down this high" if reachable(np.r_[p[:2], 0.03], state["roll"])
                       else "too close to the base" if r < 0.15 else "too far out")
                print(f"Can't go there: {why} ({r*100:.0f} cm out, {p[2]*100:.0f} cm up)")
                state["warned"] = time.time()
        elif k in "zc":
            roll = float(np.clip(state["roll"] + (0.15 if k == "z" else -0.15), lo[4], hi[4]))
            if reachable(d.mocap_pos[cur].copy(), roll):
                state["roll"] = roll
        elif k == " ":
            state["grip"] = CLOSED if state["grip"] == OPEN else OPEN
            print("Gripper", "closing" if state["grip"] == CLOSED else "opening")
        elif k == "r":
            state = reset(); print("Reset")
        elif k == "x":
            running[0] = False
    gap = d.mocap_pos[cur] - state["p_cmd"]          # glide toward the red dot in a straight line
    dist = np.linalg.norm(gap)
    if dist > 1e-9:
        state["p_cmd"] = state["p_cmd"] + gap * min(1.0, TIP_SPEED * FRAME / dist)
    q = ik_grasp(state["q_sol"], state["p_cmd"], state["roll"])
    state["q_sol"] = q
    d.ctrl[:5] += np.clip(q - d.ctrl[:5], -MAX_SPEED * FRAME, MAX_SPEED * FRAME)
    d.ctrl[GRIP] += np.clip(state["grip"] - d.ctrl[GRIP], -3 * FRAME, 3 * FRAME)
    for _ in range(max(1, int(round(FRAME / m.opt.timestep)))):
        mujoco.mj_step(m, d)
    return np.linalg.norm(d.site_xpos[gid] - d.mocap_pos[cur])


if __name__ == "__main__":
    threading.Thread(target=read_keys, daemon=True).start()
    print(__doc__.split("Then ")[1])
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running() and running[0]:
            t0 = time.time()
            control_step()
            viewer.sync()
            time.sleep(max(0.0, FRAME - (time.time() - t0)))
    running[0] = False
