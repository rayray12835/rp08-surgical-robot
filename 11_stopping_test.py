"""Step 11: how fast does the arm stop? (simulation)

Run:  python 11_stopping_test.py        (no window, prints results, takes about a minute)

What it does
------------
1. Top speed: for many arm poses, works out how fast the tool tip can move if every joint
   runs at the speed cap in our controller (2 rad/s). Reported for the poses over the
   phantom and for anywhere the arm can reach.
2. Stopping: swings the arm across the front of the table (tool pointing down), then at
   some moment sets the speed scale to 0, exactly what our safety layer does for STOP.
   It measures how fast the tip was moving at that moment, how far it keeps going, and how
   long until it is still (tip slower than 2 mm/s). Done at full speed and at SLOW (x0.3),
   stopping at different points of the swing, and the worst case of each is reported.

These are the robot numbers for the separation distance (separation_distance.py):
  V_R_FULL, V_R_SLOW   (robot speed)
  T_S_FULL, S_S_FULL   (stopping time and distance from full speed)
  T_S_SLOW, S_S_SLOW   (stopping time and distance from SLOW)
They come from the simulated motors, so they get replaced by measurements on the real arm.
"""
import itertools

import mujoco
import numpy as np

from rp08_ik import ExactIK
from rp08_utils import load, ARM_JOINTS, TOOL_SITE

m, d = load()
ik = ExactIK(m)
sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)
jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
qadr = [m.jnt_qposadr[j] for j in jids]
dadr = [m.jnt_dofadr[j] for j in jids]

MAX_SPEED = 2.0                 # rad/s per joint, the cap our controller uses (same as 09)
FRAME = 1 / 60                  # control loop period, 60 Hz
steps_per_frame = max(1, int(round(FRAME / m.opt.timestep)))


def tip_jacobian():
    """3 x 5 matrix: how fast the tip moves (m/s) per rad/s of each arm joint, at the current pose."""
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    jp = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jp, None, sid)
    return jp[:, dadr]


def max_tip_speed(q):
    """Fastest the tip can go with every joint at +/- MAX_SPEED (worst sign combination)."""
    d.qpos[:] = 0
    d.qpos[qadr] = q
    J = tip_jacobian()
    return max(np.linalg.norm(J @ (np.array(s) * MAX_SPEED))
               for s in itertools.product((-1, 1), repeat=5))


def tip_speed():
    return np.linalg.norm(tip_jacobian() @ d.qvel[dadr])


# ---------------- 1. top speed ----------------
rng = np.random.default_rng(1)
anywhere = [max_tip_speed(rng.uniform(ik.lo, ik.hi)) for _ in range(2000)]
over_phantom = []
for out in np.linspace(0.15, 0.24, 6):            # the phantom area, tool pointing down
    for side in np.linspace(-0.06, 0.06, 5):
        for up in (0.0, 0.03, 0.06):
            q, _ = ik.solve_tool_down(np.array([ik.pan_xy[0] + out, side, up]))
            if q is not None:
                over_phantom.append(max_tip_speed(q))
v_full = max(over_phantom)
print("1) Top tool tip speed (all joints at the 2 rad/s cap)")
print(f"   over the phantom: {v_full:.2f} m/s at full speed, {0.3 * v_full:.2f} m/s at SLOW")
print(f"   anywhere in reach: {max(anywhere):.2f} m/s at full speed, {0.3 * max(anywhere):.2f} m/s at SLOW\n")

# ---------------- 2. stopping ----------------
swings = []
for out in (0.14, 0.20, 0.26):
    for up in (0.02, 0.08):
        a = ik.solve_tool_down(np.array([ik.pan_xy[0] + out * np.cos(-1.2), out * np.sin(-1.2), up]))[0]
        b = ik.solve_tool_down(np.array([ik.pan_xy[0] + out * np.cos(1.2), out * np.sin(1.2), up]))[0]
        if a is not None and b is not None:
            swings.append((a, b))

results = {}
for scale in (1.0, 0.3):
    rows = []
    for a, b in swings:
        for when in (0.3, 0.5, 0.7):                    # stop 30%, 50% or 70% of the way through
            mujoco.mj_resetData(m, d)
            d.qpos[qadr] = a
            d.ctrl[:5] = a
            mujoco.mj_forward(m, d)
            for _ in range(30 * steps_per_frame):       # settle at the start
                mujoco.mj_step(m, d)
            frames = int(np.abs(b - a).max() / (MAX_SPEED * scale * FRAME) * when)
            for _ in range(frames):                     # same controller as 09: capped steps x scale
                d.ctrl[:5] += scale * np.clip(b - d.ctrl[:5], -MAX_SPEED * FRAME, MAX_SPEED * FRAME)
                for _ in range(steps_per_frame):
                    mujoco.mj_step(m, d)
            # STOP: speed scale 0 means the setpoint stops moving. Measure what the arm does.
            mujoco.mj_forward(m, d)
            v0, p0, t0 = tip_speed(), d.site_xpos[sid].copy(), d.time
            travel, t_stop = 0.0, None
            for _ in range(int(1.0 / m.opt.timestep)):
                mujoco.mj_step(m, d)
                travel = max(travel, np.linalg.norm(d.site_xpos[sid] - p0))
                if t_stop is None and tip_speed() < 0.002:
                    t_stop = d.time - t0
            rows.append((v0, travel, t_stop if t_stop is not None else np.nan))
    r = np.array(rows)
    results[scale] = (np.nanmax(r[:, 2]), r[:, 1].max())
    label = "full speed" if scale == 1.0 else "SLOW (x0.3)"
    print(f"2) Stopping from {label}, {len(rows)} trials")
    print(f"   tip speed when STOP was triggered: {r[:, 0].min():.2f} to {r[:, 0].max():.2f} m/s")
    print(f"   worst stopping time:     {np.nanmax(r[:, 2]) * 1000:.0f} ms")
    print(f"   worst stopping distance: {r[:, 1].max() * 1000:.1f} mm\n")

print("Copy into separation_distance.py:")
print(f"   V_R_FULL = {v_full:.2f}")
print(f"   V_R_SLOW = {0.3 * v_full:.2f}")
print(f"   T_S_FULL, S_S_FULL = {results[1.0][0]:.3f}, {results[1.0][1]:.4f}")
print(f"   T_S_SLOW, S_S_SLOW = {results[0.3][0]:.3f}, {results[0.3][1]:.4f}")
