"""Step 2: measure how far the SO-101 can reach with the tool pointing down.

This sets where the spine phantom can go. Run: python 02_reach_check.py
"""
import mujoco
import numpy as np

from rp08_utils import load, TOOL_SITE

TILT_DEG = 20          # tool counts as "pointing down" within this angle of vertical
TIP_Z = (0.03, 0.08)   # tip height band (m) = roughly the top of the phantom
N = 300_000

m, d = load()
sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)
pan_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "shoulder")
mujoco.mj_kinematics(m, d)
pan_xy = d.xpos[pan_body][:2].copy()  # the arm rotates about this point, not the base origin

rng = np.random.default_rng(0)
lo, hi = m.jnt_range[:4, 0], m.jnt_range[:4, 1]
radii, heights = [], []
for q in rng.uniform(lo, hi, size=(N, 4)):
    d.qpos[:4] = q
    d.qpos[4:] = 0
    mujoco.mj_kinematics(m, d)
    tip = d.site_xpos[sid]
    tool_axis = d.site_xmat[sid].reshape(3, 3)[:, 0]
    if -tool_axis[2] > np.cos(np.deg2rad(TILT_DEG)) and TIP_Z[0] <= tip[2] <= TIP_Z[1]:
        radii.append(np.hypot(*(tip[:2] - pan_xy)))
        heights.append(tip[2])

r = np.array(radii) * 100
print(f"Tool within {TILT_DEG} deg of vertical, tip {TIP_Z[0]*100:.0f}-{TIP_Z[1]*100:.0f} cm above the table")
print(f"  samples found:      {len(r)}")
print(f"  max reach:          {r.max():.1f} cm from the shoulder pan axis")
print(f"  reliable reach:     {np.percentile(r, 95):.1f} cm (95th percentile)")
print(f"  pan axis sits {pan_xy[0]*100:.1f} cm in front of the base origin")
print("Keep every point on the phantom you want to touch inside the reliable reach.")
