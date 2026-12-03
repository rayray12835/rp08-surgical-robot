"""Step 1: load the SO-101 in the RP08 scene and move every joint.

Run on macOS:   mjpython 01_view_arm.py
Run on Windows/Linux:   python 01_view_arm.py
Add --headless to skip the window and just print joint readings.
"""
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

from rp08_utils import load, TOOL_SITE

m, d = load()
sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)

print("Actuators (index: name, range in rad):")
for i in range(m.nu):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    print(f"  {i}: {name:14s} {m.actuator_ctrlrange[i].round(2)}")


READY = np.array([0.0, -0.7, 0.3, 0.8, 0.0, 0.5])  # arm raised above the table (rad)


def command(t):
    """Slow sine wave on each joint around the READY pose, small enough to stay clear of the table."""
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    amp = 0.2 * (hi - lo) / 2
    phase = np.arange(m.nu) * 0.8
    return np.clip(READY + amp * np.sin(0.5 * t + phase), lo, hi)


d.qpos[:6] = READY  # start in the ready pose instead of the fully stretched zero pose


if "--headless" in sys.argv:
    for step in range(int(13.0 / m.opt.timestep)):
        d.ctrl[:] = command(d.time)
        mujoco.mj_step(m, d)
        if step % int(1.0 / m.opt.timestep) == 0:
            print(f"t={d.time:4.1f}s  joints={np.round(d.qpos[:6], 2)}  tool tip={np.round(d.site_xpos[sid], 3)} m")
    sys.exit()

with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        start = time.time()
        d.ctrl[:] = command(d.time)
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(max(0, m.opt.timestep - (time.time() - start)))
