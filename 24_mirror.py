"""Step 24 (real hardware, read-only): the sim copies the real arm live. This is the check that
rp08_calib.json is right, and the first time the model and the real arm run together.

    source ~/lerobot-env/bin/activate
    mjpython 24_mirror.py /dev/tty.usbmodem5C842879111

(mjpython, not python: on a Mac, MuJoCo's live viewer has to run on the main thread, and mjpython
does that.) Torque stays OFF; move the arm by hand and the sim arm should move exactly the same way.
The Terminal shows the joint angles, where the tool point is (mm, in the model's base frame) and how
far the closest part of the arm is from the floor/table (the same distance check the safety code uses).
Close the viewer window to stop.
"""
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import scservo_sdk as scs

from rp08_hw import IDS, JOINTS, counts_to_rad, load_calib
from rp08_utils import TOOL_SITE, arm_geoms, load, min_distance

PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/tty.usbmodem5C842879111"
TORQUE_ENABLE, PRESENT_POS = 40, 56

zero, sign, _, _ = load_calib()
port, pk = scs.PortHandler(PORT), scs.PacketHandler(0)
if not port.openPort() or not port.setBaudRate(1_000_000):
    sys.exit(f"Could not open {PORT}.")
for sid in IDS:
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 0)

m, d = load()
adr = [m.joint(n).qposadr[0] for n in JOINTS]
site = m.site(TOOL_SITE).id
arm = [g for g in arm_geoms(m) if m.body(m.geom_bodyid[g]).name != "shoulder"]  # shoulder always sits ~16 mm off the table
floor = m.geom("table").id          # the tabletop box in rp08_scene.xml (z = 0 is its surface)
counts = zero.copy()

with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        for k, sid in enumerate(IDS):
            p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
            if res == scs.COMM_SUCCESS:
                counts[k] = p
        q = counts_to_rad(counts, zero, sign)
        d.qpos[adr] = q
        mujoco.mj_forward(m, d)            # kinematics only: no physics, the sim just copies the pose
        tool = d.site_xpos[site] * 1000
        gap = min_distance(m, d, arm, floor)[0] * 1000
        print("deg " + " ".join(f"{a:7.1f}" for a in np.degrees(q)) +
              f" | tool mm {tool[0]:6.0f} {tool[1]:6.0f} {tool[2]:6.0f} | table gap {gap:5.0f} mm", end="\r")
        viewer.sync()
        time.sleep(0.02)

print("\nDone. Torque stays off.")
port.closePort()
