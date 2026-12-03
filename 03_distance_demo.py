"""Step 3: speed scaling around a moving person (first draft of collision class 2).

The arm sweeps the tool over the phantom. A "hand" comes in from the side. The arm slows
(hand turns yellow) and stops (hand turns red) based on the live arm-to-hand distance.
Thresholds live in speed_scaling.py and are placeholders.

Run on macOS: mjpython 03_distance_demo.py      (add --headless to print a log instead)
"""
import sys
import time

import mujoco
import mujoco.viewer

from rp08_utils import load
from speed_scaling import SpeedScalingDemo

m, d = load()
demo = SpeedScalingDemo(m, d)

if "--headless" in sys.argv:
    print("\n  t(s)  hand y(m)  min dist(cm)  speed")
    for i in range(int(16.0 / m.opt.timestep)):
        demo.step()
        if i % int(0.5 / m.opt.timestep) == 0:
            hand_y = d.mocap_pos[demo.hand_mocap][1]
            print(f"  {d.time:4.1f}    {hand_y:.2f}       {demo.dist*100:5.1f}      {demo.scale*100:3.0f}%")
    sys.exit()

with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        start = time.time()
        demo.step()
        viewer.sync()
        time.sleep(max(0, m.opt.timestep - (time.time() - start)))
