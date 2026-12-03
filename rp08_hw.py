"""Bridge between the real arm (servo counts) and the sim (model joint radians).

    rad = sign * (counts - zero) * 2*pi/4096
    counts = zero + sign * rad * 4096/(2*pi)

zero  = the count each servo reads when the real arm is in the model's zero pose (all joints 0 rad)
sign  = +1 if counts go up when the joint turns the model's + way, -1 if they go down
4096 counts per turn is the STS3215's resolution (12-bit magnetic encoder).
These come from rp08_calib.json, written by 23_calibrate_joints.py.
"""
import json
from pathlib import Path

import numpy as np

CALIB = Path(__file__).resolve().parent / "rp08_calib.json"
RAD_PER_COUNT = 2 * np.pi / 4096
IDS = [1, 2, 3, 4, 5]
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def load_calib(path=CALIB):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run 23_calibrate_joints.py first.")
    c = json.loads(Path(path).read_text())
    zero = np.array([c[j]["zero"] for j in JOINTS], float)
    sign = np.array([c[j]["sign"] for j in JOINTS], float)
    lo = np.array([c[j]["min_counts"] for j in JOINTS], float)   # measured mechanical ends (counts)
    hi = np.array([c[j]["max_counts"] for j in JOINTS], float)
    return zero, sign, lo, hi


def counts_to_rad(counts, zero, sign):
    return sign * (np.asarray(counts, float) - zero) * RAD_PER_COUNT


def rad_to_counts(rad, zero, sign):
    return zero + sign * np.asarray(rad, float) / RAD_PER_COUNT
