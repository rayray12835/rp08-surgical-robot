"""Step 23 (real hardware): calibrate joints 1-5 so the sim's ExactIK, Jacobian and collision checks
can drive the real arm. Nothing moves by itself: torque is OFF the whole time and you move the arm.

    source ~/lerobot-env/bin/activate
    python 23_calibrate_joints.py /dev/tty.usbmodem5C842879111

Before you start, open the sim at its zero pose in a SECOND Terminal:
    cd ~/"Capstone(RP08)/rp08-sim" && .venv/bin/python -m mujoco.viewer --mjcf=SO-ARM100/Simulation/SO101/rp08_scene.xml
Press space in the viewer to pause it. In the right panel, open "Control": dragging a joint's
slider to the RIGHT shows which way is + for that joint.

What it measures, per joint:
  zero       counts when the real arm matches the sim's zero pose
  sign       +1 if counts rise when the joint turns the sim's + way, else -1
  min/max    counts at the joint's real mechanical ends (stays inside these when moving)
Then it shows the live angles in degrees so you can check the real arm against the sim.
Writes rp08_calib.json. Uses rp08_hw.py for the counts <-> radians maths.
"""
import json
import sys
import time

import numpy as np
import scservo_sdk as scs

from rp08_hw import CALIB, IDS, JOINTS, counts_to_rad

PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/tty.usbmodem5C842879111"
TORQUE_ENABLE, PRESENT_POS = 40, 56
HOMING_OFFSET, LOCK = 31, 55   # EEPROM homing offset (sign-magnitude, bit 11) and EEPROM lock
HALF_TURN = 2047
MODEL_RANGE_DEG = {"shoulder_pan": (-110, 110), "shoulder_lift": (-100, 100),   # from rp08_scene.xml
                   "elbow_flex": (-96.8, 96.8), "wrist_flex": (-95, 95), "wrist_roll": (-157.2, 162.8)}
MARGIN = 40          # counts kept back from each measured end (about 3.5 degrees)
NEAR_WRAP = 100      # readings this close to 0 or 4095 mean the joint crosses the wrap-around

port, pk = scs.PortHandler(PORT), scs.PacketHandler(0)
if not port.openPort() or not port.setBaudRate(1_000_000):
    sys.exit(f"Could not open {PORT}.")


def write_offset(sid, off):
    """Write a homing offset to EEPROM (unlock, write, lock)."""
    val = (abs(int(off)) & 0x7FF) | (0x800 if off < 0 else 0)
    pk.write1ByteTxRx(port, sid, LOCK, 0)
    pk.write2ByteTxRx(port, sid, HOMING_OFFSET, val)
    pk.write1ByteTxRx(port, sid, LOCK, 1)
    time.sleep(0.02)


def read_all(n=10):
    """Average n readings of every joint (smooths encoder noise)."""
    out = []
    for sid in IDS:
        vals = []
        for _ in range(n):
            p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
            if res == scs.COMM_SUCCESS:
                vals.append(p)
            time.sleep(0.005)
        if not vals:
            sys.exit(f"ID {sid} didn't answer. Is the E-stop released?")
        out.append(float(np.mean(vals)))
    return np.array(out)


for sid in IDS:
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 0)
print("Torque is OFF on all joints. Hold the arm: it can drop when you let go.\n")

input("1) Pose the real arm to match the sim's zero pose exactly (look at it from the side AND\n"
      "   from above). Hold it there and press Enter. ")
zero = read_all()
print("   zero counts:", zero.astype(int))
if input("   Set homing offsets so this pose reads 2047 on every joint? Moves the 0/4095\n"
         "   wrap-around far away from your working range. Recommended. [y/n] ").strip().lower() == "y":
    input("   Keep holding the arm still in the zero pose, then press Enter. ")
    for sid in IDS:
        write_offset(sid, 0)               # clear the old offset so we read the raw encoder
    raw = read_all()
    for sid, r in zip(IDS, raw):
        write_offset(sid, r - HALF_TURN)   # raw - offset = 2047 at this pose
    zero = read_all()
    print("   raw encoder:", raw.astype(int), "-> now reads:", zero.astype(int))
    if np.any(np.abs(zero - HALF_TURN) > 15):
        print("   Some joints aren't near 2047. Was the arm still? Re-run before trusting this.")
print()

calib, ok = {}, True
for k, (sid, name) in enumerate(zip(IDS, JOINTS)):
    print(f"2.{k + 1}) {name} (ID {sid}). In the viewer, drag its slider RIGHT to see the + way.")
    if name == "wrist_roll":
        input("     Turn the roll about 45 degrees the + way and press Enter. ")
        plus = read_all()[k]
        sign = 1 if plus > zero[k] else -1
        lo, hi = 60.0, 4035.0             # roll has no hard stop; only the wrap-around margin
        if abs(plus - zero[k]) < 150:
            print("     That barely moved (<150 counts). Re-run and turn it further.")
            ok = False
    else:
        input("     Move it slowly to its + END (where the frame stops it) and press Enter. ")
        plus = read_all()[k]
        input("     Now to its - END and press Enter. ")
        minus = read_all()[k]
        sign = 1 if plus > minus else -1
        lo, hi = min(plus, minus) + MARGIN, max(plus, minus) - MARGIN
        span = abs(plus - minus) * 360 / 4096
        m_lo, m_hi = MODEL_RANGE_DEG[name]
        print(f"     real range {span:.0f} deg (model says {m_hi - m_lo:.0f} deg)")
        if abs(plus - minus) < 300:
            print("     That range is tiny. Did it move? Re-run this joint.")
            ok = False
        if not (min(plus, minus) < zero[k] < max(plus, minus)):
            print("     The zero pose isn't between the two ends: the joint likely crosses the 0/4095\n"
                  "     wrap-around. Tell Claude before using this calibration.")
            ok = False
    if min(lo, hi, zero[k]) < NEAR_WRAP or max(lo, hi, zero[k]) > 4095 - NEAR_WRAP:
        print("     WARNING: this joint reads close to 0/4095. It needs its homing offset fixed first.")
        ok = False
    calib[name] = {"id": sid, "zero": round(float(zero[k]), 1), "sign": sign,
                   "min_counts": round(float(lo), 1), "max_counts": round(float(hi), 1)}
    print(f"     sign {sign:+d}, safe counts {lo:.0f} to {hi:.0f}\n")

CALIB.write_text(json.dumps(calib, indent=2))
print(f"Saved {CALIB}" + ("" if ok else "  (with warnings above: check them before trusting it)"))

z = np.array([calib[j]["zero"] for j in JOINTS])
s = np.array([calib[j]["sign"] for j in JOINTS])
print("\n3) Check: move the arm around. These are the angles the sim would use (degrees).")
print("   Set the same angles on the sliders in the viewer: the sim arm should match the real one.")
print("   Ctrl-C to finish.\n   " + "  ".join(f"{n[:11]:>11}" for n in JOINTS))
try:
    while True:
        deg = np.degrees(counts_to_rad(read_all(3), z, s))
        print("   " + "  ".join(f"{a:11.1f}" for a in deg), end="\r")
        time.sleep(0.1)
except KeyboardInterrupt:
    print("\nDone. Torque stays off.")
port.closePort()
