"""Step 13 (real hardware): first powered movement, one joint at a time.

Run in the LeRobot environment:
    source ~/lerobot-env/bin/activate
    python 13_first_move.py /dev/tty.usbmodem5C842879111

What it does, for each joint you say yes to:
  1. reads where the joint is now and sets that as its target, so turning torque on causes no jump
  2. turns torque on (the joint now holds itself)
  3. moves about 9 degrees toward the middle of its range, slowly, then back to where it started
  4. keeps holding position until you tell it to let go

Why so cautious: the arm isn't calibrated yet, so the code doesn't know each joint's safe limits,
and the 12 V 2 A supply can sag if several motors pull hard at once. Small, slow, one at a time.

Keep a hand on the E-stop. Ctrl+C at any point makes every joint hold where it is.
"""
import sys
import time

import scservo_sdk as scs

PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/tty.usbmodem5C842879111"
BAUD = 1_000_000
JOINTS = {1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex", 4: "wrist_flex", 5: "wrist_roll"}

# STS3215 registers (same table LeRobot uses)
TORQUE_ENABLE, ACCEL, GOAL_POS, GOAL_SPEED = 40, 41, 42, 46
PRESENT_POS, PRESENT_LOAD = 56, 60

STEP = 100          # 100 of 4096 counts per turn = about 9 degrees
SPEED = 300         # counts per second = about 26 degrees per second
ACCEL_VAL = 10      # gentle start and stop
LOAD_LIMIT = 600    # out of 1000; above this we stop and hold (something is pushing back)

port = scs.PortHandler(PORT)
pk = scs.PacketHandler(0)
if not port.openPort() or not port.setBaudRate(BAUD):
    sys.exit(f"Could not open {PORT}.")


def read_pos(sid):
    pos, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
    return pos if res == scs.COMM_SUCCESS else None


def read_load(sid):
    raw, _, _ = pk.read2ByteTxRx(port, sid, PRESENT_LOAD)
    return raw & 0x3FF  # bit 10 is direction, the rest is size


def hold_all():
    """Make every powered joint hold exactly where it is right now."""
    for sid in JOINTS:
        p = read_pos(sid)
        if p is not None:
            pk.write2ByteTxRx(port, sid, GOAL_POS, p)


def move_to(sid, goal, timeout=4.0):
    pk.write2ByteTxRx(port, sid, GOAL_POS, goal)
    t0 = time.time()
    while time.time() - t0 < timeout:
        p, load = read_pos(sid), read_load(sid)
        if load > LOAD_LIMIT:
            hold_all()
            print(f"    load {load} is too high, stopped and holding")
            return False
        if p is not None and abs(p - goal) <= 8:
            return True
        time.sleep(0.05)
    print("    didn't reach the target in time, holding where it is")
    hold_all()
    return False


powered = []
try:
    for sid, name in JOINTS.items():
        start = read_pos(sid)
        if start is None:
            print(f"{name}: no reply, skipping (is the E-stop released?)")
            continue
        delta = STEP if start < 2048 else -STEP  # always move toward the middle of the range
        ans = input(f"\n{name} (ID {sid}) is at {start}. Move it {delta:+d} counts and back? [Enter = yes, s = skip, q = quit] ")
        if ans.strip().lower() == "q":
            break
        if ans.strip().lower() == "s":
            continue

        pk.write2ByteTxRx(port, sid, GOAL_POS, start)      # target = where it already is
        pk.write1ByteTxRx(port, sid, ACCEL, ACCEL_VAL)
        pk.write2ByteTxRx(port, sid, GOAL_SPEED, SPEED)
        pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 1)
        powered.append(sid)

        print(f"    moving to {start + delta} ...")
        if move_to(sid, start + delta):
            time.sleep(0.5)
            print(f"    back to {start} ...")
            move_to(sid, start)
        print(f"    {name} done, now at {read_pos(sid)}")
except KeyboardInterrupt:
    print("\nStopped. Every joint is holding where it is.")
    hold_all()

if powered:
    input("\nThe joints you moved are still holding the arm up. Support the arm with your hand, "
          "then press Enter to let go (it will go limp).")
    for sid in powered:
        pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 0)
port.closePort()
print("Done. Torque is off.")
