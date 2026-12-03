"""Step 16 (real hardware): joint tour. Each joint makes one big smooth move on its own, then returns.

    python 16_joint_tour.py /dev/tty.usbmodem5C842879111            # asks before starting
    python 16_joint_tour.py /dev/tty.usbmodem5C842879111 --yes      # 5 s countdown, no prompt
    python 16_joint_tour.py /dev/tty.usbmodem5C842879111 --release  # support the arm, then torque off

Every joint only ever moves from where it starts TOWARD the middle of its 0-4095 count range.
That matters before calibration: a joint near count 0 that is told to go below 0 wraps to 4095
and spins the long way round. Moving toward the middle can never cross that wrap.

Moves are smooth (cosine ease in/out between poses). If any joint is pushed harder than
LOAD_LIMIT (for example the tool touching the table) everything holds where it is and the script
ends. At the end the arm returns to its start pose and KEEPS HOLDING; use --release to let go.
"""
import math
import sys
import time

import scservo_sdk as scs

args = sys.argv[1:]
PORT = args[0] if args and not args[0].startswith("--") else "/dev/tty.usbmodem5C842879111"
BAUD, IDS = 1_000_000, [1, 2, 3, 4, 5]
TORQUE_ENABLE, ACCEL, GOAL_POS, GOAL_SPEED, PRESENT_POS, PRESENT_LOAD = 40, 41, 42, 46, 56, 60
LOAD_LIMIT, RATE, SEG = 750, 50.0, 2.5
DEG = 4096 / 360

# Poses as degrees away from the start pose, per joint ID (1 pan, 2 lift, 3 elbow, 4 wrist flex, 5 roll)
POSES = [
    {1: 60}, {},     # shoulder pan: base swings 60 degrees and back
    {2: 20}, {},     # shoulder lift: whole arm raises/lowers 20 degrees and back
    {3: 45}, {},     # elbow: folds 45 degrees and back
    {4: 60}, {},     # wrist flex: tips 60 degrees and back
    {5: 270}, {},    # wrist roll: spins the tool three-quarters of a turn and back
]
NAMES = {1: "shoulder pan", 2: "shoulder lift", 3: "elbow", 4: "wrist flex", 5: "wrist roll"}

port, pk = scs.PortHandler(PORT), scs.PacketHandler(0)
if not port.openPort() or not port.setBaudRate(BAUD):
    sys.exit(f"Could not open {PORT}.")


def pos(sid):
    p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
    return p if res == scs.COMM_SUCCESS else None


sync = scs.GroupSyncWrite(port, pk, GOAL_POS, 2)


def send(targets):
    sync.clearParam()
    for sid, t in targets.items():
        t = int(round(t))
        sync.addParam(sid, [t & 0xFF, (t >> 8) & 0xFF])
    sync.txPacket()


def hold_here():
    send({sid: p for sid in IDS if (p := pos(sid)) is not None})


if "--release" in args:
    input("Support the arm with your hand, then press Enter to let it go limp.")
    for sid in IDS:
        pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 0)
    sys.exit("Torque off.")

start = {}
for sid in IDS:
    p = pos(sid)
    if p is None:
        sys.exit(f"ID {sid} didn't answer. Is the E-stop released?")
    start[sid] = p
direction = {sid: (1 if start[sid] < 2048 else -1) for sid in IDS}   # toward the middle


def pose_counts(pose):
    return {sid: start[sid] + direction[sid] * pose.get(sid, 0) * DEG for sid in IDS}


targets = [pose_counts(p) for p in POSES]
for k, t in enumerate(targets):
    for sid, c in t.items():
        if not 50 <= c <= 4045:
            sys.exit(f"Pose {k + 1} would put ID {sid} at {int(c)}, outside the safe count range. Not running.")

send(start)
for sid in IDS:
    pk.write1ByteTxRx(port, sid, ACCEL, 0)
    pk.write2ByteTxRx(port, sid, GOAL_SPEED, 2000)
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 1)

if "--yes" in args:
    for n in range(5, 0, -1):
        print(f"Starting in {n}... hand on the E-stop", flush=True)
        time.sleep(1)
else:
    input("Arm is holding. Hand on the E-stop, then press Enter to start.")

prev, tick, ok = start, 0, True
try:
    for k, goal in enumerate(targets):
        moving = [NAMES[j] for j in POSES[k]] or ["back to start"]
        print(f"{k + 1:>2}/{len(targets)}  " + ", ".join(moving), flush=True)
        t0 = time.time()
        while (t := time.time() - t0) < SEG:
            s = 0.5 - 0.5 * math.cos(math.pi * t / SEG)          # smooth 0 -> 1
            send({sid: prev[sid] + s * (goal[sid] - prev[sid]) for sid in IDS})
            sid = IDS[tick % len(IDS)]
            raw, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_LOAD)
            if res == scs.COMM_SUCCESS and (raw & 0x3FF) > LOAD_LIMIT:
                print(f"ID {sid} load {raw & 0x3FF} too high (touching something?). Holding here.")
                hold_here()
                ok = False
                break
            tick += 1
            time.sleep(1 / RATE)
        if not ok:
            break
        send(goal)
        prev = goal
        time.sleep(0.4)
except KeyboardInterrupt:
    print("\nStopped. Holding.")
    hold_here()

port.closePort()
print("Finished. The arm is still holding itself up. To let go, support it and run with --release.")
