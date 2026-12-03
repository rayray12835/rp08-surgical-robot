"""Step 14 (real hardware): a 20-second smooth "look around" demo, all five joints at once.

Run in the LeRobot environment:
    source ~/lerobot-env/bin/activate
    python 14_demo_wave.py /dev/tty.usbmodem5C842879111            # arm only
    python 14_demo_wave.py /dev/tty.usbmodem5C842879111 --cam 1    # arm + live wrist camera window

What it does: starting from wherever the arm is now, every joint swings gently on its own sine wave
(the base sways, the shoulder, elbow and wrist ripple like a wave, and the wrist roll twirls the tool
like a screwdriver). Motion fades in over 2 s and fades out over 2 s, so it starts and ends exactly
where it began. 50 updates per second are sent to all five servos in one packet (sync write), which
is what makes it smooth instead of jerky.

Safety: small swings (about 5 to 35 degrees), fades in and out, stops and holds if any joint is
pushed harder than LOAD_LIMIT, Ctrl+C holds everything in place. Keep a hand on the E-stop.
"""
import math
import sys
import time

import scservo_sdk as scs

args = sys.argv[1:]
PORT = args[0] if args and not args[0].startswith("--") else "/dev/tty.usbmodem5C842879111"
CAM = int(args[args.index("--cam") + 1]) if "--cam" in args else None

BAUD = 1_000_000
IDS = [1, 2, 3, 4, 5]
TORQUE_ENABLE, ACCEL, GOAL_POS, GOAL_SPEED = 40, 41, 42, 46
PRESENT_POS, PRESENT_LOAD = 56, 60

DURATION, FADE, RATE = 20.0, 2.0, 50.0
LOAD_LIMIT = 700
# (amplitude in counts, frequency in Hz, phase in radians). 4096 counts = one full turn.
WAVES = {
    1: (120, 0.12, 0.0),            # shoulder pan: slow sway, about +/-10 deg
    2: (60, 0.25, 0.0),             # shoulder lift: small, it carries the most weight
    3: (90, 0.25, math.pi / 2),     # elbow: follows the shoulder a quarter-cycle later
    4: (130, 0.25, math.pi),        # wrist flex: half a cycle behind, so it ripples like a wave
    5: (400, 0.20, 0.0),            # wrist roll: +/-35 deg screwdriver twirl
}

port, pk = scs.PortHandler(PORT), scs.PacketHandler(0)
if not port.openPort() or not port.setBaudRate(BAUD):
    sys.exit(f"Could not open {PORT}.")

start = {}
for sid in IDS:
    p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
    if res != scs.COMM_SUCCESS:
        sys.exit(f"ID {sid} didn't answer. Is the E-stop released?")
    start[sid] = p
# If a joint sits near either end of its count range, centre its swing a little further in, so the
# swing never crosses 0/4095 (crossing that wraps and the servo spins the long way round).
# The fade-in carries it there and the fade-out brings it back to exactly where it started.
center = {sid: min(max(start[sid], WAVES[sid][0] + 60), 4035 - WAVES[sid][0]) for sid in IDS}

cap = None
if CAM is not None:
    import cv2
    cap = cv2.VideoCapture(CAM)
    if not cap.isOpened():
        print(f"Camera {CAM} didn't open, running without it.")
        cap = None

sync = scs.GroupSyncWrite(port, pk, GOAL_POS, 2)


def send(targets):
    sync.clearParam()
    for sid, t in targets.items():
        t = int(t)
        sync.addParam(sid, [t & 0xFF, (t >> 8) & 0xFF])
    sync.txPacket()


def hold_here():
    now = {}
    for sid in IDS:
        p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
        if res == scs.COMM_SUCCESS:
            now[sid] = p
    send(now)


send(start)  # targets = where the joints already are, so torque-on causes no jump
for sid in IDS:
    pk.write1ByteTxRx(port, sid, ACCEL, 0)
    pk.write2ByteTxRx(port, sid, GOAL_SPEED, 1500)
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 1)

input("Arm is holding. Hand on the E-stop, then press Enter to start the demo.")
t0, i, stopped = time.time(), 0, False
try:
    while (t := time.time() - t0) < DURATION:
        env = min(1.0, t / FADE, (DURATION - t) / FADE)       # fade in, full, fade out
        send({sid: start[sid] + env * (center[sid] - start[sid] + a * math.sin(2 * math.pi * f * t + ph))
              for sid, (a, f, ph) in WAVES.items()})
        sid = IDS[i % len(IDS)]                                 # check one joint's load per tick
        raw, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_LOAD)
        if res == scs.COMM_SUCCESS and (raw & 0x3FF) > LOAD_LIMIT:
            print(f"ID {sid} load {raw & 0x3FF} too high, stopping and holding.")
            hold_here()
            stopped = True
            break
        if cap is not None:
            ok, frame = cap.read()
            if ok:
                cv2.imshow("wrist camera (q to stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    hold_here()
                    stopped = True
                    break
        i += 1
        time.sleep(max(0.0, (i / RATE) - (time.time() - t0)))
    if not stopped:
        send(start)
except KeyboardInterrupt:
    print("\nStopped. Holding.")
    hold_here()

if cap is not None:
    cap.release()
    cv2.destroyAllWindows()
input("Support the arm with your hand, then press Enter to let it go limp.")
for sid in IDS:
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 0)
port.closePort()
print("Done. Torque is off.")
