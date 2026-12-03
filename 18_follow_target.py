"""Step 18 (real hardware): the arm follows a coloured object using the wrist camera.

    source ~/lerobot-env/bin/activate
    python 18_follow_target.py /dev/tty.usbmodem5C842879111 --cam 0

How it works (visual servoing): every camera frame we find the object, measure how far it is from
the centre of the image in pixels, and nudge two joints to shrink that error:
    left/right error  -> shoulder pan (base turns)
    up/down error     -> wrist flex (camera tilts)
The nudge is proportional to the error (bigger miss = bigger step), capped per frame so it never
lunges. The other three joints just hold still.

In the camera window:
    click on the object   pick its colour to track (do this first)
    space                 start / pause following
    x / y                 flip direction if that axis moves AWAY from the target
    w                     swap axes if left/right moves the wrist instead of the base
    q                     quit (arm holds, then asks before going limp)

Safety: each joint can only travel LIMIT counts (about 35 degrees) from where it started and never
past the ends of its count range, steps are capped, and it stops if a joint is pushed hard.
"""
import sys
import time

import cv2
import numpy as np
import scservo_sdk as scs

args = sys.argv[1:]
PORT = args[0] if args and not args[0].startswith("--") else "/dev/tty.usbmodem5C842879111"
CAM = int(args[args.index("--cam") + 1]) if "--cam" in args else 0

IDS = [1, 2, 3, 4, 5]
PAN, TILT = 1, 4
TORQUE_ENABLE, ACCEL, GOAL_POS, GOAL_SPEED, PRESENT_POS, PRESENT_LOAD = 40, 41, 42, 46, 56, 60
GAIN = 0.06          # counts per pixel of error, per frame
MAX_STEP = 12        # counts per frame cap
DEADBAND = 25        # pixels: close enough, don't move
LIMIT = 400          # counts either side of the start position (about 35 degrees)
LOAD_LIMIT = 700
MIN_AREA = 300       # pixels: ignore specks

port, pk = scs.PortHandler(PORT), scs.PacketHandler(0)
if not port.openPort() or not port.setBaudRate(1_000_000):
    sys.exit(f"Could not open {PORT}.")

start = {}
for sid in IDS:
    p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
    if res != scs.COMM_SUCCESS:
        sys.exit(f"ID {sid} didn't answer. Is the E-stop released?")
    start[sid] = p
lo = {s: max(60, start[s] - LIMIT) for s in IDS}
hi = {s: min(4035, start[s] + LIMIT) for s in IDS}

cap = cv2.VideoCapture(CAM)
if not cap.isOpened():
    sys.exit(f"Camera {CAM} didn't open.")

for sid in IDS:   # hold everything exactly where it is
    pk.write2ByteTxRx(port, sid, GOAL_POS, start[sid])
    pk.write1ByteTxRx(port, sid, ACCEL, 0)
    pk.write2ByteTxRx(port, sid, GOAL_SPEED, 1500)
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 1)

target = {PAN: float(start[PAN]), TILT: float(start[TILT])}
sign = {PAN: 1, TILT: 1}
swap = False
following = False
hsv_lo = hsv_hi = None
frame_hsv = None


def pick(event, x, y, flags, _):
    global hsv_lo, hsv_hi
    if event == cv2.EVENT_LBUTTONDOWN and frame_hsv is not None:
        h, s, v = (int(c) for c in frame_hsv[y, x])
        hsv_lo = np.array([max(0, h - 10), max(40, s - 60), max(40, v - 60)])
        hsv_hi = np.array([min(179, h + 10), 255, 255])
        print(f"tracking colour around H={h} S={s} V={v}")


win = "wrist camera: click object, space = follow, q = quit"
cv2.namedWindow(win)
cv2.setMouseCallback(win, pick)
tick = 0
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]
        cx0, cy0 = w // 2, h // 2
        cv2.drawMarker(frame, (cx0, cy0), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)
        found = None
        if hsv_lo is not None:
            mask = cv2.inRange(frame_hsv, hsv_lo, hsv_hi)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                if cv2.contourArea(c) > MIN_AREA:
                    m = cv2.moments(c)
                    found = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))
                    cv2.drawContours(frame, [c], -1, (0, 255, 0), 2)
                    cv2.circle(frame, found, 6, (0, 0, 255), -1)
                    cv2.line(frame, (cx0, cy0), found, (0, 0, 255), 1)

        if following and found:
            ex, ey = found[0] - cx0, found[1] - cy0
            if swap:
                ex, ey = ey, ex
            for sid, e in ((PAN, ex), (TILT, ey)):
                if abs(e) > DEADBAND:
                    step = max(-MAX_STEP, min(MAX_STEP, GAIN * e)) * sign[sid]
                    target[sid] = max(lo[sid], min(hi[sid], target[sid] + step))
                    pk.write2ByteTxRx(port, sid, GOAL_POS, int(target[sid]))
            sid = (PAN, TILT)[tick % 2]
            raw, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_LOAD)
            if res == scs.COMM_SUCCESS and (raw & 0x3FF) > LOAD_LIMIT:
                print(f"ID {sid} pushed too hard, pausing.")
                following = False
            tick += 1

        status = ("FOLLOWING" if following else "paused") + ("" if hsv_lo is not None else "  (click the object)")
        status += f"   pan dir {sign[PAN]:+d}  tilt dir {sign[TILT]:+d}" + ("  swapped" if swap else "")
        cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            following = not following and hsv_lo is not None
        if key == ord("x"):
            sign[PAN] *= -1
        if key == ord("y"):
            sign[TILT] *= -1
        if key == ord("w"):
            swap = not swap
except KeyboardInterrupt:
    pass

for sid in (PAN, TILT):   # hold where it is now
    p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
    if res == scs.COMM_SUCCESS:
        pk.write2ByteTxRx(port, sid, GOAL_POS, p)
cap.release()
cv2.destroyAllWindows()
input("Holding. Support the arm with your hand, then press Enter to let it go limp.")
for sid in IDS:
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 0)
port.closePort()
print("Done. Torque is off.")
