"""Step 19 (real hardware): follow a coloured object using a measured image Jacobian.

    source ~/lerobot-env/bin/activate
    python 19_follow_jacobian.py /dev/tty.usbmodem5C842879111 --cam 0

Why this beats step 18
----------------------
Step 18 assumed "left/right in the image = base, up/down = wrist". That's only true in some poses:
in general each joint moves the image diagonally, so the fixed rule sometimes steers the wrong way.

Here we use the image Jacobian J (2x2): how many pixels the object moves in the image (u, v) for
one count of base (pan) and one count of wrist (tilt):
        [du]   [J11 J12] [d_pan ]
        [dv] = [J21 J22] [d_tilt]
To remove a pixel error e we want J dq = -e, so dq = -J^-1 e  (scaled by a gain so it settles
smoothly instead of overshooting). That steers both joints together, in the right ratio, always.

The arm isn't calibrated yet, so J can't come from the MuJoCo model. Instead we MEASURE it:
when you press space the arm nudges the base, then the wrist, and watches the object move
(hold the object still for those 2 seconds). While tracking, J keeps getting corrected from each
move it makes (Broyden's update), so it stays right as the pose changes.

If the object leaves the frame, the arm keeps going the way it was going and slows down for about
a second (to catch it again), then holds.

Window keys: click the object = pick colour, space = measure J and start, p = pause, r = re-measure,
q = quit. Safety: each joint stays within LIMIT counts of where it started and inside 60-4035,
steps are capped, and it pauses if a joint is pushed hard. Keep a hand on the E-stop.
"""
import sys
import time

import cv2
import numpy as np
import scservo_sdk as scs

args = sys.argv[1:]
PORT = args[0] if args and not args[0].startswith("--") else "/dev/tty.usbmodem5C842879111"
CAM = int(args[args.index("--cam") + 1]) if "--cam" in args else 0

IDS, PAN, TILT = [1, 2, 3, 4, 5], 1, 4
TORQUE_ENABLE, ACCEL, GOAL_POS, GOAL_SPEED, PRESENT_POS, PRESENT_LOAD = 40, 41, 42, 46, 56, 60
GAIN = 0.35          # fraction of the pixel error removed per frame
MAX_STEP = 35        # counts per frame cap (about 3 degrees)
DEADBAND = 12        # pixels
PROBE = 70           # counts used to measure J
LIMIT = 700          # counts either side of the start (about 60 degrees)
LOAD_LIMIT = 750
MIN_AREA = 250
BROYDEN = 0.15       # how fast J is corrected while tracking
COAST_FRAMES = 25    # frames to keep moving after losing the object

port, pk = scs.PortHandler(PORT), scs.PacketHandler(0)
if not port.openPort() or not port.setBaudRate(1_000_000):
    sys.exit(f"Could not open {PORT}.")


def read_pos(sid):
    p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
    return p if res == scs.COMM_SUCCESS else None


start = {}
for sid in IDS:
    p = read_pos(sid)
    if p is None:
        sys.exit(f"ID {sid} didn't answer. Is the E-stop released?")
    start[sid] = p
lo = np.array([max(60, start[s] - LIMIT) for s in (PAN, TILT)], float)
hi = np.array([min(4035, start[s] + LIMIT) for s in (PAN, TILT)], float)

cap = cv2.VideoCapture(CAM)
if not cap.isOpened():
    sys.exit(f"Camera {CAM} didn't open.")
for sid in IDS:
    pk.write2ByteTxRx(port, sid, GOAL_POS, start[sid])
    pk.write1ByteTxRx(port, sid, ACCEL, 0)
    pk.write2ByteTxRx(port, sid, GOAL_SPEED, 3000)
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 1)

q = np.array([start[PAN], start[TILT]], float)   # commanded pan, tilt
J = None
hsv = {"lo": None, "hi": None, "frame": None}


def command(qv):
    qv = np.clip(qv, lo, hi)
    pk.write2ByteTxRx(port, PAN, GOAL_POS, int(qv[0]))
    pk.write2ByteTxRx(port, TILT, GOAL_POS, int(qv[1]))
    return qv


def pick(event, x, y, flags, _):
    if event == cv2.EVENT_LBUTTONDOWN and hsv["frame"] is not None:
        h, s, v = (int(c) for c in hsv["frame"][y, x])
        hsv["lo"] = np.array([max(0, h - 10), max(40, s - 60), max(40, v - 60)])
        hsv["hi"] = np.array([min(179, h + 10), 255, 255])
        print(f"tracking colour around H={h} S={s} V={v}")


def grab():
    """Read a frame, find the object. Returns (frame, centre or None)."""
    ok, frame = cap.read()
    if not ok:
        return None, None
    hsv["frame"] = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if hsv["lo"] is None:
        return frame, None
    mask = cv2.inRange(hsv["frame"], hsv["lo"], hsv["hi"])
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return frame, None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < MIN_AREA:
        return frame, None
    m = cv2.moments(c)
    cv2.drawContours(frame, [c], -1, (0, 255, 0), 2)
    return frame, np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def settle_and_measure(n=6):
    """Wait for the arm to stop, then average the object's position over a few frames."""
    time.sleep(0.35)
    pts = []
    for _ in range(n):
        frame, s = grab()
        if frame is not None:
            cv2.imshow(win, frame)
            cv2.waitKey(1)
        if s is not None:
            pts.append(s)
    return np.mean(pts, axis=0) if len(pts) >= n // 2 else None


def measure_J(qv):
    """Nudge each joint by PROBE counts and see how far the object moves in the image."""
    s0 = settle_and_measure()
    if s0 is None:
        return None
    cols = []
    for k in range(2):
        dq = np.zeros(2)
        dq[k] = PROBE if qv[k] + PROBE <= hi[k] else -PROBE
        command(qv + dq)
        s1 = settle_and_measure()
        command(qv)
        if s1 is None:
            return None
        cols.append((s1 - s0) / dq[k])
        settle_and_measure(2)
    Jm = np.column_stack(cols)
    if abs(np.linalg.det(Jm)) < 1e-4:
        print("The two joints move the image almost the same way here; try a different pose.")
        return None
    return Jm


win = "wrist camera: click object, space = start, p = pause, r = re-measure, q = quit"
cv2.namedWindow(win)
cv2.setMouseCallback(win, pick)
following, coast, vel = False, 0, np.zeros(2)
prev_s, prev_q, tick = None, q.copy(), 0
try:
    while True:
        frame, s = grab()
        if frame is None:
            continue
        h, w = frame.shape[:2]
        centre = np.array([w / 2, h / 2])
        cv2.drawMarker(frame, tuple(int(c) for c in centre), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)

        if following:
            if s is not None:
                e = s - centre
                cv2.circle(frame, tuple(int(c) for c in s), 6, (0, 0, 255), -1)
                # Broyden: correct J using what the last move actually did to the image
                if prev_s is not None:
                    dq_last, ds_last = q - prev_q, s - prev_s
                    if np.linalg.norm(dq_last) > 3:
                        J += BROYDEN * np.outer(ds_last - J @ dq_last, dq_last) / (dq_last @ dq_last)
                dq = np.zeros(2) if np.linalg.norm(e) < DEADBAND else -GAIN * np.linalg.solve(J, e)
                dq = np.clip(dq, -MAX_STEP, MAX_STEP)
                prev_s, prev_q = s, q.copy()
                vel, coast = dq, COAST_FRAMES
            elif coast > 0:                 # lost it: keep going the same way, slowing down
                vel *= 0.88
                dq, coast = vel, coast - 1
                prev_s = None
            else:
                dq = np.zeros(2)
            q = command(q + dq)
            sid = (PAN, TILT)[tick % 2]
            raw, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_LOAD)
            if res == scs.COMM_SUCCESS and (raw & 0x3FF) > LOAD_LIMIT:
                print(f"ID {sid} pushed too hard, pausing.")
                following = False
            tick += 1

        if hsv["lo"] is None:
            status = "click the object to pick its colour"
        elif not following:
            status = "paused - space to start" if J is None else "paused - p to resume, r to re-measure"
        else:
            status = "FOLLOWING" if s is not None else ("searching..." if coast else "lost - holding")
        cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in (ord(" "), ord("r")) and hsv["lo"] is not None and (J is None or key == ord("r")):
            print("Measuring the Jacobian: hold the object still...")
            J = measure_J(q)
            if J is None:
                print("Couldn't see the object steadily during the test moves. Try again.")
            else:
                print("J (pixels per count):\n", np.round(J, 3))
                following, prev_s = True, None
        elif key in (ord(" "), ord("p")) and J is not None:
            following, prev_s = not following, None
except KeyboardInterrupt:
    pass

for sid in (PAN, TILT):
    p = read_pos(sid)
    if p is not None:
        pk.write2ByteTxRx(port, sid, GOAL_POS, p)
cap.release()
cv2.destroyAllWindows()
input("Holding. Support the arm with your hand, then press Enter to let it go limp.")
for sid in IDS:
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 0)
port.closePort()
print("Done. Torque is off.")
