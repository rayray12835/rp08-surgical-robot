"""Step 22 (real hardware): tell Claude what to follow, then follow it with all 5 joints.
Press c, type e.g. "the yellow sticky note" in the Terminal. One frame goes to the Claude API,
which returns a box around that object. The box sets the tracking colour, and the same safe
visual-servoing loop as step 21 does the following. Claude never sends joint commands.
Needs an API key from console.anthropic.com (paid per call):  export ANTHROPIC_API_KEY=...

Everything below is step 21:

    source ~/lerobot-env/bin/activate
    python 22_follow_claude.py /dev/tty.usbmodem5C842879111 --cam 0

What the camera measures (4 image features, all made unitless so they can be mixed):
    x      = (u - cx) / (w/2)        left/right offset from the image centre, -1..1
    y      = (v - cy) / (h/2)        up/down offset, -1..1
    lnS    = ln(sqrt(area))          size; a log so "twice as close" and "half as close" are equal steps
    theta  = blob's long-axis angle  from second-order image moments, radians in (-pi/2, pi/2]
Goal: x = 0, y = 0, lnS and theta = whatever they were when you pressed space (or g).

What it controls: joints 1-5 (pan, shoulder lift, elbow, wrist flex, wrist roll).
4 features, 5 joints -> one spare degree of freedom (two if the object is round and theta is ignored).

The method (image-based visual servoing, uncalibrated):
  1. Measure the 4x5 image Jacobian J by nudging each joint and watching the features change.
  2. Each frame:  dq = -GAIN * J+ e  +  (I - J+ J) * NULL_GAIN * (q_rest - q)
       J+ is the damped least-squares pseudo-inverse  J^T (J J^T + lambda^2 I)^-1:
          the smallest joint move that removes the error, and it stays bounded near singularities.
       (I - J+ J) projects onto the null space: joint motions that DON'T change what the camera sees.
          We use them to drift back toward the start posture, so the spare DOF does something useful
          instead of wandering.
  3. Broyden update corrects J after every move, so it stays right as the pose changes.
theta is only trusted when the blob is elongated (long/short axis >= ELONG_MIN); a round blob has no
angle, so its row is switched off and roll is then driven by x, y (the camera sits off the roll axis,
so rolling also moves the image sideways).

Keys: click object = pick colour, space = measure J and start, p = pause/resume, r = re-measure J,
g = take the current size and angle as the new goal, q = quit.
Safety layer (all five, always on):
  - each joint stays inside a box around its start pose (LIMIT, tighter for lift and elbow)
  - each step is capped (MAX_STEP counts per frame)
  - servo torque is capped in the servo itself (TORQUE_LIMIT, register 48)
  - slower speed with an acceleration ramp (SPEED, ACC)
  - it pauses if any joint strains for OVER_CHECKS checks in a row, or if a servo stops answering
Clamp the base to the table before running. Keep the laptop out of reach of the arm.
"""
import sys
import base64
import json
import os
import time

import cv2
import numpy as np
import scservo_sdk as scs
import anthropic

args = sys.argv[1:]
PORT = args[0] if args and not args[0].startswith("--") else "/dev/tty.usbmodem5C842879111"
CAM = int(args[args.index("--cam") + 1]) if "--cam" in args else 0

IDS = [1, 2, 3, 4, 5]
NAMES = ["pan", "lift", "elbow", "w_flex", "w_roll"]
TORQUE_ENABLE, ACCEL, GOAL_POS, GOAL_SPEED, PRESENT_POS, PRESENT_LOAD = 40, 41, 42, 46, 56, 60
TORQUE_LIMIT_REG = 48   # SMS_STS_TORQUE_LIMIT_L in Feetech's SCServo SDK (SMS_STS.h), 0-1000 = 0-100%
LIMIT = np.array([900, 450, 450, 700, 900], float)  # counts either side of start: pan, lift, elbow, flex, roll
MAX_STEP = 40        # counts per frame per joint (3.5 deg; x30 fps = about 105 deg/s top speed)
TORQUE_LIMIT = 600   # 60% of max torque: enough to move and hold, less force in a crash
SPEED, ACC = 2400, 50   # servo speed cap; ramp 50 x 100 steps/s^2 (full speed in about 0.25 s)
LOAD_LIMIT = 600     # load (0-1000) counted as straining
OVER_CHECKS = 3      # straining checks in a row before pausing (joints are checked in turn)
PROBE = np.array([60, 40, 40, 60, 80], float)  # counts per joint for measuring J (lift/elbow swing the camera most)
GAIN = 0.35          # fraction of the feature error removed per frame
DAMP = 0.05          # damping, as a fraction of J's largest singular value
NULL_GAIN = 0.003    # how hard the spare DOF pulls back toward the start posture (per frame)
DEADBAND = 0.03      # error size below which the arm only does the posture drift
BROYDEN = 0.15       # how fast J is corrected while tracking
COAST_FRAMES = 25    # frames to keep moving after losing the object
SWEEP = 8            # counts per frame of base sweep while searching
MIN_AREA = 250
ELONG_MIN = 1.4      # long/short axis ratio needed to trust the angle
QMIN, QMAX = 60.0, 4035.0
MODEL = "claude-sonnet-5-5"

port, pk = scs.PortHandler(PORT), scs.PacketHandler(0)
if not port.openPort() or not port.setBaudRate(1_000_000):
    sys.exit(f"Could not open {PORT}.")


def read_pos(sid):
    p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
    return p if res == scs.COMM_SUCCESS else None


start = []
for sid in IDS:
    p = read_pos(sid)
    if p is None:
        sys.exit(f"ID {sid} didn't answer. Is the E-stop released?")
    start.append(p)
q_rest = np.array(start, float)       # posture the null space pulls back toward
q = q_rest.copy()                     # commanded joint positions (counts)
lo = np.maximum(QMIN, q_rest - LIMIT)   # safety box around the start pose
hi = np.minimum(QMAX, q_rest + LIMIT)

cap = cv2.VideoCapture(CAM)
if not cap.isOpened():
    sys.exit(f"Camera {CAM} didn't open.")
for sid, p in zip(IDS, start):
    pk.write2ByteTxRx(port, sid, GOAL_POS, p)   # goal = where it is, BEFORE torque on, so nothing jumps
    pk.write1ByteTxRx(port, sid, ACCEL, ACC)
    pk.write2ByteTxRx(port, sid, GOAL_SPEED, SPEED)
    pk.write2ByteTxRx(port, sid, TORQUE_LIMIT_REG, TORQUE_LIMIT)
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 1)

sync = scs.GroupSyncWrite(port, pk, GOAL_POS, 2)


def command(qv):
    """Clamp to the safety box and send all 5 goals in one packet."""
    qv = np.clip(qv, lo, hi)
    sync.clearParam()
    for sid, t in zip(IDS, qv.astype(int)):
        sync.addParam(sid, [int(t) & 0xFF, (int(t) >> 8) & 0xFF])
    sync.txPacket()
    return qv


hsv = {"lo": None, "hi": None, "frame": None}


def pick(event, x, y, flags, _):
    if event == cv2.EVENT_LBUTTONDOWN and hsv["frame"] is not None:
        h, s, v = (int(c) for c in hsv["frame"][y, x])
        hsv["lo"] = np.array([max(0, h - 10), max(40, s - 60), max(40, v - 60)])
        hsv["hi"] = np.array([min(179, h + 10), 255, 255])
        print(f"tracking colour around H={h} S={s} V={v}")


client = anthropic.Anthropic() if os.environ.get("ANTHROPIC_API_KEY") else None


def ask_claude(frame, request):
    """Send ONE frame and your request to Claude. Returns ((x1, y1, x2, y2), label) in full-size
    pixels, or (None, None). This takes seconds, so it is only used to choose WHAT to follow;
    the fast local loop does the following."""
    h, w = frame.shape[:2]
    scale = 640 / w                                   # send a 640-wide copy: fewer tokens, faster
    small = cv2.resize(frame, (640, int(round(h * scale))))
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    prompt = (f"This is a {small.shape[1]}x{small.shape[0]} image from a robot arm's wrist camera. "
              f"Find: {request}. Reply with ONLY JSON, no other text: "
              '{"found": true or false, "box": [x1, y1, x2, y2], "label": "short name"} '
              "where box is the object's bounding box in pixels of this image.")
    msg = client.messages.create(model=MODEL, max_tokens=200, messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                     "data": base64.b64encode(jpg.tobytes()).decode()}},
        {"type": "text", "text": prompt}]}])
    text = msg.content[0].text
    try:
        ans = json.loads(text[text.find("{"):text.rfind("}") + 1])
    except ValueError:
        print("Claude's reply wasn't JSON:", text)
        return None, None
    if not ans.get("found"):
        print("Claude couldn't find it in this frame.")
        return None, None
    x1, y1, x2, y2 = (int(round(c / scale)) for c in ans["box"])
    return (max(0, x1), max(0, y1), min(w, x2), min(h, y2)), ans.get("label", request)


def colour_from_box(box):
    """Set the tracking colour from the middle half of Claude's box (avoids the background at the edges)."""
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) // 4, (y2 - y1) // 4
    patch = hsv["frame"][y1 + my:y2 - my, x1 + mx:x2 - mx].reshape(-1, 3)
    if len(patch) < 20:
        print("Box too small to read a colour from.")
        return False
    h, s, v = (int(c) for c in np.median(patch, axis=0))
    if s < 60:
        print(f"Object is low-saturation (S={s}): grey/white/black objects track badly by colour.")
    hsv["lo"] = np.array([max(0, h - 10), max(40, s - 60), max(40, v - 60)])
    hsv["hi"] = np.array([min(179, h + 10), 255, 255])
    print(f"tracking colour around H={h} S={s} V={v}")
    return True


def wrap(a):
    """Wrap an angle difference into (-pi/2, pi/2]: a line at 90 deg and -90 deg is the same line."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


def grab():
    """Read a frame and measure the features.
    Returns (frame, f, angle_ok, centre_px); f is None if the object isn't seen."""
    ok, frame = cap.read()
    if not ok:
        return None, None, False, None
    hsv["frame"] = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if hsv["lo"] is None:
        return frame, None, False, None
    mask = cv2.inRange(hsv["frame"], hsv["lo"], hsv["hi"])
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return frame, None, False, None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < MIN_AREA:
        return frame, None, False, None
    m = cv2.moments(c)
    u, v = m["m10"] / m["m00"], m["m01"] / m["m00"]
    # second-order central moments -> orientation and elongation of the blob
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
    spread = np.sqrt(((mu20 - mu02) / 2) ** 2 + mu11 ** 2)
    l1, l2 = (mu20 + mu02) / 2 + spread, (mu20 + mu02) / 2 - spread   # eigenvalues = axis variances
    angle_ok = l2 > 0 and np.sqrt(l1 / l2) >= ELONG_MIN
    h, w = frame.shape[:2]
    f = np.array([(u - w / 2) / (w / 2), (v - h / 2) / (h / 2), np.log(np.sqrt(area)), theta])
    cv2.drawContours(frame, [c], -1, (0, 255, 0), 2)
    if angle_ok:   # draw the long axis
        d = 40 * np.array([np.cos(theta), np.sin(theta)])
        cv2.line(frame, (int(u - d[0]), int(v - d[1])), (int(u + d[0]), int(v + d[1])), (255, 0, 255), 2)
    return frame, f, angle_ok, (int(u), int(v))


def diff(f1, f0):
    """Feature difference, with the angle wrapped."""
    d = f1 - f0
    d[3] = wrap(d[3])
    return d


def settle_and_measure(n=6):
    """Wait for the arm to stop, then average the features over a few frames."""
    time.sleep(0.4)
    fs, oks = [], []
    for _ in range(n):
        frame, f, ok, _ = grab()
        if frame is not None:
            cv2.imshow(win, frame)
            cv2.waitKey(1)
        if f is not None:
            fs.append(f)
            oks.append(ok)
    if len(fs) < n // 2:
        return None, False
    fs = np.array(fs)
    mean = fs.mean(axis=0)
    mean[3] = fs[0, 3] + np.mean([wrap(a - fs[0, 3]) for a in fs[:, 3]])   # average angles safely
    return mean, all(oks)


def measure_J(qv):
    """Nudge each of the 5 joints by PROBE counts; column k = feature change / counts moved."""
    f0, ok0 = settle_and_measure()
    if f0 is None:
        return None
    cols, angle_seen = [], ok0
    for k in range(5):
        dq = np.zeros(5)
        dq[k] = PROBE[k] if qv[k] + PROBE[k] <= hi[k] else -PROBE[k]
        command(qv + dq)
        f1, ok1 = settle_and_measure()
        command(qv)
        if f1 is None:
            print(f"Lost the object while probing {NAMES[k]}.")
            return None
        col = diff(f1, f0) / dq[k]
        if not (ok0 and ok1):
            col[3] = 0.0
            angle_seen = False
        cols.append(col)
        settle_and_measure(2)
    Jm = np.column_stack(cols)
    sv = np.linalg.svd(Jm[:3], compute_uv=False)
    print("singular values of the x/y/size rows:", np.round(sv, 5))
    if sv[-1] < 1e-3 * sv[0]:
        print("These 5 joints can't independently move x, y and size in this pose. Try another pose.")
        return None
    if not angle_seen:
        print("Object looks round, so its angle is ignored (roll still helps centre it).")
    return Jm


def control(Jm, e, angle_ok, qv):
    """Damped least-squares step for the task, plus a null-space pull toward the rest posture."""
    W = np.diag([1.0, 1.0, 1.0, 1.0 if angle_ok else 0.0])
    Jw, ew = W @ Jm, W @ e
    smax = np.linalg.svd(Jw, compute_uv=False)[0]
    lam2 = (DAMP * smax) ** 2
    Jpinv = Jw.T @ np.linalg.inv(Jw @ Jw.T + lam2 * np.eye(4))
    task = np.zeros(5) if np.linalg.norm(ew) < DEADBAND else -GAIN * Jpinv @ ew
    null = (np.eye(5) - Jpinv @ Jw) @ (NULL_GAIN * (q_rest - qv))
    return task + null


win = "all 5 joints: click object, space = start, p = pause, r = re-measure, g = new goal, c = ask Claude, q = quit"
cv2.namedWindow(win)
cv2.setMouseCallback(win, pick)
J, goal = None, None
claude_box, claude_label, box_time, reset_goal = None, "", 0.0, False
following, coast, vel, sweep_dir = False, 0, np.zeros(5), 1
over, tick = np.zeros(5, int), 0
prev_f, prev_q, prev_ok = None, q.copy(), False
try:
    while True:
        frame, f, angle_ok, px = grab()
        if frame is None:
            continue
        h, w = frame.shape[:2]
        cv2.drawMarker(frame, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)

        if following:
            if f is not None:
                if reset_goal:              # new object: keep ITS current size and angle
                    goal[2], goal[3], reset_goal = f[2], f[3], False
                e = diff(f, goal)
                cv2.circle(frame, px, 6, (0, 0, 255), -1)
                # Broyden: fix J using what the last move really did to the features
                if prev_f is not None:
                    dq_last, df_last = q - prev_q, diff(f, prev_f)
                    if np.linalg.norm(dq_last) > 3:
                        if not (angle_ok and prev_ok):
                            df_last[3] = (J @ dq_last)[3]       # no angle info: leave that row alone
                        J += BROYDEN * np.outer(df_last - J @ dq_last, dq_last) / (dq_last @ dq_last)
                dq = control(J, e, angle_ok, q)
                prev_f, prev_q, prev_ok = f, q.copy(), angle_ok
                vel, coast = dq, COAST_FRAMES
                if dq[0] != 0:
                    sweep_dir = 1 if dq[0] > 0 else -1
            elif coast > 0:                 # lost it: keep going the same way, slowing down
                vel *= 0.88
                dq, coast = vel, coast - 1
                prev_f = None
            else:                           # still lost: sweep the base until the colour shows up
                if q[0] >= hi[0] - 5:
                    sweep_dir = -1
                elif q[0] <= lo[0] + 5:
                    sweep_dir = 1
                dq = np.zeros(5)
                dq[0] = sweep_dir * SWEEP
                prev_f = None
            dq = np.clip(dq, -MAX_STEP, MAX_STEP)
            q = command(q + dq)
            k = tick % 5                    # check one joint per frame, in turn
            raw, res, _ = pk.read2ByteTxRx(port, IDS[k], PRESENT_LOAD)
            if res != scs.COMM_SUCCESS:
                print(f"{NAMES[k]} stopped answering (E-stop?). Pausing.")
                following = False
            else:
                over[k] = over[k] + 1 if (raw & 0x3FF) > LOAD_LIMIT else 0
                if over[k] >= OVER_CHECKS:
                    print(f"{NAMES[k]} strained {OVER_CHECKS} checks in a row (load {raw & 0x3FF}). Pausing; p to resume.")
                    following = False
                    over[:] = 0
            tick += 1

        if hsv["lo"] is None:
            status = "click the object to pick its colour"
        elif not following:
            status = "press space to start" if J is None else "paused - p to resume"
        else:
            status = ("FOLLOWING" + (" +angle" if angle_ok else "")) if f is not None else \
                     ("searching..." if coast else "searching (sweep)")
        cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        for i, (name, val) in enumerate(zip(NAMES, q)):   # live joint readout
            cv2.putText(frame, f"{name} {int(val)}", (10, 50 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1)
        if claude_box is not None and time.time() - box_time < 4:   # show Claude's answer briefly
            cv2.rectangle(frame, claude_box[:2], claude_box[2:], (255, 128, 0), 2)
            cv2.putText(frame, "Claude: " + claude_label, (claude_box[0], max(15, claude_box[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 128, 0), 2)
        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in (ord(" "), ord("r")) and hsv["lo"] is not None and (J is None or key == ord("r")):
            print("Measuring the Jacobian (5 probe moves): hold the object still...")
            Jm = measure_J(q)
            if Jm is None:
                print("Couldn't measure. Try again.")
            else:
                J = Jm
                print("J (rows x, y, lnS, theta; columns", NAMES, "):\n", np.round(J, 5))
                g, _ = settle_and_measure(3)
                goal = np.array([0.0, 0.0, g[2], g[3]]) if g is not None else np.array([0, 0, 4.0, 0])
                following, prev_f = True, None
        elif key == ord("p") and J is not None:
            following, prev_f = not following, None
        elif key == ord("c"):
            if client is None:
                print("No ANTHROPIC_API_KEY set. Quit, export it in this Terminal, and run again.")
            else:
                following = False               # hold still while we wait for the answer
                request = input("\nWhat should I follow? (type in the Terminal) > ").strip()
                ok, clean = cap.read()          # a fresh frame with no drawings on it
                if request and ok:
                    print("Asking Claude...")
                    t0 = time.time()
                    box, label = ask_claude(clean, request)
                    print(f"answer in {time.time() - t0:.1f} s")
                    if box is not None:
                        hsv["frame"] = cv2.cvtColor(clean, cv2.COLOR_BGR2HSV)
                        if colour_from_box(box):
                            claude_box, claude_label, box_time = box, label, time.time()
                            print(f"Claude found '{label}' at {box}")
                            if J is None:
                                print("Press space to measure the Jacobian and start.")
                            else:
                                following, prev_f, reset_goal = True, None, True
        elif key == ord("g") and f is not None and goal is not None:
            goal[2], goal[3] = f[2], f[3]
            print("new goal: size", round(float(np.exp(f[2])), 1), "px, angle", round(float(np.degrees(f[3])), 1), "deg")
except KeyboardInterrupt:
    pass

for sid in IDS:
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
