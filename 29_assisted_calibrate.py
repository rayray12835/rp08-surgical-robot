"""Step 29: the arm moves the wrist camera through 20 poses. After each move it waits:
you slide/tilt the board until it is fully in view, then press Enter (or space) in the
camera window to keep it, s to skip, q to stop. Then it moves to the next pose.

Before running:
  - Close 26_calibrate_camera.py (it holds the camera) and 24_mirror.py (it holds the servo port).
  - Torque off, put the arm in the home pose by hand: camera pointing down, whole board in view.
  - Base clamped, hand on the E-stop.

    source ~/lerobot-env/bin/activate
    python 29_assisted_calibrate.py /dev/tty.usbmodem5C842879111 --cam 0

Writes rp08_camera.json (same format as 26) and saves every kept view to calib_views/.
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import scservo_sdk as scs

args = sys.argv[1:]
if not args or args[0].startswith("--"):
    sys.exit("Usage: python 29_assisted_calibrate.py /dev/tty.usbmodemXXXX --cam 0")
PORT = args[0]
CAM = int(args[args.index("--cam") + 1]) if "--cam" in args else 0

# Board
PATTERN = (9, 6)          # inner corners
SQUARE = 12.4             # mm, measured over 5 squares with calipers
MIN_VIEWS = 15            # calibrate only if at least this many views were kept

# Servos (Feetech STS3215 registers)
IDS = [1, 2, 3, 4, 5]
TORQUE_ENABLE, ACCEL, GOAL_POS, GOAL_SPEED = 40, 41, 42, 46
PRESENT_POS, PRESENT_LOAD = 56, 60
DEG = 4096 / 360                      # counts per degree
LOAD_LIMIT = 500                      # out of 1000; higher means it's pushing on something
SEG = 1.5                             # seconds per move
RATE = 50                             # commands per second during a move

# Poses: degrees away from home for (pan = ID 1, wrist flex = ID 4, wrist roll = ID 5).
# Wrist flex only goes one way from home because home is at its stop;
# "+" here means away from that stop. You show the script which way that is at the start.
POSES = [
    (0, 0, 0), (0, 10, 0), (0, 20, 0), (0, 30, 0),
    (0, 0, 20), (0, 0, 40), (0, 0, -20), (0, 0, -40),
    (0, 20, 30), (0, 20, -30), (0, 30, 45), (0, 30, -45),
    (8, 0, 0), (-8, 0, 0), (8, 15, 20), (-8, 15, -20),
    (0, 40, 0), (0, 10, 60), (0, 10, -60), (0, 35, 60),
]

# ---------- servos ----------
port = scs.PortHandler(PORT)
pk = scs.PacketHandler(0)
if not port.openPort() or not port.setBaudRate(1_000_000):
    sys.exit(f"Couldn't open {PORT}. Is 24_mirror.py still running?")


def read2(sid, addr):
    v, res, _ = pk.read2ByteTxRx(port, sid, addr)
    return v if res == scs.COMM_SUCCESS else None


def read_all():
    out = {}
    for sid in IDS:
        out[sid] = read2(sid, PRESENT_POS)
        if out[sid] is None:
            sys.exit(f"ID {sid} didn't answer. E-stop released? GND connected?")
    return out


# The servos have no limits saved, so learn which way wrist flex is free by having you show it.
for sid in IDS:
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 0)
at_stop = read_all()[4]
input("\nTorque is off. By hand, tilt WRIST FLEX (motor 4) about 20 deg AWAY from its stop,\n"
      "hold it there, and press Enter.")
moved = read_all()[4] - at_stop
if abs(moved) < 5 * DEG:
    sys.exit(f"Wrist flex only moved {abs(moved) / DEG:.1f} deg. Rerun and move it further.")
flex_dir = 1 if moved > 0 else -1
print(f"Got it: wrist flex is free in the {'+' if flex_dir > 0 else '-'} count direction.")
input("Now put the arm back in the home pose (whole board in view) and press Enter.")
home = read_all()

sign = {1: 1, 4: flex_dir, 5: 1}


def pose_counts(pose):
    out = dict(home)
    for sid, deg in zip((1, 4, 5), pose):
        out[sid] = home[sid] + sign[sid] * deg * DEG
    return out


targets = [pose_counts(p) for p in POSES]
for k, t in enumerate(targets):
    for sid, c in t.items():
        if not 50 <= c <= 4045:
            sys.exit(f"Pose {k + 1} would put ID {sid} at {int(c)}, outside the safe count range. Not running.")

sync = scs.GroupSyncWrite(port, pk, GOAL_POS, 2)


def send(t):
    sync.clearParam()
    for sid, c in t.items():
        c = int(round(c))
        sync.addParam(sid, [c & 0xFF, (c >> 8) & 0xFF])
    sync.txPacket()


def hold_here():
    send({sid: p for sid in IDS if (p := read2(sid, PRESENT_POS)) is not None})


# ---------- camera ----------
cap = cv2.VideoCapture(CAM)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    sys.exit(f"Camera {CAM} didn't open. Is 26_calibrate_camera.py still running?")

objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


img_pts = []        # kept corners, also drawn as green dots so you can see coverage


def wait_for_board(label):
    """Live view after each move. You place the board; Enter/space keeps it, s skips, q stops."""
    for _ in range(5):
        cap.read()                          # throw away frames buffered during the move
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, PATTERN, cv2.CALIB_CB_FAST_CHECK)
        view = frame.copy()
        for pts in img_pts:
            for x, y in pts.reshape(-1, 2):
                cv2.circle(view, (int(x), int(y)), 3, (0, 200, 0), -1)
        if found:
            cv2.drawChessboardCorners(view, PATTERN, corners, found)
        cv2.putText(view, f"{label}  kept {len(img_pts)}   Enter=keep  s=skip  q=stop",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("assisted calibration", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (13, 10, ord(" ")):
            if not found:
                print("  board isn't fully found yet, adjust it and try again")
                continue
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
            return frame, corners, gray.shape[::-1]
        if key == ord("s"):
            return None
        if key == ord("q"):
            return "quit"


print(f"Wrist flex will move {'up' if flex_dir > 0 else 'down'} in counts (away from its limit).")
send(home)                                  # target = where it is, so torque-on causes no jump
for sid in IDS:
    pk.write1ByteTxRx(port, sid, ACCEL, 0)
    pk.write2ByteTxRx(port, sid, GOAL_SPEED, 1500)
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 1)
input("Arm is holding. Base clamped, hand on the E-stop? Press Enter to start.\n"
      "Then use the CAMERA WINDOW: Enter = keep, s = skip, q = stop. Hands off the board before Enter.")

os.makedirs("calib_views", exist_ok=True)
for f in os.listdir("calib_views"):          # clear the last run's images
    if f.startswith("view_") and f.endswith(".png"):
        os.remove(os.path.join("calib_views", f))
obj_pts, size = [], None
prev, ok_run = home, True
try:
    for k, goal in enumerate(targets):
        t0 = time.time()
        while (t := time.time() - t0) < SEG:
            s = 0.5 - 0.5 * math.cos(math.pi * t / SEG)
            send({sid: prev[sid] + s * (goal[sid] - prev[sid]) for sid in IDS})
            for sid in (1, 4, 5):
                raw = read2(sid, PRESENT_LOAD)
                if raw is not None and (raw & 0x3FF) > LOAD_LIMIT:
                    print(f"ID {sid} load {raw & 0x3FF} too high (touching something?). Holding here.")
                    hold_here()
                    ok_run = False
                    break
            if not ok_run:
                break
            time.sleep(1 / RATE)
        if not ok_run:
            break
        send(goal)
        prev = goal
        time.sleep(0.8)                     # let the arm stop wobbling

        now = read_all()
        reached = tuple(round((now[s] - home[s]) * sign[s] / DEG, 1) for s in (1, 4, 5))
        label = f"Pose {k + 1:2d}/{len(targets)} target {POSES[k]} reached {reached}"
        got = wait_for_board(f"Pose {k + 1}/{len(targets)}")
        if got == "quit":
            print("Stopped by you.")
            break
        if got is None:
            print(f"{label}: skipped")
            continue
        frame, corners, sz = got
        size = sz
        obj_pts.append(objp)
        img_pts.append(corners)
        cv2.imwrite(f"calib_views/view_{k + 1:02d}.png", frame)
        print(f"{label}: kept (total {len(img_pts)})")
except KeyboardInterrupt:
    print("\nStopped. Holding.")
    hold_here()

# Back to home, slowly, unless something was pushing back.
if ok_run:
    send(home)
    time.sleep(1.5)
cap.release()
cv2.destroyAllWindows()

if len(img_pts) >= MIN_VIEWS:
    # k3 fixed at 0: a ~70 deg lens doesn't need it, and with few edge views it just cancels k2.
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None,
                                                     flags=cv2.CALIB_FIX_K3)
    per_view = []
    for o, i, r, t in zip(obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj - i) ** 2, axis=2)))))
    print(f"\nViews used: {len(img_pts)}")
    print(f"RMS reprojection error: {rms:.3f} px")
    print("Per-view error (px):", [round(e, 2) for e in per_view])
    print("K =\n", np.round(K, 1))
    print("distortion =", np.round(dist.ravel(), 4))
    json.dump({"K": K.tolist(), "dist": dist.ravel().tolist(), "size": list(size),
               "rms_px": rms, "per_view_px": per_view, "square_mm": SQUARE,
               "views": len(img_pts)}, open("rp08_camera.json", "w"), indent=2)
    print("Saved rp08_camera.json")
else:
    print(f"\nOnly {len(img_pts)} views found, need {MIN_VIEWS}. Not calibrating. "
          "Raise the camera a little with the arm (more board in view) and rerun.")

input("\nSupport the arm with your hand, then press Enter to let it go limp.")
for sid in IDS:
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 0)
port.closePort()
print("Done. Torque is off.")
