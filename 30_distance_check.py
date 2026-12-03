"""Step 30: check the camera calibration against a ruler.

Lay the board flat under the camera, camera pointing down. The script uses
rp08_camera.json and solvePnP to work out how far the board is from the camera,
and shows it live, averaged over the last 30 frames so it doesn't jitter.

    source ~/lerobot-env/bin/activate
    python 30_distance_check.py --cam 0

space = print the current reading to Terminal, q = quit.
"""
import json
import sys
from collections import deque

import cv2
import numpy as np

CAM = int(sys.argv[sys.argv.index("--cam") + 1]) if "--cam" in sys.argv else 0
PATTERN = (9, 6)
RUN1_F = 881.0        # average fx/fy from run 1, to show what that calibration would have said

cal = json.load(open("rp08_camera.json"))
K = np.array(cal["K"])
dist = np.array(cal["dist"])
SQUARE = cal["square_mm"]
f_now = (K[0, 0] + K[1, 1]) / 2

objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE
centre = objp.mean(axis=0)                     # middle of the corner grid, in board mm

cap = cv2.VideoCapture(CAM)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, cal["size"][0])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cal["size"][1])
if not cap.isOpened():
    sys.exit(f"Camera {CAM} didn't open. Is another script using it?")

plane_hist, tilt_hist = deque(maxlen=30), deque(maxlen=30)

while True:
    ok, frame = cap.read()
    if not ok:
        continue
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, PATTERN, cv2.CALIB_CB_FAST_CHECK)
    view = frame.copy()
    text = "board not found"
    if found:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        _, rvec, tvec = cv2.solvePnP(objp, corners, K, dist)
        R, _ = cv2.Rodrigues(rvec)
        normal = R[:, 2]                                   # board's "up" direction, in camera coords
        plane_mm = abs(float(normal @ tvec.ravel()))       # straight-line gap from camera to board plane
        tilt = np.degrees(np.arccos(min(1.0, abs(normal[2]))))   # 0 = camera square to the board
        plane_hist.append(plane_mm)
        tilt_hist.append(tilt)
        cv2.drawFrameAxes(view, K, dist, rvec, tvec, 3 * SQUARE)
        cv2.drawChessboardCorners(view, PATTERN, corners, found)
        d = np.mean(plane_hist)
        text = f"camera to board: {d / 10:.1f} cm   tilt {np.mean(tilt_hist):.1f} deg"

    cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.imshow("distance check", view)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" ") and plane_hist:
        d = np.mean(plane_hist)
        print(f"camera to board {d:.1f} mm (spread {np.std(plane_hist):.1f} mm over {len(plane_hist)} frames), "
              f"tilt {np.mean(tilt_hist):.1f} deg | run 1 calibration would say {d * RUN1_F / f_now:.1f} mm")
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
