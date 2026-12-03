"""Step 26: calibrate the wrist camera (intrinsics) with a 9x6 checkerboard.

    source ~/lerobot-env/bin/activate
    python 26_calibrate_camera.py --cam 0

Live view: corners are drawn when the board is found.
space = keep this view (only when found), c = calibrate (needs 15+), q = quit.
Writes rp08_camera.json: camera matrix K, distortion, image size, RMS error.
"""
import json
import sys

import cv2
import numpy as np

CAM = int(sys.argv[sys.argv.index("--cam") + 1]) if "--cam" in sys.argv else 0
PATTERN = (9, 6)      # inner corners: 9 along a row, 6 down a column
SQUARE = 12.4       # mm, measured over 5 squares with calipers
MIN_VIEWS = 15

# Where each corner is on the real, flat board, in mm. z = 0 because the board is flat.
objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE

cap = cv2.VideoCapture(CAM)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
obj_pts, img_pts, size = [], [], None
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

while True:
    ok, frame = cap.read()
    if not ok:
        continue
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    size = gray.shape[::-1]                                   # (width, height)
    found, corners = cv2.findChessboardCorners(gray, PATTERN, cv2.CALIB_CB_FAST_CHECK)
    view = frame.copy()
    if found:
        cv2.drawChessboardCorners(view, PATTERN, corners, found)
    cv2.putText(view, f"kept {len(img_pts)}/{MIN_VIEWS}  space=keep  c=calibrate  q=quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("camera calibration", view)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" ") and not found:
        print("space pressed, but the board isn't fully found in this frame")

    if key == ord(" ") and found:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)   # sharpen to sub-pixel
        obj_pts.append(objp)
        img_pts.append(corners)
        print(f"kept view {len(img_pts)}")
    elif key == ord("c") and len(img_pts) >= MIN_VIEWS:
        rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
        print(f"\nRMS reprojection error: {rms:.3f} px")
        print("K =\n", np.round(K, 1))
        print("distortion =", np.round(dist.ravel(), 4))
        json.dump({"K": K.tolist(), "dist": dist.ravel().tolist(), "size": list(size),
                   "rms_px": rms, "square_mm": SQUARE, "views": len(img_pts)},
                  open("rp08_camera.json", "w"), indent=2)
        print("Saved rp08_camera.json")
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()