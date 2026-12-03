"""Step 28: calibrate the wrist camera with the camera still and the board moved by hand.

The arm only holds the camera. You tilt and slide the board under it.
Green dots show where corners have already been captured, so you can see
which parts of the image still need the board (edges and corners matter most).

    source ~/lerobot-env/bin/activate
    python 28_handheld_calibrate.py --cam 0

space = keep this view (only when the board is found), c = calibrate (needs 15+), q = quit.
Writes rp08_camera.json and saves each kept view to calib_views/.
"""
import json
import os
import sys

import cv2
import numpy as np

CAM = int(sys.argv[sys.argv.index("--cam") + 1]) if "--cam" in sys.argv else 0
PATTERN = (9, 6)      # inner corners
SQUARE = 12.4         # mm, measured over 5 squares with calipers
MIN_VIEWS = 15

objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

os.makedirs("calib_views", exist_ok=True)
for f in os.listdir("calib_views"):          # clear old images
    if f.startswith("view_") and f.endswith(".png"):
        os.remove(os.path.join("calib_views", f))

cap = cv2.VideoCapture(CAM)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    sys.exit(f"Camera {CAM} didn't open. Is another script using it?")

obj_pts, img_pts, size = [], [], None

while True:
    ok, frame = cap.read()
    if not ok:
        continue
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    size = gray.shape[::-1]
    found, corners = cv2.findChessboardCorners(gray, PATTERN, cv2.CALIB_CB_FAST_CHECK)
    view = frame.copy()
    for pts in img_pts:                                   # coverage so far
        for x, y in pts.reshape(-1, 2):
            cv2.circle(view, (int(x), int(y)), 3, (0, 200, 0), -1)
    if found:
        cv2.drawChessboardCorners(view, PATTERN, corners, found)
    cv2.putText(view, f"kept {len(img_pts)}/{MIN_VIEWS}  space=keep  c=calibrate  q=quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("camera calibration", view)
    key = cv2.waitKey(1) & 0xFF

    if key == ord(" "):
        if not found:
            print("space pressed, but the board isn't fully found in this frame")
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
        obj_pts.append(objp)
        img_pts.append(corners)
        cv2.imwrite(f"calib_views/view_{len(img_pts):02d}.png", frame)
        print(f"kept view {len(img_pts)}")
    elif key == ord("c"):
        if len(img_pts) < MIN_VIEWS:
            print(f"need {MIN_VIEWS} views, have {len(img_pts)}")
            continue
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
        print("Saved rp08_camera.json  (press q to close)")
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
