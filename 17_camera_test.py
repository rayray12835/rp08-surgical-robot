"""Step 17: find the wrist camera and check its view.

    source ~/lerobot-env/bin/activate
    python 17_camera_test.py

Opens each camera index in turn (0, 1, 2) in a live window. The window title says which index
you're looking at and its resolution.
    n = next camera     s = save a snapshot (wrist_cam_<index>.jpg)     q = quit
The wrist camera is the one looking down past the tool. Remember its index: the demos take it as
--cam <index>. The first time, macOS asks to let Terminal use the camera: allow it, then run again.
"""
import cv2

idx = 0
while idx < 3:
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        print(f"camera {idx}: not available")
        idx += 1
        continue
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    title = f"camera {idx}  ({w}x{h})   n = next, s = snapshot, q = quit"
    print(f"showing camera {idx} at {w}x{h}")
    action = "n"
    while True:
        ok, frame = cap.read()
        if ok:
            cv2.imshow(title, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and ok:
            cv2.imwrite(f"wrist_cam_{idx}.jpg", frame)
            print(f"saved wrist_cam_{idx}.jpg")
        if key in (ord("n"), ord("q")):
            action = chr(key)
            break
    cap.release()
    cv2.destroyAllWindows()
    if action == "q":
        break
    idx += 1
print("done")
