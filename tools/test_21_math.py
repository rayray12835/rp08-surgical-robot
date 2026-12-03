"""Offline check of 21_follow_all.py's maths (no arm, no camera).
Pulls the functions wrap/diff/control out of the file and runs them on a made-up Jacobian."""
import ast
from pathlib import Path

import cv2
import numpy as np

src = (Path(__file__).resolve().parent.parent / "21_follow_all.py").read_text()
tree = ast.parse(src)
ns = {"np": np, "GAIN": 0.35, "DAMP": 0.05, "NULL_GAIN": 0.003, "DEADBAND": 0.03}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ("wrap", "diff", "control"):
        exec(compile(ast.Module([node], []), "21", "exec"), ns)

rng = np.random.default_rng(0)
J_true = rng.normal(0, 0.003, (4, 5))          # features per count, roughly real scale
ns["q_rest"] = np.full(5, 2048.0)

# 1) convergence: the true plant is J_true, controller uses a 20%-wrong copy
J_est = J_true * (1 + 0.2 * rng.normal(size=J_true.shape))
q = np.full(5, 2048.0)
f = np.array([0.6, -0.4, 0.3, 0.5])            # start error
for it in range(40):
    dq = ns["control"](J_est, f, True, q)
    q += dq
    f = f + J_true @ dq
print("1) error after 40 frames:", np.round(np.linalg.norm(f), 4), "(started at", round(float(np.linalg.norm([0.6, -0.4, 0.3, 0.5])), 3), ")")

# 2) null-space step leaves the features unchanged (only posture moves)
q_off = np.array([2500.0, 1800, 2300, 2048, 1500])
dq = ns["control"](J_true, np.zeros(4), True, q_off)
print("2) null step moves joints by", np.round(np.abs(dq).max(), 3), "counts, features by", np.round(np.abs(J_true @ dq).max(), 6))

# 3) angle row off when round: theta error is ignored
dq_on = ns["control"](J_true, np.array([0, 0, 0, 0.5]), True, ns["q_rest"])
dq_off = ns["control"](J_true, np.array([0, 0, 0, 0.5]), False, ns["q_rest"])
print("3) step with angle on:", np.round(np.abs(dq_on).max(), 1), "counts; off:", np.round(np.abs(dq_off).max(), 3))

# 4) wrap: 85 deg vs -85 deg is a 10 deg difference, not 170
print("4) wrap(170 deg) =", round(float(np.degrees(ns["wrap"](np.radians(170)))), 1), "deg")

# 5) moment angle on a synthetic tilted rectangle (same formula as grab())
img = np.zeros((480, 640), np.uint8)
box = cv2.boxPoints(((320, 240), (160, 50), 30)).astype(np.int32)
cv2.fillPoly(img, [box], 255)
m = cv2.moments(img, True)
mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
spread = np.sqrt(((mu20 - mu02) / 2) ** 2 + mu11 ** 2)
l1, l2 = (mu20 + mu02) / 2 + spread, (mu20 + mu02) / 2 - spread
print("5) rectangle drawn at 30 deg, measured", round(float(np.degrees(theta)), 1), "deg, elongation", round(float(np.sqrt(l1 / l2)), 2))
