"""Offline check of 22_follow_claude.py's new functions with a FAKE Claude (no API call, no arm).
Draws a yellow square on a 1280x720 frame, fakes Claude's JSON answer in 640-wide pixels,
and checks the box is scaled back correctly and the colour picked is yellow."""
import ast
import base64
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

src = (Path(__file__).resolve().parent.parent / "22_follow_claude.py").read_text()
ns = {"np": np, "cv2": cv2, "json": json, "base64": base64, "MODEL": "fake",
      "hsv": {"lo": None, "hi": None, "frame": None}}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("ask_claude", "colour_from_box"):
        exec(compile(ast.Module([node], []), "22", "exec"), ns)

frame = np.full((720, 1280, 3), 60, np.uint8)
cv2.rectangle(frame, (800, 300), (1000, 500), (0, 230, 255), -1)       # yellow square (BGR)


class FakeMessages:
    def create(self, **kw):
        img = kw["messages"][0]["content"][0]["source"]["data"]
        small = cv2.imdecode(np.frombuffer(base64.b64decode(img), np.uint8), cv2.IMREAD_COLOR)
        print("image sent to Claude:", small.shape[1], "x", small.shape[0])
        # the square is at 800-1000 x 300-500 full size = 400-500 x 150-250 at 640 wide
        reply = 'Sure! {"found": true, "box": [400, 150, 500, 250], "label": "yellow square"}'
        return SimpleNamespace(content=[SimpleNamespace(text=reply)])


ns["client"] = SimpleNamespace(messages=FakeMessages())
box, label = ns["ask_claude"](frame, "the yellow square")
print("box in full-size pixels:", box, "label:", label, "(expected (800, 300, 1000, 500))")
ns["hsv"]["frame"] = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
ns["colour_from_box"](box)
mask = cv2.inRange(ns["hsv"]["frame"], ns["hsv"]["lo"], ns["hsv"]["hi"])
print("mask pixels:", int(mask.sum() / 255), "(square is", 201 * 201, "px)")
