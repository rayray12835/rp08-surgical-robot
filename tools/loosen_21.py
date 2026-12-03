"""Loosens the speed limits in 21_follow_all.py (box, step cap, speed, ramp). Keeps the torque cap,
load watch and lost-contact pause. Then rebuild 22 with tools/make_22.py."""
from pathlib import Path

f = Path(__file__).resolve().parent.parent / "21_follow_all.py"
src = f.read_text()
edits = [
    ('LIMIT = np.array([700, 300, 300, 500, 700], float)',
     'LIMIT = np.array([900, 450, 450, 700, 900], float)'),
    ('MAX_STEP = 25        # counts per frame per joint (about 2.2 degrees)',
     'MAX_STEP = 40        # counts per frame per joint (3.5 deg; x30 fps = about 105 deg/s top speed)'),
    ('SPEED, ACC = 1500, 20   # about half of top speed; ramp of 20 x 100 steps/s^2',
     'SPEED, ACC = 2400, 50   # servo speed cap; ramp 50 x 100 steps/s^2 (full speed in about 0.25 s)'),
]
for old, new in edits:
    if src.count(old) != 1:
        raise SystemExit(f"not found once:\n{old}")
    src = src.replace(old, new)
f.write_text(src)
print("loosened", f)
