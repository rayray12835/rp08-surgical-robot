"""Puts the safety layer back into 21_follow_all.py (edits it in place, keeping a copy of the
unsafe version in old/). Each replacement must match exactly once or nothing is written."""
from pathlib import Path

here = Path(__file__).resolve().parent.parent
f = here / "21_follow_all.py"
src = f.read_text()
(here / "old").mkdir(exist_ok=True)
(here / "old" / "21_follow_all_NO_SAFETY.py").write_text(src)

edits = [
    # docstring
    ('Only the 60-4035 clamp is kept (0/4095 wrap-around). The E-stop is the safety.\n',
     'Safety layer (all five, always on):\n'
     '  - each joint stays inside a box around its start pose (LIMIT, tighter for lift and elbow)\n'
     '  - each step is capped (MAX_STEP counts per frame)\n'
     '  - servo torque is capped in the servo itself (TORQUE_LIMIT, register 48)\n'
     '  - slower speed with an acceleration ramp (SPEED, ACC)\n'
     '  - it pauses if any joint strains for OVER_CHECKS checks in a row, or if a servo stops answering\n'
     'Clamp the base to the table before running. Keep the laptop out of reach of the arm.\n'),
    # constants
    ('TORQUE_ENABLE, ACCEL, GOAL_POS, GOAL_SPEED, PRESENT_POS = 40, 41, 42, 46, 56\n',
     'TORQUE_ENABLE, ACCEL, GOAL_POS, GOAL_SPEED, PRESENT_POS, PRESENT_LOAD = 40, 41, 42, 46, 56, 60\n'
     'TORQUE_LIMIT_REG = 48   # SMS_STS_TORQUE_LIMIT_L in Feetech\'s SCServo SDK (SMS_STS.h), 0-1000 = 0-100%\n'
     'LIMIT = np.array([700, 300, 300, 500, 700], float)  # counts either side of start: pan, lift, elbow, flex, roll\n'
     'MAX_STEP = 25        # counts per frame per joint (about 2.2 degrees)\n'
     'TORQUE_LIMIT = 600   # 60% of max torque: enough to move and hold, less force in a crash\n'
     'SPEED, ACC = 1500, 20   # about half of top speed; ramp of 20 x 100 steps/s^2\n'
     'LOAD_LIMIT = 600     # load (0-1000) counted as straining\n'
     'OVER_CHECKS = 3      # straining checks in a row before pausing (joints are checked in turn)\n'),
    # safety box from the start pose
    ('q = q_rest.copy()                     # commanded joint positions (counts)\n',
     'q = q_rest.copy()                     # commanded joint positions (counts)\n'
     'lo = np.maximum(QMIN, q_rest - LIMIT)   # safety box around the start pose\n'
     'hi = np.minimum(QMAX, q_rest + LIMIT)\n'),
    # slower, ramped, torque-limited
    ('    pk.write1ByteTxRx(port, sid, ACCEL, 0)\n'
     '    pk.write2ByteTxRx(port, sid, GOAL_SPEED, 3000)\n',
     '    pk.write1ByteTxRx(port, sid, ACCEL, ACC)\n'
     '    pk.write2ByteTxRx(port, sid, GOAL_SPEED, SPEED)\n'
     '    pk.write2ByteTxRx(port, sid, TORQUE_LIMIT_REG, TORQUE_LIMIT)\n'),
    # command() clamps to the box
    ('    """Clamp to the wrap-around margin and send all 5 goals in one packet."""\n'
     '    qv = np.clip(qv, QMIN, QMAX)\n',
     '    """Clamp to the safety box and send all 5 goals in one packet."""\n'
     '    qv = np.clip(qv, lo, hi)\n'),
    # probe direction respects the box
    ('        dq[k] = PROBE[k] if qv[k] + PROBE[k] <= QMAX else -PROBE[k]\n',
     '        dq[k] = PROBE[k] if qv[k] + PROBE[k] <= hi[k] else -PROBE[k]\n'),
    # sweep inside the box
    ('                if q[0] >= QMAX - 5:\n', '                if q[0] >= hi[0] - 5:\n'),
    ('                elif q[0] <= QMIN + 5:\n', '                elif q[0] <= lo[0] + 5:\n'),
    # step cap + load / contact check after every command
    ('            q = command(q + dq)\n',
     '            dq = np.clip(dq, -MAX_STEP, MAX_STEP)\n'
     '            q = command(q + dq)\n'
     '            k = tick % 5                    # check one joint per frame, in turn\n'
     '            raw, res, _ = pk.read2ByteTxRx(port, IDS[k], PRESENT_LOAD)\n'
     '            if res != scs.COMM_SUCCESS:\n'
     '                print(f"{NAMES[k]} stopped answering (E-stop?). Pausing.")\n'
     '                following = False\n'
     '            else:\n'
     '                over[k] = over[k] + 1 if (raw & 0x3FF) > LOAD_LIMIT else 0\n'
     '                if over[k] >= OVER_CHECKS:\n'
     '                    print(f"{NAMES[k]} strained {OVER_CHECKS} checks in a row (load {raw & 0x3FF}). '
     'Pausing; p to resume.")\n'
     '                    following = False\n'
     '                    over[:] = 0\n'
     '            tick += 1\n'),
    # counters
    ('following, coast, vel, sweep_dir = False, 0, np.zeros(5), 1\n',
     'following, coast, vel, sweep_dir = False, 0, np.zeros(5), 1\n'
     'over, tick = np.zeros(5, int), 0\n'),
]

for old, new in edits:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"Expected 1 match, found {n}:\n{old}")
    src = src.replace(old, new)
f.write_text(src)
print("safety layer added to", f)
