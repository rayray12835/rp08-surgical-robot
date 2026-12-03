"""Builds 20_follow_continuous.py from 19_follow_jacobian.py by exact text replacements.
Each replacement must match exactly once, or the script stops and writes nothing."""
from pathlib import Path

here = Path(__file__).resolve().parent.parent
src = (here / "19_follow_jacobian.py").read_text()

edits = [
    # 1. docstring: describe the new behaviour
    ('"""Step 19 (real hardware): follow a coloured object using a measured image Jacobian.',
     '"""Step 20 (real hardware): continuous following with a measured image Jacobian.\n'
     'Same as step 19, but it never stops on its own: no load pause, no step cap, no box around the\n'
     'start pose, space only starts, and when the object is lost it sweeps the base to find it again.\n'
     'Only the 60-4035 clamp stays (stops the 0/4095 wrap-around). The E-stop is the safety.'),
    ('    python 19_follow_jacobian.py', '    python 20_follow_continuous.py'),
    # 2. new constant for the search sweep
    ('COAST_FRAMES = 25    # frames to keep moving after losing the object\n',
     'COAST_FRAMES = 25    # frames to keep moving after losing the object\n'
     'SWEEP = 8            # counts per frame while searching (about 0.7 degrees)\n'),
    # 3. remove the +-LIMIT box: use the full servo range minus the wrap-around margin
    ('lo = np.array([max(60, start[s] - LIMIT) for s in (PAN, TILT)], float)\n'
     'hi = np.array([min(4035, start[s] + LIMIT) for s in (PAN, TILT)], float)\n',
     'lo = np.array([60.0, 60.0])        # only the wrap-around margin is kept\n'
     'hi = np.array([4035.0, 4035.0])\n'),
    # 4. sweep direction memory
    ('following, coast, vel = False, 0, np.zeros(2)\n',
     'following, coast, vel = False, 0, np.zeros(2)\n'
     'sweep_dir = 1                      # which way the base sweeps when searching\n'),
    # 5. remove the step cap
    ('                dq = np.clip(dq, -MAX_STEP, MAX_STEP)\n', ''),
    # 6. remember which way the object went
    ('                vel, coast = dq, COAST_FRAMES\n',
     '                vel, coast = dq, COAST_FRAMES\n'
     '                if dq[0] != 0:\n'
     '                    sweep_dir = 1 if dq[0] > 0 else -1\n'),
    # 7. search instead of hold once the coast runs out
    ('            else:\n                dq = np.zeros(2)\n',
     '            else:                           # still lost: sweep the base until the colour shows up\n'
     '                if q[0] >= hi[0] - 5:\n'
     '                    sweep_dir = -1\n'
     '                elif q[0] <= lo[0] + 5:\n'
     '                    sweep_dir = 1\n'
     '                dq = np.array([sweep_dir * SWEEP, 0.0])\n'
     '                prev_s = None\n'),
    # 8. remove the load check (and its serial read)
    ('            sid = (PAN, TILT)[tick % 2]\n'
     '            raw, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_LOAD)\n'
     '            if res == scs.COMM_SUCCESS and (raw & 0x3FF) > LOAD_LIMIT:\n'
     '                print(f"ID {sid} pushed too hard, pausing.")\n'
     '                following = False\n'
     '            tick += 1\n', ''),
    # 9. status text
    ('"lost - holding"', '"searching (sweep)"'),
    # 10. space only starts; p is the only pause key
    ('elif key in (ord(" "), ord("p")) and J is not None:',
     'elif key == ord("p") and J is not None:'),
]

for old, new in edits:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"Expected 1 match, found {n}:\n{old}")
    src = src.replace(old, new)

out = here / "20_follow_continuous.py"
out.write_text(src)
print("wrote", out)
