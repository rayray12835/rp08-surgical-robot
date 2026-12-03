"""Step 25 (real hardware): the sim's ExactIK drives the real arm.

    source ~/lerobot-env/bin/activate
    python 25_ik_moves.py /dev/tty.usbmodem5C842879111 --dry     # plan + check only, nothing moves
    python 25_ik_moves.py /dev/tty.usbmodem5C842879111           # plan, check, then run
    mjpython 25_ik_moves.py /dev/tty.usbmodem5C842879111 --view  # same, with the sim mirroring live

The pipeline, for every target point (tool tip position in mm, tool pointing down):
  1. ExactIK.solve_tool_down(target, q_prev)   -> goal joint angles (radians). Joint limits used
     are the MEASURED ranges from rp08_calib.json, intersected with the model's.
  2. Plan a joint-space path from where the arm is to the goal, with cosine easing (starts and
     stops smoothly) and a peak joint speed of VMAX.
  3. Check every pose on that path in the model BEFORE moving:
        - every joint inside its measured range
        - the arm stays at least GAP_MIN from the table (min_distance, same as the sim safety code)
     A move that fails any check is refused and never sent.
  4. Run it: radians -> counts with the calibration, all 5 sent together 50 times a second.
     While moving it watches each joint: if one strains (load) or falls far behind its command
     (blocked), the arm holds where it is and the run stops.
  5. Report: forward kinematics on the MEASURED joint angles -> where the model says the tool
     ended up vs the target (mm).
The tool point is the model's gripper tip (gripperframe). Your real tool is the new bayonet mount,
so the real tip is somewhere else until the model gets the new tool geometry.
"""
import sys
import time

import mujoco
import numpy as np
import scservo_sdk as scs

from rp08_hw import IDS, JOINTS, counts_to_rad, load_calib, rad_to_counts
from rp08_ik import ExactIK
from rp08_utils import TOOL_SITE, arm_geoms, load, min_distance

args = sys.argv[1:]
DRY, VIEW = "--dry" in args, "--view" in args
PORT = next((a for a in args if not a.startswith("--")), "/dev/tty.usbmodem5C842879111")

# Tool-tip targets, mm, model frame: x forward from the base, y to the left, z up from the table.
TOUR_MM = [(250, 0, 120), (250, 100, 100), (180, 120, 80), (180, -120, 80), (250, -100, 100), (250, 0, 120)]
# (with your measured ranges, tool-down reach tops out around z = 120 mm at x = 220-250 mm)
VMAX = np.radians(60)     # peak joint speed during a move
RATE = 50                 # setpoints per second
GAP_MIN = 0.030           # m, closest the arm may come to the table
TORQUE_ENABLE, ACCEL, GOAL_POS, GOAL_SPEED, PRESENT_POS, PRESENT_LOAD = 40, 41, 42, 46, 56, 60
TORQUE_LIMIT_REG, TORQUE_LIMIT = 48, 600
LOAD_LIMIT, OVER_CHECKS = 650, 4    # straining checks in a row (each joint checked every 5th tick)
LAG_LIMIT = np.radians(15)          # measured angle this far behind the command = blocked

# ------------------------------------------------------------------ model, calibration, limits
m, d = load()
adr = [m.joint(n).qposadr[0] for n in JOINTS]
site = m.site(TOOL_SITE).id
table = m.geom("table").id
arm = [g for g in arm_geoms(m) if m.body(m.geom_bodyid[g]).name != "shoulder"]
zero, sign, lo_c, hi_c = load_calib()
r1, r2 = counts_to_rad(lo_c, zero, sign), counts_to_rad(hi_c, zero, sign)   # sign -1 swaps the ends
ik = ExactIK(m)
ik.lo = np.maximum(ik.lo, np.minimum(r1, r2))      # measured range AND model range
ik.hi = np.minimum(ik.hi, np.maximum(r1, r2))


def fk(q):
    d.qpos[adr] = q
    mujoco.mj_kinematics(m, d)
    return d.site_xpos[site].copy()


def table_gap(q):
    d.qpos[adr] = q
    mujoco.mj_kinematics(m, d)
    return min_distance(m, d, arm, table)[0]


def plan(q0, q1):
    """Cosine-eased joint path. Peak speed of a cosine ease is pi/2 x the average, hence the pi/2."""
    n = max(2, int(np.ceil(np.abs(q1 - q0).max() / VMAX * RATE * np.pi / 2)))
    s = (1 - np.cos(np.linspace(0, np.pi, n + 1))) / 2
    return q0 + np.outer(s, q1 - q0)


def check(path):
    """Every pose inside the limits and clear of the table. A start pose that is already outside
    the range or close to the table is allowed, as long as the path doesn't make it worse."""
    lo = np.minimum(ik.lo, np.minimum(path[0], path[-1]))   # both ends are real poses: allowed
    hi = np.maximum(ik.hi, np.maximum(path[0], path[-1]))
    out = (path < lo - 1e-6) | (path > hi + 1e-6)              # (steps x joints) True where outside
    if out.any():
        j = int(np.argmax(out.any(axis=0)))                     # first joint that goes outside
        return False, f"{JOINTS[j]} leaves its measured range", None
    g0 = table_gap(path[0])
    floor = min(GAP_MIN, g0) - 0.002
    gaps = [table_gap(q) for q in path[::2]] + [table_gap(path[-1])]
    if min(gaps) < floor:
        return False, f"comes within {min(gaps) * 1000:.0f} mm of the table", min(gaps)
    return True, "ok", min(gaps)


# ------------------------------------------------------------------ hardware
if not DRY:
    port, pk = scs.PortHandler(PORT), scs.PacketHandler(0)
    if not port.openPort() or not port.setBaudRate(1_000_000):
        sys.exit(f"Could not open {PORT}.")
    sync = scs.GroupSyncWrite(port, pk, GOAL_POS, 2)


def read_counts():
    c = []
    for sid in IDS:
        p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
        if res != scs.COMM_SUCCESS:
            sys.exit(f"ID {sid} didn't answer. Is the E-stop released?")
        c.append(p)
    return np.array(c, float)


def send(q):
    sync.clearParam()
    for sid, t in zip(IDS, np.round(rad_to_counts(q, zero, sign)).astype(int)):
        sync.addParam(sid, [int(t) & 0xFF, (int(t) >> 8) & 0xFF])
    sync.txPacket()


def hold_and_stop(msg):
    volts = [pk.read1ByteTxRx(port, sid, 62)[0] / 10 for sid in IDS]
    msg += f" | servo volts {volts}"
    for sid in IDS:
        p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
        if res == scs.COMM_SUCCESS:
            pk.write2ByteTxRx(port, sid, GOAL_POS, p)
    raise RuntimeError(msg)


def run(path, viewer=None):
    """Stream the path at RATE Hz, watching one joint per tick for strain or lag."""
    over, fail, meas = np.zeros(5, int), np.zeros(5, int), path[0].copy()
    for i, q in enumerate(path):
        t0 = time.time()
        send(q)
        k = i % 5
        p, res, _ = pk.read2ByteTxRx(port, IDS[k], PRESENT_POS)
        ld, res2, _ = pk.read2ByteTxRx(port, IDS[k], PRESENT_LOAD)
        if res != scs.COMM_SUCCESS or res2 != scs.COMM_SUCCESS:
            fail[k] += 1                                   # one missed reply happens; 3 in a row doesn't
            if fail[k] >= 3:
                hold_and_stop(f"{JOINTS[k]} stopped answering 3 checks in a row (E-stop or power?)")
            continue
        fail[k] = 0
        new = counts_to_rad(p, zero[k], sign[k])
        if abs(new - meas[k]) > np.radians(25) and i > 5:  # can't move 25 deg in 0.1 s: a garbled reading
            continue
        meas[k] = new
        lag = abs(meas[k] - path[max(0, i - 5), k])       # compare with where it was told to be ~0.1 s ago
        over[k] = over[k] + 1 if ((ld & 0x3FF) > LOAD_LIMIT or lag > LAG_LIMIT) else 0
        if over[k] >= OVER_CHECKS:
            hold_and_stop(f"{JOINTS[k]} is blocked or straining (load {ld & 0x3FF}, "
                          f"lag {np.degrees(lag):.0f} deg)")
        if viewer is not None:
            d.qpos[adr] = meas
            mujoco.mj_forward(m, d)
            viewer.sync()
        time.sleep(max(0.0, 1 / RATE - (time.time() - t0)))


# ------------------------------------------------------------------ plan everything first
q_now = np.zeros(5) if DRY else counts_to_rad(read_counts(), zero, sign)
q_start = q_now.copy()
print("start pose (deg):", np.round(np.degrees(q_now), 1), "  tool mm:", np.round(fk(q_now) * 1000))
print(f"\n{'target mm':>18} | {'result':<44} | gap mm | time s")
moves, q_prev = [], q_now
for t in TOUR_MM:
    target = np.array(t) / 1000
    q_goal, pitch = ik.solve_tool_down(target, q_prev=q_prev)
    if q_goal is None:
        print(f"{str(t):>18} | {'out of reach with your joint ranges':<44} |")
        continue
    path = plan(q_prev, q_goal)
    ok, why, gap = check(path)
    gap_s = f"{gap * 1000:6.0f}" if gap is not None else "     -"
    sim_err = np.linalg.norm(fk(q_goal) - target) * 1000          # IK check in the model: should be ~0
    lean = f"tool {np.degrees(pitch - np.pi / 2):+.0f} deg from vertical, IK err {sim_err:.3f} mm" if ok else why
    print(f"{str(t):>18} | {lean:<44} | {gap_s} | {len(path) / RATE:5.1f}")
    if ok:
        moves.append((t, path))
        q_prev = q_goal
home = plan(q_prev, q_start)
ok, why, _ = check(home)
print(f"{'back to start':>18} | {why:<44} |        | {len(home) / RATE:5.1f}")
if ok:
    moves.append(("start", home))

if DRY:
    sys.exit("\nDry run: nothing moved.")
if not moves:
    sys.exit("\nNo move passed the checks.")

# ------------------------------------------------------------------ run
input(f"\n{len(moves)} moves passed. Base clamped, laptop out of reach, hand on the E-stop? Enter to run. ")
start_counts = read_counts()
for sid, c in zip(IDS, start_counts):
    pk.write2ByteTxRx(port, sid, GOAL_POS, int(c))      # goal = where it is, before torque on
    pk.write1ByteTxRx(port, sid, ACCEL, 0)              # we stream smooth setpoints ourselves
    pk.write2ByteTxRx(port, sid, GOAL_SPEED, 3000)
    pk.write2ByteTxRx(port, sid, TORQUE_LIMIT_REG, TORQUE_LIMIT)
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 1)

viewer = None
if VIEW:
    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(m, d)

print(f"\n{'target mm':>18} | {'model says tool reached (mm)':<30} | error mm")
try:
    for t, path in moves:
        run(path, viewer)
        time.sleep(0.4)                                   # let it settle
        q_meas = counts_to_rad(read_counts(), zero, sign)
        if t != "start":
            q_fix = path[-1] + (path[-1] - q_meas)   # aim past the goal by however far it fell short
            send(q_fix)
            time.sleep(0.4)
            q_meas = counts_to_rad(read_counts(), zero, sign)
        reached = fk(q_meas) * 1000
        err = "" if t == "start" else f"{np.linalg.norm(reached - np.array(t)):6.1f}"
        print(f"{str(t):>18} | {str(np.round(reached).astype(int).tolist()):<30} | {err}")
except RuntimeError as e:
    print(f"\nSTOPPED: {e}. Holding position.")
except KeyboardInterrupt:
    for sid in IDS:
        p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
        if res == scs.COMM_SUCCESS:
            pk.write2ByteTxRx(port, sid, GOAL_POS, p)
    print("\nCtrl-C: holding position.")

if viewer is not None:
    viewer.close()
input("\nHolding. Support the arm with your hand, then press Enter to let it go limp.")
for sid in IDS:
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 0)
port.closePort()
print("Done. Torque is off.")
