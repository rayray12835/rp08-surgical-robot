"""Step 8: check the exact IK against MuJoCo, then map where the tool-down pose can reach.

Run:  python 08_ik_exact_test.py      (no window, prints results)

Test 1 - round trip on 1000 random poses:
    pick random joint angles -> MuJoCo computes where the jaw tip ends up (forward kinematics)
    -> exact IK is asked to get back to that tip -> MuJoCo checks where the IK's answer puts the tip.
    If the IK is right, the tip lands on the same spot (error ~0) every time.
Test 2 - speed: exact IK vs the old iterative IK.
Test 3 - reach table: for the tool pointing down, which spots (distance out x height) are reachable.
"""
import time

import mujoco
import numpy as np

from rp08_ik import ExactIK
from rp08_utils import ARM_JOINTS, TOOL_SITE, ik_tool_down, load

m, d = load()
ik = ExactIK(m)
sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)
jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
qadr = [m.jnt_qposadr[j] for j in jids]


def tip_of(q):
    """Forward kinematics with MuJoCo: joint angles -> jaw tip position (m) and tool direction."""
    d.qpos[:] = 0
    d.qpos[qadr] = q
    mujoco.mj_kinematics(m, d)
    return d.site_xpos[sid].copy(), d.site_xmat[sid].reshape(3, 3)[:, 0].copy()


print("Model measurements used by the IK:")
print(f"  shoulder_lift joint: {ik.S[0]*100:.2f} cm out from pan axis, {ik.S[1]*100:.2f} cm above table")
print(f"  upper arm {ik.l1*100:.2f} cm, forearm {ik.l2*100:.2f} cm, "
      f"upper-arm kink {90 - np.degrees(ik.alpha1):.1f} deg")
v = ik.hand_vector(0.0)
print(f"  wrist_flex -> jaw tip: {v[0]*100:.2f} cm along, {v[2]*100:.2f} cm up/down\n")

# ---------------- Test 1: round trip ----------------
rng = np.random.default_rng(0)
N = 1000
worst, n_ok, n_same_q = 0.0, 0, 0
for _ in range(N):
    q_true = rng.uniform(ik.lo, ik.hi)
    tip, _ = tip_of(q_true)
    pitch = q_true[1] + q_true[2] + q_true[3]           # tool tilt below horizontal
    sols = ik.solve(tip, pitch, q_true[4])
    if not sols:
        continue
    errs = [np.linalg.norm(tip_of(q)[0] - tip) for q in sols]
    worst = max(worst, min(errs))
    n_ok += 1
    n_same_q += any(np.allclose(q, q_true, atol=1e-6) for q in sols)
print(f"Test 1 - round trip on {N} random poses:")
print(f"  IK found a solution for {n_ok}/{N}")
print(f"  recovered the exact original joint angles in {n_same_q}/{N}")
print(f"  worst tip error: {worst*1000:.6f} mm\n")

# ---------------- Test 2: speed ----------------
target = np.array([0.24, 0.0, 0.10])
t0 = time.perf_counter()
for _ in range(200):
    ik.solve_tool_down(target)
t_exact = (time.perf_counter() - t0) / 200
t0 = time.perf_counter()
for _ in range(20):
    ik_tool_down(m, d, target)
t_old = (time.perf_counter() - t0) / 20
print("Test 2 - time per solve:")
print(f"  exact IK {t_exact*1000:.3f} ms vs old iterative IK {t_old*1000:.1f} ms\n")

# ---------------- Test 3: reach table (tool pointing down) ----------------
outs = [10, 15, 20, 25, 28, 30, 32]
ups = [0, 2, 5, 8, 10, 12, 15, 20]
print("Test 3 - tool-down reach (jaw tip position measured from the pan axis):")
print("  Y = reachable with the tool exactly vertical, ~ = reachable leaning up to 15 deg, . = out of reach")
print("  height \\ out  " + "".join(f"{o:>5d}" for o in outs) + "  cm")
for up in reversed(ups):
    row = []
    for out in outs:
        tgt = np.array([ik.pan_xy[0] + out / 100, 0.0, up / 100])
        q, pitch = ik.solve_tool_down(tgt)
        row.append(".    " if q is None else ("Y    " if abs(pitch - np.pi / 2) < 1e-9 else "~    "))
    print(f"  {up:>4d} cm       " + "".join(f"{c:>5s}" for c in row))
