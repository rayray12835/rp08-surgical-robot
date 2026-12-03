"""Step 12: where are the arm's singularities? (simulation)

Run:  python 12_singularity_map.py       (no window, prints a table)

The idea in one line: near a singularity, a tiny tool movement needs a huge joint movement.

How it measures that
--------------------
For each spot in front of the arm (tool pointing straight down), the exact IK gives the joint
angles. Then the target is nudged 0.5 mm in each direction (forward, sideways, up) and solved
again. Comparing the answers shows how many degrees the joints have to turn per mm the tool
moves. The table reports the WORST direction (the largest singular value of that
joints-per-mm matrix, which is the inverse Jacobian).

  small number  = well conditioned: the joints move a little for each mm of tool movement
  big number    = close to a singularity: the joints have to whip around to move the tool

It also converts that into the fastest the tool can move in its worst direction without any
joint going over the 2 rad/s cap in our controller.
"""
import numpy as np

from rp08_ik import ExactIK
from rp08_utils import load

m, d = load()
ik = ExactIK(m)
MAX_SPEED = 2.0      # rad/s, the joint speed cap in our controller
H = 0.0005           # 0.5 mm nudge


def deg_per_mm(target):
    """Worst-case joint degrees per mm of tool movement at `target` (None if out of reach)."""
    q0, pitch = ik.solve_tool_down(target)
    if q0 is None:
        return None
    cols = []
    for k in range(3):
        step = np.zeros(3)
        step[k] = H
        pair = []
        for sign in (1, -1):
            sols = ik.solve(target + sign * step, pitch, 0.0, allow_reach_back=False)
            if not sols:
                return None          # right at the edge of reach: counts as out of reach
            pair.append(min(sols, key=lambda q: np.abs(q - q0).sum()))
        cols.append((pair[0] - pair[1]) / (2 * H))          # rad per metre, one column per direction
    M = np.array(cols).T                                    # 5 joints x 3 directions
    worst = np.linalg.svd(M, compute_uv=False)[0]           # rad per metre in the worst direction
    return np.degrees(worst) / 1000                         # degrees per mm


outs = [10, 15, 20, 25, 28, 30]
ups = [0, 3, 6, 10]
print("Joint degrees needed per mm of tool movement, worst direction (tool pointing down)")
print("Distances are from the base's rotation axis. Phantom area = 15 to 24 cm out, 0 to 6 cm up.\n")
print("  height \\ out  " + "".join(f"{o:>8d}" for o in outs) + "   cm")
grid = {}
for up in reversed(ups):
    row = []
    for out in outs:
        v = deg_per_mm(np.array([ik.pan_xy[0] + out / 100, 0.0, up / 100]))
        grid[(out, up)] = v
        row.append("   -   " if v is None else f"{v:7.2f}")
    print(f"  {up:>4d} cm       " + " ".join(row))

phantom = [v for (o, u), v in grid.items() if 15 <= o <= 24 and u <= 6 and v is not None]
reach = [v for v in grid.values() if v is not None]
best, worst_ph, worst_all = min(reach), max(phantom), max(reach)
print(f"\nBest spot anywhere:           {best:.2f} deg per mm")
print(f"Worst spot over the phantom:  {worst_ph:.2f} deg per mm")
print(f"Worst spot in reach:          {worst_all:.2f} deg per mm  ({worst_all / worst_ph:.1f}x the phantom's worst)")
for name, v in (("over the phantom", worst_ph), ("at the worst spot", worst_all)):
    vmax = MAX_SPEED / np.radians(v * 1000)        # (2 rad/s) / (rad per metre) = metres per second
    print(f"Fastest tool speed in the worst direction {name}: {vmax:.2f} m/s before a joint hits 2 rad/s")
