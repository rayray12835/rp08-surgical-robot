"""Exact (analytical) inverse kinematics for the SO-101 follower arm.

Why this exists
---------------
The old IK (ik_tool_down in rp08_utils.py) is iterative: it nudges the joints over and over
until the tip lands on the target. That can get stuck (local minima) and jitter near full
stretch. This file solves the same problem with geometry instead, so the answer comes out in
one step, is always the same for the same target, and tells you honestly when a target is
out of reach.

How the arm is broken down
--------------------------
1. shoulder_pan turns the whole arm about a vertical axis. Looking from above, it just points
   the arm at the target -> one atan2.
2. shoulder_lift, elbow_flex and wrist_flex all bend in the same vertical plane, so in that
   plane the arm is a 2-link arm (upper arm + forearm) with a "hand" on the end.
3. If we know which way the tool must point (e.g. straight down), we can step back from the
   target along the hand to find where the wrist joint has to be. Then the upper arm and
   forearm form a triangle from shoulder to wrist, solved with the law of cosines.
4. wrist_roll spins the tool about its own axis. It doesn't change where the tool points,
   but the jaw tip sits 0.8 cm below that axis, so rolling swings the tip slightly sideways.
   That sideways shift is included.

All lengths are read from the MuJoCo model at start-up (not typed in by hand), so if the
model file changes, this updates by itself. Units: metres and radians.
"""
import mujoco
import numpy as np

from rp08_utils import ARM_JOINTS, TOOL_SITE


def _rot_y(theta):
    """Rotation about +y. Every pitch joint on this arm (lift, elbow, wrist flex) turns about +y."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_axis(axis, theta):
    """Rodrigues' formula: rotation by theta about a unit axis."""
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K


def _wrap(a):
    """Put an angle in [-pi, pi] so it can be compared against the joint limits."""
    return (a + np.pi) % (2 * np.pi) - np.pi


class ExactIK:
    def __init__(self, m):
        self.m = m
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
        self.lo, self.hi = m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, TOOL_SITE)

        # Measure the arm in its zero pose (all joints at 0), where the "arm frame" lines up
        # with the world frame. Every constant below is a measurement, not a guess.
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        pan, lift, elbow, wflex, roll = (d.xanchor[j].copy() for j in jids)
        tip = d.site_xpos[sid].copy()

        # Sanity checks: the geometry below assumes these axis directions.
        assert np.allclose(d.xaxis[jids[0]], [0, 0, -1], atol=1e-6), "pan axis is not -z"
        for j in jids[1:4]:
            assert np.allclose(d.xaxis[j], [0, 1, 0], atol=1e-6), "pitch axis is not +y"

        self.pan_xy = pan[:2]                         # where the pan axis meets the table plane
        self.S = np.array([lift[0] - pan[0], lift[2]])  # shoulder_lift joint in the arm plane (out, up)
        self.y_plane = lift[1] - pan[1]               # the pitch joints sit 1.8 cm to the side of the pan axis
        a1 = elbow - lift                             # upper arm: shoulder_lift -> elbow_flex
        a2 = wflex - elbow                            # forearm:   elbow_flex -> wrist_flex
        self.l1, self.l2 = np.hypot(a1[0], a1[2]), np.hypot(a2[0], a2[2])
        self.alpha1 = np.arctan2(a1[2], a1[0])        # direction of each link at zero pose (the 14 deg kink lives here)
        self.alpha2 = np.arctan2(a2[2], a2[0])
        self.wrist_to_rollaxis = roll - wflex         # from wrist_flex joint to a point on the roll axis
        self.rollaxis_to_tip = tip - roll             # from that point to the jaw tip (includes the 0.8 cm drop)
        self.roll_axis = d.xaxis[jids[4]].copy()

    # ----------------------------------------------------------------------------------------
    def hand_vector(self, roll):
        """Vector from the wrist_flex joint to the jaw tip, in the arm frame, before any pitch."""
        return self.wrist_to_rollaxis + _rot_axis(self.roll_axis, roll) @ self.rollaxis_to_tip

    def solve(self, target, pitch, roll=0.0, allow_reach_back=True):
        """All joint solutions that put the jaw tip at `target` with the tool tilted `pitch` below
        horizontal (pi/2 = pointing straight down) and wrist roll = `roll`.

        Returns a list of 5-element arrays (up to 4: facing/folded-back x elbow-up/down),
        keeping only the ones inside the joint limits. Set allow_reach_back=False to skip the
        folded-back poses (the arm leaning back over its own base).
        """
        target = np.asarray(target, float)
        v = self.hand_vector(roll)

        # --- Step 1: pan. Seen from above, the tip sits `e` to the side of the arm's plane.
        e = self.y_plane + v[1]
        dx, dy = target[0] - self.pan_xy[0], target[1] - self.pan_xy[1]
        rho = np.hypot(dx, dy)                        # horizontal distance from pan axis to target
        if rho <= abs(e):
            return []                                 # target is inside the pan axis "dead zone"
        vp = _rot_y(pitch) @ v                        # hand vector after tilting the tool by `pitch`
        sols = []
        # r > 0: the arm faces the target (normal). r < 0: the arm faces away and folds back over
        # its own base to reach it. Both are real poses, so both are checked against the limits.
        rs = (np.sqrt(rho**2 - e**2), -np.sqrt(rho**2 - e**2)) if allow_reach_back else (np.sqrt(rho**2 - e**2),)
        for r in rs:
            q_pan = _wrap(np.arctan2(e, r) - np.arctan2(dy, dx))

            # --- Step 2: step back from the tip along the hand to find the wrist joint.
            W = np.array([r - vp[0], target[2] - vp[2]])  # wrist_flex position in the arm plane (out, up)

            # --- Step 3: shoulder -> wrist triangle (law of cosines).
            D = W - self.S
            c = (D @ D - self.l1**2 - self.l2**2) / (2 * self.l1 * self.l2)
            if abs(c) > 1:
                continue                              # wrist point is too far (or too close) to reach
            for beta in (-np.arccos(c), np.arccos(c)):  # beta < 0 = elbow up (the normal SO-101 pose)
                u1 = np.arctan2(D[1], D[0]) - np.arctan2(self.l2 * np.sin(beta), self.l1 + self.l2 * np.cos(beta))
                q_lift = _wrap(self.alpha1 - u1)      # joints turn clockwise in this view, hence alpha - u
                q_elbow = _wrap(self.alpha2 - (u1 + beta) - q_lift)
                q_wflex = _wrap(pitch - q_lift - q_elbow)  # the three pitch joints add up to the tool tilt
                q = np.array([q_pan, q_lift, q_elbow, q_wflex, _wrap(roll)])
                if np.all(q >= self.lo - 1e-9) and np.all(q <= self.hi + 1e-9):
                    sols.append(q)
        return sols

    def solve_tool_down(self, target, roll=0.0, tilt_tol_deg=15.0, q_prev=None, step_deg=0.5):
        """Tool pointing down, allowed to lean up to `tilt_tol_deg` toward/away from the base.

        Tries exactly vertical first, then leans a little more each try, and returns the first
        pose that fits inside the joint limits. Same target in -> same answer out, every time.
        If several branches fit, picks the one closest to `q_prev` so the arm doesn't flip.

        Returns (q, pitch_used) or (None, None) if nothing fits (target out of reach).
        """
        base = np.pi / 2
        for k in range(int(tilt_tol_deg / step_deg) + 1):
            for sign in ((1,) if k == 0 else (1, -1)):
                pitch = base + sign * np.deg2rad(k * step_deg)
                sols = self.solve(target, pitch, roll, allow_reach_back=False)
                if sols:
                    if q_prev is None:
                        return sols[0], pitch           # elbow-up comes first
                    return min(sols, key=lambda q: np.abs(q - q_prev).sum()), pitch
        return None, None
