"""Drive the real arm from the MuJoCo sliders.

Open the "Control" panel on the right of the viewer and drag a joint's slider.
The sim arm moves, and the real arm follows it.

Safety:
  - At start the sliders are set to where the real arm already is, so nothing jumps.
  - Every target is clamped to the measured safe range in rp08_calib.json.
  - Speed is capped twice: in software (about 30 deg/s) and in the servo itself.
  - It stops and holds if a servo strains (load too high) or stops answering 3 times in a row.
  - Ctrl+C or closing the viewer makes every joint hold where it is (torque stays on).

Keep a hand on the E-stop. Drag slowly.

Run:
  mjpython 27_sim_drive.py /dev/tty.usbmodem5C842879111
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import scservo_sdk as scs

from rp08_hw import IDS, JOINTS, counts_to_rad, load_calib, rad_to_counts

PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/tty.usbmodem5C842879111"
HERE = Path(__file__).resolve().parent
SCENES = [HERE / "SO-ARM100/Simulation/SO101/rp08_scene.xml", HERE / "rp08_scene.xml"]

# STS3215 registers (same table LeRobot and 25_ik_moves.py use)
TORQUE_ENABLE, ACCEL, GOAL_POS, GOAL_SPEED = 40, 41, 42, 46
PRESENT_POS, PRESENT_LOAD = 56, 60

SPEED = 300                     # servo speed cap, counts/s (about 26 deg/s)
ACCEL_VAL = 10                  # gentle start and stop
LOAD_LIMIT = 600                # out of 1000; above this, stop and hold
SEND_HZ = 20                    # how often targets go to the real arm
MAX_STEP = np.radians(1.5)      # most a joint target can change per send (1.5 deg x 20/s = 30 deg/s)
EDGE = 20                       # extra counts kept back from each calibrated end


class Stop(Exception):
    pass


# ---------- model ----------
model = None
for path in SCENES:
    if path.exists():
        try:
            model = mujoco.MjModel.from_xml_path(str(path))
            print(f"Loaded {path.relative_to(HERE)}")
            break
        except Exception as e:
            print(f"Couldn't load {path.relative_to(HERE)}: {e}")
if model is None:
    sys.exit("No scene loaded. Check where rp08_scene.xml is.")
data = mujoco.MjData(model)

qadr, act = [], []
for name in JOINTS:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        sys.exit(f"Joint '{name}' isn't in the model.")
    a = [i for i in range(model.nu) if model.actuator_trnid[i, 0] == jid]
    if not a:
        sys.exit(f"No actuator drives '{name}' in the model.")
    qadr.append(model.jnt_qposadr[jid])
    act.append(a[0])
qadr, act = np.array(qadr), np.array(act)

# ---------- real arm ----------
zero, sign, lo, hi = load_calib()
lo, hi = lo + EDGE, hi - EDGE

port, pk = scs.PortHandler(PORT), scs.PacketHandler(0)
if not port.openPort() or not port.setBaudRate(1_000_000):
    sys.exit(f"Could not open {PORT}.")


def read_counts():
    out = []
    for sid in IDS:
        for _ in range(3):
            p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
            if res == scs.COMM_SUCCESS:
                out.append(p)
                break
        else:
            return None, sid
    return np.array(out, float), None


def hold_all():
    for sid in IDS:
        p, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_POS)
        if res == scs.COMM_SUCCESS:
            pk.write2ByteTxRx(port, sid, GOAL_POS, p)


counts, missing = read_counts()
if counts is None:
    sys.exit(f"ID {missing} didn't answer. Is the 12 V on and the E-stop released?")

# start the sim and the sliders exactly where the real arm is
q_now = counts_to_rad(counts, zero, sign)
data.qpos[qadr] = q_now
data.ctrl[act] = np.clip(q_now, model.actuator_ctrlrange[act, 0], model.actuator_ctrlrange[act, 1])
mujoco.mj_forward(model, data)

# hold the current pose first, then turn torque on, so nothing jumps
for k, sid in enumerate(IDS):
    pk.write2ByteTxRx(port, sid, GOAL_POS, int(counts[k]))
    pk.write2ByteTxRx(port, sid, GOAL_SPEED, SPEED)
    pk.write1ByteTxRx(port, sid, ACCEL, ACCEL_VAL)
    pk.write1ByteTxRx(port, sid, TORQUE_ENABLE, 1)

print("Torque ON. Open 'Control' on the right of the viewer and drag a slider slowly.")
print("Ctrl+C or close the viewer to stop. Keep a hand on the E-stop.\n")

sent = q_now.copy()
fail = np.zeros(len(IDS), int)
clamped_before = np.zeros(len(IDS), bool)
last_send = 0.0

try:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            t0 = time.time()
            with viewer.lock():
                target = data.ctrl[act].copy()
                mujoco.mj_step(model, data)
            viewer.sync()

            if t0 - last_send >= 1.0 / SEND_HZ:
                last_send = t0
                sent = sent + np.clip(target - sent, -MAX_STEP, MAX_STEP)
                raw_goal = np.round(rad_to_counts(sent, zero, sign))
                goal = np.clip(raw_goal, lo, hi).astype(int)

                clamped = raw_goal != goal
                for k in np.where(clamped & ~clamped_before)[0]:
                    print(f"{JOINTS[k]} is at its safe limit; the real arm won't go further than this.")
                clamped_before = clamped

                for k, sid in enumerate(IDS):
                    pk.write2ByteTxRx(port, sid, GOAL_POS, int(goal[k]))

                for k, sid in enumerate(IDS):
                    raw, res, _ = pk.read2ByteTxRx(port, sid, PRESENT_LOAD)
                    if res != scs.COMM_SUCCESS:
                        fail[k] += 1
                        if fail[k] >= 3:
                            raise Stop(f"{JOINTS[k]} stopped answering 3 times in a row (E-stop or power?)")
                        continue
                    fail[k] = 0
                    if (raw & 0x3FF) > LOAD_LIMIT:
                        raise Stop(f"{JOINTS[k]} load {raw & 0x3FF} is too high (something is pushing back)")

            left = model.opt.timestep - (time.time() - t0)
            if left > 0:
                time.sleep(left)
except Stop as e:
    print(f"\nSTOPPED: {e}")
except KeyboardInterrupt:
    print("\nCtrl+C")
finally:
    hold_all()
    port.closePort()
    print("Every joint is holding where it is. Torque is still on, so support the arm before you power off.")
