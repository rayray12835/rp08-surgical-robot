# RP08: Robot Arm for Safe Human-Robot Collaboration in the OR

My capstone project at Toronto Metropolitan University (Biomedical Engineering, 2026 to 2027). Our team is building a small surgical assistant arm that slows down, stops and backs away when a person or the spine phantom gets too close, with an AR app that shows the surgeon what the robot is about to do. I'm the robot lead, so this repo is the robot side: the MuJoCo simulation, the inverse kinematics, the collision layer, the code that runs the real arm, and the CAD for our printed parts.

<p align="center">
  <img src="media/capstone-arm.jpg" width="640" alt="The SO-101 arm next to its printed control console and emergency stop">
</p>

## What's in here

**Simulation (MuJoCo, Python)**
The SO-101 arm sits in a mock OR scene (`rp08_scene.xml`) with a table, a phantom block and a movable "hand". Scripts 01 to 12 build up from viewing the arm to a full safety layer you can test by dragging an obstacle around.

**Exact inverse kinematics** (`rp08_ik.py`)
The first IK was iterative and stalled near full reach. I replaced it with a closed form solution: the pan joint is one atan2, the shoulder, elbow and wrist reduce to a two link arm solved with the law of cosines, and the wrist roll offset is included. It solved 1000 of 1000 random test poses with 0 mm error (`08_ik_exact_test.py`).

**Collision layer** (`rp08_safety.py`, `speed_scaling.py`)
Every frame it measures the closest distance between the arm and each obstacle and checks whether the next step moves the arm closer or further away. That distance sets the mode: NORMAL, SLOW (speed x0.3) or STOP. Zones use hysteresis so the arm doesn't flicker on the boundary, and in STOP a move that increases the distance is still allowed, so the arm can back away instead of freezing next to someone.

**Safety numbers** (`11_stopping_test.py`, `12_singularity_map.py`, `separation_distance.py`)
Stopping time and distance at full and SLOW speed, a map of where the arm gets close to a singularity, and the protective separation distance from ISO/TS 15066 built from those numbers.

**Real hardware** (scripts 10, 13 to 30, `rp08_hw.py`)
Servo checks and calibration for the six Feetech STS3215 servos on one bus, driving the real arm from the sim's IK and sliders, wrist camera calibration against a checkerboard (the arm moves the camera through 20 poses by itself), and visual servoing that follows an object with all five joints using a measured image Jacobian.

**CAD** (`cad/`)
STL files for our printed parts: the control console, the emergency stop housing, the camera cover, and the tool collar and receiver for the bayonet tool mount. `toolmount_v16_source.py` builds the tool mount in Fusion 360 through its Python API, so every dimension is a parameter at the top of the file.

## Media

| Real arm | Speed scaling in sim |
|---|---|
| <video src="media/capstone-arm-moving.mp4" width="300"></video> | <video src="media/capstone-speed-scaling.mp4" width="420"></video> |

If the videos don't play inline, they're in [`media/`](media/).

<p align="center">
  <img src="media/fig_block.png" width="640" alt="System block diagram">
</p>

## Run it

You need Python 3.10 to 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then download the SO-101 model files from TheRobotStudio and drop our scene next to them:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/TheRobotStudio/SO-ARM100.git
cd SO-ARM100 && git sparse-checkout set Simulation/SO101 && cd ..
cp rp08_scene.xml SO-ARM100/Simulation/SO101/
```

On a Mac the 3D window needs `mjpython` instead of `python`. Most scripts take `--headless` to print results without the window.

| Script | What it does |
|---|---|
| `01_view_arm.py` | Arm in the OR scene with every joint moving |
| `02_reach_check.py` | Reliable reach with the tool pointing down (28.6 cm) |
| `03_distance_demo.py` | Arm slows and stops as the hand comes in |
| `06_drag_target.py` | Drag a ball and the tool tip follows it using the exact IK |
| `08_ik_exact_test.py` | IK round trip on 1000 random poses |
| `09_safety_drag.py` | Same as 06 with the collision layer on |
| `11_stopping_test.py` | Stopping time and distance |
| `12_singularity_map.py` | Where the arm is badly conditioned |
| `separation_distance.py` | ISO/TS 15066 separation distance |
| `10_check_servos.py` | Reads ID, voltage, temperature and position of every servo |
| `27_sim_drive.py` | Drive the real arm from the MuJoCo sliders |
| `27_auto_calibrate.py` | Arm calibrates its own wrist camera |
| `21_follow_all.py` | Visual servoing with all five joints |

The hardware scripts take the serial port and camera index, for example:

```bash
python 21_follow_all.py /dev/tty.usbmodemXXXX --cam 0
```

Keep a hand on the emergency stop whenever the real arm is powered.

## Team

RP08, Toronto Metropolitan University. The collision rule interface in `rp08_safety.py` was agreed with my teammate Muniba, who owns the rule side; the class here is the stand in that follows our spec. The AR app lives with the rest of the team.

Built on the open source [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) arm by TheRobotStudio.
