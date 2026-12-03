"""Protective separation distance for the RP08 arm (ISO/TS 15066, speed and separation monitoring).

Run:  python separation_distance.py      (plain Python, no other libraries needed)

What it answers:
  1. How far from a person must the arm STOP, given it is already moving at SLOW speed?
  2. How far would it need to stop if it were still at FULL speed?
  3. How far out must the SLOW zone start so the arm has slowed down before the person
     reaches the STOP zone?

The formula (ISO/TS 15066, clause 5.5.4.2.3):

    S_p = S_h + S_r + S_s + C + Z_d + Z_r

    S_h = v_h * (T_r + T_s)   how far the PERSON moves while the robot reacts and stops
    S_r = v_r * T_r           how far the ROBOT moves before it even starts stopping
    S_s                       how far the robot travels while braking
    C                         intrusion distance (a body part reaching past the detection edge)
    Z_d                       how wrong the camera can be about where the person is
    Z_r                       how wrong the robot can be about where it is

Every input is in the block below with where it came from. Change a number, run it again.
"""

# ---------------- INPUTS (metres, seconds) ----------------

# Person
V_H = 1.6        # walking approach speed, ISO 13855. CHECK: ISO 13855 uses 2.0 m/s for hand/arm
                 # reaching when the distance works out under 0.5 m. Decide which applies to us.

# Reaction time T_r = camera + processing + robot
T_CAMERA = 0.033      # one depth frame at 30 fps (Orbbec Astra Pro spec)
T_PROCESSING = 0.050  # PLACEHOLDER: Alisha's person detection time, until she measures it
T_ROBOT = 0.017       # one control loop at 60 Hz (our controller)

# Robot speed at the tool tip (from 11_stopping_test.py, joint cap 2 rad/s)
V_R_FULL = 1.25  # worst case over the phantom area at full speed (all joints at the cap)
V_R_SLOW = 0.37  # same, at SLOW (30% of full)

# Robot stopping (from the MuJoCo simulation, worst of 18 trials each, from 11_stopping_test.py)
T_S_FULL, S_S_FULL = 0.140, 0.0048   # stopping from full speed: 140 ms, 4.8 mm
T_S_SLOW, S_S_SLOW = 0.050, 0.0011   # stopping from SLOW speed: 50 ms, 1.1 mm

# Uncertainties and intrusion
C = 0.0          # TO DECIDE (Muniba): intrusion distance from ISO 13855 for our detection method
Z_D = 0.0        # TO MEASURE (Alisha): person position uncertainty of the depth camera
Z_R = 0.005      # PLACEHOLDER: robot position uncertainty, until Razan's repeatability test

# What the code uses right now (rp08_safety.py, PERSON zones)
CURRENT_STOP = 0.30
CURRENT_SLOW = 0.50

# ---------------- CALCULATION ----------------

T_R = T_CAMERA + T_PROCESSING + T_ROBOT


def protective_distance(v_r, t_s, s_s):
    """S_p for a robot moving at v_r that takes t_s seconds and s_s metres to stop."""
    terms = {
        "S_h  person moving  v_h*(T_r+T_s)": V_H * (T_R + t_s),
        "S_r  robot reacting v_r*T_r": v_r * T_R,
        "S_s  robot braking": s_s,
        "C    intrusion": C,
        "Z_d  camera uncertainty": Z_D,
        "Z_r  robot uncertainty": Z_R,
    }
    return sum(terms.values()), terms


def show(title, total, terms):
    print(title)
    for name, value in terms.items():
        print(f"    {name:<36s} {value * 100:6.1f} cm")
    print(f"    {'TOTAL S_p':<36s} {total * 100:6.1f} cm\n")


print(f"Reaction time T_r = {T_CAMERA*1000:.0f} + {T_PROCESSING*1000:.0f} + {T_ROBOT*1000:.0f} ms "
      f"= {T_R*1000:.0f} ms\n")

stop_min, terms = protective_distance(V_R_SLOW, T_S_SLOW, S_S_SLOW)
show("1) Minimum STOP distance (arm already at SLOW speed):", stop_min, terms)

full_min, terms = protective_distance(V_R_FULL, T_S_FULL, S_S_FULL)
show("2) Minimum STOP distance if the arm were still at FULL speed:", full_min, terms)

# 3) The SLOW zone has to start far enough out that, by the time the person reaches the STOP
#    zone, the arm has already slowed down. While the arm reacts (T_r) and decelerates
#    (at most T_S_FULL), the gap can close by up to (v_h + v_r_full) * (T_r + T_S_FULL).
closing = (V_H + V_R_FULL) * (T_R + T_S_FULL)
slow_min = stop_min + closing
print("3) Minimum SLOW distance (so the arm is slow before the STOP zone):")
print(f"    STOP distance from (1)               {stop_min * 100:6.1f} cm")
print(f"    + gap closed while slowing down      {closing * 100:6.1f} cm   (v_h + v_r_full) * (T_r + T_s_full)")
print(f"    {'TOTAL':<36s} {slow_min * 100:6.1f} cm\n")

print("Compared with the code right now:")
for name, current, needed in (("STOP", CURRENT_STOP, stop_min), ("SLOW", CURRENT_SLOW, slow_min)):
    verdict = "OK" if current >= needed else f"TOO SMALL, needs at least {needed * 100:.0f} cm"
    print(f"    {name}: {current * 100:.0f} cm -> {verdict}")
print("\nRemember C and Z_d are still 0 here, so the real numbers will be bigger.")
