"""Step 10 (real hardware): check that all six servos answer on one chain.

Run in the LeRobot environment (not the sim one):
    source ~/lerobot-env/bin/activate
    python 10_check_servos.py /dev/tty.usbmodem5C842879111

What it does: asks each ID (1-6) "are you there?" and reads back its model, supply voltage,
temperature and current position. READ ONLY: it never turns torque on or moves anything,
so it's safe on the small 12 V 2 A supply.

What good looks like:
    every ID says OK, model 777 (= STS3215), voltage about 12 V, temperature near room temp,
    and the position number changes if you turn that servo's horn by hand and run it again.
"""
import sys

import scservo_sdk as scs   # Feetech's own SDK, installed with lerobot[feetech]

PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/tty.usbmodem5C842879111"
BAUD = 1_000_000            # LeRobot sets every servo to this during setup-motors
NAMES = {1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex",
         4: "wrist_flex", 5: "wrist_roll", 6: "gripper"}

# STS3215 register addresses (same table LeRobot uses)
ADDR_POSITION, ADDR_VOLTAGE, ADDR_TEMP = 56, 62, 63

port = scs.PortHandler(PORT)
packet = scs.PacketHandler(0)           # 0 = protocol used by STS servos
if not port.openPort():
    sys.exit(f"Could not open {PORT}. Is the USB cable in, and is the port name right?")
if not port.setBaudRate(BAUD):
    sys.exit("Could not set the baud rate.")

print(f"Checking servos on {PORT}\n")
print(f"  {'ID':>2}  {'joint':13s} {'status':8s} {'model':>5s} {'volts':>6s} {'temp':>5s} {'position (0-4095)':>18s}")
missing = []
for sid, name in NAMES.items():
    model, result, _ = packet.ping(port, sid)
    if result != scs.COMM_SUCCESS:
        print(f"  {sid:>2}  {name:13s} {'NO REPLY':8s}")
        missing.append(name)
        continue
    pos, _, _ = packet.read2ByteTxRx(port, sid, ADDR_POSITION)
    volts, _, _ = packet.read1ByteTxRx(port, sid, ADDR_VOLTAGE)
    temp, _, _ = packet.read1ByteTxRx(port, sid, ADDR_TEMP)
    flag = "" if model == 777 else "  <- not an STS3215?"
    print(f"  {sid:>2}  {name:13s} {'OK':8s} {model:>5d} {volts/10:>5.1f}V {temp:>4d}C {pos:>18d}{flag}")

port.closePort()
print()
if missing:
    print("Missing: " + ", ".join(missing))
    print("Check that servo's two cables are fully pushed in (the chain passes through every servo,")
    print("so one loose plug cuts off everything after it), then run this again.")
else:
    print("All six answered. Ready to assemble.")
