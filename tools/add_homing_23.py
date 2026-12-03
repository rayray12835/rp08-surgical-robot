"""Adds the homing-offset step to 23_calibrate_joints.py.
Feetech STS3215: Present_Position = raw encoder - Homing_Offset (register 31, 2 bytes, EEPROM).
The offset is sign-magnitude: bits 0-10 = size, bit 11 = negative. EEPROM is write-protected
by the Lock register (55): 0 = unlocked, 1 = locked. Same registers and method as LeRobot's
Feetech code (Homing_Offset = 31, Lock = 55; homing offset = raw position - 2047 at the middle pose).
Setting it so the zero pose reads 2047 puts the 0/4095 wrap-around 180 degrees away from zero,
outside every joint's range (largest is roll, about +-160 degrees)."""
from pathlib import Path

f = Path(__file__).resolve().parent.parent / "23_calibrate_joints.py"
src = f.read_text()
edits = [
    ('TORQUE_ENABLE, PRESENT_POS = 40, 56\n',
     'TORQUE_ENABLE, PRESENT_POS = 40, 56\n'
     'HOMING_OFFSET, LOCK = 31, 55   # EEPROM homing offset (sign-magnitude, bit 11) and EEPROM lock\n'
     'HALF_TURN = 2047\n'),
    ('def read_all(n=10):',
     'def write_offset(sid, off):\n'
     '    """Write a homing offset to EEPROM (unlock, write, lock)."""\n'
     '    val = (abs(int(off)) & 0x7FF) | (0x800 if off < 0 else 0)\n'
     '    pk.write1ByteTxRx(port, sid, LOCK, 0)\n'
     '    pk.write2ByteTxRx(port, sid, HOMING_OFFSET, val)\n'
     '    pk.write1ByteTxRx(port, sid, LOCK, 1)\n'
     '    time.sleep(0.02)\n'
     '\n\n'
     'def read_all(n=10):'),
    ('zero = read_all()\nprint("   zero counts:", zero.astype(int), "\\n")\n',
     'zero = read_all()\n'
     'print("   zero counts:", zero.astype(int))\n'
     'if input("   Set homing offsets so this pose reads 2047 on every joint? Moves the 0/4095\\n"\n'
     '         "   wrap-around far away from your working range. Recommended. [y/n] ").strip().lower() == "y":\n'
     '    input("   Keep holding the arm still in the zero pose, then press Enter. ")\n'
     '    for sid in IDS:\n'
     '        write_offset(sid, 0)               # clear the old offset so we read the raw encoder\n'
     '    raw = read_all()\n'
     '    for sid, r in zip(IDS, raw):\n'
     '        write_offset(sid, r - HALF_TURN)   # raw - offset = 2047 at this pose\n'
     '    zero = read_all()\n'
     '    print("   raw encoder:", raw.astype(int), "-> now reads:", zero.astype(int))\n'
     '    if np.any(np.abs(zero - HALF_TURN) > 15):\n'
     '        print("   Some joints aren\'t near 2047. Was the arm still? Re-run before trusting this.")\n'
     'print()\n'),
]
for old, new in edits:
    if src.count(old) != 1:
        raise SystemExit(f"not found once:\n{old}")
    src = src.replace(old, new)
f.write_text(src)
print("homing step added to", f)
