"""Builds 22_follow_claude.py from the SAFE 21_follow_all.py by exact text replacements.
Adds a slow command layer: press c, type what to follow, Claude finds it in one camera frame,
then the same safe 5-joint loop follows it. Each replacement must match exactly once."""
from pathlib import Path

here = Path(__file__).resolve().parent.parent
src = (here / "21_follow_all.py").read_text()
if "TORQUE_LIMIT_REG" not in src:
    raise SystemExit("21_follow_all.py has no safety layer; run tools/make_21_safe.py first.")

ASK = '''client = anthropic.Anthropic() if os.environ.get("ANTHROPIC_API_KEY") else None


def ask_claude(frame, request):
    """Send ONE frame and your request to Claude. Returns ((x1, y1, x2, y2), label) in full-size
    pixels, or (None, None). This takes seconds, so it is only used to choose WHAT to follow;
    the fast local loop does the following."""
    h, w = frame.shape[:2]
    scale = 640 / w                                   # send a 640-wide copy: fewer tokens, faster
    small = cv2.resize(frame, (640, int(round(h * scale))))
    ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    prompt = (f"This is a {small.shape[1]}x{small.shape[0]} image from a robot arm's wrist camera. "
              f"Find: {request}. Reply with ONLY JSON, no other text: "
              '{"found": true or false, "box": [x1, y1, x2, y2], "label": "short name"} '
              "where box is the object's bounding box in pixels of this image.")
    msg = client.messages.create(model=MODEL, max_tokens=200, messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                     "data": base64.b64encode(jpg.tobytes()).decode()}},
        {"type": "text", "text": prompt}]}])
    text = msg.content[0].text
    try:
        ans = json.loads(text[text.find("{"):text.rfind("}") + 1])
    except ValueError:
        print("Claude's reply wasn't JSON:", text)
        return None, None
    if not ans.get("found"):
        print("Claude couldn't find it in this frame.")
        return None, None
    x1, y1, x2, y2 = (int(round(c / scale)) for c in ans["box"])
    return (max(0, x1), max(0, y1), min(w, x2), min(h, y2)), ans.get("label", request)


def colour_from_box(box):
    """Set the tracking colour from the middle half of Claude's box (avoids the background at the edges)."""
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) // 4, (y2 - y1) // 4
    patch = hsv["frame"][y1 + my:y2 - my, x1 + mx:x2 - mx].reshape(-1, 3)
    if len(patch) < 20:
        print("Box too small to read a colour from.")
        return False
    h, s, v = (int(c) for c in np.median(patch, axis=0))
    if s < 60:
        print(f"Object is low-saturation (S={s}): grey/white/black objects track badly by colour.")
    hsv["lo"] = np.array([max(0, h - 10), max(40, s - 60), max(40, v - 60)])
    hsv["hi"] = np.array([min(179, h + 10), 255, 255])
    print(f"tracking colour around H={h} S={s} V={v}")
    return True


'''

KEY = '''        elif key == ord("c"):
            if client is None:
                print("No ANTHROPIC_API_KEY set. Quit, export it in this Terminal, and run again.")
            else:
                following = False               # hold still while we wait for the answer
                request = input("\\nWhat should I follow? (type in the Terminal) > ").strip()
                ok, clean = cap.read()          # a fresh frame with no drawings on it
                if request and ok:
                    print("Asking Claude...")
                    t0 = time.time()
                    box, label = ask_claude(clean, request)
                    print(f"answer in {time.time() - t0:.1f} s")
                    if box is not None:
                        hsv["frame"] = cv2.cvtColor(clean, cv2.COLOR_BGR2HSV)
                        if colour_from_box(box):
                            claude_box, claude_label, box_time = box, label, time.time()
                            print(f"Claude found '{label}' at {box}")
                            if J is None:
                                print("Press space to measure the Jacobian and start.")
                            else:
                                following, prev_f, reset_goal = True, None, True
'''

edits = [
    ('"""Step 21 (real hardware): follow a coloured object with ALL 5 joints.',
     '"""Step 22 (real hardware): tell Claude what to follow, then follow it with all 5 joints.\n'
     'Press c, type e.g. "the yellow sticky note" in the Terminal. One frame goes to the Claude API,\n'
     'which returns a box around that object. The box sets the tracking colour, and the same safe\n'
     'visual-servoing loop as step 21 does the following. Claude never sends joint commands.\n'
     'Needs an API key from console.anthropic.com (paid per call):  export ANTHROPIC_API_KEY=...\n'
     '\nEverything below is step 21:'),
    ('    python 21_follow_all.py', '    python 22_follow_claude.py'),
    ('import time\n', 'import base64\nimport json\nimport os\nimport time\n'),
    ('import scservo_sdk as scs\n', 'import scservo_sdk as scs\nimport anthropic\n'),
    ('QMIN, QMAX = 60.0, 4035.0\n', 'QMIN, QMAX = 60.0, 4035.0\nMODEL = "claude-sonnet-5-5"\n'),
    ('def wrap(a):\n', ASK + 'def wrap(a):\n'),
    ('J, goal = None, None\n',
     'J, goal = None, None\n'
     'claude_box, claude_label, box_time, reset_goal = None, "", 0.0, False\n'),
    ('            if f is not None:\n                e = diff(f, goal)\n',
     '            if f is not None:\n'
     '                if reset_goal:              # new object: keep ITS current size and angle\n'
     '                    goal[2], goal[3], reset_goal = f[2], f[3], False\n'
     '                e = diff(f, goal)\n'),
    ('q = quit"\ncv2.namedWindow(win)', 'c = ask Claude, q = quit"\ncv2.namedWindow(win)'),
    ('        cv2.imshow(win, frame)\n        key = cv2.waitKey(1) & 0xFF\n',
     '        if claude_box is not None and time.time() - box_time < 4:   # show Claude\'s answer briefly\n'
     '            cv2.rectangle(frame, claude_box[:2], claude_box[2:], (255, 128, 0), 2)\n'
     '            cv2.putText(frame, "Claude: " + claude_label, (claude_box[0], max(15, claude_box[1] - 8)),\n'
     '                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 128, 0), 2)\n'
     '        cv2.imshow(win, frame)\n        key = cv2.waitKey(1) & 0xFF\n'),
    ('        elif key == ord("g")', KEY + '        elif key == ord("g")'),
]

for old, new in edits:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"Expected 1 match, found {n}:\n{old}")
    src = src.replace(old, new)
out = here / "22_follow_claude.py"
out.write_text(src)
print("wrote", out)
