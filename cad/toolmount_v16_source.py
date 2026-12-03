# RP08 bayonet + electromagnet tool mount, v1. Dims in mm (converted to cm for the Fusion API).
# Frame: z up = toward the gripper servo horn. z=0 = mouth of the magnet pocket.
import adsk.core, adsk.fusion, math, os
VI = adsk.core.ValueInput.createByReal
P3 = adsk.core.Point3D.create
NB = adsk.fusion.FeatureOperations.NewBodyFeatureOperation
JN = adsk.fusion.FeatureOperations.JoinFeatureOperation
CT = adsk.fusion.FeatureOperations.CutFeatureOperation
POS = adsk.fusion.ExtentDirections.PositiveExtentDirection
NEG = adsk.fusion.ExtentDirections.NegativeExtentDirection
def c(mm): return mm / 10.0

# ---- parameters (mm) ----
MAG_D, MAG_H = 25.0, 20.0          # P25/20 holding electromagnet
MAG_PROUD = 0.3                    # magnet face sits 0.3 below the pocket mouth
PLATE_D, PLATE_T = 25.0, 3.0       # steel armature disc in the tool collar
PLATE_PROUD = 0.3                  # plate stands 0.3 above collar top
RCV_R = 20.0                       # receiver radius (40 OD, same as Rumaisa's disc)
SKIRT_H = 14.0                     # bayonet skirt length below z=0
CEIL_T = 1.8                       # plastic between magnet top and the neck (wire groove lives here)
NECK_D, NECK_H, NECK_FLAT = 24.0, 6.0, -11.7   # Wrist_Roll_Follower keeps within D24 for 6 mm off the horn
CLAMP_T = 3.0                      # plastic under each M3x6 screw head, same as the original
LIP_ID, LIP_OD, LIP_H, LIP_HALF = 19.9, 24.0, 0.95, 110.0   # C-shaped locating lip around the horn
HORN_HALF = 4.95                   # horn holes on a 9.9 mm square (from robot_attachment)
COL_R = 16.0                       # collar radius (32 OD)
FIT = 0.25                         # radial clearance collar -> skirt
COL_H = 26.0
BORE_D, BORE_H = 23.3, 18.0        # handle is ~23.0 over the flutes
LUG_D, LUG_DROP, LUG_OUT = 3.0, 6.0, 3.0   # M3 screws as lugs
SLOT_W = 3.6
LOCK_DEG = 30.0
CAM_R = 48.0                       # camera centre distance from the tool axis
CAM_PCB = 38.0
CAM_HOLE = 28.00                    # camera M2 hole pitch (measured)
STANDOFF = 4.0                     # posts grow UP from the plate; board sits on top, lens down through window
WIN_X, WIN_Y = 17.0, 17.0          # square lens window
ARM_T = 6.0
BLOCK_X, BLOCK_Y0, BLOCK_Y1, BLOCK_H = 21.0, 3.0, 28.0, 19.0   # solid shoulder joining camera plate to body

POCKET_D = MAG_D + 0.2
MAG_FACE = -MAG_PROUD
POCKET_TOP = MAG_H - MAG_PROUD
SHOULDER = POCKET_TOP + CEIL_T
HORN_FACE = SHOULDER + NECK_H
COL_TOP = MAG_FACE - PLATE_PROUD
LUG_Z = COL_TOP - LUG_DROP
SKIRT_BOT = -SKIRT_H


def plane(comp, z):
    pi = comp.constructionPlanes.createInput()
    pi.setByOffset(comp.xYConstructionPlane, VI(c(z)))
    return comp.constructionPlanes.add(pi)


def profs(sk):
    oc = adsk.core.ObjectCollection.create()
    for p in sk.profiles:
        oc.add(p)
    return oc


def ext(comp, prof, dist, op, down=False, bodies=None):
    inp = comp.features.extrudeFeatures.createInput(prof, op)
    inp.setOneSideExtent(adsk.fusion.DistanceExtentDefinition.create(VI(c(dist))), NEG if down else POS)
    if bodies:
        inp.participantBodies = bodies
    return comp.features.extrudeFeatures.add(inp)


def circles(comp, z, r, pts):
    sk = comp.sketches.add(plane(comp, z))
    for (x, y) in pts:
        sk.sketchCurves.sketchCircles.addByCenterRadius(P3(c(x), c(y), 0), c(r))
    return sk


def disc(comp, z, r, h, op, down=False, bodies=None, at=(0, 0)):
    sk = circles(comp, z, r, [at])
    return ext(comp, profs(sk), h, op, down, bodies)


def radial(comp, z, r, length, op, bodies=None):
    """Cylinder along +X from the axis, radius r, centred at height z."""
    sk = comp.sketches.add(comp.yZConstructionPlane)
    p = sk.modelToSketchSpace(P3(0, 0, c(z)))
    sk.sketchCurves.sketchCircles.addByCenterRadius(p, c(r))
    for d in (POS, NEG):
        inp = comp.features.extrudeFeatures.createInput(sk.profiles.item(0), op)
        inp.setOneSideExtent(adsk.fusion.DistanceExtentDefinition.create(VI(c(length))), d)
        if bodies:
            inp.participantBodies = bodies
        f = comp.features.extrudeFeatures.add(inp)
        bb = None
        for fc in f.faces:
            bb = fc.boundingBox if bb is None else bb
            if fc.boundingBox.maxPoint.x > bb.maxPoint.x:
                bb = fc.boundingBox
        if bb is not None and bb.maxPoint.x > c(1):
            return f
        f.deleteMe()
    raise Exception('radial extrude direction failed')


def pattern(comp, feats, n):
    oc = adsk.core.ObjectCollection.create()
    for f in feats:
        oc.add(f)
    inp = comp.features.circularPatternFeatures.createInput(oc, comp.zConstructionAxis)
    inp.quantity = VI(n)
    inp.totalAngle = adsk.core.ValueInput.createByString('360 deg')
    return comp.features.circularPatternFeatures.add(inp)


def new_comp(root, name, rot_deg=0.0):
    m = adsk.core.Matrix3D.create()
    if rot_deg:
        m.setToRotation(math.radians(rot_deg), adsk.core.Vector3D.create(0, 0, 1), P3(0, 0, 0))
    occ = root.occurrences.addNewComponent(m)
    occ.component.name = name
    return occ, occ.component


def build():
    doc = app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
    des = adsk.fusion.Design.cast(app.activeProduct)
    des.designType = adsk.fusion.DesignTypes.ParametricDesignType
    root = des.rootComponent

    # ================= RECEIVER (robot side, printed) =================
    _, rc = new_comp(root, 'Receiver')
    body = disc(rc, SKIRT_BOT, RCV_R, SHOULDER - SKIRT_BOT, NB).bodies.item(0)
    body.name = 'Receiver'
    B = [body]
    sk = rc.sketches.add(plane(rc, SKIRT_BOT))                                             # camera shoulder block (joined before any cuts)
    sk.sketchCurves.sketchLines.addTwoPointRectangle(P3(c(-BLOCK_X), c(BLOCK_Y0), 0), P3(c(BLOCK_X), c(BLOCK_Y1), 0))
    ext(rc, profs(sk), BLOCK_H, JN, bodies=B)
    disc(rc, SHOULDER, NECK_D / 2, NECK_H, JN, bodies=B)                                   # neck
    sk = rc.sketches.add(plane(rc, SHOULDER))                                              # flat on neck (-X)
    sk.sketchCurves.sketchLines.addTwoPointRectangle(P3(c(-RCV_R - 2), c(-RCV_R - 2), 0), P3(c(NECK_FLAT), c(RCV_R + 2), 0))
    ext(rc, profs(sk), NECK_H + LIP_H + 1, CT, bodies=B)
    a = math.radians(LIP_HALF)                                                              # C lip, open toward -X
    sk = rc.sketches.add(plane(rc, HORN_FACE))
    Ls, As, O = sk.sketchCurves.sketchLines, sk.sketchCurves.sketchArcs, P3(0, 0, 0)
    ri, ro = LIP_ID / 2, LIP_OD / 2
    p = lambda r, t: P3(c(r * math.cos(t)), c(r * math.sin(t)), 0)
    Ls.addByTwoPoints(p(ri, -a), p(ro, -a)); As.addByCenterStartSweep(O, p(ro, -a), 2 * a)
    Ls.addByTwoPoints(p(ro, a), p(ri, a)); As.addByCenterStartSweep(O, p(ri, -a), 2 * a)
    ext(rc, profs(sk), LIP_H, JN, bodies=B)
    disc(rc, SKIRT_BOT, COL_R + FIT, SKIRT_H, CT, bodies=B)                                # skirt bore
    disc(rc, 0, POCKET_D / 2, POCKET_TOP, CT, bodies=B)                                    # magnet pocket
    hp = [(sx * HORN_HALF, sy * HORN_HALF) for sx in (-1, 1) for sy in (-1, 1)]
    ext(rc, profs(circles(rc, POCKET_TOP, 1.65, hp)), HORN_FACE - POCKET_TOP, CT, bodies=B)          # D3.3 to horn
    ext(rc, profs(circles(rc, POCKET_TOP, 3.1, hp)), HORN_FACE - CLAMP_T - POCKET_TOP, CT, bodies=B) # D6.2 counterbores
    disc(rc, POCKET_TOP, 2.8, HORN_FACE - POCKET_TOP, CT, bodies=B)                        # D5.6 horn-screw clearance
    sk = rc.sketches.add(plane(rc, POCKET_TOP))                                            # magnet lead groove (-Y)
    sk.sketchCurves.sketchLines.addTwoPointRectangle(P3(c(-1.5), c(-RCV_R - 1), 0), P3(c(1.5), 0, 0))
    ext(rc, profs(sk), CEIL_T, CT, bodies=B)
    ss = radial(rc, MAG_H / 2, 1.25, RCV_R + 1, CT, bodies=B)                # M3 set screw holding magnet
    pattern(rc, [ss], 2)
    # bayonet: axial entry slot at 0 deg + locking arc 0..(LOCK+cap) deg
    sk = rc.sketches.add(plane(rc, SKIRT_BOT))
    sk.sketchCurves.sketchLines.addTwoPointRectangle(P3(c(COL_R - 1), c(-SLOT_W / 2), 0), P3(c(RCV_R + 1), c(SLOT_W / 2), 0))
    entry = ext(rc, profs(sk), (LUG_Z + SLOT_W / 2) - SKIRT_BOT, CT, bodies=B)
    ri, ro = COL_R - 1, RCV_R + 1
    cap = math.degrees((SLOT_W / 2) / ((ri + ro) / 2))
    sw = math.radians(LOCK_DEG + cap)
    sk = rc.sketches.add(plane(rc, LUG_Z - SLOT_W / 2))
    L = sk.sketchCurves.sketchLines
    A = sk.sketchCurves.sketchArcs
    O = P3(0, 0, 0)
    L.addByTwoPoints(P3(c(ri), 0, 0), P3(c(ro), 0, 0))
    A.addByCenterStartSweep(O, P3(c(ro), 0, 0), sw)
    L.addByTwoPoints(P3(c(ro * math.cos(sw)), c(ro * math.sin(sw)), 0), P3(c(ri * math.cos(sw)), c(ri * math.sin(sw)), 0))
    A.addByCenterStartSweep(O, P3(c(ri), 0, 0), sw)
    arc = ext(rc, profs(sk), SLOT_W, CT, bodies=B)
    pattern(rc, [entry, arc], 3)
    # camera arm + plate at +Y (clear of the slots at 0/120/240 deg)
    sk = rc.sketches.add(plane(rc, SKIRT_BOT))
    L = sk.sketchCurves.sketchLines
    L.addTwoPointRectangle(P3(c(-7), c(17.5), 0), P3(c(7), c(CAM_R - CAM_PCB / 2 - 1), 0))
    L.addTwoPointRectangle(P3(c(-(CAM_PCB / 2 + 2)), c(CAM_R - CAM_PCB / 2 - 2), 0), P3(c(CAM_PCB / 2 + 2), c(CAM_R + CAM_PCB / 2 + 2), 0))
    ext(rc, profs(sk), ARM_T, JN, bodies=B)
    h = CAM_HOLE / 2
    cp = [(sx * h, CAM_R + sy * h) for sx in (-1, 1) for sy in (-1, 1)]
    ext(rc, profs(circles(rc, SKIRT_BOT + ARM_T, 2.5, cp)), STANDOFF, JN, bodies=B)            # posts up
    ext(rc, profs(circles(rc, SKIRT_BOT + ARM_T + STANDOFF, 0.9, cp)), ARM_T + STANDOFF, CT, down=True, bodies=B)  # M2 pilots
    sk = rc.sketches.add(plane(rc, SKIRT_BOT))                                                # lens window
    sk.sketchCurves.sketchLines.addTwoPointRectangle(P3(c(-WIN_X / 2), c(CAM_R - WIN_Y / 2), 0), P3(c(WIN_X / 2), c(CAM_R + WIN_Y / 2), 0))
    ext(rc, profs(sk), ARM_T, CT, bodies=B)

    # ================= COLLAR (tool side, printed) =================
    _, cc = new_comp(root, 'ToolCollar', rot_deg=LOCK_DEG)   # shown locked: lugs at 30/150/270 deg
    cb = disc(cc, COL_TOP, COL_R, COL_H, NB, down=True).bodies.item(0)
    cb.name = 'ToolCollar'
    C = [cb]
    disc(cc, COL_TOP, PLATE_D / 2 + 0.15, PLATE_T - PLATE_PROUD, CT, down=True, bodies=C)   # plate pocket
    disc(cc, COL_TOP - COL_H, BORE_D / 2, BORE_H, CT, bodies=C)                             # handle bore
    lh = radial(cc, LUG_Z, 1.25, COL_R + 1, CT, bodies=C)                                   # lug tapped holes
    pattern(cc, [lh], 3)
    radial(cc, COL_TOP - COL_H + 8, 1.25, COL_R + 1, CT, bodies=C)                          # handle set screw
    lug = radial(cc, LUG_Z, LUG_D / 2, COL_R + LUG_OUT, NB)                                 # M3 screw lugs (bought)
    lug.bodies.item(0).name = 'M3 lug screw'
    pattern(cc, [lug], 3)

    # ================= BOUGHT PARTS (reference only) =================
    _, pc = new_comp(root, 'Bought parts (reference)')
    disc(pc, MAG_FACE, MAG_D / 2, MAG_H, NB).bodies.item(0).name = 'P25-20 electromagnet'
    disc(pc, MAG_FACE, PLATE_D / 2, PLATE_T, NB, down=True).bodies.item(0).name = 'Steel armature disc'
    zb = SKIRT_BOT + ARM_T + STANDOFF
    sk = pc.sketches.add(plane(pc, zb))
    sk.sketchCurves.sketchLines.addTwoPointRectangle(P3(c(-CAM_PCB / 2), c(CAM_R - CAM_PCB / 2), 0), P3(c(CAM_PCB / 2), c(CAM_R + CAM_PCB / 2), 0))
    ext(pc, profs(sk), 1.6, NB).bodies.item(0).name = 'Wrist camera PCB'
    disc(pc, zb, 7.0, 17.0, NB, down=True, at=(0, CAM_R)).bodies.item(0).name = 'Camera lens (approx)'
    disc(pc, COL_TOP - COL_H + BORE_H, 11.5, 60, NB, down=True).bodies.item(0).name = 'Screwdriver handle (stub)'
    return doc, des


doc, des = build()
vp = app.activeViewport
cam = vp.camera
cam.viewOrientation = adsk.core.ViewOrientations.IsoTopRightViewOrientation
cam.isFitView = True
vp.camera = cam
vp.fit()
out = os.path.expanduser('~/robotic-arm/fusion_out')
vp.saveAsImageFile(os.path.join(out, 'v16_iso.png'), 1400, 1100)
cam = vp.camera
cam.viewOrientation = adsk.core.ViewOrientations.FrontViewOrientation
cam.isFitView = True
vp.camera = cam
vp.fit()
vp.saveAsImageFile(os.path.join(out, 'v16_front.png'), 1400, 1100)
print('built', [o.component.name for o in des.rootComponent.occurrences])
