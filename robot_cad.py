# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["build123d", "numpy", "numba", "mujoco"]
# ///
"""The robot's parts as solids, from the same sizes as robot.py and hand.py.

    uv run robot_cad.py      writes cad/: a STEP file for each part that is made, robot.step with all of them in place, and parts.csv, what to make and buy;
                             and prints how the parts agree with the simulated robot and what the slender ones bear

Millimetres here. A part is made (weighed by its volume) or bought (weighed by its maker's figure; only its outside is drawn). The right arm is the left one's mirror image.
"""
import csv
from collections import defaultdict

import numpy as np
from build123d import Axis, Box, Color, Compound, Cylinder, Kind, Plane, PolarLocations, Pos, Rot, chamfer, export_step, fillet, mirror, offset

import hand, robot
from robot import BASE, CHAIN, HERE, LIFT, MAST, MOUNT, STEEL, TRAY, WHEEL

LOOKS = dict(white=((.86, .87, .86), 0, .42), dark=((.045, .048, .055), .2, .5), grey=((.62, .64, .67), .85, .38), steel=((.42, .43, .45), .9, .35), rubber=((.02, .02, .02), 0, .85), glass=((.01, .02, .04), .1, .08), accent=((.95, .34, .06), 0, .45), silicone=((.35, .52, .68), 0, .6))      # colour (linear), metal, roughness
DENSITY = dict(alu=2.70e-6, steel=7.85e-6, pla=1.0e-6, pom=1.41e-6, silicone=1.15e-6)      # kg/mm3; pla: printed, with its hollows
TURN = dict(x=Rot(0, 90, 0), y=Rot(-90, 0, 0), z=Rot(0, 0, 0))
PARTS = []      # (body, name, solid, look, material or None, kg or None, what to buy)


def add(body, name, solid, look, stuff=None, kg=None, buy=""): PARTS.append((body, name, solid, look, stuff, kg, buy))
def block(x, y, z, r=0, along="z"):
    """A box from (x0, x1), (y0, y1), (z0, z1), its edges along an axis rounded."""
    b = Pos((x[0] + x[1]) / 2, (y[0] + y[1]) / 2, (z[0] + z[1]) / 2) * Box(x[1] - x[0], y[1] - y[0], z[1] - z[0]); return fillet(b.edges().filter_by(getattr(Axis, along.upper())), r) if r else b
def rod(at, r, h, along="z", inside=0): c = Cylinder(r, h); c = c - Cylinder(inside, h + 2) if inside else c; return Pos(*at) * TURN[along] * c
def ring(at, r, n, d, h, along="z", start=0): return [Pos(*at) * TURN[along] * x for x in PolarLocations(r, n, start_angle=start) * Cylinder(d / 2, h)]
def motor(at, r, h, along="z", way=1):
    """A geared motor: its can with cooling grooves, and on its output side the flange that turns, with its bolts."""
    c = chamfer(Cylinder(r, h - 4).edges(), 1.6); c -= [Pos(0, 0, z) * (Cylinder(r + 1, 1.6) - Cylinder(r - 1.6, 2)) for z in np.arange(-h / 2 + 10, h / 2 - 12, 5)]; f = Pos(0, 0, h / 2 - 1) * (Cylinder(r * .72, 6) - Cylinder(r * .22, 8)) - PolarLocations(r * .55, 8) * (Pos(0, 0, h / 2 + 1) * Cylinder(1.9, 4)); f = Pos(0, 0, -1) * f; return Pos(*at) * TURN[along] * Rot(0 if way > 0 else 180, 0, 0) * (c + f)
def tube(x, y, z, wall, r, along):
    """A square tube with rounded edges, open at its ends."""
    k = "xyz".index(along); a = [x, y, z]; b = [(lo + wall, hi - wall) if i != k else (lo - 1, hi + 1) for i, (lo, hi) in enumerate(a)]; return block(*a, r, along) - block(*b, max(r - wall, .5), along)


def base():
    B, M, W = {k: v * 1000 for k, v in BASE.items() if k not in ("mass", "steel")}, MAST, {k: v * 1000 for k, v in WHEEL.items()}; L, D, lo, hi = B["long"] / 2, B["wide"] / 2, B["low"], B["high"]; spots = [(i * W["x"], j * W["y"]) for i in (1, -1) for j in (1, -1)]; mx, hx, hy, top = M["x"] * 1000, M["half"][0] * 1000, M["half"][1] * 1000, M["high"] * 1000
    out = block((-L, L), (-D, D), (lo + 4, hi - 8), 34); wells = [rod((x, y, 60), 59, 200) for x, y in spots]; shell = out - offset(out, -3, kind=Kind.INTERSECTION) - block((-L + 8, L - 8), (-D + 8, D - 8), (0, lo + 20)) - block((-L + 8, L - 8), (-D + 8, D - 8), (hi - 20, hi)) - [rod((x, y, 40), 62, 80) for x, y in spots] - [block((x, x + 5), (-D - 1, D + 1), (150, 176), 2, "y") for x in range(-60, 61, 12)]; add("robot", "cover", shell, "white", "pla")
    add("robot", "light", (block((-L - .6, L + .6), (-D - .6, D + .6), (hi - 15, hi - 11), 34) - block((-L + 2, L - 2), (-D + 2, D - 2), (0, 400), 32)), "accent", "pla")
    deck = block((-L, L), (-D, D), (hi - 8, hi), 34) - block((mx - hx, mx + hx), (-hy, hy), (0, 400)) - [rod((x, y, hi), 2.6, 30) for x in (-120, 0, 120, 205) for y in (-175, 175)]; add("robot", "deck", chamfer(deck.edges().group_by(Axis.Z)[-1], 1.2), "dark", "alu")
    t = {k: v * 1000 for k, v in TRAY.items()}; rim = block((t["back"], t["front"]), (-t["out"], t["out"]), (hi, hi + t["rim"]), 14); rim = rim - offset(rim, -t["thick"], kind=Kind.INTERSECTION) - block((t["back"] + 3, t["front"] - 3), (3 - t["out"], t["out"] - 3), (hi - 1, hi + 99), 11); add("robot", "tray", rim, "white", "alu"); add("robot", "tray-mat", block((t["back"] + 4, t["front"] - 4), (4 - t["out"], t["out"] - 4), (hi, hi + 1.2), 10), "rubber", None, .12, "silicone mat 1.2 mm, so that nothing slides")
    for i, (x, a, b, kg) in enumerate(STEEL[0]): add("robot", f"ballast-{i + 1}", block(((x - a) * 1000, (x + a) * 1000), (-b * 1000, b * 1000), (lo + 4, lo + 4 + 2000 * STEEL[1])) - [rod((x * 1000 + i * a * 700, j * b * 800, 60), 4.5, 80) for i in (1, -1) for j in (1, -1)], "steel", "steel")
    floor = block((-L + 4, L - 4), (-D + 4, D - 4), (lo, lo + 4), 32) - wells; add("robot", "floor", floor, "dark", "alu"); frame = [block((x - 6, x + 6), (-D + 22, D - 22), (hi - 46, hi - 8)) for x in (-104, 104)]; add("robot", "cross-beam-front", frame[1], "grey", "alu"); add("robot", "cross-beam-rear", frame[0], "grey", "alu")
    for i, (x, y) in enumerate(spots): add("robot", f"steering-seat-{i + 1}", block((x - 46 if x > 0 else x - 40, x + 40 if x > 0 else x + 46), (y - 44, y + 44), (hi - 18, hi - 8), 8) - rod((x, y, hi), 20, 60), "grey", "alu"); add("robot", f"steering-motor-{i + 1}", motor((x, y, hi - 41), 39.2, 45, "z", -1), "dark", None, .405, "RobStride 02, steers")
    on = lo + 5 + 2000 * STEEL[1]; add("robot", "battery", block((-95, 95), (-150, -20), (on, on + 80), 5), "dark", None, 9.6, "battery 48 V 30 Ah, LiFePO4"); add("robot", "computer", block((-60, 90), (0, 105), (on, on + 54), 4), "grey", None, 1.6, "computer with a GPU (Jetson AGX Orin class)"); add("robot", "vacuum-pump", rod((-30, 140, on + 25), 24, 130, "x"), "grey", None, 1.3, "vacuum pump 24 V, 60 kPa, 12 l/min, with 2 valves for each cup"); add("robot", "power", block((-95, -65), (0, 105), (on, on + 54), 3), "dark", None, .9, "converters 48/24/12 V and the emergency stop's relay")
    # the mast: a closed extrusion with a groove on each side, two rails and the belt on its front
    post = tube((mx - hx, mx + hx), (-hy, hy), (lo + 4 + 2000 * STEEL[1], top), 4, 5, "z") - [block((mx - 4, mx + 4), (j * hy - 2.5, j * hy + 2.5), (hi + 30, top - 30)) for j in (1, -1)]; add("robot", "mast", post, "grey", "alu"); foot = block((mx - hx - 24, mx + hx + 24), (-hy - 30, hy + 30), (hi, hi + 10), 10) - block((mx - hx, mx + hx), (-hy, hy), (0, 999)) - [rod((mx + i * (hx + 14), j * (hy + 8), hi), 3.4, 60) for i in (1, -1) for j in (1, 0, -1)]; add("robot", "mast-foot", foot, "dark", "alu")
    for j in (1, -1): add("robot", f"rail-{'left' if j > 0 else 'right'}", block((mx + hx, mx + hx + 4), (j * 40 - 6, j * 40 + 6), (LIFT["low"] * 1000 - 60, top - 20)), "steel", None, .62, "linear rail 12 mm, 1.4 m, with 2 blocks")
    add("robot", "belt", block((mx + hx, mx + hx + 1.8), (-10, 10), (LIFT["low"] * 1000 - 60, top - 24)), "rubber", None, .12, "toothed belt 20 mm, 5 mm pitch, steel cords"); add("robot", "lift-motor", rod((mx, 0, hi + 40), 30, 56, "z"), "dark", None, .88, "RobStride 03, drives the belt through 5:1"); add("robot", "spring", rod((mx, 0, hi + 260), 24, 260, "z"), "steel", None, 1.6, "constant-force springs, 2 x 110 N, take the arms' weight")
    cap = block((mx - hx - 2, mx + hx + 2), (-hy - 2, hy + 2), (top - 6, top), 6); add("robot", "mast-cap", cap, "dark", "pla"); z = top + 18; x = mx + 15; head = block((x - 12.5, x + 12.5), (-45, 45), (z - 12.5, z + 12.5), 8, "x"); add("robot", "camera-head", fillet(head.edges().group_by(Axis.X)[-1], 2) - [rod((x + 12.5, y, z), 5, 3, "x") for y in (-25, 0, 25)], "white", None, .07, "stereo depth camera, 90 x 25 x 25 mm (RealSense D435 class): wider, and the folded arms run into it with the lift up")
    for i, y in enumerate((-42, 0, 42)): add("robot", f"lens-{i + 1}", rod((x + 20.6, y, z), 8.6, 1.6, "x"), "glass", None, .01, "")
    add("robot", "stop", rod((mx, 0, top + 41), 15, 10) + rod((mx, 0, top + 37), 9, 4), "accent", None, .05, "emergency stop")
    for k in ("front-left", "front-right", "rear-left", "rear-right"):
        r, w = W["radius"], W["width"] / 2; f = block((-22, 22), (-w - 9, w + 9), (55 + 1, 55 + 9), 6) + block((-16, 16), (w + 2, w + 9), (-14, 60), 5, "y") + rod((0, 0, 55 + 12), 18, 12); add(f"{k}-fork", "fork", f - rod((0, w + 5, 0), 6, 30, "y"), "grey", "alu"); add(f"{k}-fork", "bearing", rod((0, 0, 55 + 14), 30, 9, "z", 18.2), "steel", None, .16, "crossed-roller bearing 60 mm")
        add(f"{k}-wheel", "tyre", fillet(rod((0, 0, 0), r, 2 * w, "y").edges(), 5) - rod((0, 0, 0), r - 9, 2 * w + 2, "y"), "rubber", "silicone"); hub = rod((0, 0, 0), r - 9, 2 * w - 4, "y"); hub -= [Pos(0, y, 0) * TURN["y"] * p for y in (-w, w) for p in PolarLocations(24, 6) * Cylinder(7.5, 10)]; add(f"{k}-wheel", "hub-motor", hub, "grey", None, .42, "hub motor 14 Nm, inside the wheel")


def carriage():
    hx, x0 = MAST["half"][0] * 1000, MAST["x"] * 1000; f = x0 + hx; ax, oy = MOUNT["ahead"] * 1000, MOUNT["out"] * 1000
    back = block((f + 5, f + 32), (-60, 60), (-30, 120), 8, "x") - block((f + 4, f + 22), (-52, 52), (-24, 114)) - [rod((f + 30, y, z), 2.7, 30, "x") for y in (-40, 40) for z in (0, 90)]; add("carriage", "back", back, "dark", "alu")
    shelf = block((f + 18, ax + 60), (-110, 110), (-18, 0), 12) + [block((ax - 60, ax + 60), (y - 55, y + 55), (-18, 0), 22) for y in (oy, -oy)]; pockets = [block((x, x + 42), (y, y + 44), (-19, -5), 5) for x in (-96, -46) for y in (-98, -48, 4, 54)] + [rod((ax, y, -12), 33, 14) for y in (oy, -oy)] + [q for y in (oy, -oy) for q in ring((ax, y, -9), 50, 8, 4.4, 40)]; add("carriage", "shelf", shelf - pockets, "grey", "alu")
    for j in (1, -1): rib = block((f + 30, f + 78), (j * 52 - 4, j * 52 + 4), (0, 48)); add("carriage", f"rib-{'left' if j > 0 else 'right'}", rib - Pos(f + 88, j * 52, 58) * TURN["y"] * Cylinder(52, 20), "dark", "alu")


def arm(s):
    at = {k: np.array(c) * 1000 for k, c in zip(robot.JOINTS, CHAIN)}; g = lambda body, name, solid, *a, **k: add(f"{s}-{body}", name, solid if s == "left" or body.startswith(("hand", "finger")) else mirror(solid, about=Plane.YZ), *a, **k)
    g("mount", "motor", motor((0, 0, 30), 60, 58), "dark", None, 1.42, "RobStride 04, yaw"); g("mount", "collar", rod((0, 0, 4), 60, 8, "z", 52), "accent", "alu")
    g("yaw", "turntable", rod((0, 0, 5), 58, 8) - ring((0, 0, 5), 33, 8, 4.4, 20) & block((-30, 30), (-60, 60), (0, 12)), "grey", "alu"); g("yaw", "motor", motor((0, 0, 65), 60, 56, "x", -1), "dark", None, 1.42, "RobStride 04, shoulder"); g("yaw", "cradle", (block((-28, 28), (-56, 56), (8, 42), 6) - rod((0, 0, 65), 60.4, 80, "x")), "white", "alu")
    L1 = at["elbow"][1]; plate = rod((-36, 0, 0), 43, 9, "x") - ring((-36, 0, 0), 33, 8, 4.4, 20, "x"); g("upper", "hub", chamfer(plate.edges().group_by(Axis.X)[0], 1.5) + block((-73, -40), (4, 64), (-22, 22), 5, "y"), "white", "alu"); g("upper", "tube", tube((-76, -34), (60, L1 - 48), (-24, 24), 2.5, 9, "y") - [block((-90, -20), (y, y + 34), (-9, 9), 8, "x") for y in np.arange(84, L1 - 90, 52)], "white", "alu")
    g("upper", "elbow-seat", (rod((-52, L1, 0), 50, 12, "x", 46.5) + (block((-73, -37), (L1 - 60, L1 - 40), (-21, 21), 5, "y") - rod((-52, L1, 0), 46.4, 80, "x"))), "white", "alu"); g("upper", "motor", motor((-52, L1, 0), 46, 51, "x", 1), "dark", None, .88, "RobStride 03, elbow")
    y, z = at["wrist"][1:]; g("fore", "hub", rod((-14, 0, 12), 33, 8, "x") + block((-22, 26), (-52, 4), (-10, 48), 8, "x") - block((-9, 30), (-48, 40), (-30, 42)), "white", "alu"); g("fore", "tube", tube((-20, 20), (y + 41, -50), (z - 30, z + 10), 2.5, 8, "y") - [block((-40, 40), (q, q + 32), (z - 18, z - 2), 7, "x") for q in np.arange(-118, y + 50, -48)], "white", "alu"); g("fore", "wrist-seat", rod((0, y, z), 44, 10, "x", 41.5) + (block((-18, 18), (y + 34, y + 48), (z - 28, z + 8), 4, "y") - rod((0, y, z), 41.4, 80, "x")), "white", "alu"); g("fore", "motor", motor((0, y, z), 41.4, 49, "x", 1), "dark", None, .621, "RobStride 06, wrist")
    y = at["bend"][1]; g("wrist", "motor", motor((0, y, 0), 41.4, 49, "z", 1), "dark", None, .621, "RobStride 06, bend"); g("wrist", "seat", (rod((0, y, 0), 44, 10, "z", 41.5) + (block((-26, 26), (y + 30, y + 50), (-16, 16), 5, "y") - rod((0, y, 0), 41.4, 80))), "white", "alu")
    g("bend", "fork", block((-22, 22), (-50, -42), (-34, 34), 6, "y") + block((-22, 22), (-46, -8), (26, 34), 5) - ring((0, -46, 0), 15, 6, 3.2, 30, "y"), "white", "alu")
    # the hand: its frame has x ahead
    g("hand", "motor", motor((74, 0, 0), 39.2, 45.5, "x", 1), "dark", None, .405, "RobStride 02, turns the hand"); g("hand", "collar", rod((56, 0, 0), 39, 6, "x", 34), "accent", "alu")
    (a, b), wy, tz = (np.array(hand.PALM["x"]) * 1000), hand.PALM["wide"] * 1000, hand.PALM["thick"] * 1000; up, lip, neck, out_ = (hand.CUP[k] * 1000 for k in ("up", "lip", "neck", "out"))
    palm = block((a, b), (-wy, wy), (-tz, tz), 7, "x"); palm = chamfer(palm.edges().group_by(Axis.X)[-1], 1.5) - block((a + 3, b - 4), (-wy + 3, wy - 3), (-tz + 3, tz - 3)) - [block((b - 10, b + 1), (-wy + 6, wy - 6), (q - 4, q + 4)) for q in (-9, 9)] - rod((a, 0, 0), 24, 10, "x"); g("hand-palm", "housing", palm, "white", "alu"); g("hand-palm", "jaw-motor", motor((a + 24, 0, 0), 22, 40, "x", 1), "dark", None, .191, "RobStride 05, both jaws through a pinion and two racks")
    for i, q in enumerate((-9, 9)): g("hand-palm", f"rail-{i + 1}", block((b - 6, b - 1), (-wy + 6, wy - 6), (q - 2.5, q + 2.5)), "steel", None, .02, "linear rail 5 mm, 200 mm, with a block for each jaw")
    g("hand-palm", "rod-guide", block((58, 148), (-16, 16), (up - 16, up + 10), 6, "x") - rod((103, 0, up), 10.4, 100, "x"), "dark", "pom")
    J = {k: np.array(v) * 1000 if not np.isscalar(v) else v * 1000 for k, v in hand.JAW.items()}; w = J["wide"]
    for f, o in (("a", 1), ("b", -1)):
        t = J["thick"]; side = lambda x0, x1, th, ww=w: block((x0, x1), (0, o * th) if o > 0 else (o * th, 0), (-ww, ww)); body = side(b + 1, J["root"], t[0]) + side(J["root"], J["tip"], t[1]); g(f"finger-{f}", "jaw", body - side(J["root"] + 2, J["tip"] - 1, 1.2, w - 1) - [rod((x, o * 5, 0), 5, 60, "y") for x in (b + 16, b + 34)], "grey", "alu")
        g(f"finger-{f}", "tip", side(J["tip"], J["end"], t[2]), "steel", "steel"); g(f"finger-{f}", "pad", side(J["root"] + 2, J["tip"] - 1, 1.2, w - 1), "rubber", None, .004, "silicone pad 1.2 mm, glued")
    N = {k: np.array(v) * 1000 if k in ("low",) else v * 1000 for k, v in hand.NIB.items()}; e, y, q = J["end"], N["side"], np.degrees(hand.NIB["lean"])
    lips = [rod(((e + N["lip"]) / 2, y, z), N["radius"], N["lip"] - e, "x", 1.5) for z in (-N["row"], 0, N["row"])]; low = Pos(N["low"][0], y, N["low"][1]) * Rot(0, q, 0) * Pos(0, 0, 2) * (Cylinder(N["radius"], 4) - Cylinder(1.5, 5)); hoses = [rod((J["root"] + 20, J["thick"][1] + 1.6, z), 1.6, 88, "x", 1) for z in (-6, 0, 6)]
    for k, q in enumerate((*lips, low)): g("finger-a", f"port-{k + 1}", q, "silicone", None, .0005, "vacuum port with a soft lip 10 mm, glued into the tip of the jaw")
    for k, q in enumerate(hoses): g("finger-a", f"port-hose-{k + 1}", q, "rubber", None, .0005, "vacuum hose 3.2 x 2 mm: the outer two ports ahead, the middle one, the one at the edge")
    x = lip - out_ - neck; g("finger-rod", "rod", rod((x - 72, 0, up), 8, 130, "x", 5.5) + block((x - 14, x + 5), (-10, 10), (up - 7, up + 7), 3, "x") - block((x - 5, x + 8), (-6, 6), (up - 9, up + 9)), "steel", "alu")
    g("finger-sleeve", "half-sleeve", rod((78, 0, up), 10, 140, "x", 8.3), "grey", "alu")      # the rod comes out of a sleeve that comes out half as far (a cord round its end pulls the rod), so that each keeps 2 cm or more in the other
    R, r = hand.CUP["radius"] * 1000, hand.CUP["small"] * 1000; bell = Pos(0, 0, 0) * rod((9, 0, 0), 9, 10, "x"); g("finger-tilt", "hinge", rod((2, 0, 0), 5, 11.6, "y") + bell - rod((9, 0, 0), 3, 30, "x"), "steel", "pom"); cup = [rod((14 + 4 * i, 0, 0), R * k, 2.2, "x", R * k - 5) for i, k in enumerate((.62, .74, .84))] + [rod((16 + 4 * i, 0, 0), R * k - 4, 2.4, "x", R * k - 7) for i, k in enumerate((.66, .78))]
    from build123d import Cone; skirt = Pos(neck - 6, 0, 0) * Rot(0, 90, 0) * (Cone(R * .72, R, 7) - Cone(R * .72 - 2.4, R - 1.6, 7.02)); inner = Pos(neck - 7, 0, 0) * Rot(0, 90, 0) * (Cone(r * .7, r, 9) - Cone(r * .7 - 2, r - 1.2, 9.02)); plate = rod((14, 0, 0), R * .62, 3, "x", 3) + rod((20, 0, 0), 9, 10, "x", 6); body = plate + inner + skirt
    for c in cup: body += c
    g("finger-tilt", "cup", body, "silicone", None, .032, f"bellows cup {2 * R:.0f} mm with a lip of soft foam and a {2 * r:.0f} mm one inside, silicone, each its own hose")


def weigh(p): return p[5] if p[4] is None else p[2].volume * DENSITY[p[4]]


def agree():
    """Where a body's parts stick out of the boxes the simulator touches with, and what they weigh against them. The covers of the base are drawn round its one box."""
    boxes, mass = defaultdict(list), defaultdict(float)
    for k in robot.SHAPES:
        for c, h, kg in robot.shapes("left", k): boxes[f"left-{k}"].append((c, h)); mass[f"left-{k}"] += kg
    for k, c, h, kg in hand.boxes(): k = "left-hand-palm" if k == "palm" else f"left-finger-{k}"; boxes[k].append((c, h)); mass[k] += kg
    print(f"{'body':18}{'parts kg':>9}{'model kg':>9}  sticks out of the boxes, mm")
    for k in boxes:
        P = [p for p in PARTS if p[0] == k]; lo, hi = np.min([np.subtract(c, h) for c, h in boxes[k]], 0) * 1000, np.max([np.add(c, h) for c, h in boxes[k]], 0) * 1000; b = [p[2].bounding_box() for p in P]; a, z = np.min([tuple(q.min) for q in b], 0), np.max([tuple(q.max) for q in b], 0); print(f"{k:18}{sum(map(weigh, P)):9.2f}{mass[k]:9.2f}  {np.maximum(0, lo - a).round(1)} {np.maximum(0, z - hi).round(1)}")
    whole = lambda k: sum(weigh(p) for p in PARTS if k(p[0])); print(f"the base with its mast {whole(lambda b: b == 'robot'):.1f} kg (model {BASE['mass'] + sum(v[3] for v in STEEL[0]) + MAST['mass'] + .07:.1f}); the carriage {whole(lambda b: b == 'carriage'):.1f} (4.0); all {whole(lambda b: True):.1f} kg")


def strong():
    """What the slender parts bear: bending as beams, at the most the motors give or the arms hold out."""
    def beam(b, h, w, M, L, E=70000.): i = (b * h ** 3 - (b - 2 * w) * (h - 2 * w) ** 3) / 12; return M * 1000 * h / 2 / i, M * 1000 * L ** 2 / (2 * E * i)
    for name, (b, h, w), M, L, limit in (("upper arm", (42, 48, 2.5), robot.JOINTS["shoulder"][2], 1000 * robot.UPPER - 110, 160), ("forearm", (40, 40, 2.5), robot.JOINTS["elbow"][2], 1000 * robot.FORE - 90, 160), ("mast, both arms out with 9 kg in each", (110, 70, 4), 9.81 * (16.3 * .35 + 18 * .9), 1520, 160)): s, d = beam(b, h, w, M, L); print(f"{name}: {M:.0f} Nm bends it to {s:.0f} MPa of the {limit} its aluminium bears (6063-T5), and by {d:.1f} mm")
    t, w, F = hand.JAW["thick"][1] * 1000, 2000 * hand.JAW["wide"], hand.FORCE["jaw"]; l = 1000 * (hand.GRIP - hand.JAW["root"]); print(f"a jaw: {F:.0f} N at its grip bends its thinner part to {6 * F * l / (w * t * t):.0f} MPa of 500 (7075-T6), and by {4 * F * l ** 3 / (71000 * w * t ** 3):.2f} mm")


def whole(path):
    """All parts where they are with the arms ready before it."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(robot.text()); d = mujoco.MjData(m); d.joint("lift").qpos = .5
    for s in ("left", "right"):
        for j, q in zip(robot.JOINTS, np.array(robot.POSES["Ready"]) * (1 if s == "left" else robot.MIRROR)): d.joint(f"{s}-{j}").qpos = q
    mujoco.mj_kinematics(m, d); tree = defaultdict(list)
    for body, name, solid, look, *_ in PARTS:
        b = d.body(body); R = b.xmat.reshape(3, 3); p = Plane(origin=tuple(b.xpos * 1000), x_dir=tuple(R[:, 0]), z_dir=tuple(R[:, 2])).location * solid; p.label, p.color = name, Color(*LOOKS[look][0]); tree[body].append(p)
    export_step(Compound(label="robot", children=[Compound(label=k, children=v) for k, v in tree.items()]), str(path))


if __name__ == "__main__":
    base(); carriage(); arm("left"); arm("right"); agree(); strong()
    D = HERE / "cad"; D.mkdir(exist_ok=True); count = defaultdict(list)
    for p in PARTS: count[p[6] if p[4] is None else p[1] + "|" + p[0].split("-")[-1]].append(p)
    with open(D / "parts.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(("part", "number", "made of, or what to buy", "kg each"))
        for k, P in count.items():
            if k: w.writerow((f"{P[0][0]}|{P[0][1]}".replace("left-", "").replace("front-", ""), len(P), P[0][4] or P[0][6], f"{weigh(P[0]):.3f}"))
    for body, name, solid, look, stuff, *_ in PARTS:
        if stuff and not body.startswith(("right-", "front-right", "rear-")): solid.label = f"{body}-{name}"; export_step(solid, str(D / f"{body}-{name}.step"))
    whole(D / "robot.step"); print(D, len(list(D.glob("*.step"))), "STEP files")
