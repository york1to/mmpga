"""The robot's hands: two jaws on a rail, opening 16 cm, and beside them a suction cup on a rod that comes out past the jaws and tilts (docs/robot.md).

Its frame: x the way the hand points, y from jaw to jaw, z towards the cup. A grip is a place in that frame and how it is turned, x always the way in: 0 between
the jaws, 1 the cup straight ahead, 2 the cup tilted by a right angle, to come down on a thing with the hand level, 3 the port in the tip of the shut jaws, 4 the one on the tip's edge, to come down on a thing with the hand all but level. Metres, newtons.
"""
import numpy as np

import fast

OPEN = .08      # how far a jaw goes from the middle
PALM = dict(x=(.100, .150), wide=.105, thick=.028)      # the rail with the rack and its motor (RobStride 05); the turning motor (RS02) lies behind it
JAW = dict(root=.200, end=.265, tip=.245, wide=.012, thick=(.014, .009, .004))      # its three parts: to `root`, to `tip`, to `end`, and how thick each is. The tip is a steel blade
GRIP = .250      # where the middle of a grip is
CUP = dict(radius=.036, small=.015, up=.048, lip=.340, neck=.032, out=.160, far=.230, tube=.008, sleeve=.010)      # a bellows cup of 72 mm, its lip of soft foam for what is rough, with one of 30 mm in it, each with its own vacuum: the small one holds alone where the large one finds no room; lip: how far out it is when the rod is, 75 mm past the jaws; far: how far the rod comes out at the most, into what is too deep and too low for the palm; it comes out of a sleeve that comes out half as far; neck: from its hinge to its lip
NIB = dict(radius=.005, row=.010, lip=.268, side=.002, low=(.256, -.0165), lean=np.radians(15))      # vacuum ports with soft lips of 10 mm in the tip of jaw a: three ahead in a row across it, the middle one also alone, and one down from its edge and leaning, so that the palm stays clear of the shelf: with the jaws shut they get wherever a finger does, for what weighs a few grams
OVER = (2, 4)      # the grips that look down from a level hand
FORCE = dict(jaw=120., idle=40., rod=60., tilt=3.)      # a jaw at the most; as it opens and shuts on nothing
STIFF = 12000.      # N/m: a jaw presses with this times how far inside the thing it is sent
HOLDS = {1: (CUP["small"], 28., 14., .42), 2: (CUP["radius"], 174., 87., 3.8), 3: (NIB["radius"], 2.4, 1.2, .012), 4: (NIB["radius"] + NIB["row"], 7.2, 3.6, .07)}      # what the small cup, the large one, a port in the jaw and the row of three hold: N straight, N sideways, Nm. 60 kPa on the 5.7, 36.3 and .5 cm2 inside their lips are 34, 218 and 3 N, and a bellows keeps about four fifths. A pick is planned with half of it. To be measured
MASS = dict(palm=.64, jaw=.08, rod=.065, sleeve=.025, cup=.04)
PARTS = ("a", "b", "rod", "tilt", "sleeve"); RANGE = dict(a=OPEN, b=OPEN, rod=CUP["far"], tilt=np.pi / 2, sleeve=CUP["far"] / 2)
GRIPS = 6; NONE = np.zeros(2); RODS = {1: CUP["out"], 2: CUP["out"], 5: CUP["far"]}; WIDTHS = np.linspace(0, 2 * OPEN, 9)
n = lambda *v: " ".join(f"{x:.6g}" for x in np.ravel(v))


def grip(s, kind=0):
    """In the frame of the arm's last link: where the grip is, and how its frame is turned."""
    return [(np.array([GRIP, 0, 0]), np.eye(3)), (np.array([CUP["lip"], 0, CUP["up"]]), np.eye(3)), (np.array([CUP["lip"] - CUP["neck"], 0, CUP["up"] + CUP["neck"]]), np.array([[0, 0, -1.], [0, 1, 0], [1, 0, 0]])), (np.array([NIB["lip"], NIB["side"], 0]), np.eye(3)), (np.array([NIB["low"][0], NIB["side"], NIB["low"][1]]), np.array([[np.sin(NIB["lean"]), 0, -np.cos(NIB["lean"])], [0, -1, 0], [-np.cos(NIB["lean"]), 0, -np.sin(NIB["lean"])]])), (np.array([CUP["lip"] + CUP["far"] - CUP["out"], 0, CUP["up"]]), np.eye(3))][kind]


def closing(s, wide, kind=0): return np.array([wide / 2, wide / 2, RODS.get(kind, 0), np.pi / 2 * (kind == 2), RODS.get(kind, 0) / 2])


def boxes():
    """What touches: (body, middle, half sizes, kg), with the jaws shut and the rod in."""
    (a, b), J, C = PALM["x"], JAW, CUP; out = [("palm", ((a + b) / 2, 0, 0), ((b - a) / 2, PALM["wide"], PALM["thick"]), MASS["palm"]), ("palm", (.103, 0, C["up"] - .003), (.045, .016, .013), .05)]
    for f, o in (("a", 1), ("b", -1)):
        for x0, x1, t in ((b + .001, J["root"], J["thick"][0]), (J["root"], J["tip"], J["thick"][1]), (J["tip"], J["end"], J["thick"][2])): out.append((f, ((x0 + x1) / 2, o * t / 2, 0), ((x1 - x0) / 2, t / 2, J["wide"]), MASS["jaw"] / 3))
    x = C["lip"] - C["out"]; h = x - C["neck"]; r = C["radius"] * .75
    return out + [("rod", (h - .075, 0, C["up"]), (.065, C["tube"], C["tube"]), MASS["rod"]), ("sleeve", (.078, 0, C["up"]), (.070, C["sleeve"], C["sleeve"]), MASS["sleeve"]), ("tilt", (.017, 0, 0), (.012, r, r), MASS["cup"])]      # the cup's box ends 1 mm short of its lip


def xml(s, colour):
    """Its bodies, to stand in the arm's last link."""
    B = boxes(); C = CUP; h = C["lip"] - C["out"] - C["neck"]; geoms = lambda k: "".join(f'<geom class="robot-pad-{s}" group="1" type="box" pos="{n(c)}" size="{n(z)}" mass="{kg:.4g}" rgba="{colour}"/>' for p, c, z, kg in B if p == k)
    out = f'<body name="{s}-hand-palm">{geoms("palm")}<site name="{s}-grip" pos="{GRIP} 0 0" size=".003" rgba="0 0 0 0"/>'
    for f, o in (("a", 1), ("b", -1)): out += f'\n            <body name="{s}-finger-{f}"><joint name="{s}-finger-{f}" type="slide" axis="0 {o} 0" range="0 {OPEN}" armature=".15" damping="6"/>{geoms(f)}{f'<site name="{s}-nib" pos="{NIB["lip"]} {NIB["side"]} 0" size=".003" rgba="0 0 0 0"/><site name="{s}-nib-low" pos="{n(grip(s, 4)[0])}" xyaxes="{n(grip(s, 4)[1][:, :2].T)}" size=".003" rgba="0 0 0 0"/>' if f == "a" else ""}</body>'
    q = np.array([np.cos(np.pi / 4), 0, -np.sin(np.pi / 4), 0])
    return out + f'''
            <body name="{s}-finger-sleeve"><joint name="{s}-finger-sleeve" type="slide" axis="1 0 0" range="0 {C["far"] / 2}" armature=".1" damping="6"/>{geoms("sleeve")}</body>
            <body name="{s}-finger-rod"><joint name="{s}-finger-rod" type="slide" axis="1 0 0" range="0 {C["far"]}" armature=".1" damping="6"/>{geoms("rod")}
            <body name="{s}-finger-tilt" pos="{n(h, 0, C["up"])}"><joint name="{s}-finger-tilt" axis="0 -1 0" range="0 {np.pi / 2:.5f}" armature=".003" damping=".05"/>{geoms("tilt")}<site name="{s}-suck" pos="{C["neck"]} 0 0" size=".003" rgba="0 0 0 0"/></body></body></body>'''


def motors(s):
    return [f'<position name="{s}-finger-{f}" joint="{s}-finger-{f}" kp="{kp}" kv="{kv}" ctrlrange="{lo} {hi:.5f}" forcerange="-{F} {F}"/>' for f, kp, kv, lo, hi, F in (("a", STIFF, 160, -.02, OPEN, FORCE["jaw"]), ("b", STIFF, 160, -.02, OPEN, FORCE["jaw"]), ("rod", 4000, 80, 0, CUP["far"], FORCE["rod"]), ("tilt", 20, .5, 0, np.pi / 2, FORCE["tilt"]), ("sleeve", 4000, 80, 0, CUP["far"] / 2, FORCE["rod"]))]


class Hand:
    """One hand in a running model: told how far open, which grip, and how hard to press."""
    def __init__(self, m, d, s):
        names = [f"{s}-finger-{k}" for k in PARTS]; J = [m.joint(k).id for k in names]; self.s = s; self.act = np.array([m.actuator(k).id for k in names]); self.q, self.v = m.jnt_qposadr[J], m.jnt_dofadr[J]; self.sites = [m.site(f"{s}-{k}").id for k in ("grip", "suck", "suck", "nib", "nib-low", "suck")]
        self.kind = 0; self.now = self.goal = 2 * OPEN; self.press = 0.; self.kept = None

    def joints(self, wide, kind=None): return closing(self.s, wide, self.kind if kind is None else kind)
    def wide(self, d): return max(0., float(d.qpos[self.q[:2]].sum()))
    def there(self, d): return abs(d.qpos[self.q[2]] - RODS.get(self.kind, 0)) < .004 and abs(d.qpos[self.q[3]] - np.pi / 2 * (self.kind == 2)) < .03      # the cup, in or out as it should be

    def turned(self, d, kind):
        """How the frame of a grip lies in the scene. The cup's own frame has x out of it whichever way it is tilted."""
        return d.site_xmat[self.sites[kind]].reshape(3, 3).copy()

    def step(self, m, d, rate):
        """One step of the model. Pressing, each jaw is sent so far inside the thing that it presses as hard as asked, and stays there; its motors carry its own weight."""
        most = FORCE["jaw"] if self.press else FORCE["idle"]
        if self.press and self.kept is None: self.kept = np.maximum(d.qpos[self.q[:2]] - self.press / STIFF, -.02)
        elif not self.press and self.kept is not None: self.kept = None; self.now = min(self.wide(d), 2 * OPEN)
        self.now = fast.finger(d.ctrl, self.act, d.qpos, self.q, self.v, d.qfrc_bias, d.qfrc_applied, m.actuator_forcerange, float(self.now), float(self.goal), float(rate), self.kept is not None, NONE if self.kept is None else self.kept, self.kind, float(RODS.get(self.kind, 0)), CUP["out"], float(most), STIFF)
