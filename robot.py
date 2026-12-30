# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco", "numpy", "numba"]
# ///
"""The robot: a slim base on four steered wheels, a mast with a fast lift, two arms of 1.2 m and jaws with a suction cup (hand.py). Our own design.

    uv run robot.py --check   drives, turns, lifts, reaches and leans with it on an empty floor, and prints what it managed

Metres, kilograms, newtons; x forward, y to its left, z up. The sizes come from what the home asks for, the motors from their makers' figures.
"""
import sys
from pathlib import Path

import numpy as np

import fast, hand

HERE = Path(__file__).resolve().parent
BASE = dict(long=.46, wide=.40, low=.035, high=.20, mass=21., com=.152, steel=65.7)      # battery, computers, vacuum pump and frame; com: how high their middle of mass is; the steel lies under them
STEEL = ((0, .12, .18, 47.8), (.165, .045, .09, 8.95), (-.165, .045, .09, 8.95)), .035      # its plates between the wheels: (x, half sizes, kg) and half their height; 7.9 kg a litre
WHEEL = dict(radius=.0508, width=.040, x=.178, y=.147, drive=14., turn=16., speed=.8)      # x, y: the pivots from the middle; Nm
TRAY = dict(back=-.115, front=.225, out=.195, rim=.04, thick=.003)      # on the base's top, before the mast: what it takes out of its way, or along, stands there
MAST = dict(x=-.165, half=(.035, .055), high=1.72, mass=8.)      # a rail of aluminium with the lift's belt in it, at the back of the base
COLUMN = dict(high=1.76)      # the camera on top of it
LIFT = dict(low=.33, high=1.50, speed=.25, force=1500, press=150)      # of the carriage's shelf, on which the arms stand; a counterweight spring takes the arms' own weight; press: with no more than that it goes down on what is in its way, or it would lift its own wheels off the floor
MOUNT = dict(ahead=.06, out=.145)      # where the arms stand on it
UPPER, FORE = .43, .41      # between the shoulder and the elbow, and the elbow and the wrist
CHAIN = np.array([[0, 0, .060], [0, 0, .065], [0, UPPER, 0], [0, -FORE, .06], [0, -.095, 0], [0, 0, 0]])      # where each joint is in the link before it. Joints 2 to 4 are parallel and the last two cross, so that it is solved in closed form (inverse)
AXES = ((2, -1), (0, 1), (0, 1), (0, -1), (2, -1), (1, -1))      # and about which axis, which way
JOINTS = dict(yaw=(-3, 3, 60.), shoulder=(.1, 3.7, 80.), elbow=(-3.1, -.36, 40.), wrist=(-1.95, 1.95, 20.), bend=(-1.9, 1.9, 20.), turn=(-3, 3, 11.))      # limits, and the Nm it allows itself for the seconds of a lift: a little over half of the peak of RobStride 04, 04, 03, 06, 06 and 02 (120, 120, 60, 36, 36, 17); what they hold for good is 40, 40, 20, 11, 11 and 6
HEAVY = dict(yaw=80., shoulder=102., elbow=51., wrist=30., bend=30., turn=14.)      # and for the seconds in which it lifts more than 2.5 kg: 85 % of their peak, nearer to that they may not hold it long enough. To be measured
SPEED = 1.2      # rad/s; they could do several times that, but at 1.8 it falls over when it swings both arms out at the top with 5 kg in each hand
HAND = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.]])      # the hand's frame in the last link's own
SHAPES = dict(      # what touches and what it weighs: boxes (middle, half sizes, kg), of the left arm; the right one is its mirror picture. The upper arm lies 5.5 cm beside the forearm, on the inner side, so that they fold past each other
    mount=[((0, 0, .030), (.060, .060, .030), 1.55)], yaw=[((0, 0, .0625), (.030, .060, .0625), 1.75)],
    upper=[((-.053, .010, 0), (.022, .055, .045), .22), ((-.055, UPPER / 2 + .005, 0), (.021, UPPER / 2 - .055, .024), 1.3 * UPPER - .14), ((-.052, UPPER, 0), (.026, .050, .050), 1.05)],
    fore=[((.002, -.010, .012), (.025, .045, .038), .15), ((0, -FORE / 2 - .005, .050), (.020, FORE / 2 - .045, .020), 1.05 * FORE - .10), ((0, -FORE, .060), (.027, .044, .044), .72)],
    wrist=[((0, -.0915, 0), (.044, .0475, .027), .74)], bend=[((0, -.030, 0), (.024, .022, .036), .16)], hand=[((.074, 0, 0), (.024, .039, .039), .50)])

LINKS = tuple(JOINTS); PARTS = dict(yaw="yaw", shoulder="upper", elbow="fore", wrist="wrist", bend="bend", turn="hand")      # the body behind each joint
WHITE, DARK, GREY, RUBBER, EYE, PALE = "0.90 0.90 0.88 1", "0.13 0.14 0.15 1", "0.55 0.57 0.59 1", "0.06 0.06 0.06 1", "0.25 0.5 0.75 1", "0.79 0.82 0.93 1"
n = lambda *v: " ".join(f"{x:.6g}" for x in np.ravel(v))


def rot(a, k):
    """Turns by a about axis k, for many a at once."""
    a = np.asarray(a, float); c, s, o, i = np.cos(a), np.sin(a), 0 * a, 0 * a + 1; r = (((i, o, o), (o, c, -s), (o, s, c)), ((c, o, s), (o, i, o), (-s, o, c)), ((c, -s, o), (s, c, o), (o, o, i)))[k]; return np.stack([np.stack(x, -1) for x in r], -2)


def seat(s):
    """How the arm's own foot stands on the carriage: where, and how turned. Its -y looks forward."""
    return np.array([MOUNT["ahead"], MOUNT["out"] * (1 if s == "left" else -1), 0]), rot(np.pi / 2, 2)


def quat(R):
    w = np.sqrt(max(0, 1 + np.trace(R))) / 2
    if w > 1e-3: return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    v = np.sqrt(np.maximum(0, 1 + 2 * np.diag(R) - np.trace(R))) / 2; k = int(v.argmax()); return np.r_[0, v * np.where(np.arange(3) == k, 1, np.sign(R[k]))]


def forward(q):
    """Where the links are with joints q (N, 6), in the frame of the arm's foot: each link's middle and turn, the last one's as the hand's."""
    p, R, out = np.zeros((len(q), 3)), np.tile(np.eye(3), (len(q), 1, 1)), {}
    for i, (k, way) in enumerate(AXES): p = p + R @ CHAIN[i]; R = R @ rot(way * q[:, i], k); out[PARTS[LINKS[i]]] = p, R
    out["hand"] = p, R @ HAND; return out


def inverse(p, R, tip):
    """Joints that bring the point `tip` of the hand to p, the hand turned as R, in the frame of the arm's foot, for N places at once: (N, 8, 6), and which of them the arm can do. Exact but for .4 mm: joints 2 to 4 are parallel, the last two cross."""
    lo, hi = np.array([v[:2] for v in JOINTS.values()], float).T; c = np.ascontiguousarray; return fast.inverse(c(p, float), c(R, float), c(np.broadcast_to(np.asarray(tip, float), (len(p), 3))), CHAIN.astype(float), HAND.astype(float), c(lo), c(hi))


def shapes(s, k):
    """The boxes of a link of the left or right arm."""
    return [((c[0] * (1 if s == "left" or k == "hand" else -1), *c[1:]), h, kg) for c, h, kg in SHAPES[k]]


def arm(s):
    """One arm as MuJoCo bodies; group 1: what the page shows robot.glb instead of."""
    boxes = lambda k: "".join(f'<geom class="robot-{s}" group="1" type="box" pos="{n(c)}" size="{n(h)}" mass="{kg}" rgba="{WHITE if k in ("upper", "fore") else DARK}"/>' for c, h, kg in shapes(s, k)); text = boxes("hand") + "\n            " + hand.xml(s, DARK)
    for i in range(5, -1, -1):
        j = LINKS[i]; k, way = AXES[i]; lo, hi, _ = JOINTS[j]; ax = np.eye(3)[k] * way; b = PARTS[j]; q = ""
        if b == "hand": ax = HAND.T @ ax; q = f' quat="{n(quat(HAND))}"'
        text = f'''<body name="{s}-{b}" pos="{n(CHAIN[i])}"{q}><joint name="{s}-{j}" axis="{n(ax)}" range="{lo} {hi}" armature="{(.08, .08, .05, .02, .02, .015)[i]}" damping="{(1.5, 1.5, 1., .3, .3, .2)[i]}"/>{"" if b == "hand" else boxes(b)}
          {text}</body>'''
    o, S = seat(s); return f'<body name="{s}-mount" pos="{n(o)}" quat="{n(quat(S))}">{boxes("mount")}\n          {text}</body>'


T, t = TRAY, TRAY["thick"] / 2; RIM = [(x, 0, t, T["out"], .08) for x in (T["back"] + t, T["front"] - t)] + [((T["back"] + T["front"]) / 2, y * (T["out"] - t), (T["front"] - T["back"]) / 2, t, .07) for y in (1, -1)]


def text():
    B, W, K, L = BASE, WHEEL, MAST, LIFT; mid = (B["low"] + B["high"]) / 2
    # what may touch what: 1 loose things, 2 what stands, 4 doors ; 8 the left arm, 16 the right one, 32 the base and column. An arm meets the other and the body, not itself.
    cls = lambda name, con, aff, more="": f'<default class="{name}"><geom contype="{con}" conaffinity="{aff}" friction=".8" {more}/></default>'
    box = lambda at, half, kg, c, kind="body", group=1: f'<geom class="robot-{kind}" group="{group}" type="box" pos="{n(at)}" size="{n(half)}" mass="{kg}" rgba="{c}"/>'
    wheel = lambda k, x, y: f'''<body name="{k}-fork" pos="{n(x, y, W["radius"])}"><joint name="{k}-wheel-turn" axis="0 0 1" range="-3.6 3.6" armature=".03" damping=".3"/><geom class="robot-seen" group="1" type="box" pos="0 0 .055" size=".05 .05 .02" mass=".67" rgba="{GREY}"/>
        <body name="{k}-wheel"><joint name="{k}-wheel" axis="0 1 0" armature=".02" damping=".05"/><geom class="robot-wheel" group="1" type="cylinder" fromto="0 {-W["width"] / 2} 0 0 {W["width"] / 2} 0" size="{W["radius"]}" mass=".51" rgba="{RUBBER}"/></body></body>'''
    spots = {a + b: (x * W["x"], y * W["y"]) for a, x in (("front-", 1), ("rear-", -1)) for b, y in (("left", 1), ("right", -1))}
    act = [f'<velocity name="{k}-wheel" joint="{k}-wheel" kv="12" ctrlrange="-20 20" forcerange="-{W["drive"]} {W["drive"]}"/>\n    <position name="{k}-wheel-turn" joint="{k}-wheel-turn" kp="160" kv="6" ctrlrange="-3.6 3.6" forcerange="-{W["turn"]} {W["turn"]}"/>' for k in spots] + [f'<position name="lift" joint="lift" kp="60000" kv="4500" ctrlrange="0 {L["high"] - L["low"]:.4g}" forcerange="-{L["force"]} {L["force"]}"/>']
    for s in ("left", "right"):
        act += [f'<position name="{s}-{j}" joint="{s}-{j}" kp="{kp}" kv="{kv}" ctrlrange="{JOINTS[j][0]} {JOINTS[j][1]}" forcerange="-{JOINTS[j][2]} {JOINTS[j][2]}"/>' for j, kp, kv in zip(JOINTS, (900, 1100, 700, 250, 200, 120), (60, 70, 40, 10, 8, 5))]
        act += hand.motors(s)
    line = "\n    "
    return f'''<!-- written by robot.py: change it there -->
<mujoco model="robot">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <default>
    {cls("robot-body", 32, 7)}
    {cls("robot-wheel", 32, 7, 'priority="1" condim="4" solref=".01 1"').replace('".8"', '"1 .005 .001"')}
    {cls("robot-left", 8, 55)}
    {cls("robot-right", 16, 47)}
    {cls("robot-pad-left", 8, 55, 'priority="1" condim="4" solimp=".95 .9995 .001"').replace('".8"', '"1 .01 .001"')}
    {cls("robot-pad-right", 16, 47, 'priority="1" condim="4" solimp=".95 .9995 .001"').replace('".8"', '"1 .01 .001"')}
    <default class="robot-seen"><geom contype="0" conaffinity="0" mass="0"/></default>
  </default>
  <worldbody>
    <body name="robot"><freejoint name="robot"/>
      <geom class="robot-body" group="1" type="box" pos="0 0 {mid:.4g}" size="{n(B["long"] / 2, B["wide"] / 2, (B["high"] - B["low"]) / 2)}" mass="0" rgba="{WHITE}"/>
      <geom class="robot-seen" group="1" type="box" pos="0 0 {B["com"]}" size=".15 .15 .05" mass="{B["mass"]}" rgba="{GREY}"/>
      {line.join(f'<geom class="robot-seen" group="1" type="box" pos="{x} 0 {B["low"] + STEEL[1] + .004:.4g}" size="{a} {b} {STEEL[1]}" mass="{kg}" rgba="{DARK}"/>' for x, a, b, kg in STEEL[0])}
      {line.join(box((x, y, B["high"] + TRAY["rim"] / 2), (a, b, TRAY["rim"] / 2), kg, GREY) for x, y, a, b, kg in RIM)}
      {box((K["x"], 0, (B["high"] + K["high"]) / 2), (*K["half"], (K["high"] - B["high"]) / 2), K["mass"], GREY)}
      {box((K["x"] + .015, 0, K["high"] + .018), (.0125, .045, .0125), .07, DARK)}
      <camera name="robot-eyes" pos="{K["x"] + .045:.4g} 0 {K["high"] + .018:.4g}" xyaxes="0 -1 0 .5 0 .866" fovy="70"/>
      {line.join(wheel(k, *v) for k, v in spots.items())}
      <body name="carriage" pos="0 0 {L["low"]}"><joint name="lift" type="slide" axis="0 0 1" range="0 {L["high"] - L["low"]:.4g}" armature="4" damping="60"/>
        {box((K["x"] + K["half"][0] + .018, 0, .045), (.014, .06, .075), 1.4, DARK)}
        {box((-.005, 0, -.009), (.107, .11, .009), 1.6, GREY)}
        {line.join(box((MOUNT["ahead"], y * MOUNT["out"], -.009), (.06, .055, .009), .5, GREY) for y in (1, -1))}
        {arm("left")}
        {arm("right")}
      </body>
    </body>
  </worldbody>
  <actuator>
    {line.join(act)}
  </actuator>
  <custom>
    <numeric name="drive" data="{n(W["radius"], W["x"], W["y"], W["speed"])}"/>
    <numeric name="rates" data="{n(LIFT["speed"], SPEED)}"/>
    <numeric name="shut" data="{n([hand.closing(s, 0) for s in ("left", "right")])}"/>
    <numeric name="open" data="{n([hand.closing(s, 2 * hand.OPEN) for s in ("left", "right")])}"/>
    <numeric name="mirror" data="{n(MIRROR)}"/>
    <numeric name="own" data="1"/>
    {line.join(f'<numeric name="{k}" data="{n(*v)}"/>' for k, v in POSES.items())}
  </custom>
</mujoco>
'''


# the poses the page offers, for the left arm; the right one is its mirror picture: MIRROR
POSES = {"Tucked": (-.049, .965, -1.266, 1.95, .335, 1.532), "Ready": (0, .713, -.391, .322, 0, 0), "Reach": (0, 2.122, -1.088, 1.034, 0, 0), "Down": (0, 2.124, -1.07, -.517, 0, 0)}      # tucked, all of the arm stays over the base
MIRROR = np.array([-1, 1, 1, 1, -1, -1])


def wheels(v, u, w, at):
    """What the four wheels do for the base to go v forward, u to its left and turn by w: the turn of each fork, the nearest to `at` (forwards or backwards; a little past half a turn, or it would jump there), and the speed of the wheel. In the order front left, front right, rear left, rear right."""
    return fast.wheels(float(v), float(u), float(w), np.asarray(at, float), float(WHEEL["x"]), float(WHEEL["y"]), float(WHEEL["radius"]))


def own_weight(m, d, dofs, acts, more=0, heavy=False):
    """The motors carry the arms' and the lift's own weight, as far as they are strong enough, and the base feels it: what the makers' controller adds to the position loop. more: what the thing in a hand adds, once it is felt. Together they never give more than the joint has; heavy: for some seconds (HEAVY)."""
    if not hasattr(own_weight, "most"): own_weight.most = [np.array([LIFT["force"] if m.actuator(a).name == "lift" else t[m.actuator(a).name.split("-")[1]] for a in acts]) for t in ({k: v[2] for k, v in JOINTS.items()}, HEAVY)]
    most = own_weight.most[heavy]; f = np.clip(d.qfrc_bias[dofs] + more, -most, most); d.qfrc_applied[dofs] = f; m.actuator_forcerange[acts, 0], m.actuator_forcerange[acts, 1] = np.where(most == LIFT["force"], np.maximum(-most - f, -LIFT["press"]), -most - f), most - f


def carriers(m):
    """The dofs and the motors of the lift and the arms' joints, for own_weight."""
    acts = np.array([m.actuator(k).id for k in ("lift", *(f"{s}-{j}" for s in ("left", "right") for j in JOINTS))]); return m.jnt_dofadr[m.actuator_trnid[acts, 0]], acts


def bears(m, d, s, kg, p, heavy=False):
    """How much of what its motors have an arm needs to hold still as it is in d (kinematics and comPos done), with kg at p: over 1 it sinks."""
    J = [m.joint(f"{s}-{j}").id for j in JOINTS]; B = m.jnt_bodyid[J]; most = np.array(list(HEAVY.values()) if heavy else [v[2] for v in JOINTS.values()]); a = d.xanchor[J]
    r = 9.81 * ((d.subtree_com[B] - a) * m.body_subtreemass[B, None] + (p - a) * kg); x = d.xaxis[J]; return float((np.abs(r[:, 0] * x[:, 1] - r[:, 1] * x[:, 0]) / most).max())


def steady(m, d, kg=0, at=(0, 0, 0)):
    """How far inside its wheels its weight falls, as it is in d (comPos done) with kg more at a place: metres to the nearest side; less than 0 it tips."""
    b = m.body("robot").id; M = m.body_subtreemass[b]; c = (d.subtree_com[b] * M + np.asarray(at) * kg) / (M + kg) - d.xpos[b]; u = np.abs(d.xmat[b].reshape(3, 3).T @ c); return float(min(WHEEL["x"] - u[0], WHEEL["y"] - u[1]))


def check(f):
    import mujoco
    def world(stuff="", pose="Tucked", lift=.2, load=0):
        m = mujoco.MjModel.from_xml_string(text().replace("<worldbody>", '<worldbody><geom type="plane" size="0 0 1" contype="2" conaffinity="0" friction=".8"/>' + stuff)); d = mujoco.MjData(m); m.opt.noslip_iterations = 3; put(m, d, pose, lift); d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]] = d.ctrl
        for s in ("left", "right"): m.body_mass[m.body(f"{s}-hand").id] += load; m.body_ipos[m.body(f"{s}-hand").id] = (m.body_ipos[m.body(f"{s}-hand").id] * .5 + hand.grip(s)[0] * load) / (.5 + load)
        mujoco.mj_setConst(m, d); d.qpos[m.jnt_qposadr[m.actuator_trnid[:, 0]]] = d.ctrl; mujoco.mj_forward(m, d); return m, d, carriers(m), [hand.Hand(m, d, s) for s in ("left", "right")]
    def put(m, d, pose, lift):
        d.ctrl[m.actuator("lift").id] = lift
        for s in ("left", "right"): d.ctrl[[m.actuator(f"{s}-{j}").id for j in JOINTS]] = np.array(POSES[pose]) * (1 if s == "left" else MIRROR)
    spots = ("front-left", "front-right", "rear-left", "rear-right"); lean = lambda m, d: np.degrees(np.arccos(np.clip(d.xmat[m.body("robot").id][8], -1, 1)))
    def run(w, secs, v=0, u=0, r=0, haste=1.2, weigh=True):
        m, d, k, H = w[:4]; most = 0; W, T = ([m.actuator(f"{s}-wheel{e}").id for s in spots] for e in ("", "-turn")); q = [m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in T]; now = w[4]
        for _ in range(int(secs / m.opt.timestep)): now += np.clip((v, u, r) - now, -haste * .002, haste * .002) * (1, 1, 4); d.ctrl[T], d.ctrl[W] = wheels(*now, d.qpos[q]); own_weight(m, d, *k); [h.step(m, d, .0003) for h in H]; mujoco.mj_step(m, d); most = max(most, lean(m, d))
        return most
    at = lambda d: np.r_[d.qpos[:2], 2 * np.arctan2(d.qpos[6], d.qpos[3])]
    w = (*world(), np.zeros(3)); m, d = w[:2]; run(w, 1); print(f"weighs {m.body_mass.sum():.1f} kg, middle of mass {100 * d.subtree_com[1][2]:.0f} cm up; an arm {m.body_subtreemass[m.body('left-mount').id]:.2f} kg")
    for name, go in (("forwards", (.8, 0, 0)), ("sideways", (0, .5, 0)), ("aslant", (.4, .4, 0)), ("turning on the spot", (0, 0, 1.6))): a = at(d); most = run(w, 2, *go); b = at(d); stop = run(w, 1.2); c = at(d); off = (b - a)[:2] @ [[np.cos(a[2]), -np.sin(a[2])], [np.sin(a[2]), np.cos(a[2])]]; print(f"{name}: {off[0]:+.2f} m ahead, {off[1]:+.2f} aside, {np.degrees(b[2] - a[2]):+.0f} deg in 2 s; leans {max(most, stop):.1f} deg; stops in {np.hypot(*(c - b)[:2]):.2f} m")
    for kg, r in ((.5, .033), (2, .045), (5, .06), (9, .075)):      # a can between the jaws, its foot on a table
        w = (*world(pose="Reach", lift=.2), np.zeros(3)); p = w[1].site("left-grip").xpos.copy(); z = p[2] - .1
        w = (*world(f'<geom type="box" pos="{p[0] + .2} {p[1]} {z / 2}" size=".21 .3 {z / 2}" contype="2" conaffinity="0"/><body name="bottle" pos="{n(p)}"><freejoint/><geom type="cylinder" size="{r} .1" mass="{kg}" contype="1" conaffinity="7" friction=".8"/></body>', "Reach", .2), np.zeros(3)); m, d = w[:2]; h = w[3][0]; free = m.jnt_qposadr[m.body("bottle").jntadr[0]]; d.qpos[free:free + 3] = p; d.qpos[h.q] = h.joints(h.now)
        h.goal = 0; run(w, .8); h.press = hand.FORCE["jaw"]; run(w, .5)
        for x in np.linspace(.2, .4, 60): d.ctrl[m.actuator("lift").id] = x; run(w, .2 / 60 / LIFT["speed"])
        run(w, 1); off = np.linalg.norm(d.body("bottle").xpos - d.site("left-grip").xpos); print(f"a can of {kg} kg, {200 * r:.1f} cm thick: " + (f"lifted, {100 * (d.body('bottle').xpos[2] - p[2]):.0f} cm up; the arm sags {100 * (p[2] + .2 - d.site('left-grip').xpos[2]):.1f} cm; it moved {1000 * off:.0f} mm in the hand" if off < .06 else "stays or slips out"))
    m, d = world()[:2]; o, S = seat("left"); p0, G = hand.grip("left"); q = [m.jnt_qposadr[m.joint(f"left-{j}").id] for j in JOINTS]
    for far in (.35, .5, .65, .8, .95):      # the hand forwards at the height of a table, by the best of its poses
        most = 0
        for lift in np.linspace(0, LIFT["high"] - LIFT["low"], 9):
            for roll in range(4):
                Q, ok = inverse(((np.array([far, MOUNT["out"], .8 - LIFT["low"] - lift]) - o) @ S)[None], (S.T @ rot(roll * np.pi / 2, 0) @ G.T)[None], p0)
                for x in Q[0][ok[0]]: d.qpos[q] = x; d.qpos[m.jnt_qposadr[m.joint("lift").id]] = lift; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); most = max(most, max((kg for kg in np.arange(0, 15, .1) if bears(m, d, "left", kg, d.site("left-grip").xpos) < 1), default=0))
        print(f"with the hand {100 * far:.0f} cm before the middle of the base an arm bears {most:.1f} kg in it")
    A = [f"{s}-{j}" for s in ("left", "right") for j in JOINTS]
    for load, thrown in ((0, 0), (1, 0), (3, 0), (5, 0), (0, 1), (3, 1)):      # as fast as the robot moves its arms, and all at once with all the motors have, which it never does
        w = (*world(pose="Tucked", lift=LIFT["high"] - LIFT["low"], load=load), np.zeros(3)); m, d = w[:2]; run(w, .5); a = [m.actuator(k).id for k in A]; x = d.ctrl[a].copy(); y = np.r_[POSES["Reach"], np.array(POSES["Reach"]) * MIRROR]; most = 0
        for t in np.linspace(0, 1, 2 if thrown else 1 + int(np.abs(y - x).max() / SPEED / .02))[1:]: d.ctrl[a] = x + (y - x) * t; most = max(most, run(w, .02))
        most = max(most, run(w, 4)); c = d.subtree_com[m.body("robot").id] - (*d.qpos[:2], 0); print(f"both arms out at the top{', thrown,' if thrown else ''} with {load} kg in each hand: leans {most:.1f} deg; " + (f"the shoulder is {np.degrees(abs(d.qpos[m.jnt_qposadr[m.joint('left-shoulder').id]] - POSES['Reach'][1])):.1f} deg off; it would tip over forwards at {np.degrees(np.arctan2(WHEEL['x'] - c[0], c[2])):.0f} deg or {9.81 * (WHEEL['x'] - c[0]) / c[2]:.1f} m/s2" if most < 45 else "falls over"))


if __name__ == "__main__":
    f = HERE / "robot.xml"; f.write_text(text())
    if "--check" in sys.argv: check(f)
