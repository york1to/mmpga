# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mujoco", "numpy", "numba", "scipy", "pillow", "scikit-image"]
# ///
"""What an agent can do with the robot of robot.py in a scene: see, find, go, pick, place, and move by hand where that fails.

    from robot_tools import Robot; r = Robot(); r.pick("headphones"); r.place([-1.14, -.14, .714])

Needs home/robot.xml (what touches) and home/scene.json (what things are called). Time passes only while a tool runs, so every motion blocks and ends
by itself: it arrived, it touched something, or it gave up. A result is {ok, reason, ...what was measured}. `ok` comes from what a real
robot could tell too (where it is, how wide its fingers stand, what it touches), or see: where the item
itself is, once it is in the hand or put down, is read from the simulator in place of a camera's picture of it, to a few centimetres. The rest of the
simulator's state is `truth`, for whoever scores. Metres, radians, the scene's axes. Beneath: a grid and a shortest path; thousands of places to stand and ways to take the
item at once, by arms solved in closed form (robot.py) and a map of distances round it; MuJoCo's own collisions for the best of them; RRT-Connect round
what is in the way.
"""
import collections, contextlib, copy, heapq, itertools, json, math, os, re, sys
from pathlib import Path

if sys.platform == "linux": os.environ.setdefault("MUJOCO_GL", "egl")      # its cameras without a screen
import mujoco, numpy as np
from PIL import Image, ImageDraw
from scipy import fft
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from scipy.spatial import ConvexHull
from skimage.graph import MCP_Geometric

import fast, hand as jaws
from hand import CUP, GRIPS, HOLDS, OPEN, OVER, WIDTHS
from robot import AXES, HAND, PARTS, TRAY, BASE, CHAIN, COLUMN, JOINTS as LIMITS, LIFT, MAST, MIRROR, POSES, SPEED, bears, carriers, forward, inverse, own_weight, seat, steady, wheels

HERE = Path(__file__).parent; ARMS = ("left", "right"); JOINTS = tuple(LIMITS); CELL = .03; TURNS = 24      # the grid of the floor: 3 cm, and headings 15 degrees apart
L, W = BASE["long"] / 2, BASE["wide"] / 2; SPARE, CLOSE = .025, -.012      # what it keeps free round itself as it drives, and as it stands; the grid is 3 cm coarse
ARM = CHAIN.astype(float), np.array([a for a, _ in AXES]), np.array([w for _, w in AXES], float), HAND.astype(float)      # the arm for fast.py
GRIP = {s: [np.stack(v) for v in zip(*(jaws.grip(s, k) for k in range(GRIPS)))] for s in ARMS}; WRIST = {s: np.einsum("ki,kij->kj", p + (-CHAIN[5, 1], 0, 0), G) for s, (p, G) in GRIP.items()}; LONG = CHAIN[2, 1] + math.hypot(*CHAIN[3, 1:]) - CHAIN[4, 1]      # from where the last two axes cross to the grip; how far that point gets from the shoulder
BAR = .03      # half of how far apart they are before they close on a handle
REST = .02      # how far apart the jaws are when they do nothing
MOST = 9.      # kg the jaws hold by friction, twice over; what the arm bears depends on how it stands (robot.py's bears)
BOTH = 16.      # kg it takes out of the way with both arms
SUCKS = 9.4      # kg a cup is trusted with
TRAVEL = .60      # the lift no higher than this as it drives, or the folded arms don't pass under a door
LEAKS = "plushdoll keybunch hanger mop pinchhanger meshbin wiretray runner clog comb swabs crumple eggtray toothbrush".split()      # kinds with no tight flat side for a cup
LOW = np.array([[.5, 0, .87], [0, 1, 0], [-.87, 0, .5]])      # the hand pointing down before the robot, as it carries cloth
SCALE = np.array([3, 1, 1, 1, .5, .5, .4])      # what a step of the lift and of each joint counts for, in a way of the arm
FALLS = "slab book folded phonecase strip blister clearcase carton traveladapter eyecase runner clog earbudcase usbhub papers wrap comb".split()      # hard things that may fall the last few centimetres onto their foot, if they are flat; soft ones all may
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v); turned = lambda a: math.atan2(math.sin(a), math.cos(a)); rnd = lambda v, n=3: np.round(np.asarray(v, float), n).tolist()
spin = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.]])


class Robot:
    def __init__(self, place=HERE / "home", film=None, at=(1.4, -.55, 0.), doors=(), record=False):      # at: (x, y, yaw) to start from; doors: those that stand open; record: keep where everything was, 10 times a second
        place = Path(place); self.items = {t["id"]: t for t in json.loads((place / "scene.json").read_text())["items"]}; self.areas = json.loads((place / "scene.json").read_text()).get("areas"); self.file = place / "robot.xml"
        x = re.sub(r'<asset>.*?</asset>|\n *<geom class="seen"[^\n]*', "", self.file.read_text(), flags=re.S); self.m = m = mujoco.MjModel.from_xml_string(x); self.d = mujoco.MjData(m); self.d2 = mujoco.MjData(m)      # without what is only seen: a tenth of the time to load
        m.opt.noslip_iterations = 3      # else what the fingers hold creeps out of them, half a millimetre a second, however hard they press; how much friction holds stays as it is
        self.base = m.body("robot").id; self.free = m.jnt_qposadr[m.body_jntadr[self.base]]; self.name = [m.body(i).name for i in range(m.nbody)]; self.number = {n: i for i, n in enumerate(self.name)}; self.mine = np.array([m.body_rootid[i] == self.base for i in range(m.nbody)]); self.tray = set(); self.after, self.lies, self.lane, self.anew, self.luck = [], [], None, 0, 0
        self.wheels = {i for i in range(m.nbody) if self.name[i].endswith("-wheel")}; self.links = {i for i in range(m.nbody) if self.name[i].startswith(ARMS) and not self.name[i].endswith("-mount") and self.mine[i]}; self.gap = -.003; self.touching = np.where(m.geom_group == 3)[0]; self.act = {m.actuator(i).name: i for i in range(m.nu)}
        self.q = {n: m.jnt_qposadr[m.actuator_trnid[a][0]] for n, a in self.act.items()}; self.motors = [(n, a) for n, a in self.act.items() if "wheel" not in n and "finger" not in n]; self.hands = {s: jaws.Hand(m, self.d, s) for s in ARMS}; self.kind = dict.fromkeys(ARMS, 0); self.deep = self.luck = self.chance = 0; self.brief = False; self.freed = {}; self.kin = {}; self.ride = {}; self.gentle = True; self.stuck = set(); self.aside = []; self.sucked = {}; self.felt = dict.fromkeys(ARMS, 0.); self.pair = None      # kind: which of the hand's grips (hand.py) is meant; felt: how much of what it holds the arm has taken up; pair: what both hands hold together
        self.jam = None; self.leant = 0.; self.heavy = False; self.speed = .55; self.rest = {s: np.array(POSES["Tucked"]) * (1 if s == "left" else MIRROR) for s in ARMS}; self.own = carriers(m); spots = [f"{a}-{b}-wheel" for a in ("front", "rear") for b in ARMS]; self.roll, self.fork = ([self.act[k + e] for k in spots] for e in ("", "-turn")); self.forks = [self.q[k + "-turn"] for k in spots]
        self.goal = {n: 0. for n in self.act if "finger" not in n}; self.helped = []; self.look = 0; self.deeper = False; self.holding = {s: None for s in ARMS}; self.rates = {n: LIFT["speed"] if n == "lift" else SPEED for n in self.goal}; self.v = np.zeros(3); self.film = film; self.frames = []; self.eye = None; self.record = record; self.log = []; self.was = None; self.lain = {}; self.lifts = True; self.near_body = {s: m.body(f"{s}-hand").id for s in ARMS}; self.checks = 0; self.block = collections.Counter(); self.full = set(); self.load = None; self.known = {}; self.thought = {}; self.weigh = 0.      # weigh: kg of what is about to be taken
        for s in ARMS:
            for j, a in zip(JOINTS, self.rest[s]): self.goal[f"{s}-{j}"] = a
        self.shape(); self.areas = self.areas or [[f(t["at"][k] for t in self.items.values() if t["kind"] != "wall") for k in (0, 1) for f in (min, max)]]; self.x0, self.y0 = min(a[0] for a in self.areas), min(a[2] for a in self.areas); self.goal["lift"] = .2; self.soft = {i for i, t in self.items.items() if t.get("soft")}; self.loose = {i for i in range(m.nbody) if m.body_dofnum[i] == 6 and not self.mine[i]}; self.light = {i for i in self.loose if m.body_subtreemass[i] < 1}      # light: what a hand may push aside
        for n, g in self.goal.items():
            if "wheel" not in n: self.d.qpos[self.q[n]] = self.d.ctrl[self.act[n]] = g
        for h in self.hands.values(): h.now = h.goal = REST; self.d.qpos[h.q] = h.joints(REST, 0)
        if at: self.d.qpos[self.free:self.free + 7] = at[0], at[1], .004, math.cos(at[2] / 2), 0, 0, math.sin(at[2] / 2)
        for i in doors: j = m.joint(i); self.d.qpos[j.qposadr[0]] = j.range[1]
        mujoco.mj_forward(m, self.d); self.run(.5); self.first = self.d.xpos.copy()

    # --- time ---------------------------------------------------------------------------------------------------------

    def lean(self):
        """How far the body leans forward and to its left, as sines."""
        R = self.d.xmat[self.base].reshape(3, 3); return -float(R[2, 0]), -float(R[2, 1])

    def step(self, v=0., w=0., u=0.):
        """One step of time, the base going v forward and u to its left and turning by w, as fast as it may change that."""
        d, dt = self.d, self.m.opt.timestep; x, y = self.lean()
        if math.hypot(x, y) > .15: v, u, w = v if v * x > 0 else 0, u if u * y > 0 else 0, 0      # as its sense of balance would: only the way that sets it down again
        if round(d.time / dt) % 20 == 0:
            hard = self.wedged(); fast = np.abs(self.v).max() > .02
            if not fast: self.leant = hard
            if hard < max(50, 1.3 * self.leant + 20) or not fast: self.jam = None
            elif self.jam is None: self.jam = self.v * (1, 1, .3)
        if self.jam is not None and np.dot((v, u, .3 * w), self.jam) >= 0: v = u = w = 0      # wedged: only the way it came
        k = np.array((.6, .6, 2.) if self.tray else (1.2, 1.2, 5.)) * dt; self.v += np.clip((v - self.v[0], u - self.v[1], w - self.v[2]), -k, k);      # gently with a bottle on its tray
        d.ctrl[self.fork], d.ctrl[self.roll] = wheels(*self.v, d.qpos[self.forks])
        for n, i in self.motors:
            e = self.goal[n] - d.ctrl[i]
            if e: k = self.rates[n] * dt; d.ctrl[i] += min(max(e, -k), k)
        for h in self.hands.values(): h.step(self.m, d, .15 * dt)
        if self.sucked and round(d.time / dt) % 10 == 0: self.strain()
        n = round(d.time / dt)
        if n % 50 == 0: self.near()
        own_weight(self.m, d, *self.own, self.burden(), self.heavy)
        for t, end in list(self.freed.items()):
            if d.time > end: del self.freed[t]
            elif d.tree_asleep[t] < 0: d.tree_asleep[t] = -1 - mujoco.mjMINAWAKE
        try: mujoco.mj_step(self.m, d)
        except mujoco.FatalError: self.rouse(); mujoco.mj_step(self.m, d)
        if self.record and round(d.time / dt) % int(.1 / dt) == 0: self.log.append(self.moved())
        if self.film and int(d.time / dt) % int(1 / 15 / dt) == 0: self.frames.append(self.watch())

    def burden(self):
        """What the things in its hands ask of the motors, half a second after they were taken: an arm knows from its currents what it holds."""
        out = np.zeros(self.m.nv)
        for s in ARMS:
            i = self.holding[s]; self.felt[s] = min(1., self.felt[s] + 2 * self.m.opt.timestep) if i and self.lifts else 0.
            if not self.felt[s]: continue
            b = self.body(i); J = np.zeros((3, self.m.nv)); mujoco.mj_jac(self.m, self.d, J, None, self.d.subtree_com[b] if not self.pair else self.hand(s)[0], self.near_body[s]); out += J[2] * 9.81 * float(self.m.body_subtreemass[b]) * self.felt[s] * (.5 if self.pair else 1)
        return out[self.own[0]]

    def free_to_fall(self, body):
        """MuJoCo puts to sleep what has been still for ten steps and hangs together with nothing awake: a thing held still would do so in mid-air as soon as the hand lets go. For a second after it is let go it is kept awake."""
        if (t := self.m.body_treeid[body]) >= 0: self.freed[int(t)] = self.d.time + 1

    def rouse(self):
        """MuJoCo 4.2.0 now and then lets something asleep be touched by what is awake and gives up ("contact involves sleeping geom"): that, and what sleeps with it, is woken."""
        d, m = self.d, self.m; t = np.unique(m.body_treeid[m.geom_bodyid[d.contact.geom[:d.ncon]]]); t = t[t >= 0]; v = m.tree_dofadr[t[d.tree_asleep[t] >= 0]]
        d.qfrc_applied[v] = 1e-6; mujoco.mj_forward(m, d); d.qfrc_applied[v] = 0      # a force on it wakes it

    def near(self):
        """Ten times a second: what is 2.3 m or more from the robot and from every loose thing that is awake needs no looking at for contacts; it is asleep or fixed. Half of a step's time otherwise."""
        m, d = self.m, self.d
        if not hasattr(self, "tells"): g = self.touching[m.geom_contype[self.touching] > 0]; b = m.geom_bodyid[g]; self.tells = g, b, m.geom_rbound[g], np.unique(b), m.body_contype.copy(), m.body_conaffinity.copy()
        g, b, r, B, con, aff = self.tells; up = np.where((m.body_treeid >= 0) & (d.tree_asleep[m.body_treeid] < 0))[0]; up = up[(m.body_dofnum[up] > 0)]; up = up[~self.mine[up] | (up == self.base)]; C = d.xpos[up]
        far = np.sqrt(((d.geom_xpos[g][:, None] - C[None]) ** 2).sum(2)).min(1) - r; best = np.full(m.nbody, 9.); np.minimum.at(best, b, far)
        t, n = m.body_treeid, np.arange(m.ntree); to = np.where(d.tree_asleep[:m.ntree] >= 0, d.tree_asleep[:m.ntree], n); heap = n.copy()      # what sleeps in one heap wakes as one: all of it can be touched, or none. Each sleeping tree names the next of its heap, round in a ring
        for _ in range(int(m.ntree).bit_length()): heap = np.minimum(heap, heap[to]); to = to[to]
        k = t >= 0; least = np.full(m.ntree, 9.); np.minimum.at(least, heap[t[k]], best[k]); best[k] = least[heap[t[k]]]; on = best[B] < 2.3; m.body_contype[B] = np.where(on, con[B], 0); m.body_conaffinity[B] = np.where(on, aff[B], 0)

    def moved(self):
        """Now, for a replay: the time, the robot's joints, and the pose of each item or door that isn't where it was in the frame before."""
        d = self.d; now = np.concatenate([d.xpos, d.xquat], 1).round(4); one = np.where((np.abs(now - self.was) > 4e-4).any(1) & ~self.mine)[0] if self.was is not None else []; self.was = now; x, y, a = self.at()
        return [round(d.time, 2), rnd((*d.qpos[self.free:self.free + 7],), 4), {n: round(float(d.qpos[q]), 3) for n, q in self.q.items() if "wheel" not in n}, {self.name[i]: now[i].tolist() for i in one if self.name[i] in self.items}]

    def frames_since(self): out, self.log = self.log, []; return out

    def true_state(self):
        """For whoever judges a run, never for the robot: where everything is, on what, how far each door is open."""
        m = self.m
        return dict(robot=dict(at=self.at(), room=self.room(*self.at()[:2]), holding={s: self.holding[s] if self.held(s) else None for s in ARMS}), items={i: dict(at=self.d.xpos[self.body(i)].round(3).tolist(), room=self.room(*self.d.xpos[self.body(i)][:2]), up=round(float(self.d.xmat[self.body(i)][8]), 2), on=self.under(i) or self.items[i].get("on")) for i in self.items if m.body_dofnum[self.body(i)] == 6}, doors={i: round(v, 2) for i, v in self.doors(False).items()})

    def run(self, secs):
        for _ in range(int(secs / self.m.opt.timestep)): self.step()

    def settle(self, most=6.):
        """Until the arms and the lift are where they were sent, or stop short of it, or push so hard against something that the body leans."""
        t = self.d.time; still = 0; lean = max(.06, math.hypot(*self.lean()) + .04)
        while self.d.time - t < most and still < 60 and math.hypot(*self.lean()) < lean: self.step(); still = still + 1 if all(abs(self.goal[n] - self.d.ctrl[self.act[n]]) < 1e-3 for n in self.goal if "wheel" not in n) and all((h.press or abs(h.goal - h.now) < 1e-3) and h.there(self.d) for h in self.hands.values()) and np.abs(self.d.qvel[self.body_dofs]).max() < .05 else 0
        if math.hypot(*self.lean()) >= lean:      # it stops pushing or pulling where it is
            for n in self.goal:
                if "wheel" not in n: self.goal[n] = self.d.ctrl[self.act[n]] = float(self.d.qpos[self.q[n]])
            return False
        return True

    # --- where things are ---------------------------------------------------------------------------------------------

    def at(self):
        p = self.d.qpos[self.free:self.free + 7]; return float(p[0]), float(p[1]), 2 * math.atan2(p[6], p[3])

    def hand(self, s, d=None): d = d or self.d; k = self.hands[s].sites[self.kind[s]]; return d.site_xpos[k].copy(), d.site_xmat[k].reshape(3, 3).copy()      # where the grip is, and how the hand is turned

    def fingers(self, s): return self.hands[s].wide(self.d)

    def body(self, i): return self.number[i]

    def family(self, i):
        """The item and what is fixed to it: its geoms' bodies."""
        if i not in self.kin: b = self.body(i); self.kin[i] = frozenset(k for k in range(self.m.nbody) if k == b or self.m.body_parentid[k] == b or self.name[k].startswith(i + "-") and self.items.get(self.name[k], {}).get("on") == i)
        return self.kin[i]

    def geoms(self, i): return [g for b in self.family(i) for g in range(self.m.body_geomadr[b], self.m.body_geomadr[b] + self.m.body_geomnum[b]) if self.m.geom_group[g] == 3]

    def points(self, i, n=7, geoms=None):
        """Points over the surface of what can be touched of an item, in the scene."""
        out = []
        if True:
            for g in geoms or self.geoms(i):
                t, s = self.m.geom_type[g], self.m.geom_size[g]; u = np.linspace(-1, 1, n)
                if t == mujoco.mjtGeom.mjGEOM_BOX: X = np.stack(np.meshgrid(u, u, u), -1).reshape(-1, 3); X = X[np.abs(X).max(1) == 1] * s
                else:
                    a = np.linspace(0, 2 * np.pi, 24, endpoint=False); h = s[1] + (s[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0); X = np.concatenate([np.stack([s[0] * np.cos(a), s[0] * np.sin(a), np.full(24, z * h)], 1) for z in u])
                out.append(X @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g])
        return np.concatenate(out) if out else self.d.xpos[self.body(i)][None]

    def room(self, x, y):
        for n, (a, b, c, e) in zip(("room", "corridor", "alcove", "outer walkway", "shared kitchen", "laundry", "lift lobby", "lift"), self.areas or []):
            if a <= x <= b and c <= y <= e: return n
        return None

    def touched(self, d=None, but=(), by=()):
        """What the robot touches, wheels and floor apart. but: bodies that don't count; by: those its hands may touch."""
        d = d or self.d; out = set()
        G = self.m.geom_bodyid[d.contact.geom[:d.ncon]].reshape(-1, 2); k = self.mine[G].any(1) & (d.contact.dist[:d.ncon] < max(self.gap, 0))
        for (a, b), z in zip(G[k].tolist(), d.contact.dist[:d.ncon][k].tolist()):
            for x, y in ((a, b), (b, a)):
                if self.mine[x] and x not in self.tray and not self.mine[y] and z < (max(self.gap, 0) if x in self.links else 0) and x not in self.wheels and y not in but and not (y in by and ("finger" in self.name[x] or "hand" in self.name[x])) and not (x == self.base and d.xpos[y][2] < .03 and self.top(y) < .03): out.add(self.name[y])
                elif x in self.links and y in self.tray and y not in but and z < 0: out.add(self.name[y])
                elif self.mine[a] and self.mine[b] and x == a and z < -.002 and not {a, b} & self.tray: out.add("itself")
        return out

    def top(self, b):
        g = range(self.m.body_geomadr[b], self.m.body_geomadr[b] + self.m.body_geomnum[b]); return max((self.d.geom_xpos[k][2] + np.abs(self.d.geom_xmat[k].reshape(3, 3)[2]) @ self.half(k) for k in g if self.m.geom_group[k] == 3), default=0)

    def half(self, g): s, t = self.m.geom_size[g], self.m.geom_type[g]; return s if t == mujoco.mjtGeom.mjGEOM_BOX else np.array([s[0], s[0], s[1] + (s[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)]) if t != mujoco.mjtGeom.mjGEOM_SPHERE else s[[0, 0, 0]]

    # --- the way ------------------------------------------------------------------------------------------------------

    def aboard(self, x=None):
        """The bodies of the loose things on its tray, which count as the robot's own as it plans: they go where it goes."""
        d = self.d; R = d.xmat[self.base].reshape(3, 3); held = {b for i in self.holding.values() if i for b in self.family(i)} | ({b for i in [x] for b in self.family(i)} if x else set()); B = np.array(sorted(self.loose)); P = (d.xipos[B] - d.xpos[self.base]) @ R; k = (P[:, 0] > TRAY["back"]) & (P[:, 0] < TRAY["front"]) & (np.abs(P[:, 1]) < TRAY["out"]) & (P[:, 2] > BASE["high"]) & (P[:, 2] < .6)
        all_of = lambda: [k for b in self.tray for k in (self.family(self.name[b]) if self.name[b] in self.items else [b])]; self.mine[all_of()] = False; self.tray = {int(b) for b in B[k] if b not in held and d.cvel[b][3:] @ d.cvel[b][3:] < 1}; self.mine[all_of()] = True; return self.tray

    def boxes(self):
        """What can be touched, as boxes (a cylinder as the one round it): geoms, middles, turns, half sizes, bodies."""
        if not hasattr(self, "sizes"): self.sizes = np.array([self.half(g) for g in self.touching]); self.round = self.m.geom_type[self.touching] == mujoco.mjtGeom.mjGEOM_CYLINDER; self.owner = self.m.geom_bodyid[self.touching]
        return self.d.geom_xpos[self.touching], self.d.geom_xmat[self.touching].reshape(-1, 3, 3), self.sizes, self.owner

    def grid(self, without=()):
        """Free floor as distances to the nearest thing: `low` for the base (4 cm up to its top), `tall` for what is over it up to the robot's height, `clear` for both."""
        self.gridded = frozenset(without), *(self.holding[s] for s in ARMS); self.low, self.tall, self.clear = self.once(lambda: self.floor_maps(without), "grid", *self.gridded); return self.clear

    def spots_free(self, spare, ahead=0., aside=0.):
        """Where its middle may be on the grid that was made last, at each heading: (TURNS, rows, columns). It is 46 x 40 cm, its folded arms no more; where it stands only the mast counts over the base, and the arms are looked at each for itself. ahead, aside: how far what it holds stands out from its middle."""
        def make():
            shape = [fft.next_fast_len(k + 40, real=True) for k in self.clear.shape]; k = 20; v, u = np.mgrid[-k:k + 1, -k:k + 1] * CELL; a = np.arange(TURNS)[:, None, None] * 2 * math.pi / TURNS; f, g = u * np.cos(a) + v * np.sin(a), v * np.cos(a) - u * np.sin(a); out = None
            for M, front, back, side in ((self.low < CELL / 2, L, L, W), (self.tall < CELL / 2, *((max(L, ahead), L, max(W, aside)) if spare > 0 else (MAST["x"] + MAST["half"][0] + .01, MAST["half"][0] - MAST["x"] + .01, MAST["half"][1] + .02)))):
                K = (f <= front + spare) & (f >= -back - spare) & (np.abs(g) <= side + spare); F = fft.irfft2(fft.rfft2(M.astype(np.float32), shape)[None] * fft.rfft2(K[:, ::-1, ::-1].astype(np.float32), shape), shape)[:, k:k + M.shape[0], k:k + M.shape[1]] < .5; out = F if out is None else out & F
            return out
        return self.once(make, "spots", *self.gridded, spare, round(ahead, 2), round(aside, 2))

    def turn_of(self, a): return np.round(np.asarray(a) * TURNS / (2 * math.pi)).astype(int) % TURNS

    def look_up(self, M, x, y, a): return M[self.turn_of(a), np.clip(((y - self.y0) / CELL).astype(int), 0, M.shape[1] - 1), np.clip(((x - self.x0) / CELL).astype(int), 0, M.shape[2] - 1)]

    def leaving(self, spare, *more):
        """Where it may be as it drives, with what is allowed round where it stands: from there it may leave, however near things are."""
        F = self.spots_free(spare, *more); C = self.spots_free(CLOSE); x, y, a = self.at(); i, j = self.cell(x, y); k = int(self.turn_of(a)); F = F.copy(); w = np.s_[:, max(0, i - 8):i + 9, max(0, j - 8):j + 9]; F[w] |= C[w]; F[[k, (k + 1) % TURNS, k - 1], i, j] = True; F[k, max(0, i - 1):i + 2, max(0, j - 1):j + 2] = True; return F, (k, i, j)

    def joined(self, F, at):
        """The part of these places that hangs together with one of them, by moves and turns."""
        P, n = label(F, np.ones((3, 3, 3))); up = np.arange(n + 1)
        for a, b in (((0, 0), (0, 0)), ((0, 1), (0, -1)), ((0, -1), (0, 1)), ((1, 0), (-1, 0)), ((-1, 0), (1, 0))):      # the last heading meets the first
            U, V = (np.roll(P[t], s, (0, 1)) for t, s in ((0, a), (-1, (0, 0)))); m = (U > 0) & (V > 0)
            for u, v in set(zip(U[m].tolist(), V[m].tolist())):
                while up[u] != u: u = up[u]
                while up[v] != v: v = up[v]
                up[max(u, v)] = min(u, v)
        for i in range(n + 1): up[i] = up[up[i]]
        P = up[P]; return (P == P[at]) & (P > 0)

    def load_free(self):
        """Where what it holds, as it holds it now, clears what stands at its height, for its middle at each heading like spots_free(); None if it holds nothing stiff."""
        held = {i for s in ARMS if (i := self.holding[s]) and i not in self.soft and self.held(s)}
        if not held: return None
        def make():
            P, R, H, B = self.boxes(); dz = (np.abs(R[:, 2]) * H).sum(1); own = {b for i in held for b in self.family(i)}; keep = np.array([b not in own and not self.mine[b] for b in B]); (x, y, a), shape, k, out = self.at(), self.low.shape, 34, None; size = [fft.next_fast_len(n + 2 * k, real=True) for n in shape]; c, z = math.cos(a), math.sin(a)
            for i in held:
                Q = self.points(i, 12); lo, hi = Q[:, 2].min(), Q[:, 2].max(); u = (Q[:, :2] - (x, y)) @ np.array([[c, -z], [z, c]]); im = Image.new("1", shape[::-1], 0); dr = ImageDraw.Draw(im)
                for g in np.where(keep & (P[:, 2] + dz > lo - .01) & (P[:, 2] - dz < hi + .01))[0]: dr.polygon(self.outline[g], fill=1, outline=1)
                t = np.arange(TURNS)[:, None] * 2 * math.pi / TURNS; J = np.round((u[:, 0] * np.cos(t) - u[:, 1] * np.sin(t)) / CELL).astype(int).clip(-k + 1, k - 1) + k; I = np.round((u[:, 0] * np.sin(t) + u[:, 1] * np.cos(t)) / CELL).astype(int).clip(-k + 1, k - 1) + k; K = np.zeros((TURNS, 2 * k + 1, 2 * k + 1), np.float32); K[np.arange(TURNS)[:, None], I, J] = 1; K = binary_dilation(K > 0, np.ones((1, 3, 3)))
                F = fft.irfft2(fft.rfft2(np.array(im).astype(np.float32), size)[None] * fft.rfft2(K[:, ::-1, ::-1].astype(np.float32), size), size)[:, k:k + shape[0], k:k + shape[1]] < .5; out = F if out is None else out & F
            return out
        F = self.once(make, "load", *self.gridded).copy(); x, y, a = self.at(); i, j = self.cell(x, y); n = int(self.turn_of(a)); F[np.ix_([n, (n + 1) % TURNS, n - 1], range(max(0, i - 3), min(F.shape[1], i + 4)), range(max(0, j - 3), min(F.shape[2], j + 4)))] = True; return F

    def reach_of_floor(self):
        """`go`: where it can drive to from here, at which heading; `may`: where it could stand, closer to things."""
        x, y, a = self.at(); self.may = self.spots_free(CLOSE); self.roomy_floor = self.spots_free(SPARE); M = self.load_free(); F, at = self.leaving(SPARE); self.go = self.once(lambda: self.joined(F if M is None else F & M, at), "go", *self.gridded, self.cell(x, y), int(self.turn_of(a))); return self.go

    def middles(self, M): I = np.argwhere(M); return np.stack([self.x0 + (I[:, 1] + .5) * CELL, self.y0 + (I[:, 0] + .5) * CELL], 1)

    def floor_maps(self, without):
        P, R, H, B = self.boxes(); W, Y = (int((max(a[k] for a in self.areas) - o) / CELL) + 1 for k, o in ((1, self.x0), (3, self.y0)))
        now = np.concatenate([P, R.reshape(-1, 9)], 1)
        if not hasattr(self, "outline"): self.outline = [None] * len(P); self.drawn = np.full_like(now, np.nan)
        for g in np.where(~(np.abs(now - self.drawn) < 1e-4).all(1))[0]:
            Q = P[g, :2] + (np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * H[g]) @ R[g, :2].T
            try: Q = Q[ConvexHull(Q).vertices]
            except Exception: o = Q - Q.mean(0); Q = Q[np.argsort(np.arctan2(o[:, 1], o[:, 0]))]
            self.outline[g] = [((x - self.x0) / CELL, (y - self.y0) / CELL) for x, y in Q]
        self.drawn = now; dz = (np.abs(R[:, 2]) * H).sum(1); lo, hi = P[:, 2] - dz, P[:, 2] + dz; skip = {k for s in ARMS if self.holding[s] for k in self.family(self.holding[s])} | set(without); keep = np.array([b not in skip and not self.mine[b] for b in B]); maps = []
        for a, b in ((.04, BASE["high"] + .01), (BASE["high"] + .01, COLUMN["high"] + .06)):
            im = Image.new("1", (W, Y), 1); dr = ImageDraw.Draw(im)
            for x0, x1, y0, y1 in self.areas: dr.rectangle(((x0 - self.x0) / CELL, (y0 - self.y0) / CELL, (x1 - self.x0) / CELL, (y1 - self.y0) / CELL), fill=0)
            for g in np.where(keep & (hi >= a) & (lo <= b))[0]: dr.polygon(self.outline[g], fill=1, outline=1)
            maps.append(np.array(im))
        return tuple(distance_transform_edt(~k) * CELL for k in (*maps, maps[0] | maps[1]))

    def cell(self, x, y): return min(max(int((y - self.y0) / CELL), 0), self.clear.shape[0] - 1), min(max(int((x - self.x0) / CELL), 0), self.clear.shape[1] - 1)

    def way(self, x, y, yaw=None, ahead=0., aside=0., load=None):
        """The places (x, y, heading) of a way there that keeps off things, or None. It goes sideways where it is too narrow to turn."""
        F, (k, i, j) = self.leaving(SPARE, ahead, aside); b = self.cell(x, y); C = self.spots_free(CLOSE); w = np.s_[:, max(0, b[0] - 8):b[0] + 9, max(0, b[1] - 8):b[1] + 9]; F[w] |= C[w]; F = F if load is None else F & load; ends = np.arange(TURNS) if yaw is None else np.array([int(self.turn_of(yaw))]); ends = ends[F[ends, b[0], b[1]]]
        if not len(ends) or not self.joined(F, (k, i, j))[ends, b[0], b[1]].any(): return None
        over = 18; H = (k + np.arange(-over, over + 1)); goals = [h for h in range(len(H)) if H[h] % TURNS in ends]
        for wide in (40, 160, 9999):      # a small part of the floor first
            r0, r1, c0, c1 = max(0, min(i, b[0]) - wide), max(i, b[0]) + wide + 1, max(0, min(j, b[1]) - wide), max(j, b[1]) + wide + 1; G = F[H % TURNS, r0:r1, c0:c1]; near = 1 + .06 / np.maximum(self.clear[r0:r1, c0:c1] - W + .03, .03); m = MCP_Geometric(np.where(G, near[None], -1), sampling=(2., 1., 1.)); cost, _ = m.find_costs([(over, i - r0, j - c0)], [(h, b[0] - r0, b[1] - c0) for h in goals], find_all_ends=False); h = min(goals, key=lambda h: cost[h, b[0] - r0, b[1] - c0])
            if np.isfinite(cost[h, b[0] - r0, b[1] - c0]): a0 = self.at()[2]; first = turned(k * 2 * math.pi / TURNS - a0) + a0; return [(self.x0 + (q + c0 + .5) * CELL, self.y0 + (p + r0 + .5) * CELL, first + (n - over) * 2 * math.pi / TURNS) for n, p, q in m.traceback((h, b[0] - r0, b[1] - c0))]
        return None

    def doors(self, shut=True):
        """Doors, drawers and sliding leaves by id: how far open, 0 to 1; or only the shut ones."""
        m = self.m; out = {self.name[m.jnt_bodyid[j]]: float(self.d.qpos[m.jnt_qposadr[j]] / m.jnt_range[j][1]) for j in range(m.njnt) if m.jnt_type[j] >= 2 and not self.mine[m.jnt_bodyid[j]]}; out = {i: 1 - v if self.was_open(i) else v for i, v in out.items()}; return {i: v for i, v in out.items() if v < .2} if shut else out

    def was_open(self, i): return (self.items.get(i, {}).get("opens") or {}).get("stands") == "open"      # it was scanned open: its joint shuts it

    def no_way(self, x, y):
        """Why it can't get there: which shut door is on the way, if one is, or which that stands open, or what lies there."""
        big = self.big_shut(); self.grid({b for i in big for b in self.family(i)}); path = self.way(x, y); self.grid()
        if path is None:
            wide = [i for i, v in self.doors(False).items() if v > .1]
            for D in [[i] for i in wide] + [wide]:
                self.grid({b for i in big + D for b in self.family(i)}); path = self.way(x, y); self.grid()
                if path: return dict(reason="it stands open in the way there: " + ", ".join(D) + "; close it first", close_first=D)
            light = self.on_floors(); self.grid({b for i in big for b in self.family(i)} | {b for i in light for b in self.riders(i) | self.family(i)}); path = self.way(x, y); self.grid()
            if path is None: return dict(reason=f"no way there that is {200 * (W + SPARE):.0f} cm wide")
        P = np.array(path)[::3, :2]; near = lambda i: np.linalg.norm(P[:, None] - self.points(i)[None, :, :2], axis=2).min(1); on = sorted((int(near(i).argmin()), i) for i in big if near(i).min() < .1)
        if not on: L = sorted((int(near(i).argmin()), i) for i in self.on_floors() if near(i).min() < W + SPARE + .02); self.lane = P; return dict(reason="lying in the way there: " + ", ".join(i for _, i in L), in_the_way=[i for _, i in L], lies=[i for _, i in L])
        return dict(reason="shut on the way there: " + ", ".join(i for _, i in on) + "; open it first", open_first=[i for _, i in on])

    def on_floors(self):
        """The loose things on the floor, or on a mat there, that one arm lifts."""
        return [i for i in self.items if (b := self.body(i)) in self.loose and not self.mine[b] and self.m.body_dofnum[b] == 6 and self.m.body_subtreemass[b] < MOST and self.points(i)[:, 2].min() < .06]

    def behind(self, item):
        """The shut doors and drawers that an item is behind or in."""
        c = self.points(item).mean(0) if isinstance(item, str) else np.asarray(item, float); out = []; g = np.zeros(1, np.int32); z = c.copy(); own = self.family(item) if isinstance(item, str) else ()
        while (f := mujoco.mj_ray(self.m, self.d, z, np.array([0, 0, 1.]), np.array([0, 0, 0, 1, 0, 0], np.uint8), 1, -1, g)) >= 0 and ((b := self.m.geom_bodyid[g[0]]) in self.loose or b in own or self.mine[b]): z[2] += f + .002
        above = self.name[self.m.geom_bodyid[g[0]]] if f >= 0 else None; free = f < 0 or z[2] + f - c[2] > .6      # open above, as in a sink: a hand gets there past the door
        for i in self.doors():
            if i is item or isinstance(item, str) and i == item or free and self.items[i].get("on") != above: continue
            b = self.body(i); w, d, h = self.items[i]["size"]; u = self.d.xmat[b].reshape(3, 3).T @ (c - self.d.xpos[b])
            if abs(u[0]) < w / 2 + (.35 if self.items[i]["kind"] == "slidingpanel" else 0) and -.02 < u[2] < h + .02 and (abs(u[1]) < d / 2 if self.items[i]["kind"] == "drawer" else 0 < u[1] < .7 and h < 2.6): out.append(i)
        return out

    def belongs(self, i, c):
        """Whether a point is in what a hinged door shuts."""
        m, d = self.m, self.d; adr = m.jnt_qposadr[m.joint(i).id]; now = float(d.qpos[adr]); w, _, h = self.items[i]["size"]; d.qpos[adr] = 0; mujoco.mj_kinematics(m, d); u = d.xmat[self.body(i)].reshape(3, 3).T @ (c - d.xpos[self.body(i)]); d.qpos[adr] = now; mujoco.mj_kinematics(m, d)
        return abs(u[0]) < w / 2 and -.02 < u[2] < h + .02 and 0 < u[1] < .7

    def widen(self, item):
        """Swings the doors before an item right open, those that were left short of it: by their inner side, with the cup."""
        m, d = self.m, self.d; c = self.points(item).mean(0)
        for i in self.doors(False):
            j = m.joint(i).id; adr, end = m.jnt_qposadr[j], m.jnt_range[j][1]; now = float(d.qpos[adr]); w, _, h = self.items[i]["size"]
            if m.jnt_type[j] == 2 or self.was_open(i) or h > 2.6 or not .3 < now / end < .93: continue
            if self.belongs(i, c): self.tuck(); self.draw(i, j, end, self.family(i)); self.tuck()

    def drive(self, x, y, yaw=None, most=90.):
        """Along a way, round what stands there; over a step in the floor straight and with a run; when it touches something it backs off and looks for another, twice."""
        least = 0; self.come_free(); self.grid()
        for _ in range(3):
            path = self.way(x, y, yaw); step = path and self.step_on([p[:2] for p in path])
            if not step or not self.leap(*step): break
        for k in range(3):
            r = self.follow(x, y, yaw, most, least)
            if r["ok"] or not r["reason"].startswith(("stopped by", "came no")) or k == 2: return r
            px, py, _ = self.at(); self.back(.25 if self.sill() else .18); least = .5
            if math.hypot(self.at()[0] - px, self.at()[1] - py) < .04: self.back(-.18)      # what it holds is caught behind it
            if any(self.held(s) for s in ARMS): self.tuck()

    def step_on(self, path):
        """The first step in the floor on a way: where, and which way over it is square to it."""
        if not hasattr(self, "ground"):
            P, R, H, B = self.boxes(); top = P[:, 2] + (np.abs(R[:, 2]) * H).sum(1); im = Image.new("F", self.clear.shape[::-1], 0.); dr = ImageDraw.Draw(im); I = [g for g in np.argsort(top) if -.3 < top[g] < .02 and not self.mine[B[g]] and B[g] not in self.loose]
            for g in I: dr.polygon(self.outline[g], fill=float(top[g]), outline=float(top[g]))
            self.ground = np.array(im)
        G = self.ground; C = [self.cell(*p) for p in path]
        for k in range(1, len(C) - 1):
            if abs(G[C[k + 1]] - G[C[k]]) > .012:
                (r, c), a, b = C[k], path[max(0, k - 6)], path[min(len(path) - 1, k + 6)]; dx, dy = (abs(G[min(r + u, G.shape[0] - 1), min(c + v, G.shape[1] - 1)] - G[max(r - u, 0), max(c - v, 0)]) for u, v in ((0, 3), (3, 0)))
                return np.array(path[k]), np.array([np.sign(b[0] - a[0]), 0.] if dx > dy else [0., np.sign(b[1] - a[1])])
        return None

    def leap(self, at, n):
        """Up to the step, square to it, and straight over it. True if it is over."""
        best = None; a = self.at()[2]; yaw = min((math.atan2(n[1], n[0]) + k * math.pi for k in (0, 1)), key=lambda b: abs(turned(b - a))); C = self.spots_free(CLOSE)
        for side in np.arange(-10, 11) * CELL:
            c = at + side * n[::-1]; A, B = c - .4 * n, c + .42 * n; X = A + (B - A) * np.linspace(0, 1, 14)[:, None]
            if self.look_up(C, X[:, 0], X[:, 1], np.full(14, yaw)).all() and (best is None or abs(side) < best[0]): best = abs(side), A, B
        if best is None or not self.follow(*best[1], yaw, 40)["ok"]: return False
        return self.creep(*best[2], yaw, fast=.4)["ok"]

    def sill(self): return any(self.mine[a] and not self.mine[b] and .004 < self.top(b) < .04 for g in self.d.contact.geom[:self.d.ncon] for a, b in [self.m.geom_bodyid[g], self.m.geom_bodyid[g][::-1]])

    def fallen(self): return dict(ok=False, reason="the robot has fallen over", **self.where()) if math.hypot(*self.lean()) > .4 else None

    def give_way(self):
        """Stops, and goes back a little the way it was going."""
        v = np.array(self.v if self.jam is None else self.jam / (1, 1, .3)); v *= .2 / max(np.hypot(*v[:2]), .3 * abs(v[2]), 1e-6); self.stop(); t = self.d.time
        while self.d.time - t < .4: self.step(-v[0], -v[2], -v[1])
        self.stop(); self.run(.3)

    def wedged(self):
        """How hard what the robot leans against with its arms and with what they hold would tip it over, in Nm: the arms feel it in their joints. 230 Nm tip it."""
        held = {b for i in self.holding.values() if i for b in self.family(i)}; m, d = self.m, self.d; F = np.zeros(6); out = np.zeros(3); o = d.xpos[self.base]
        for c in range(d.ncon):
            a, b = m.geom_bodyid[d.contact.geom[c]]; x, y = (self.mine[k] or k in held for k in (a, b))
            if x == y or d.contact.pos[c][2] - o[2] < .3: continue
            mujoco.mj_contactForce(m, d, c, F); out += np.cross(d.contact.pos[c] - o, d.contact.frame[c].reshape(3, 3).T @ F[:3]) * (1 if y else -1)
        return float(np.hypot(*out[:2]))

    def follow(self, x, y, yaw, most, least=0):
        if f := self.fallen(): return f
        self.grid(); o = [self.out(s)[:2] for s in ARMS if self.held(s)]; ahead, aside = np.max(o, 0) if o else (0., 0.); M = self.load_free(); path = M is not None and self.way(x, y, yaw, load=M) or next((p for t in ((1, .5, 0) if o else (0,)) if (p := self.way(x, y, yaw, L + t * max(0, ahead - L) if t else 0., W + t * max(0, aside - W) if t else 0.))), None)      # with something in its hand it needs more room
        if path is None: return dict(ok=False, **self.no_way(x, y), **self.where())
        t = last = self.d.time; k, best = 0, 1e9; hit = set(); a0 = self.at()[2]; end = path[-1][2] if yaw is None else path[-1][2] + turned(yaw - path[-1][2]); path[-1] = (x, y, end); P = np.array(path); was = a0
        while True:
            px, py, a = self.at(); a = was = was + turned(a - was); near = P[k:k + 25] - (px, py, a); k += int((np.hypot(near[:, 0], near[:, 1]) + .25 * np.abs(near[:, 2])).argmin()); far, askew = math.hypot(x - px, y - py), abs(end - a); left = np.abs(np.diff(P[k:], axis=0)) @ (1, 1, .25) if k < len(P) - 1 else np.zeros(1); left = float(left.sum()) + far * (k == len(P) - 1)
            if far < .012 and askew < .012: break
            aim = P[min(k + (5 if far > .3 else 3), len(P) - 1)] - (px, py, a); room = max(0., float(self.clear[self.cell(px, py)]) - W); fast = max(least, min(self.speed, .15 + 1.2 * room)); v = aim[:2] * (3 if far > .12 or k < len(P) - 1 else 2.5); n = np.hypot(*v); top = min(fast, .06 + 1.6 * left) if left > .02 else .08; v = v * min(1, top / max(n, 1e-6)); w = float(np.clip(3 * aim[2], -1.4, 1.4)); c, z = math.cos(a), math.sin(a)
            self.step(c * v[0] + z * v[1], w, c * v[1] - z * v[0]); hit = self.touched() or hit if self.d.time % .1 < .003 else hit
            if left + .25 * askew < best - .02: best, last = left + .25 * askew, self.d.time
            if self.jam is not None or math.hypot(*self.lean()) > (.16 if self.sill() else .09): hit = self.touched() or hit; self.give_way(); self.run(.6); return self.fallen() or dict(ok=False, reason="stopped by " + (", ".join(sorted(hit)) or "its own lean"), still_to_go=round(far, 2), **self.where())      # pushed on, it would tip over
            if self.d.time - last > 3 or self.d.time - t > most:
                if far < .025 and askew < .03: break
                self.stop(); return dict(ok=False, reason="stopped by " + ", ".join(sorted(self.touched() or hit)) if self.touched() or hit else "came no farther", still_to_go=round(far, 2), **self.where())
        self.stop(); return dict(ok=True, touched=sorted(hit), **self.where())

    def creep(self, x, y, a, most=20., fast=.25):
        """Straight to a place near by, keeping its heading: under a table, between two chairs, over a sill."""
        t = last = self.d.time; best = 9.
        while True:
            px, py, b = self.at(); dx, dy = x - px, y - py; far = math.hypot(dx, dy)
            if far < .008: break
            if far < best - .01: best, last = far, self.d.time
            if self.d.time - last > 1.5 or self.d.time - t > most:
                if far < .02: break
                self.stop(); return dict(ok=False, reason="stopped by " + ", ".join(sorted(self.touched())) if self.touched() else "came no farther", still_to_go=round(far, 2), **self.where())
            v = min(fast, .03 + 1.5 * far) / far; c, s = math.cos(b), math.sin(b); self.step(v * (c * dx + s * dy), np.clip(3 * turned(a - b), -.8, .8), v * (c * dy - s * dx))
        self.stop(); self.face(a); return dict(ok=True, **self.where())

    def stand(self, base, dock):
        """To a place to stand; the last `dock` metres straight on, where there is no room to turn."""
        x, y, a = base; r = self.drive(x - dock * math.cos(a), y - dock * math.sin(a), a); return self.creep(x, y, a) if r["ok"] and dock else r

    def face(self, yaw):
        t = self.d.time; x, y, a = self.at(); e = turned(yaw - a); round_ = e - math.copysign(2 * math.pi, e)
        if abs(e) > .3 and not self.turns((x, y), a, e) and self.turns((x, y), a, round_):      # the other way round, where what it holds sweeps nothing along
            while abs(turned(yaw - self.at()[2])) > 1 or turned(yaw - self.at()[2]) * round_ < 0:
                self.step(0, math.copysign(1.2, round_))
                if self.d.time - t > 9: break
        t = last = self.d.time; best = 9
        while abs(e := turned(yaw - self.at()[2])) > .01 and self.d.time - t < 8 and self.d.time - last < 1:
            if abs(e) < best - .02 or abs(e) < .06: best, last = min(best, abs(e)), self.d.time if abs(e) > .06 or best > .06 else last
            self.step(0, np.clip(3 * e, -1.6, 1.6) + .05 * np.sign(e))
        self.stop()

    def stop(self):
        while np.abs(self.v).max() > .002: self.step()
        self.run(.15)

    def where(self): x, y, a = self.at(); return dict(at=rnd((x, y, turned(a)), 2), room=self.room(x, y))

    # --- the arms -----------------------------------------------------------------------------------------------------

    def shape(self):
        """The arms' measures, from the model; its geoms as balls, for the map of distances; and a copy of the model in which only the robot and what it holds meet other things."""
        m = self.m; self.seat = {s: seat(s) for s in ARMS}; self.foot = float(m.body("carriage").pos[2]); self.root = {s: o + S @ (0, 0, CHAIN[:2, 2].sum()) for s, (o, S) in self.seat.items()}      # root: the shoulder
        J = lambda s: [m.joint(n).id for n in ("lift", *(f"{s}-{j}" for j in JOINTS))]; self.adr = {s: m.jnt_qposadr[J(s)] for s in ARMS}; self.span = {s: m.jnt_range[J(s)].T.copy() for s in ARMS}
        self.others = {s: np.r_[self.adr[s][1:], self.hands[s].q] for s in ARMS}; self.balls = {}; self.packed = {}; f = np.concatenate([h.v for h in self.hands.values()]); self.near_hand = {s: np.array([k.startswith((f"{s}-hand", f"{s}-finger")) for k in self.name]) for s in ARMS}; self.body_dofs = np.setdiff1d(np.arange(m.body_dofadr[self.base], m.nv), f)
        for s, link in itertools.product(ARMS, ("yaw", "upper", "fore", "wrist", "bend", "hand")):
            k = m.body(f"{s}-{link}").id; C = []
            for g in range(m.body_geomadr[k], m.body_geomadr[k] + m.body_geomnum[k]):
                h, o = m.geom_size[g], m.geom_pos[g]; r = max(min(h), .004); axes = [np.linspace(-(e - r), e - r, 1 + math.ceil((e - r) / r)) if e > r * 1.01 else [0.] for e in h]; C += [(*(o + x), r) for x in np.stack(np.meshgrid(*axes), -1).reshape(-1, 3)]
            self.balls[s, link] = np.array(C)
        self.palms = {s: self.hand_balls(s) for s in ARMS}; X, r = self.palms["left"]; self.spread = np.stack([(x - p) @ G for x, p, G in zip(X, *GRIP["left"])]), r      # of the left hand, in each grip's axes, for each of WIDTHS; the right one's are the same
        X, r = self.spread; lip = np.array([(-.006, 0, 0), *((-.006, .012 * a, .012 * b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))]); more = np.repeat(X[:, :, :1], 5, 2); more[1:] = lip; self.spread = np.concatenate([X, more], 2), np.r_[r, np.full(5, .005)]      # and the cup's lip: nothing may lie where it is to seal
        self.tip = jaws.JAW["end"] - jaws.GRIP      # how far the jaws reach beyond the grip
        self.pm = p = copy.copy(m); g = np.array([not self.mine[b] and bool(m.geom_contype[k]) for k, b in enumerate(m.geom_bodyid)]); p.geom_contype[g] = 0; p.geom_conaffinity[g] = 127; self.bare = np.unique(m.geom_bodyid[g]); p.body_contype[self.bare] = 0; g = np.isin(m.geom_bodyid, list(self.links)) & (m.geom_contype > 0); p.geom_margin[g] = p.body_margin[list(self.links)] = .015; p.body_conaffinity[self.bare] = 127; self.shown = (); self.masked = {}

    def hand_balls(self, s):
        """The hand as balls in the axes of the arm's last link, for each grip and each of WIDTHS: (3, widths, balls, 3), and their radii."""
        m, d, h = self.m, self.d2, self.hands[s]; o = m.body(f"{s}-hand").id; out = []
        for k, w in itertools.product(range(GRIPS), WIDTHS):
            d.qpos[:] = self.d.qpos; d.qpos[h.q] = h.joints(w, k); mujoco.mj_kinematics(m, d); X, r = [], []
            for g in range(m.ngeom):
                b = self.name[m.geom_bodyid[g]]
                if not b.startswith((f"{s}-finger", f"{s}-hand-palm")): continue
                z = m.geom_size[g]; A = d.geom_xmat[g].reshape(3, 3)
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX: c = max(z.min(), .006); Y = np.stack(np.meshgrid(*(np.linspace(-(e - c), e - c, 1 + math.ceil((e - c) / c)) if e > c * 1.01 else [0.] for e in z)), -1).reshape(-1, 3)
                else: c = z[0]; e = z[1] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0; Y = np.linspace(-e, e, 1 + math.ceil(1.4 * e / c))[:, None] * (0, 0, 1)
                X.append((d.geom_xpos[g] + Y @ A.T - d.xpos[o]) @ d.xmat[o].reshape(3, 3)); r += [c] * len(Y)
            out.append(np.concatenate(X))
        return np.array(out).reshape(GRIPS, len(WIDTHS), -1, 3), np.array(r)

    def ik(self, s, p, R, lift, kind=None):
        """Joints that bring the grip to p, turned as R, in the base's axes, for N places at once: (N, 8, 7), the lift first, and which of them the arm can do."""
        o, S = self.seat[s]; k = np.broadcast_to(self.kind[s] if kind is None else kind, len(p)); at, G = GRIP[s][0][k], GRIP[s][1][k]; Q, ok = inverse((p - o - np.stack([0 * lift, 0 * lift, self.foot + lift], 1)) @ S, S.T @ R @ G.transpose(0, 2, 1), at); return np.concatenate([np.broadcast_to(np.asarray(lift)[:, None, None], (len(p), 8, 1)), Q], 2), ok

    def solve(self, *a, **k): return next(self.solves(*a, **k), None)

    def solves(self, s, p, R, base=None, seed=None, tries=6):
        """Lifts and joints that bring the grip of arm s to p, turned as R (x out of the hand, y across its fingers): one after another, none if out of reach. From a seed the soonest there first (the lift is slow: moving with it the hand leaves a door's arc); with tries=0 only those near it."""
        if base: x, y, a = base; o, B = np.array([x, y, .002]), spin(a)
        else: o = self.d.qpos[self.free:self.free + 3]; B = self.d.xmat[self.base].reshape(3, 3)      # as it stands, leaning too
        p = (np.asarray(p, float) - o) @ B; R = B.T @ R; lo, hi = self.span[s][:, 0]; lifts = []
        if seed is not None: lifts.append(seed[0] + np.array([0, .005, -.005, .015, -.015, .03, -.03, .06, -.06]))
        if tries: lifts.append(np.linspace(lo, hi, 40))
        for G in lifts:
            G = np.unique(np.clip(G, lo, hi)); Q, ok = self.ik(s, np.tile(p, (len(G), 1)), np.tile(R, (len(G), 1, 1)), G); Q = Q[ok]; d = np.abs((Q - seed) * (1.4 / LIFT["speed"], 1, 1, 1, 1, 1, 1)).max(1) if seed is not None else .1 * np.abs(Q[:, 4:7]).sum(1) + np.abs(Q[:, 0] - .25)
            yield from Q[np.argsort(d)][:40]

    def ball_places(self, s, Q, B, links, kind=None):
        """The balls of some links of the arm, with lift and joints Q and the robot at B, in the scene: (N, balls, 3) and their radii."""
        o, S = self.seat[s]; F = forward(Q[:, 1:]); c, z, n = np.cos(B[:, 2]), np.sin(B[:, 2]), 0 * B[:, 2]; T = np.stack([np.stack([c, -z, n], 1), np.stack([z, c, n], 1), np.stack([n, n, n + 1], 1)], 1); at = np.c_[B[:, :2], self.foot + Q[:, 0] + .002]; X, r = [], []
        for link in links: p, R = F["hand" if link == "palm" else link]; C = self.balls.get((s, link)); k = np.broadcast_to(self.kind[s] if kind is None else kind, len(Q)); Y = p[:, None] + (np.einsum("nij,nkj->nki", R, self.palms[s][0][k, 2]) if link == "palm" else np.einsum("nij,kj->nki", R, C[:, :3])); X.append(at[:, None] + np.einsum("nij,nkj->nki", T, Y @ S.T + o)); r.append(self.palms[s][1] if link == "palm" else C[:, 3])
        return np.concatenate(X, 1), np.concatenate(r)

    def has_room(self, s, Q, B, links, kind, F, lo, h):
        """Which of these postures have room in the map of distances F for all the balls of these links (ball_places); what lies outside the map is free."""
        if (s, links) not in self.packed:
            own = [k for k in links if k != "palm"]; C = [self.balls[s, k] for k in own]; r = self.palms[s][1] if "palm" in links else np.zeros(0); n = {**{b: i for i, b in enumerate(PARTS.values())}, "hand": 6}; ball = np.concatenate([*C, np.c_[np.zeros((len(r), 3)), r]])
            self.packed[s, links] = ball, np.concatenate([np.full(len(c), n[k]) for c, k in zip([*C, r], [*own, "hand"])]).astype(np.int64), len(ball) - len(r)
        o, S = self.seat[s]; k = np.broadcast_to(self.kind[s] if kind is None else kind, len(Q)).astype(np.int64); c = np.ascontiguousarray; return fast.clear(c(Q, float), c(B, float), *self.packed[s, links], c(self.palms[s][0][:, 2], float), k, float(self.foot), c(o, float), c(S, float), *ARM, c(F), c(lo, float), h)

    def as_it_is(self):
        """A mark of where everything but the robot is, to know again what was worked out for it."""
        P, R, _, B = self.boxes(); k = ~self.mine[B]; return hash((np.c_[P[k], R[k].reshape(-1, 9)] * 2e3).round().astype(np.int32).tobytes())

    def once(self, what, *key):
        """What was worked out before for things as they are, the last dozen of it."""
        key = (self.as_it_is(), *key)
        if key not in self.known:
            self.known[key] = what()
            if len(self.known) > 12: del self.known[next(iter(self.known))]
        else: self.known[key] = self.known.pop(key)
        return self.known[key]

    def field(self, c, but, far=1.15, h=.02):
        """Distances to what stands round a point, in cells of 2 cm: to all of it, and to what doesn't give way."""
        c = tuple((np.round(np.asarray(c) / .08) * .08).tolist()); return self.once(lambda: self.fields(c, but, far, h), "field", c, frozenset(but))

    def fields(self, c, but, far, h):
        P, R, H, B = self.boxes(); lo = np.array([c[0] - far, c[1] - far, 0]); n = np.array([int(2 * far / h)] * 2 + [int(2.1 / h)]); reach = (np.abs(R) * H[:, None]).sum(2); near = ((P + reach > lo) & (P - reach < lo + n * h)).all(1) & ~self.mine[B] & np.array([b not in but for b in B]) & (P[:, 2] + reach[:, 2] > .015); out = []
        for loose in (False, True):
            full = out[0].copy() if loose else np.zeros(n, bool)
            g = near & (np.array([b in self.light for b in B]) == loose); fast.fill(full, P[g], R[g], H[g], reach[g], lo, h)
            out.append(full)
        return lo, h, *(distance_transform_edt(~k).astype(np.float32) * h for k in out[::-1])

    def mask(self):
        """In the copy of the model, what is held meets the scene too."""
        now = tuple(self.holding[s] for s in ARMS) + ((self.load[1],) if self.load else ())
        if now == self.shown: return
        self.shown = now; p, m = self.pm, self.m; H = {b for i in now if i for b in self.family(i)}
        new = [b for b in self.bare if self.masked.get(b) != (b in H)]
        for b in new: self.masked[b] = b in H; k = 64 if b in H else 0; p.body_contype[b] = k; a = m.body_geomadr[b]; g = slice(a, a + m.body_geomnum[b]); p.geom_contype[g] = np.where(m.geom_contype[g] > 0, k, 0); p.body_margin[b] = p.geom_margin[g] = .015 * (k > 0)

    def free_at(self, s, q, base=None, but=(), wide=None, by=(), also=None, rub=()):
        """Whether the robot could be so without touching anything; what is in its hand goes along and mustn't either. wide: half of how far thumb and fingers are apart; by: what its hands may push aside; rub: what the thing in the hand may touch; also: other joints' places meanwhile, as {address: value}."""
        m, d = self.pm, self.d2
        if not getattr(self, "copied", None) == self.d.time: mujoco.mj_copyData(d, self.m, self.d); self.copied = self.d.time; self.mask()
        if base: x, y, a = base; d.qpos[self.free:self.free + 7] = x, y, .002, math.cos(a / 2), 0, 0, math.sin(a / 2)
        else: d.qpos[self.free:self.free + 7] = self.d.qpos[self.free:self.free + 7]
        if self.tray:
            A, B = self.d.qpos[self.free:self.free + 7], d.qpos[self.free:self.free + 7]; back, to, Q = (np.empty(4) for _ in range(3)); mujoco.mju_negQuat(back, A[3:]); mujoco.mju_mulQuat(to, B[3:], back); v = np.empty(3)
            for b in self.tray: k = m.jnt_qposadr[m.body_jntadr[b]]; mujoco.mju_rotVecQuat(v, self.d.qpos[k:k + 3] - A[:3], to); mujoco.mju_mulQuat(Q, to, self.d.qpos[k + 3:k + 7]); d.qpos[k:k + 7] = *(v + B[:3]), *Q
        d.qpos[self.adr[s]] = q; i = self.holding[s]; but = set(but); o = "left" if s == "right" else "right"; d.qpos[self.others[o]] = self.d.qpos[self.others[o]]; h = self.hands[s]; d.qpos[h.q] = self.d.qpos[h.q] if i or wide is None else h.joints(2 * wide, self.kind[s])
        for k, v in (also or {}).items(): d.qpos[k] = v
        mujoco.mj_kinematics(m, d)
        held = [(h, i, *self.hand(h)) for h in ARMS if (i := self.holding[h])] + ([self.load] if self.load else [])
        for h, i, P, H in held:
            b = self.body(i); o, T = self.hand(h, d); T = T @ H.T; Q = np.empty(4); mujoco.mju_mat2Quat(Q, (T @ self.d.xmat[b].reshape(3, 3)).ravel()); d.qpos[m.jnt_qposadr[m.body_jntadr[b]]:][:7] = *(o + T @ (self.d.xpos[b] - P)), *Q; but |= self.family(i) | self.ride.get(i, set())
        if held: mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d); mujoco.mj_collision(m, d); self.checks += 1; self.hits = self.touched(d, but, by)
        for h, i, _, _ in held:
            F = self.family(i); along = self.ride.get(i, ())
            for (a, b), z in zip(m.geom_bodyid[d.contact.geom[:d.ncon]].reshape(-1, 2), d.contact.dist[:d.ncon]):
                for x, y in ((a, b), (b, a)):
                    if x in F and y not in F and z < self.gap and not self.mine[y] and y not in rub and y not in along: self.hits.add(self.name[y])
                    elif x in F and self.mine[y] and z < -.002 and not self.name[y].startswith(tuple(f"{h_}-{n}" for h_ in (ARMS if self.pair else (h,)) for n in ("wrist", "bend", "hand", "finger"))): self.hits.add("itself")      # nor against the robot
        for h, i, P, H in held:
            if (kg := float(m.body_subtreemass[self.body(i)]) * (.5 if self.pair else 1)) > .2 and bears(m, d, h, kg, self.hand(h, d)[0] if self.pair else d.subtree_com[self.body(i)], kg > 2.5 or bool(self.pair)) > .95: self.hits.add("its weight")
        if held or self.weigh > 1: kg = [float(m.body_subtreemass[self.body(i)]) * (.5 if self.pair else 1) for _, i, _, _ in held] or [self.weigh]; at = [d.subtree_com[self.body(i)] for _, i, _, _ in held] or [self.hand(s, d)[0]]; (steady(m, d, sum(kg), np.average(at, 0, kg)) < .035) and self.hits.add("its balance")
        for k in also or {}: d.qpos[k] = self.d.qpos[k]
        if self.load: a = m.jnt_qposadr[m.body_jntadr[self.body(self.load[1])]]; d.qpos[a:a + 7] = self.d.qpos[a:a + 7]
        return not self.hits

    def reach(self, s): return np.r_[self.d.ctrl[self.act["lift"]], [self.d.ctrl[self.act[f"{s}-{j}"]] for j in JOINTS]]

    def plan(self, s, a, q, base=None, but=(), most=12000, gap=-.003, **how):
        """A way for the arm and the lift from a to q, round what is in the way, as the points between which it goes straight; None if none is found. gap: how far its arm and what it holds stay off everything, but near the ends of the way."""
        q = np.asarray(q, float); lo, hi = self.span[s]; ends = a, q
        def clear(x, g): self.gap = g; ok = self.free_at(s, x, base, but, **how); self.gap = -.003; return ok
        tight = [e for e in ends if gap > 0 and not clear(e, gap)] if gap > 0 else ends      # only an end that is itself close to something is come up to closely
        def free(x): return clear(x, gap if not len(tight) or min(np.abs((x - e) * SCALE).max() for e in tight) > .15 else -.003)
        def line(a, b): n = max(2, int(np.abs((b - a) * SCALE).max() / (.08 if gap < 0 else .05)) + 1); return all(free(a + (b - a) * t) for t in np.linspace(0, 1, n)[1:])
        if not self.free_at(s, q, base, but, **how): return None
        if line(a, q): return [q]
        rng = np.random.default_rng(0); trees = [([a], [-1]), ([q], [-1])]; swap = False; path = None; self.checks = 0
        while self.checks < most:
            goal = rng.uniform(lo, hi)
            for V, P in trees:
                for _ in range(12):
                    i = int(np.argmin(np.abs((np.array(V) - goal) * SCALE).sum(1))); step = goal - V[i]; l = np.abs(step * SCALE).max(); new = goal if l < .3 else V[i] + step * .3 / l
                    if not line(V[i], new): break
                    V.append(new); P.append(i)
                    if l < .3: break
                goal = V[-1]
            if np.allclose(trees[0][0][-1], trees[1][0][-1]):
                way = []
                for (V, P), flip in zip(trees if not swap else trees[::-1], (True, False)):
                    k, part = len(V) - 1, []
                    while k >= 0: part.append(V[k]); k = P[k]
                    way += part[::-1] if flip else part
                path = way[1:]; break
            trees.reverse(); swap = not swap
        if path is None: return None
        k = 0; short = [a]
        while not np.allclose(short[-1], path[-1]): j = next(j for j in range(len(path) - 1, -1, -1) if j <= k or line(short[-1], path[j])); short.append(path[j]); k = j + 1
        return short[1:]

    def ease(self, s):
        """Stops pressing: its joints' goals become where they are."""
        for n, x in zip(["lift"] + [f"{s}-{j}" for j in JOINTS], self.at_joints(s)): self.goal[n] = self.d.ctrl[self.act[n]] = float(x)
        self.run(.1)

    def move(self, s, q, but=(), **how):
        """The arm and the lift to q, round what is in the way; False if no way is found or it is stopped."""
        path = self.plan(s, self.reach(s), q, None, but, gap=.012, **{**how, "most": 4000})
        if not path and not self.free_at(s, a := self.reach(s), None, but):      # it leans on something: first off it, to the nearest place where it doesn't
            rng = np.random.default_rng(0); lo, hi = self.span[s]
            for far in (.04, .08, .15, .25, .4):
                X = np.clip(a + rng.normal(0, far, (60, 7)) * (.4, 1, 1, 1, 1, 1, 1), lo, hi); X = X[np.argsort(np.abs(X - a).max(1))]; free = next((x for x in X if self.free_at(s, x, None, but)), None)
                if free is not None: self.send(s, free, .5); break
        path = path or self.plan(s, self.reach(s), q, None, but, **how)
        if path is None:      # what the base stands against is no hindrance to the arm
            by = {v for g in self.d.contact.geom[:self.d.ncon] for u, v in (self.m.geom_bodyid[g], self.m.geom_bodyid[g][::-1]) if self.mine[u] and not self.mine[v] and not self.name[u].startswith(ARMS)}; path = self.plan(s, self.reach(s), q, None, {*but, *by}, **{**how, "most": 12000}) if by or not self.held(s) else None
        if path is None: return False
        doors = lambda: {j: float(self.d.qpos[self.m.jnt_qposadr[j]]) for j in range(self.m.njnt) if self.m.jnt_type[j] == 3 and not self.mine[self.m.jnt_bodyid[j]]}; was = doors(); path = list(path); again = 3
        while path:
            if again and any(abs(v - was[j]) > .03 for j, v in doors().items()) and not all(self.free_at(s, x, None, but) for x in (self.reach(s) + (path[0] - self.reach(s)) * t for t in (.25, .5, .75, 1))):      # a door has swung into its way since
                again -= 1; self.settle(1); was = doors(); path = list(self.plan(s, self.reach(s), q, None, but, **{**how, "most": 4000}) or path)
            if not self.send(s, path.pop(0), .5 if self.held(s) else 1): return False
        return np.abs(self.at_joints(s) - q)[:7].max() < .08

    def glide(self, s, p, R, but=()):
        """What is held to a place, turned about the upright only, so that nothing is spilt: straight, or over what is between."""
        a, H = self.hand(s); turn = turned(math.atan2(R[1, 0], R[0, 0]) - math.atan2(H[1, 0], H[0, 0])) if np.hypot(*H[:2, 0]) > .3 else turned(math.atan2(R[1, 1], R[0, 1]) - math.atan2(H[1, 1], H[0, 1])); p = np.asarray(p, float)
        for up in (0, .08, .16, .25):
            top = max(a[2], p[2]) + up; via = [a, p] if not up else [a, np.r_[a[:2], top], np.r_[p[:2], top], p]; way, q, k = [], self.reach(s), 0; L = [np.linalg.norm(y - x) + 1e-6 for x, y in zip(via, via[1:])]; done = 0
            for x, y, l in zip(via, via[1:], L):
                n = max(2, int(l / .03), int(abs(turn) * l / sum(L) / .15))
                for t in np.linspace(0, 1, n + 1)[1:]:
                    q = self.solve(s, x + (y - x) * t, spin(turn * (done + l * t) / sum(L)) @ H, seed=q, tries=0)
                    if q is None or way and np.abs(q - way[-1])[1:7].max() > .9 or not self.free_at(s, q, but=but): break
                    way.append(q); k += 1
                else: done += l; continue
                break
            else:
                for q in way: self.send(s, q, .8)
                self.trim(s, p, spin(turn) @ H); return True
        return False

    def at_joints(self, s): return np.r_[self.d.qpos[self.q["lift"]], [self.d.qpos[self.q[f"{s}-{j}"]] for j in JOINTS]]

    def send(self, s, q, slow=1.):
        """Every joint arrives at the same time; back to where it came from, and False, if the body leans with the push."""
        names = ["lift"] + [f"{s}-{j}" for j in JOINTS]; a = self.reach(s); secs = max(max(abs(q - a) / np.array([LIFT["speed"]] + [1.4] * 6)), .02) / slow
        for n, x, y in zip(names, a, q): self.goal[n] = y; self.rates[n] = max(abs(y - x) / secs, 1e-3)
        lean = max(.06, math.hypot(*self.lean()) + .04); self.settle(secs + 2)
        if math.hypot(*self.lean()) < lean: return True
        for n, x in zip(names, a): self.goal[n] = x
        self.settle(secs + 2); return False

    def grip(self, s, width, press=0.):
        """The jaws so far apart, and the cup out or in as the grip that is meant wants it; or shut on something, pressing with so many newtons."""
        h = self.hands[s]; h.press = 0.; h.kind = self.kind[s]
        if width > .01: h.before = width; self.pinch(s)
        h.goal = float(np.clip(width, 0, 2 * OPEN)); self.settle(2.5)
        if press: h.press = float(press); self.run(.4)
        return self.fingers(s)

    def straight(self, s, p, R, steps=6, slow=.5, until=None, but=None):
        """The grip along a straight line."""
        a, _ = self.hand(s); q = self.reach(s)
        for t in np.linspace(0, 1, steps + 1)[1:]:
            n = self.solve(s, a + (np.asarray(p) - a) * t, R, seed=q, tries=0)
            if n is None or but is not None and not self.free_at(s, n, but=but): return False
            q = n
            if not self.send(s, q, slow): return False
            if until and until(): return True
        return self.trim(s, p, R)

    def trim(self, s, p, R):
        """With its arm out it leans, by a degree or two: what the hand is off by is added to where it is sent."""
        aim = np.asarray(p, float).copy()
        for _ in range(4):
            off = p - self.hand(s)[0]
            if np.linalg.norm(off) < .003: break
            aim += off; q = self.solve(s, aim, R, seed=self.reach(s), tries=0)
            if q is None or np.abs(q - self.reach(s)).max() > .5: break
            self.send(s, q)
        return np.linalg.norm(p - self.hand(s)[0]) < .015

    def takes(self, i, again=False, raw=False, share=1.):
        """Ways to take an item, as arrays: where the grip goes (P), the hand's turn (R), by what it gets there (off) and over which point (via), half of how far the jaws are apart before (wide), how: 0 between the jaws, 1 a pinch of cloth, 2 the cup; which grip (hand.py), and what each costs. raw: also those where the hand has no room; share: how much of its weight this hand gets, the other one the rest."""
        G = self.geoms(i); O = self.points(i, 7); c = (O.min(0) + O.max(0)) / 2; kg = float(self.m.body_subtreemass[self.body(i)]); soft = i in self.soft; out = []; m = self.d.xipos[self.body(i)] if not soft else c; turns = np.arange(16) * math.pi / 8 + (math.pi / 16 if again else 0); tip = self.tip; any_ = again is not True and again > 1; rng = np.random.default_rng(int(again)); turns = rng.random(16) * 2 * math.pi if any_ else turns; some = lambda *v: rng.uniform(-1, 1, len(v)) if any_ else v; kg *= share; alone = float(share == 1); sucks = not soft and kg <= SUCKS and self.items[i]["kind"] not in LEAKS; bag = soft and kg <= .8 and self.items[i]["kind"] == "pouch"      # a filled bag: the small cup holds on its film
        def add(how, p, x, y, wide, cost, grip=0): x = unit(x); y = unit(y - x * (y @ x)); out.append((how, p, np.stack([x, y, np.cross(x, y)], 1), wide, cost + alone * (.6 * max(0, 9.8 * kg * np.linalg.norm(np.cross(p - m, y)[:2]) - 1.) if how == 0 else 0), grip))      # what the weight twists between the jaws
        for g in sorted(G, key=lambda g: -np.prod(self.half(g)))[:14]:
            A, o, h = self.d.geom_xmat[g].reshape(3, 3), self.d.geom_xpos[g], self.half(g); round_ = self.m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE); part = 0 if len(G) == 1 else .1
            for k in range(3):      # k: the axis from jaw to jaw
                a, b = [n for n in range(3) if n != k]
                if .0004 <= h[k] <= OPEN - .005:
                    if round_ and k < 2: ways = [(A[:, 2] * z, u * A[:, 0] + v * A[:, 1], h[2], 0.) for z in (1, -1) for t in turns[:8] for u, v in [(math.cos(t), math.sin(t))]] + ([(u * A[:, 0] + v * A[:, 1], -v * A[:, 0] + u * A[:, 1], h[0], h[2]) for t in turns for u, v in [(math.cos(t), math.sin(t))]] if k else [])
                    else: ways = [(ct * A[:, a] + st * A[:, b], A[:, k], min(h[a] / max(abs(ct), 1e-6), h[b] / max(abs(st), 1e-6)), abs(st) * h[a] + abs(ct) * h[b]) for t in turns for ct, st in [(math.cos(t), math.sin(t))]]
                    for w, y, front, side in ways:
                        if w[2] > .8: continue      # not from below
                        z = np.cross(w, y)
                        for t in .95 * np.array(some(0, .474, -.474, .842, -.842)) if side > .03 else (0,):
                            F = front if t == 0 or round_ else min((h[n] + math.copysign(1, w @ A[:, n]) * t * side * (z @ A[:, n])) / max(abs(w @ A[:, n]), 1e-6) for n in (a, b))
                            if F < .0025: continue
                            for deep in {min(x, 2 * F - tip - .003) for x in (.080, .045, .015, -.003)} if 2 * F > tip + .02 else {2 * F - tip - .002}:      # how far the grip is inside
                                q = o + t * side * z - w * (F - deep); add(0, q, w, y, min(OPEN, h[k] + (rng.uniform(.004, .016) if any_ else .016 if len(out) % 5 % 2 else .009)), part + alone * 1.2 * np.linalg.norm(q - m) * (.3 + min(kg, 3)) + (.12 if deep < .01 else 0) + (.2 if h[k] < .003 else 0) + (.1 if h[k] > .070 else 0))
                for n_, (r, pull, side, bend) in HOLDS.items() if round_ and k == 0 and h[0] > .010 and sucks else ():      # a cup on the round of a bottle, as far as its lip follows it
                    if n_ != 3 and h[0] < .405 * r * r / .0045 or h[2] < r + .001 or max(9.8 * kg / side, 9.8 * kg * h[0] / bend) > .56: continue
                    for t in turns:
                        f = A[:, 0] * math.cos(t) + A[:, 1] * math.sin(t)
                        for v in some(0, .5, -.5, .85, -.85):
                            for y in ((0, 0, 1.), np.cross(f, (0, 0, 1.))):
                                if np.linalg.norm(np.cross(f, y)) < .5 or 9.8 * kg * abs(v) * (h[2] - r) / bend > .56: continue
                                q = o + f * h[0] + v * (h[2] - r) * A[:, 2]; [add(2, q, -f, z, 0. if n_ > 2 else .02, .6 if n_ > 2 else .4, g_) for z, g_ in (((y, 3), (y, 4), (-np.asarray(y), 4)) if n_ == 3 else ((y, 3),) if n_ == 4 else ((y, 1), (y, 2), (-np.asarray(y), 2))) if g_ not in OVER or np.cross(-f, z)[2] > -.3]
                if not soft and not sucks or round_ and k == 1: continue
                for z in (1, -1):
                    f = A[:, k] * z
                    if f[2] < -.3 or soft and round_ and k < 2 and h[0] < .037 or not soft and round_ and k < 2: continue
                    if soft:
                        for u in some(0, .5, -.5, .85, -.85):
                            for v in some(0, .5, -.5, .85, -.85):
                                for lean in .8 * np.array(some(0, .625, -.625)) if f[2] > .5 else (0, .4):
                                    q = o + f * h[k] + u * h[a] * A[:, a] + v * h[b] * A[:, b]; t = turns[len(out) * 5 % 16]; e = A[:, a] * math.cos(t) + A[:, b] * math.sin(t); e = e if f[2] > .5 else np.cross((0, 0, 1.), f); w = -f * math.cos(lean) + (np.cross(e, f) if f[2] > .5 else np.array([0, 0, -1.])) * math.sin(lean); add(1, q, w, e if len(out) % 3 or f[2] > .5 else np.array([0, 0, 1.]), .012, .1 - .1 * max(abs(u), abs(v)) + .1 * abs(lean) + kg * .3 * np.linalg.norm((q - c)[:2]))
                    if not soft or bag:
                        for n_, (r, pull, side, bend) in HOLDS.items() if not bag else [(1, HOLDS[1])]:
                            e = r + .001
                            if min(h[a], h[b]) < e: continue
                            for u in some(0, .5, -.5, 1, -1):
                                for v in some(0, .5, -.5, 1, -1):
                                    u_, v_ = u * (h[a] - e), v * (h[b] - e)
                                    if round_ and math.hypot(u_, v_) > h[0] - e: continue
                                    q = o + f * h[k] + u_ * A[:, a] + v_ * A[:, b]; far = alone * np.linalg.norm((q - m)[:2]); load = max(9.8 * kg * (abs(f[2]) / pull + math.hypot(f[0], f[1]) / side), 9.8 * kg * far / bend)
                                    if load > .57: continue
                                    for t in turns[len(out) // 2 % 2::2]: y = A[:, a] * math.cos(t) + A[:, b] * math.sin(t); n_ > 2 and add(2, q, -f, y, 0., .5 + 1.5 * load + part + kg * far, 3); n_ == 3 and np.cross(-f, y)[2] > -.3 and add(2, q, -f, y, 0., .5 + 1.5 * load + part + kg * far, 4); n_ < 3 and add(2, q, -f, y, .02, .25 + .3 * load + part + kg * far, 1); n_ < 3 and np.cross(-f, y)[2] > -.3 and add(2, q, -f, y, .02, .3 + .3 * load + part + kg * far, 2)      # tilted, the hand comes the way of -z
        if not out: return None
        H = dict(how=np.array([o[0] for o in out]), P=np.array([o[1] for o in out]), R=np.array([o[2] for o in out]), wide=np.array([o[3] for o in out]), cost=np.array([o[4] for o in out]), grip=np.array([o[5] for o in out]))
        if self.deeper:      # only the cup straight ahead, and that further out
            k = H["grip"] == 1
            if not k.any(): return None
            H = {n: v[k] for n, v in H.items()}; H["grip"] = H["grip"] * 0 + 5
        if any_:      # a soft lip also sits a little askew
            k = np.where(H["how"] == 2)[0]; a = rng.normal(size=(len(k), 3)); a *= (rng.random(len(k)) * np.where(np.isin(H["grip"][k], (3, 4)), .2, .07) / np.linalg.norm(a, axis=1))[:, None]; o_ = 0 * a[:, 0]; K = np.stack([np.stack(v, 1) for v in ((o_, -a[:, 2], a[:, 1]), (a[:, 2], o_, -a[:, 0]), (-a[:, 1], a[:, 0], o_))], 1); H["R"][k] = (np.eye(3) + K + K @ K / 2) @ H["R"][k]; u_ = H["R"][k]; x_ = u_[:, :, 0] / np.linalg.norm(u_[:, :, 0], axis=1)[:, None]; y_ = u_[:, :, 1] - (u_[:, :, 1] * x_).sum(1)[:, None] * x_; y_ /= np.linalg.norm(y_, axis=1)[:, None]; H["R"][k] = np.stack([x_, y_, np.cross(x_, y_)], 2)
        turned_ = (np.random.default_rng(len(out)).random(len(H["P"])) < .5) & (np.isin(H["grip"], (0, 1, 3, 5))); H["R"][turned_, :, 1:] *= -1; X = H["R"][:, :, 0]; pinch = (H["how"] == 1)[:, None]; over = np.isin(H["grip"], OVER)[:, None]; far = np.where(np.random.default_rng(2).random(len(X)) < .5, .09, .18)[:, None]; H["via"] = np.where(over, -.03 * X, 0); H["off"] = np.where(over, H["via"] + (far + .03) * H["R"][:, :, 2], -far * X - .012 * pinch * X); H["P"] = H["P"] - tip * pinch * X - .002 * (H["how"] == 2)[:, None] * X
        Z = H["R"][:, 2]; low = H["P"][:, 2] + tip * Z[:, 0] - (H["wide"] + jaws.JAW["thick"][2]) * np.abs(Z[:, 1]) - jaws.JAW["wide"] * np.abs(Z[:, 2]); H["P"][:, 2] += np.clip(O[:, 2].min() + .001 - low, 0, np.where(np.abs(Z[:, 0]) < .5, np.clip(np.ptp(O[:, 2]) - .004, .005, .013), .005)) * (H["how"] == 0)      # the tips stay a millimetre over what it lies on; a level hand takes a thin thing with the lower edge of its jaws
        if raw: return H
        ok = self.fits(H, self.family(i)); H = {n: v[ok] for n, v in H.items()}
        if len(H["P"]) < 100 and not again and (more := self.takes(i, True, share=share)): H = {n: np.concatenate([v, more[n]]) for n, v in H.items()}      # the same from the angles between
        for n_ in range(2, 9) if not again else ():      # and where few fit, at any angle and place
            if len(H["P"]) > 60: break
            if more := self.takes(i, n_, share=share): H = {n: np.concatenate([v, more[n]]) for n, v in H.items()}
        if len(H["P"]) < 8 and not again:
            for h in filter(None, (self.once(lambda: (h := self.takes(i, n_, True, share)) and self.squeeze(h, self.family(i), n_), "squeeze", i, self.deeper, n_, share, self.points(i).tobytes()) for n_ in (2, 3))): ok = self.fits(h, self.family(i)); H = {n: np.concatenate([v, h[n][ok]]) for n, v in H.items()}
        if not len(H["P"]): return None
        X, rad = self.spread; w = np.clip((H["wide"] * 2 / WIDTHS[1]).round().astype(int), 0, len(WIDTHS) - 1); under = O[:, 2].min() - (H["P"][:, 2, None] + np.einsum("nj,nkj->nk", H["R"][:, 2], X[H["grip"], w]) - rad).min(1); H["cost"] = H["cost"] + .4 * (under > .004) * (not soft)      # a hand lower than its foot couldn't set it down again on anything flat
        if len(H["P"]) > 900: k = np.argsort(H["cost"] + np.random.default_rng(1).random(len(H["cost"])) * .5)[:900]; H = {n: v[k] for n, v in H.items()}
        return H

    def puts(self, item, H, to, yaw=None, level=np.eye(3), high=.012):
        """These ways to hold an item, with it standing at `to` instead (one place or some), turned by its own yaw: those that leave the bare hand free there and on the way out of it. As takes() gives them, with n, the way in H; t, which place. level: what turns it back as it stood, when it hangs askew in the hand.
        What is soft or flat may also come in leaning on its near edge, by up to 65 degrees, so that a hand that took it from above gets in under the next board; it then falls onto its foot."""
        b = self.body(item); M = level @ self.d.xmat[b].reshape(3, 3); own = math.atan2(M[1, 0], M[0, 0]); turns = np.arange(8) * math.pi / 4 if yaw is None else np.atleast_1d(yaw) - own; out = []; self.full = set(); to = np.atleast_2d(np.asarray(to, float)); fam = self.family(item)
        O = self.points(item) @ level.T; C = (O.min(0) + O.max(0)) / 2; low = np.r_[C[:2], O[:, 2].min()]; P0, R0 = H["P"] @ level.T - low, level @ H["R"]; Q0 = O - low; s = np.ptp(O, 0); falls = item in self.soft or self.items[item]["kind"] in FALLS and s[2] < .6 * min(s[:2]) and s[2] < .07
        def add(T, o, k, ways, cost, j, a):
            R = np.einsum("ij,njk->nik", T, R0[k]); P = P0[k] @ T.T + o; f = np.where(np.isin(H["grip"][k, None], OVER), -R[:, :, 2], R[:, :, 0]) * (1, 1, 0)
            for up, back in ways: out.append(dict(P=P, R=R, off=(0, 0, up) - back * f, via=0 * P, wide=H["wide"][k], how=H["how"][k], grip=H["grip"][k], cost=H["cost"][k] + cost + .1 * (back > 0) + .1 * j, n=k, t=np.full(len(k), j), yaw=np.full(len(k), a)))
        for j, p in enumerate(to):
            for t in turns:
                T = spin(t); Q = Q0 @ T.T; o = p + (0, 0, high) - np.r_[(Q[:, :2].min(0) + Q[:, :2].max(0)) / 2, 0]; there = self.meets(item, T @ level, o - T @ low)
                if there: self.full |= there; continue
                add(T, o, np.arange(len(P0)), self.ways_in, 0, j, own + t); D = R0[:, :, 0] @ T.T; k = np.where(D[:, 2] < -.45)[0]
                if not falls or not len(k): continue
                for a in np.arange(8) * math.pi / 4:
                    u = np.array([math.cos(a), math.sin(a), 0]); E = u * ((Q @ u).max() + o @ u) + (0, 0, o[2]); w = np.cross((0, 0, 1.), u)
                    for lean in (.6, 1.1):
                        c, z = math.cos(lean), math.sin(lean); W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]); L = np.eye(3) + z * W + (1 - c) * W @ W; G = D[k] @ L.T; k2 = k[(G[:, 2] > -.72) & (G[:, 2] < .35) & (G @ -u > .6)]; T2 = L @ T; o2 = L @ o + E - L @ E
                        if len(k2) and not self.meets(item, T2 @ level, o2 - T2 @ low): add(T2, o2, k2, self.ways_in[2:], .3 + .2 * lean, j, own + t)
        if not out: return None
        J = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
        if len(J["P"]) > 6000: k = np.argsort(J["cost"] + np.random.default_rng(3).random(len(J["cost"])))[:6000]; J = {n: v[k] for n, v in J.items()}
        ok = self.fits(J, fam, False); return {k: v[ok] for k, v in J.items()}

    def swung(self): D = self.doors(False); return sorted(self.full) if self.full and all(i in D and self.items[i]["kind"] != "drawer" for i in self.full) else []

    def meets(self, item, T, o):
        """What the item would touch, turned by T about the scene's origin and moved by o."""
        m, d, b = self.pm, self.d2, self.body(item); F = self.family(item); self.free_at("left", self.reach("left")); self.shown = None; held = self.holding; self.holding = {**held, "left": item}; self.mask(); self.holding = held
        Q = np.empty(4); mujoco.mju_mat2Quat(Q, (T @ self.d.xmat[b].reshape(3, 3)).ravel()); a = m.jnt_qposadr[m.body_jntadr[b]]; d.qpos[a:a + 7] = *(T @ self.d.xpos[b] + o), *Q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_collision(m, d)
        out = {self.name[y] for (u, v), z in zip(m.geom_bodyid[d.contact.geom[:d.ncon]].reshape(-1, 2), d.contact.dist[:d.ncon]) for x, y in ((u, v), (v, u)) if x in F and y not in F and z < -.004 and not self.mine[y]}
        d.qpos[a:a + 7] = self.d.qpos[a:a + 7]; self.shown = None; return out

    ways_in = ((.1, 0), (.18, 0), (.05, 0), (.03, .16), (.02, .3))      # how what is held comes to its place: from so far above, from so far back along the hand

    def can_put(self, item, to, yaw=None, arms=ARMS):
        """Whether it could take the item and then put it on or into the item `to`, or with the middle of its foot at the point `to`, turned by its own yaw (one or some): only thought through, nothing moves. If not, `full` has what stands where it would; if so, `how` has the hand and the places to stand, (x, y, yaw), to take it and to put it, and `by_way_of` where it is put down first to be taken another way."""
        gentle = self.gentle
        try:
            for self.gentle in dict.fromkeys((gentle, False)):      # as pick() does it: if there is no hold otherwise, its hand pushes aside what is light
                self.full = set(); self.how = None
                if self.puttable(item, to, yaw, arms): return True
                if self.full: break
            return False
        finally: self.gentle = gentle

    def puttable(self, item, to, yaw, arms):
        if self.m.body_dofnum[self.body(item)] != 6 or self.m.body_subtreemass[self.body(item)] > MOST: return False
        H = self.takes(item); to = self.goals(to, item)[0]
        if H is None or not len(to): return False
        if go := self.think(item, H, to, yaw, arms): _, c, g = go; self.how = dict(hand=c["s"], take=rnd(c["base"]), put=rnd(g["base"])); return True
        if self.full or not (go := self.by_way_of(item, to, yaw, arms)): return False
        self.how = go; return True

    def think(self, item, H, to, yaw, arms, bad=0):
        """A way to take it with which it can then be put there: the ways to hold it, how to take it, how to put it; or None."""
        both = self.both(item, H, to, yaw, arms); self.lost = 0
        if not both: return None
        H, J = both; n = 0
        for c in self.ways(item, H, arms):
            if g := self.goes(item, H, J, c): return H, c, g
            n += 1
            if n > 12: return None

    @contextlib.contextmanager
    def as_if(self, item, T, o):
        """Everything as it is, but the item turned by T about the scene's origin and moved by o: to think, not to act."""
        d, m = self.d, self.m; b = self.body(item); a = m.jnt_qposadr[m.body_jntadr[b]]; was = d.qpos[a:a + 7].copy(); Q = np.empty(4); mujoco.mju_mat2Quat(Q, (T @ d.xmat[b].reshape(3, 3)).ravel()); d.qpos[a:a + 7] = *(T @ d.xpos[b] + o), *Q
        def anew(): mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); self.copied = self.shown = None
        anew()
        try: yield
        finally: d.qpos[a:a + 7] = was; anew()

    def stages(self, item, to, most=5, rooms=()):
        """Free level places where something can be put down for a moment and how it is turned there (T, o as in as_if), the likeliest first: open tops up to chest height and the floor, near where it is and where it goes, near floor to stand on."""
        O = self.points(item); lo, hi = O.min(0), O.max(0); c = (lo + hi) / 2; low = np.r_[c[:2], lo[2]]; rooms = {self.room(*c[:2]), *rooms}; to = np.atleast_2d(np.asarray(to, float))[0]; P, R, H, B = self.boxes(); g = np.zeros(1, np.int32); group = np.array([0, 0, 0, 1, 0, 0], np.uint8); fam = self.family(item); C = []; self.grid(); X = self.middles(self.reach_of_floor().any(0))
        down = lambda x, y, z: (mujoco.mj_ray(self.m, self.d, np.array([x, y, z]), np.array([0, 0, -1.]), group, 1, -1, g), g[0])
        if not len(X): return
        for n in np.where((self.m.geom_type[self.touching] == mujoco.mjtGeom.mjGEOM_BOX) & (np.abs(R).max(1) > .999).all(1) & ~self.mine[B] & np.array([b not in self.loose or self.m.body_subtreemass[b] > 8 for b in B]) & np.array([b not in fam for b in B]))[0]:
            e = np.abs(R[n]) @ H[n]; z = P[n][2] + e[2]
            if not -.03 < z < 1.2 or min(e[:2]) < .06 or self.name[B[n]] in self.doors(False): continue
            for x in np.arange(P[n][0] - e[0] + .05, P[n][0] + e[0] - .04, .08):
                for y in np.arange(P[n][1] - e[1] + .05, P[n][1] + e[1] - .04, .08):
                    far = np.hypot(*(X - (x, y)).T).min()
                    if far < .7 and self.room(x, y) in rooms: C.append((math.dist((x, y), c[:2]) + math.dist((x, y), to[:2]) + 3 * max(0, .45 - z) + 2 * max(0, far - .5), n, x, y, z))
        got = []
        for _, n, x, y, z in sorted(C):
            if any(math.dist((x, y), p) < .3 for p in got): continue
            f, k = down(x, y, z + .4)
            if item in self.soft and (.3 < z < .8 or z < .03) and abs(f - .4) > .004:      # what is soft may lie on what is soft, as on a bed, or on one heap on the floor
                F = [down(x + u * .1, y + v * .1, z + .8) for u, v in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]; h = z + .8 - min(f for f, _ in F)
                if all(f > 0 and (self.name[b := self.m.geom_bodyid[k_]] in self.soft or b == B[n]) for f, k_ in F) and np.ptp([f for f, _ in F]) < .12 and h < 1.1: got.append((x, y)); yield np.eye(3), np.array([x, y, h])
                if len(got) >= most: return
                continue
            if abs(f - .4) > .004: continue
            for a in (0, math.pi / 2):
                T = spin(a); Q = (O - low) @ T.T; s = np.ptp(Q, 0) * .45
                if all(abs(down(x + u * s[0], y + v * s[1], z + .4)[0] - .4) < .004 for u, v in ((1, 1), (1, -1), (-1, 1), (-1, -1))) and not self.meets(item, T, np.array([x, y, z + .01]) - T @ low): got.append((x, y)); yield T, np.array([x, y, z])
            if len(got) >= most: return

    def by_way_of(self, item, to, yaw, arms):
        """Where to put it down first, so that it can be taken there by another side, one that fits where it is to go."""
        M = self.d.xmat[self.body(item)]; own = math.atan2(M[3], M[0]); O = self.points(item); low = np.r_[(O[:, :2].min(0) + O[:, :2].max(0)) / 2, O[:, 2].min()]; H0 = self.takes(item); up = np.array([0, 0, 6.]); fam = self.family(item)
        if H0 is None: return None
        with self.as_if(item, np.eye(3), up): H = self.takes(item)      # as if nothing stood round it
        if H is None: return None
        H["P"] = H["P"] - up; J = self.puts(item, H, to, yaw); keep = sorted(self.roomy(J, arms, fam)) if J else []
        if not keep: return None
        W = list(itertools.islice(self.ways(item, H0, arms), 5)); H = {k: v[keep] for k, v in H.items()}
        for T0, p in self.stages(item, to) if W else ():
            J = self.puts(item, H0, p, own + math.atan2(T0[1, 0], T0[0, 0]) + np.array([0, math.pi])); tried = 0
            for c in W if J and len(J["P"]) else ():
                if not (g := self.goes(item, H0, J, c)): continue
                a = g["yaw"] - own; T = spin(a); o = p - T @ low; G = dict(H, P=H["P"] @ T.T + o, R=np.einsum("ij,njk->nik", T, H["R"]), off=H["off"] @ T.T, via=H["via"] @ T.T, cost=H["cost"].copy()); J = {k: v[np.abs(np.sin((J["yaw"] - g["yaw"]) / 2)) > .1] for k, v in J.items()}; tried += 1
                with self.as_if(item, T, o): ok = self.fits(G, fam); G = {k: v[ok] for k, v in G.items()}; go = self.think(item, G, to, yaw, arms) if len(G["P"]) else None
                if go: return dict(hand=c["s"], take=rnd(c["base"]), put=rnd(go[2]["base"]), by_way_of=rnd(p), yaw=g["yaw"])
                if tried > 1 or not len(J["P"]): break
        return None

    def too_deep(self, H, G):
        """How far the bare hand stands inside these boxes and rounds with each way to hold, going in and before it, in metres."""
        P, R, S, _ = self.boxes(); G = np.array(G, int); return fast.too_deep(H["P"], H["R"], H["off"], self.spread_at(H["wide"], H["grip"]), self.spread[1], P[G], R[G], S[G], self.round[G])

    def spread_at(self, wide, grip): X0 = self.spread[0]; w = wide * 2 / WIDTHS[1]; n = np.minimum(w.astype(int), len(WIDTHS) - 2); w = (w - n)[:, None, None]; return X0[grip, n] * (1 - w) + X0[grip, n + 1] * w      # the balls of the bare hand, its jaws so wide

    def squeeze(self, H, fam, seed=0):
        """Where a hand only just doesn't fit: the ways to hold that lack least, shifted and turned a little, a few times over, as far as each kind of hold bears it. Those that leave it room between what doesn't move."""
        P, R, S, B = self.boxes(); lo, hi = H["P"].min(0) - .35, H["P"].max(0) + .35; r = np.linalg.norm(S, axis=1); G = [q for q in np.where(((P + r[:, None] > lo) & (P - r[:, None] < hi)).all(1))[0] if not self.mine[B[q]] and B[q] not in fam and B[q] not in self.loose]; rng = np.random.default_rng(seed); H = {n: v[k] for k in [np.argsort(H["cost"])[:4000]] for n, v in H.items()}; d = self.too_deep(H, G)
        for _ in range(6):
            k = np.argsort(d + .002 * rng.random(len(d)))[:50]; H, d = {n: v[k] for n, v in H.items()}, d[k]
            if d[0] > (.04, .03, .015, .01, .008, .006)[_]: return None
            k = np.repeat(np.arange(len(k)), 24); C = {n: v[k].copy() for n, v in H.items()}; N = len(k); how = C["how"][:, None]; t = rng.normal(size=(N, 3)) * np.where(how == 0, (.03, .10, .0), np.where(how == 1, (.25, .15, .15), np.where(C["grip"][:, None] > 2, (.3, .05, .05), (.3, .02, .02)))); c, z = np.cos(t), np.sin(t); o = 0 * c[:, 0]; e = o + 1
            T = np.stack([np.stack(v, 1) for v in ((e, o, o), (o, c[:, 0], -z[:, 0]), (o, z[:, 0], c[:, 0]))], 1) @ np.stack([np.stack(v, 1) for v in ((c[:, 1], o, z[:, 1]), (o, e, o), (-z[:, 1], o, c[:, 1]))], 1) @ np.stack([np.stack(v, 1) for v in ((c[:, 2], -z[:, 2], o), (z[:, 2], c[:, 2], o), (o, o, e))], 1)
            shift = rng.normal(size=(N, 3)) * np.where(how == 0, (.003, .001, .004), np.where(how == 1, (.002, .006, .006), (0, .0015, .0015))); R0 = C["R"]; C["R"] = R0 @ T; C["P"] += np.einsum("nij,nj->ni", R0, shift); C["off"], C["via"] = (np.einsum("nij,nj->ni", C["R"], np.einsum("nij,ni->nj", R0, C[n])) for n in ("off", "via")); C["cost"] = C["cost"] + .01
            H = {n: np.concatenate([v, C[n]]) for n, v in H.items()}; d = np.r_[d, self.too_deep(C, G)]
        k = d < .0015; return {n: v[k] for n, v in H.items()} if k.any() else None

    def fits(self, H, fam, own=True, only=None):
        """Which of these hand places leave the bare hand free: going in, of what doesn't give way and of the item's other parts; before that, of everything."""
        P, R, S, B = self.boxes(); r = np.linalg.norm(S, axis=1); lo, hi = H["P"].min(0) - .2, H["P"].max(0) + .2; mine = np.array([b in fam for b in B]) if own else np.zeros(len(B), bool); loose = np.array([b in self.light and not self.gentle for b in B]); near = ((P + r[:, None] > lo) & (P - r[:, None] < hi)).all(1) & ~self.mine[B] & (own | ~np.array([b in fam for b in B])); near &= True if only is None else only[B]; ok = np.ones(len(H["P"]), bool);
        for how in range(3):
            k = np.where(H["how"] == how)[0]
            if not len(k): continue
            X = self.spread_at(H["wide"][k], H["grip"][k]); g = near & ~(mine & (how > 0))
            for off in (0, 1): free, push = fast.fits(H["P"][k], H["R"][k], off * H["off"][k], X, self.spread[1], P[g], R[g], S[g], self.round[g], loose[g] & ~mine[g] & (off == 0)); ok[k[~free]] = False; H["cost"][k] += 6 * push      # what is loose is pushed aside a little, and that costs
        return ok

    def stances(self, H, arms=ARMS, but=(), by=(), rub=(), rounds=4, part=None):
        """Where to stand and how to hold the arm for some of these hand places (P, R, off, wide, how, cost), the best first, each checked: dicts of base, dock (its last metres straight on), arm s, joints q (the lift first), ready (before it goes in), n (which hand place), early (the arm goes out before the last metres)."""
        self.block = collections.Counter()
        for k in range(rounds):
            some = False
            for c in self.look_round(H, arms, but, by, rub, k, part=part): some = True; yield c
            if some: return

    def roomy(self, H, arms, but):
        """Which n of these hand places an arm gets to, by the map of distances alone."""
        out = set()
        for k in range(3): self.some = set(); next(self.look_round(H, arms, but, (), (), k), None); out |= {int(H["n"][i]) for i in self.some}
        return out

    def look_round(self, H, arms, but, by, rub, seed, most=3000, part=None):
        """One round of it, by chance."""
        self.hits = set()
        if not len(H["P"]): return
        P, R, off = H["P"], H["R"], H["off"]; rng = np.random.default_rng(seed + 10 * self.luck + 1000 * self.chance); self.grid(); here = self.at(); go = self.reach_of_floor(); may = self.may if part is None else self.may & part
        I = np.argwhere(may[:, ::2, ::2]) * (1, 2, 2); X = np.stack([self.x0 + (I[:, 2] + .5) * CELL, self.y0 + (I[:, 1] + .5) * CELL], 1); some = P[::max(1, len(P) // 40), :2]; c = some.mean(0); k = np.hypot(*(X - c).T) < LONG + .6 + np.hypot(*(some - c).T).max(); X, I = X[k], I[k]
        if len(X): far = np.linalg.norm(X[:, None] - some[None], axis=2).min(1); k = (far < LONG + .4) & (far > .2); X, I = X[k], I[k]
        self.floor = 0
        if not len(X): return
        if len(X) > 30000: k = rng.permutation(len(X))[:30000]; X, I = X[k], I[k]
        B = np.c_[X, I[:, 0] * 2 * math.pi / TURNS]; on = np.ones(len(B), bool); dock = np.full(len(B), np.nan); cs, sn = np.cos(B[:, 2]), np.sin(B[:, 2])
        for b in np.arange(0, .85, .05): x, y = B[:, 0] - b * cs, B[:, 1] - b * sn; on &= self.look_up(may, x, y, B[:, 2]); dock[on & np.isnan(dock) & self.look_up(go, x, y, B[:, 2])] = b
        k = ~np.isnan(dock); B, dock, cs, sn = B[k], dock[k], cs[k], sn[k]; self.floor = len(B)
        if len(B) > 5000: k = rng.permutation(len(B))[:5000]; B, dock, cs, sn = B[k], dock[k], cs[k], sn[k]
        if not len(B): return
        found = []; toll = .12 * np.hypot(B[:, 0] - here[0], B[:, 1] - here[1]) + .25 * dock; lo, hi = self.span["left"][:, 0]
        for s in arms:
            wrist = P - np.einsum("nij,nj->ni", R, WRIST[s][H["grip"]]); r = self.root[s]; S = B[:, :2] + np.stack([cs * r[0] - sn * r[1], sn * r[0] + cs * r[1]], 1); up = self.foot + r[2]
            n0, b0, c0 = fast.likeliest(wrist, S, H["cost"].astype(float), toll, float(up), float(lo), float(hi), LONG - .01, .35 + .3 * seed, int(rng.integers(2 ** 31)), 4000)
            if not len(n0): continue
            n, b, price = (np.repeat(v, 10) for v in (n0, b0, c0)); dh = np.linalg.norm(wrist[n, :2] - S[b], axis=1)
            tall = np.sqrt(np.maximum(LONG ** 2 - dh ** 2, 0)); l0, l1 = np.clip(wrist[n, 2] - up - tall, lo, hi), np.clip(wrist[n, 2] - up + tall, lo, hi); lift = l0 + (l1 - l0) * rng.random(len(n))
            M = np.zeros((len(n), 3, 3)); M[:, 0, 0] = M[:, 1, 1] = cs[b]; M[:, 0, 1] = sn[b]; M[:, 1, 0] = -sn[b]; M[:, 2, 2] = 1; o = np.c_[B[b, :2], np.full(len(b), .002)]; Rb = M @ R[n]; q, ok = self.ik(s, np.einsum("nij,nj->ni", M, P[n] - o), Rb, lift, H["grip"][n]); some = ok.any(1); n, b, price, lift, M, o, Rb, q, ok = (v[some] for v in (n, b, price, lift, M, o, Rb, q, ok))
            if not len(n): continue
            q2, ok2 = self.ik(s, np.einsum("nij,nj->ni", M, P[n] + off[n] - o), Rb, lift, H["grip"][n]); edge = lambda q: ((q[:, :, 1:7] > self.span[s][0, 1:7] + .05) & (q[:, :, 1:7] < self.span[s][1, 1:7] - .05)).all(2); i, j = np.where(ok & ok2 & edge(q) & edge(q2) & (np.abs(q - q2)[:, :, 1:7].max(2) < 1.6)); found += [(price[i] + .04 * np.abs(q[i, j][:, 4:7]).sum(1) + .15 * np.abs(lift[i] - self.goal["lift"]), np.full(len(i), ARMS.index(s)), n[i], b[i], q[i, j], q2[i, j])]
        if not found: return
        C, S, N, K, Q, Q2 = (np.concatenate(v) for v in zip(*found)); self.reached = len(C)
        if not len(C): return
        lo, h, full, still = self.field(P.mean(0), but); good = np.ones(len(C), bool)
        for k, s in enumerate(ARMS):
            i = np.where(S == k)[0]
            for F, J, links in ((still, Q, ("hand", "palm", "bend")), (full, Q, ("upper", "fore", "wrist")), (full, Q2, ("hand", "palm", "fore", "wrist"))):
                if len(i): good[i] = self.has_room(s, J[i], B[K[i]], links, H["grip"][N[i]], F, lo, h); i = i[good[i]]
        first = np.argsort(C)[:40]; k = np.where(good)[0]; self.some = set(N[k].tolist()); self.n_good = len(k); used = collections.Counter(); swept = {}; self.checks = 0; done = 0
        for i in k[np.argsort(C[k])] if len(k) else first:
            s, n, base = ARMS[S[i]], int(N[i]), tuple(B[K[i]]); self.kind[s] = int(H["grip"][n])
            if used[n] >= max(8, 400 // len(P)) or used[n, K[i]] >= 2: continue
            if done > most: return
            self.checks = 0; used[n] += 1; used[n, K[i]] += 1; ok = self.free_at(s, Q[i], base, but, H["wide"][n], by, rub=rub) and self.free_at(s, Q2[i], base, but if H["how"][n] == 1 else (), H["wide"][n], rub=rub)
            if ok and self.weigh > .2 and not self.holding[s] and not self.load: self.free_at(s, Q[i], base, but, H["wide"][n], by, rub=rub); ok = bears(self.pm, self.d2, s, self.weigh, P[n], self.weigh > 2.5) < .9
            via = H["via"][n] if "via" in H else 0 * off[n]
            for t in (.35, .7) if ok else (): m = self.solve(s, P[n] + via + (off[n] - via) * t, R[n], base, seed=Q[i] if t < .5 else Q2[i], tries=0); ok = ok and m is not None and self.free_at(s, m, base, but, H["wide"][n], by, rub=rub)      # and between the two
            if not ok: self.block.update(self.hits)
            early = False
            if ok and (d := float(dock[K[i]])):
                back = lambda b: (base[0] - b * math.cos(base[2]), base[1] - b * math.sin(base[2]), base[2]); key = (K[i], S[i], round(Q[i, 0] / .04)); arm = self.reach(s)[1:] if self.holding[s] else self.rest[s]; load = self.load or self.holding[s]
                if load: swept[key] = False      # how it will be carried isn't known yet
                if key not in swept: swept[key] = all(self.free_at(s, np.r_[min(Q[i, 0], TRAVEL), arm], back(b)) for b in np.arange(0, d, .05))
                if not swept[key]:
                    self.block.update(self.hits); early = ok = all(self.free_at(s, Q2[i], back(b), but if H["how"][n] == 1 else (), H["wide"][n]) for b in np.arange(0, d + .01, .05))
            done += self.checks
            if ok: yield dict(base=base, dock=float(dock[K[i]]), s=s, kind=self.kind[s], q=Q[i], ready=Q2[i], n=n, early=early)

    # --- the tools ----------------------------------------------------------------------------------------------------

    def state(self): return dict(ok=True, **self.where(), shoulders=round(float(self.d.qpos[self.q["lift"]]) + self.foot + self.root["left"][2], 2), hands={s: dict(at=rnd(self.hand(s)[0]), fingers_open=round(self.fingers(s), 3), holding=self.holding[s] if self.held(s) else None) for s in ARMS}, tray=sorted({self.name[b] for b in self.aboard()} & set(self.items)), seconds=round(self.d.time, 1))

    def pinch(self, s, item=None):
        """Cloth between the closed fingers: the model has all of it rigid, so it is tied to the hand while it is held."""
        e = self.m.equality(f"{s}-pinch").id
        if item: b = self.body(item); a = self.m.eq_obj1id[e]; A, C = (self.d.xmat[k].reshape(3, 3) for k in (a, b)); p, _ = self.hand(s); Q = np.empty(4); q = np.empty(4); mujoco.mju_negQuat(q, self.d.xquat[a]); mujoco.mju_mulQuat(Q, q, self.d.xquat[b]); self.m.eq_obj2id[e] = b; self.m.eq_data[e][:11] = np.r_[C.T @ (p - self.d.xpos[b]), A.T @ (p - self.d.xpos[a]), Q, 1]
        if self.d.eq_active[e]: self.free_to_fall(self.m.eq_obj2id[e])
        self.d.eq_active[e] = bool(item); self.sucked.pop(s, None)
        if item and self.kind[s]: self.sucked[s] = [self.seal(s, item) or (3 if self.kind[s] in (3, 4) else 1), 0]

    def lever(self, s, p, m):
        """How far beside the hand's hold p the weight at m hangs, level. Held by both hands, only its distance from the line between them bends a cup, half for each."""
        o = "right" if s == "left" else "left"; u = (m - p)[:2]
        if not (self.pair and self.held(o)): return float(np.linalg.norm(u))
        v = (self.hand(o)[0] - p)[:2]; return abs(float(u[0] * v[1] - u[1] * v[0])) / max(float(np.linalg.norm(v)), .05) / 2

    def strain(self):
        """The cup lets go of what pulls harder than it holds, for a fiftieth of a second."""
        d = self.d
        for s in list(self.sucked):
            e = self.m.equality(f"{s}-pinch").id; f = d.efc_force[:d.nefc][(d.efc_id[:d.nefc] == e) & (d.efc_type[:d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)][:3]
            if len(f) < 3: continue
            p, R = self.hand(s); b = self.m.eq_obj2id[e]; pull = float(f @ R[:, 0]); side = float(np.linalg.norm(f - pull * R[:, 0])); kg = self.m.body_subtreemass[b]; bend = min(abs(float(f[2])), 9.81 * kg) * (self.m.body_dofnum[b] == 6) * self.lever(s, p, d.subtree_com[b]); _, most, aside, turn = HOLDS[self.sucked[s][0]]; load = max(pull / most, side / aside, bend / turn); self.sucked[s][1] = self.sucked[s][1] + 1 if load > 1 else 0; self.strained = max(load, getattr(self, "strained", 0))
            if self.sucked[s][1] > 1: self.free_to_fall(b); d.eq_active[e] = 0; del self.sucked[s]; self.lost_by = dict(pull=round(pull), side=round(side), bend=round(bend, 2), touching=sorted(self.touched())[:4])

    def seal(self, s, item):
        """Which cup has its whole rim on one side of the item, within the 5 mm its bellows gives: 2 the large one, 1 the small one; 4 the ports in the jaw, 3 the middle one alone, if they are what it uses; 0 none."""
        p, R = self.hand(s); F = self.family(item); g = np.zeros(1, np.int32)
        for n in {3: (4, 3), 4: (3,)}.get(self.kind[s], (2, 1)):
            z = []; r = .9 * HOLDS[3 if n > 2 else n][0]
            for a, w in [(a, w) for w in ((-jaws.NIB["row"], 0, jaws.NIB["row"]) if n == 4 else (0,)) for a in np.arange(9) * math.pi / 4]: f = mujoco.mj_ray(self.m, self.d, p + R @ (-.004 if n < 3 else -.0025, *((r * math.cos(a), w + r * math.sin(a)) if a < 6.2 else (0, w))), R[:, 0], np.array([0, 0, 0, 1, 0, 0], np.uint8), 1, self.m.body(f"{s}-finger-{'a' if n > 2 else 'tilt'}").id, g); z.append(f - (.004 if n < 3 else .0025) if f >= 0 and self.m.geom_bodyid[g[0]] in F else 9)
            if max(z) < .006 and np.ptp(z) < .005: return n
        return 0

    def pinched(self, s): return bool(self.d.eq_active[self.m.equality(f"{s}-pinch").id])

    def held(self, s): return self.holding[s] is not None and (self.pinched(s) or self.has(s, self.holding[s]))

    def has(self, s, item):
        """Whether the hand touches an item: what its camera sees and its fingers feel, as they stop short."""
        G = self.m.geom_bodyid[self.d.contact.geom[:self.d.ncon]].reshape(-1, 2); mine = self.near_hand[s][G]; fam = np.isin(G, list(self.family(item))); return bool((mine & fam[:, ::-1]).any())

    def let(self, s, wide=2 * OPEN):
        """Lets go; the cup leaves what it held and goes back in."""
        cup = self.kind[s] > 0; self.holding[s] and self.free_to_fall(self.body(self.holding[s])); self.pinch(s); self.holding[s] = None; self.hands[s].press = 0.; self.heavy = any(i and self.m.body_subtreemass[self.body(i)] > 2.5 for i in self.holding.values())
        if cup: h, H = self.hand(s); self.straight(s, h - .03 * H[:, 0], H, 3)
        else: self.grip(s, wide)

    def into(self, s): R = self.hand(s)[1]; return -R[:, 2] if self.kind[s] in OVER else R[:, 0]      # the way the hand points

    def find(self, query, limit=12):
        """Items whose name, id, brand or kind has every word, the nearest first."""
        x, y, _ = self.at(); words = query.lower().split(); hits = [i for i, t in self.items.items() if all(w in " ".join(str(t.get(k, "")) for k in ("id", "name", "brand", "model", "kind", "group")).lower() for w in words)]; far = lambda i: math.hypot(self.d.xpos[self.body(i)][0] - x, self.d.xpos[self.body(i)][1] - y)
        return dict(ok=bool(hits), reason=None if hits else "nothing by that name; try one word of it", found=len(hits), items=[self.about(i) for i in sorted(hits, key=far)[:limit]])

    def about(self, i): t = self.items[i]; P = self.points(i); b = self.body(i); return dict(id=i, name=t["name"], at=rnd((P.min(0) + P.max(0)) / 2, 2), size=rnd(np.ptp(P, 0), 2), room=self.room(*self.d.xpos[b][:2]), on=self.under(i) or t.get("on"), movable=bool(self.m.body_dofnum[b] == 6), **(dict(open=round(self.doors(False)[i], 2)) if i in self.doors(False) else {}))

    def under(self, i):
        """What a moved item stands on, by looking straight down from it; None for one that is where the scene has it."""
        b = self.body(i)
        if self.m.body_dofnum[b] != 6 or np.linalg.norm(self.d.xpos[b] - self.first[b]) < .03: return None
        s = next((s for s in ARMS if self.holding[s] == i and self.held(s)), None)
        if s: return s + " hand"
        P = self.points(i); c = (P.min(0) + P.max(0)) / 2; g = np.zeros(1, np.int32); f = mujoco.mj_ray(self.m, self.d, np.array([c[0], c[1], c[2]]), np.array([0, 0, -1.]), np.array([0, 0, 0, 1, 0, 0], np.uint8), 1, b, g); return self.name[self.m.geom_bodyid[g[0]]] if f >= 0 else "floor"

    def go_to(self, target, yaw=None):
        """To an item, to stand before it and face it, or to (x, y)."""
        self.tuck()
        if not isinstance(target, str): return self.drive(*target[:2], target[2] if len(target) > 2 else yaw)
        if target not in self.items: return dict(ok=False, reason="no item has this id; use find")
        P = self.points(target); c = (P.min(0) + P.max(0)) / 2; self.grid(); here = self.at(); go = self.reach_of_floor(); X = self.middles(go.any(0)); a = np.arctan2(c[1] - X[:, 1], c[0] - X[:, 0]); k = self.look_up(go, X[:, 0], X[:, 1], a); X, a = X[k], a[k]; near = np.linalg.norm(np.maximum(0, np.maximum(P.min(0)[:2] - X, X - P.max(0)[:2])), axis=1); room = self.room(*c[:2]); k = near < 1.2; X, a, near = X[k], a[k], near[k]; same = np.array([self.room(*x) == room for x in X], bool)
        if not len(X): return dict(ok=False, reason="no place to stand within 1.2 m of it that can be reached", **self.where())
        k = np.argmin(np.abs(near - .4) + .1 * np.linalg.norm(X - here[:2], axis=1) + .5 * ~same); r = self.drive(*X[k], float(a[k])); return dict(r, distance=round(float(np.linalg.norm(self.at()[:2] - c[:2])), 2))

    def tuck(self):
        self.aboard()
        if self.pair: return
        for s in ARMS:
            if self.held(s): self.carry(s)
            else: self.pinch(s); self.holding[s] = None; self.hands[s].press = 0.; self.kind[s] = self.hands[s].kind = 0; self.hands[s].goal = REST; q = np.r_[min(self.reach(s)[0], TRAVEL), self.rest[s]]; np.abs(q - self.reach(s)).max() < .02 and not self.caught(s) or self.move(s, q) and not self.caught(s) or self.back(.2) or self.move(s, q) and not self.caught(s) or self.come_out(s, q)

    def caught(self, s): return np.abs(self.at_joints(s) - self.reach(s))[1:7].max() > .12      # the arm isn't where it was sent: something holds it

    def come_out(self, s, q):
        """An arm that is caught in a shelf or behind a door: it goes slack where it is, the base and the lift take it out as it stands, and only then it folds to q. Before, it was sent home through what held it, and taken for folded."""
        for _ in range(3):
            if self.caught(s):
                for n, v in zip([f"{s}-{j}" for j in JOINTS], self.at_joints(s)[1:]): self.goal[n] = float(v); self.rates[n] = 2.
                self.settle(1)
            self.leave(s) or self.back(.15)
            if self.move(s, q) and not self.caught(s): return True
        return self.send(s, q)

    def out(self, s, q=None):
        """How far the arm and what it holds stand out from the middle of the base, level with the floor; how far to its side, which is what counts in a narrow way; and how low what it holds hangs."""
        x, y, a = self.at(); q = self.reach(s) if q is None else q; X, r = self.ball_places(s, q[None], np.array([[x, y, a]]), ("upper", "fore", "wrist", "hand", "palm")); aside = np.array([-math.sin(a), math.cos(a)]); far, wide = float((np.linalg.norm(X[0, :, :2] - (x, y), axis=1) + r).max()), float((np.abs((X[0, :, :2] - (x, y)) @ aside) + r).max()); i = self.holding[s]
        if not i: return far, wide, 9.
        self.free_at(s, q); d = self.d2; b = self.body(i); O = (self.points(i, 5) - self.d.xpos[b]) @ self.d.xmat[b].reshape(3, 3) @ d.xmat[b].reshape(3, 3).T + d.xpos[b]; return max(far, float(np.linalg.norm(O[:, :2] - (x, y), axis=1).max())), max(wide, float(np.abs((O[:, :2] - (x, y)) @ aside).max())), float(O[:, 2].min())

    def carry(self, s):
        """What is held close to the body, level as it was taken and turned about the upright as needs least room for the turning base, cloth hanging from the hand, over the height of tables and basins if it can be; straight there, or round what is in the way."""
        x, y, a = self.at(); _, R = self.hand(s); side = 1 if s == "left" else -1; other = "left" if s == "right" else "right"; aside = .27 if self.held(other) else .1; cost = lambda o: o[0] + 1.5 * max(0, o[1] - W - .01) + .3 * max(0, .92 - o[2]); X = self.into(s); now = math.atan2(X[1], X[0]) if np.hypot(*X[:2]) > .3 else math.atan2(R[1, 1], R[0, 1]) - math.pi / 2; got = []
        for ahead in (.24, .3, .36, .44):
            for z in (.95, 1.1, 1.25):
                for turn in (0, .5, -.5, 1., 1.5, 2., -1., -1.5):
                    T = spin(a - side * turn - now) @ R if self.holding[s] not in self.soft or abs(turn) > 1 else spin(a - side * turn) @ LOW @ np.eye(3); w = spin(a) @ (ahead, side * aside, 0) + (x, y, z); q = next(self.solves(s, w, T, tries=6), None)
                    if q is not None and np.all(np.abs(q - self.reach(s))[4:7] < 2.6): got.append((cost(self.out(s, q)) + .02 * abs(turn) + .05 * abs(z - .95), len(got), w, T, q))
        got.sort(key=lambda g: g[:2]); here = cost(self.out(s))
        if got and here < got[0][0] + .03: return True
        n = 0
        for c, _, w, T, q in got:
            if c > here - .02: break
            if not self.free_at(s, q): continue
            if np.abs(T[2] - R[2]).max() < .1 and self.glide(s, w, T): return True
            n += 1
            if n < 4 and self.move(s, q, most=3000): return True
            if n > 9: break
        return False

    def pick(self, item, to=None, yaw=None, via=False, clear=2):
        """Goes where it can reach the item, takes it and lifts it. to, yaw: where place() is to put it after, so that it is taken by a side that leaves the hand room there; if no side does both here and there, it is put down on the way and taken again (by_way_of). clear: loose things in its way are put aside first, and what is in theirs, so many deep; `aside` names them."""
        if f := self.fallen(): return f
        if not self.deep: self.aside = []; self.stuck = set(); self.after = []; self.alone = set()
        self.after.append(item)
        try:
            r = self.picked(item, to, yaw, via, clear); t = self.d.time
            for self.anew in (1, 2) if not self.deep and clear and not self.brief else ():      # what failed is begun anew, from where it stands now and by other chances
                if r["ok"] or r.get("open_first") or r.get("close_first") or self.d.time - t > 400 or any(self.held(s) for s in ARMS) or item not in self.items or self.m.body_dofnum[self.body(item)] != 6: break
                self.widen(item); self.stuck = set(); self.aside = []; q = self.picked(item, to, yaw, via, clear); r = q if q["ok"] or q.get("open_first") or q.get("close_first") else r
            return r
        finally:
            self.after.pop()
            if not self.deep: self.anew = 0

    def picked(self, item, to, yaw, via, clear):
        self.luck = 3 * self.anew if not self.deep else self.luck; self.deep += 1; self.gentle = True
        try: r = self.picks(item, to, yaw, via)
        finally: self.deep -= 1
        if not r["ok"] and not r.get("open_first") and not r.get("close_first") and item in self.items and self.m.body_dofnum[self.body(item)] == 6 and item not in self.alone and not any(self.held(s) for s in ARMS) and (self.m.body_subtreemass[self.body(item)] > .8 or np.ptp(self.points(item), 0).max() > .3):
            q = self.pick_both(item); r = q if q["ok"] or self.m.body_subtreemass[self.body(item)] > MOST else r
        t = self.d.time; luck = self.luck; chances = [3 * self.anew + 1, 3 * self.anew + 2] if self.deep == 0 and not self.brief and self.m.body_subtreemass[self.body(item)] <= MOST else []
        def again():      # once more, by other chances
            r = None
            while chances and not (r and (r["ok"] or r.get("open_first") or r.get("close_first") or any(self.held(s) for s in ARMS))) and item in self.items:
                self.luck = chances.pop(0); self.deep += 1
                try: r = self.picks(item, to, yaw, via)
                finally: self.deep -= 1; self.luck = luck
            return r
        for n in range(24):      # longer only where it has a way to clear
            if r["ok"] or not clear or n > 7 and not self.lies or self.d.time - t > (1200 if self.lies else 400) or r.get("open_first") or r.get("close_first") or all(self.held(s) for s in ARMS) or item not in self.items or self.m.body_dofnum[self.body(item)] != 6: break
            self.shut_off(item, .35 if not self.block and r["reason"].startswith("the arm can't") else 0); but = self.stuck | self.under_it(item);      # where the arm found nothing to try, it has to get nearer
            names = [i for i in self.lies if i not in but][:1] or self.heavy_on(item, but) or (self.off_the_floor(item, but) if not self.block and not r["reason"].startswith("no part") else []) or self.in_front(item, but) or [i for i, _ in sorted(self.block.most_common(3), key=lambda x: x[0] in self.items and self.m.body_subtreemass[self.body(x[0])] > 8) if i in self.items and i not in but and i not in self.aside and self.body(i) in self.loose and self.body(i) not in self.tray and i != item and self.m.body_subtreemass[self.body(i)] < BOTH][:1] or self.off_the_floor(item, but)
            if not names and r["reason"].startswith(("no part", "the arm can't", "no free way", "held, but", "the jaws")): names = [i for i in self.under_it(item) if i in self.items and self.body(i) in self.loose and i not in self.stuck and i not in self.aside and self.m.body_subtreemass[self.body(i)] < MOST][:1]      # what it lies on or in, with all that is there: a drawer, a lid
            if not names and r["reason"].startswith(("no way there", "the nearest", "the arm can't")): c, me = self.points(item).mean(0), np.array(self.at()[:2]); names = [i for _, i in sorted((np.linalg.norm(v - c), i) for i in self.items if i != item and i not in but and i not in self.aside and self.body(i) in self.loose and self.body(i) not in self.tray and self.m.body_subtreemass[self.body(i)] < MOST for v in [self.points(i).mean(0)] if np.linalg.norm(v - c) < .15 and (c - v)[:2] @ (c[:2] - me) > 0)][:1]      # its neighbour on the robot's side
            if not names: break
            if any(self.m.body_subtreemass[self.body(i)] > MOST for i in names) and (q := again()):      # before it moves furniture for it
                r = q if q["ok"] or q.get("open_first") else r
                if q["ok"] or any(self.held(s) for s in ARMS): break
            self.deep += 1
            try: why = self.set_aside(item, names, clear); self.gentle = True; r = r if why else self.pick_both(item) if self.m.body_subtreemass[self.body(item)] > MOST and not any(self.held(s) for s in ARMS) else self.picks(item, to, yaw, via)
            finally: self.deep -= 1
            if why: r = dict(r, reason=f"{r['reason'].split('; ')[0]}; {why}")
        if not r["ok"] and not r.get("open_first") and not r.get("close_first") and not all(self.held(s) for s in ARMS) and item in self.items and self.m.body_dofnum[self.body(item)] == 6:      # else it pushes what is light aside with its hand
            self.deep += 1; self.gentle = False
            try: q = self.picks(item, to, yaw, via); r = q if q["ok"] or q.get("open_first") else r
            finally: self.deep -= 1; self.gentle = True
        if self.d.time - t < 400 and not (r["ok"] or r.get("open_first") or r.get("close_first") or any(self.held(s) for s in ARMS) or r["reason"].startswith(("no part", "no way", "too heavy", "the nearest")) or item not in self.items or self.m.body_dofnum[self.body(item)] != 6): r = q if (q := again()) and (q["ok"] or q.get("open_first")) else r
        for _ in range(0 if self.brief else 2):      # else it is slid out to where a hand gets round it
            if r["ok"] or r.get("open_first") or r.get("close_first") or any(self.held(s) for s in ARMS) or item not in self.items or self.m.body_dofnum[self.body(item)] != 6 or not self.coax(item): break
            self.deep += 1
            try: q = self.picks(item, to, yaw, via); r = q if q["ok"] or q.get("open_first") else r
            finally: self.deep -= 1
        return dict(r, aside=list(self.aside)) if self.aside else r

    def coax(self, item):
        """Slides a thing that no hand gets round towards the open, on what it stands on: the closed tips press on it from above, or from one side if it stands before a wall. Whether it came along."""
        O = self.points(item, 7); lo, hi = O.min(0), O.max(0); c = (lo + hi) / 2; s = hi - lo; fam = self.family(item); G = np.zeros(1, np.int32); group = np.array([0, 0, 0, 1, 0, 0], np.uint8); X, rad = self.spread; tips = [(X[0, 0][k], rad[k]) for k in [X[0, 0][:, 0] > -.012]][0]; out = []; far = {}
        if self.m.body_subtreemass[self.body(item)] > 1.5 or max(s[:2]) > .4: return False
        ray = lambda p, v: (float(mujoco.mj_ray(self.m, self.d, np.asarray(p, float), np.asarray(v, float), group, 1, -1, G)), int(self.m.geom_bodyid[G[0]]))
        for a in np.arange(16) * math.pi / 8:
            t = -np.array([math.cos(a), math.sin(a), 0]); d = 0
            while d < .12 and 0 <= ray(c * (1, 1, 0) + t * (d + .01) + (0, 0, lo[2] + .008), (0, 0, -1))[0] < .02 or d < .12 and ray(c * (1, 1, 0) + t * (d + .01) + (0, 0, lo[2] + .008), (0, 0, -1))[1] in fam: d += .01
            while d > .02 and any(self.meets(item, np.eye(3), t * d * k + (0, 0, .004)) for k in (.35, .7, 1)): d -= .02
            if d > .025: far[a] = d
        for a, d in far.items():
            i = np.array([math.cos(a), math.sin(a), 0]); side = np.array([-i[1], i[0], 0])
            for w in ((0, 0, -1.), side, -side):
                w = np.array(w)
                if w[2] and s[2] > 1.3 * min(s[:2]) or not w[2] and not 0 <= ray(c + w * (np.abs(w) @ s / 2 + .001), w)[0] < .06: continue
                for u in (.7, 0, -.5, .4):
                    for v in (0, .5, -.5):
                        q = c + i * u * (np.abs(i) @ s / 2) + (side * v * (np.abs(side) @ s / 2) if w[2] else (0, 0, v * s[2] / 2)); f, b = ray(q - w * (np.abs(w) @ s / 2 + .004), w)
                        if f < 0 or b not in fam: continue
                        q = q - w * (np.abs(w) @ s / 2 + .004 - f)
                        for dip in (.1, .3, .55, .85, 1.15):
                            x = i * math.cos(dip) + (0, 0, -math.sin(dip))
                            for y in (side, np.cross(x, side)):
                                R = np.stack([x, y, np.cross(x, y)], 1); B = tips[0] @ R.T; P = q - w * ((B @ w + tips[1]).max() + .0015) - i * (B @ i).max() * .7; out.append((P, R, d * -i, w, .3 * abs(dip - .3) - 2 * d - .1 * u + .1 * abs(v)))
        if not out: return False
        P, R, T, V, C = (np.array(v) for v in zip(*out)); n = len(P); H = dict(how=np.ones(n, int), P=P, R=R, wide=np.full(n, .001), cost=C, grip=np.zeros(n, int), via=0 * P, off=-.12 * np.stack([R[:, 0, 0], R[:, 1, 0], np.minimum(R[:, 2, 0], 0)], 1) - .012 * V, T=T, V=V); ok = self.fits(H, fam); H = {k: v[ok] for k, v in H.items()}
        if not len(H["P"]): return False
        was = c.copy()
        for c in itertools.islice(self.ways(item, H, tuple(s for s in ARMS if not self.held(s)), fam), 2):
            n = c["n"]; self.take(item, c, H["P"][n], H["R"][n], H["off"][n], .001, 3, H["T"][n]); O = self.points(item)
            if np.linalg.norm((O.min(0) + O.max(0))[:2] / 2 - was[:2]) > .015: return True
        return False

    def picks(self, item, to=None, yaw=None, via=False):
        """One hand takes it: with what usually serves, and what that doesn't get to with the cup all the way out."""
        r = self.picks_(item, to, yaw, via)
        if self.deeper or r["ok"] or not r["reason"].startswith(("the arm can't", "no free way", "no part")) or any(self.held(s) for s in ARMS) or item not in self.items or self.m.body_subtreemass[self.body(item)] > 1.5: return r
        self.deeper = True; block = self.block
        try: q = self.picks_(item, to, yaw, via)
        finally: self.deeper = False
        if q["ok"]: return q
        self.block = block; return r

    def picks_(self, item, to=None, yaw=None, via=False):
        if item not in self.items: return dict(ok=False, reason="no item has this id; use find")
        if self.m.body_dofnum[self.body(item)] != 6: return dict(ok=False, reason="it is fixed, or held by something the model doesn't have")
        if all(self.held(s) for s in ARMS): return dict(ok=False, reason="both hands are full")
        if to is not None and not len(to := self.goals(to, item)[0]): return dict(ok=False, reason="no free level place where it is to go big enough")
        kg = float(self.m.body_subtreemass[self.body(item)]); why = ""; bad = []; self.weigh = kg; tries = self.lost = 0; self.block = collections.Counter()
        if kg > MOST: return dict(ok=False, reason=f"too heavy for one arm: about {kg:.1f} kg, and it lifts {MOST:g}")
        for tries in range(1, 5):
            self.tuck(); self.come_free(); mine = self.body(item) in self.tray; fam = list(self.family(item)); self.mine[fam] = False; H = self.takes(item); self.mine[fam] = mine
            if H is not None and bad: keep = np.array([all(np.linalg.norm(p - q) > .08 or R[:, 0] @ T[:, 0] < .9 for q, T in bad) for p, R in zip(H["P"], H["R"])]); H = {k: v[keep] for k, v in H.items()} if keep.any() else None
            if H is None:
                why = why or "no part of it that a hand gets at fits between the jaws (15 cm) or gives the cup a flat side"; break
            free = tuple(s for s in ARMS if not self.held(s))
            if self.body(item) in self.tray: go = self.from_tray(item, H, free); to = None
            elif to is None: go = next(self.ways(item, H, free), None)
            elif go := self.think(item, H, to, yaw, free): H, go, put = go
            elif d := self.swung(): return dict(ok=False, reason="open only half, over where it is to go: " + ", ".join(d) + "; open it first", open_first=d, tried=tries, **self.where())
            elif self.full: return dict(ok=False, reason="it has no room where it is to go", in_the_way=sorted(self.full), tried=tries, **self.where())
            elif tries == 1 and not via and (first := self.by_way_of(item, to, yaw, free)):
                r = self.pick(item, first["by_way_of"], first["yaw"], True)
                if not r["ok"]: return r
                r = self.place(first["by_way_of"], r["hand"], first["yaw"])
                if self.holding["left"] == item or self.holding["right"] == item: return dict(r, ok=False, reason="put down first to be taken another way: " + str(r["reason"]))
                return dict(self.pick(item, to, yaw, True), by_way_of=first["by_way_of"])
            else:
                if next(self.ways(item, H, free), None): why = why or "it could be taken, but no side to take it by, nor another floor, gets it to its place"
                break
            if go is None:
                if self.lost: why = why or "no free way for the arm to it"
                break
            why = self.take(item, go, *(H[k][go["n"]] for k in ("P", "R", "off", "wide", "how", "via")))
            if not why: s = go["s"]; self.thought[item] = put if to is not None else None; return dict(ok=True, reason=None, hand=s, fingers_open=round(self.fingers(s), 3), **(dict(pinched=True) if H["how"][go["n"]] == 1 else dict(sucked=True) if H["how"][go["n"]] == 2 else {}), **self.where())
            bad.append((H["P"][go["n"]], H["R"][go["n"]]))
        if b := self.shut_off(item): return dict(ok=False, reason="shut on the way there: " + ", ".join(b) + "; open it first", open_first=b, tried=tries, **self.where())
        if b := self.behind(item): return dict(ok=False, reason="behind or in what is shut: " + ", ".join(b) + "; open it first", open_first=b, tried=tries, **self.where())
        if why.startswith("on the way: stopped by") and not any(self.held(s) for s in ARMS):      # it ran into a door that stands open: that one shut, unless the thing is in there
            J = self.doors(False); c = self.points(item).mean(0); w = [i for i in why.split("stopped by ")[1].split(", ") if i in J and self.m.jnt_type[self.m.joint(i).id] == 3 and not self.was_open(i) and float(self.d.qpos[self.m.jnt_qposadr[self.m.joint(i).id]]) > .15 * self.m.jnt_range[self.m.joint(i).id][1] and not self.belongs(i, c)][:1]
            if w: return dict(ok=False, reason="it stands open in the way there: " + w[0] + "; close it first", close_first=w, tried=tries, **self.where())
        on, k = set(), item
        while k and k not in on: on.add(k); k = self.items.get(k, {}).get("on")
        if (b := [i for i, _ in self.block.most_common(4) if i in self.doors() and self.items[i].get("on") in on and self.points(i)[:, 2].min() < self.points(item)[:, 2].mean() < self.points(i)[:, 2].max()]) and not any(self.held(s) for s in ARMS): return dict(ok=False, reason="shut and in the arm's way: " + b[0] + "; open it first", open_first=b[:1], in_the_way=[i for i, _ in self.block.most_common(5)], tried=tries, **self.where())
        return dict(ok=False, **(dict(reason=why, in_the_way=[i for i, _ in self.block.most_common(5)]) if why else self.no_reach(item)), tried=tries, **self.where())

    def lying(self):
        """What touches what now, as pairs of bodies, and how upright each touch is. The simulation itself lists nothing between things that sleep."""
        def look():
            m, d = self.m, mujoco.MjData(self.m); d.qpos[:] = self.d.qpos; was = m.opt.enableflags, m.body_contype.copy(), m.body_conaffinity.copy(); m.opt.enableflags = was[0] & ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
            if hasattr(self, "tells"): m.body_contype[:], m.body_conaffinity[:] = self.tells[4:]      # far from the robot too
            try: mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_collision(m, d)
            finally: m.opt.enableflags, m.body_contype[:], m.body_conaffinity[:] = was
            return m.geom_bodyid[d.contact.geom[:d.ncon]].reshape(-1, 2).copy(), d.contact.frame[:d.ncon, 2].copy()
        return self.once(look, "lying")

    def upon(self, b):
        """The loose things that stand on one."""
        G, z = self.lying(); return {int(v) for v in [*G[(z > .6) & (G[:, 0] == b), 1], *G[(z < -.6) & (G[:, 1] == b), 0]] if v in self.loose}

    def riders(self, item):
        """What lies on an item, and on that: it comes along when the item is carried level."""
        out, todo = set(), list(self.family(item))
        while todo:
            for v in self.upon(todo.pop()):
                if v not in out and v not in self.family(item): out |= self.family(self.name[v]); todo.append(v)
        return out

    def under_it(self, item):
        """The ids of the loose things it lies on, and of what those lie on."""
        out, todo = set(), set(self.family(item)); G, n = self.lying(); P = [(int(b), int(a)) if z > 0 else (int(a), int(b)) for (a, b), z in zip(G, n) if abs(z) > .6]      # upper, lower: a contact's normal points from the first to the second
        while todo:
            a = todo.pop()
            for u, v in P:
                if u == a and v in self.loose and self.name[v] not in out and v not in self.family(item): out.add(self.name[v]); todo.add(v)
        return out

    def in_front(self, item, but=()):
        """What to take away first, so that a hand has room to take an item: the fewest loose things, those on top first; [] if that wouldn't help."""
        H = [h for h in (self.takes(item, k, True) for k in (False, True, 2, 3)) if h]; H += filter(None, [self.squeeze(h, self.family(item), 9) for h in H[-1:]])
        if not H: return []
        H = {k: np.concatenate([h[k] for h in H]) for k in H[0]}; k = np.argsort(H["cost"])[:6000]; H = {n: v[k] for n, v in H.items()}; fam = self.family(item); c = self.points(item).mean(0); free = np.array([b in self.loose and b not in fam and self.m.body_subtreemass[b] < BOTH and self.name[b] not in but for b in range(self.m.nbody)]); ok = self.fits({n: v.copy() for n, v in H.items()}, fam, only=~free); H = {n: v[ok] for n, v in H.items()}
        if not len(H["P"]): return []
        N = [b for b in np.where(free)[0] if np.linalg.norm(np.maximum(0, np.abs(self.points(self.name[b]) - c) - .02), axis=1).min() < .5]; bad = np.zeros((len(H["P"]), len(N)), bool)
        for j, b in enumerate(N): only = np.zeros(self.m.nbody, bool); only[b] = True; bad[:, j] = ~self.fits({n: v.copy() for n, v in H.items()}, fam, only=only)
        up = [{N.index(v) for v in self.upon(b) if v in N} for b in N]; out = []
        def all_on(j, seen): return seen if j in seen else (seen.add(j), [all_on(k, seen) for k in up[j]], seen)[-1]
        many = np.array([sum(1 + float(self.m.body_subtreemass[N[k]]) / 3 for k in all_on(j, set())) for j in range(len(N))]); n = np.lexsort((H["cost"], bad @ many))[0]      # with what lies on them, and the heavy ones last
        if bad[n] @ many > 10: return []
        def add(j):
            for k in up[j]: k in out or add(k)
            j in out or out.append(j)
        x = H["R"][n] @ ((0, 0, -1.) if H["grip"][n] in OVER else (1., 0, 0))
        for j in sorted(np.where(bad[n])[0], key=lambda j: self.points(self.name[N[j]]).mean(0) @ x): j in out or add(j)      # the foremost first
        return [self.name[N[j]] for j in out]

    def heavy_on(self, item, but=()):
        """What lies on a thing that takes both arms and weighs too much to come along, the topmost first."""
        if self.m.body_subtreemass[self.body(item)] < MOST: return []
        B = [b for b in self.riders(item) if b in self.loose and 2 < self.m.body_subtreemass[b] < BOTH and self.name[b] in self.items and self.name[b] not in but]; return [self.name[b] for b in sorted(B, key=lambda b: -self.points(self.name[b]).mean(0)[2])][:1]

    def off_the_floor(self, item, but=(), far_=.95):
        """What stands on the floor where the robot would have to stand, or on its way there, to reach an item: as few loose things as will do; [] if none does."""
        c = self.points(item).mean(0); P, R, H, B = self.boxes(); near = set(B[(P[:, 2] - (np.abs(R[:, 2]) * H).sum(1) < COLUMN["high"]) & (np.linalg.norm(np.maximum(0, np.abs(P[:, :2] - c[:2]) - (np.abs(R[:, :2]) * H[:, None]).sum(2)), axis=1) < 1.6)].tolist()); fam = self.family(item)
        low = lambda b: (lambda i: i.startswith("floor") or self.items.get(i, {}).get("on", "").startswith("floor"))(str(self.items[self.name[b]].get("on"))) or self.points(self.name[b])[:, 2].min() < .1      # on the floor or on what lies there, a mat; or put or fallen there since
        L = [b for b in near if b in self.loose and b not in fam and self.m.body_subtreemass[b] < BOTH and self.name[b] not in but and self.name[b] in self.items and low(b)]
        up = {b: self.riders(self.name[b]) | self.family(self.name[b]) for b in L}; x, y, _ = self.at()
        def places(gone):      # how much floor it gets to near by, a disc for the base
            free, _ = label(self.grid({k for b in gone for k in up[b]}) > W + CLOSE); i, j = self.cell(x, y); w = free[max(0, i - 12):i + 13, max(0, j - 12):j + 13]; here = set(np.unique(w[w > 0]).tolist()); I = np.argwhere(np.isin(free, list(here))) if here else np.zeros((0, 2)); far = np.hypot(self.x0 + (I[:, 1] + .5) * CELL - c[0], self.y0 + (I[:, 0] + .5) * CELL - c[1]); return int(((far < far_) & (far > .3)).sum())
        kg = {b: sum(float(self.m.body_mass[k]) for k in up[b]) for b in L}; now = places([])
        for M in ([b for b in L if kg[b] < 8], L):      # first without the heavy ones: the chair, not the desk behind it with all that is on it
            most = places(M); need = now + max(12, .3 * (most - now)); keep = list(M)
            if most < max(12, 1.3 * now): keep = []
            elif one := [b for b in M if places([b]) >= need]: keep = [min(one, key=kg.get)]
            else:
                for b in sorted(M, key=lambda b: -kg[b]):
                    if places([k for k in keep if k != b]) >= need: keep.remove(b)
            if keep: break
        self.grid(); return [self.name[b] for b in keep] or (self.off_the_floor(item, but, .75) if far_ > .9 else [])      # what lies flat is taken from above, and from nearer

    def out_of_the_way(self, i, P, after):
        """These places for a thing, first those where it leaves the way open, from here to the floor before what is still wanted (`after`) and about the room."""
        self.grid(self.family(i)); x, y, _ = self.at(); X, Y = self.x0 + (np.arange(self.clear.shape[1]) + .5) * CELL, self.y0 + (np.arange(self.clear.shape[0]) + .5) * CELL; r = np.ptp(self.points(i), 0)[:2].max() / 2 + W + CLOSE; a, b = self.cell(x, y)
        near = [(np.hypot(X[None] - c[0], Y[:, None] - c[1]) < .95) for c in after] + [np.hypot(X[None] - x, Y[:, None] - y) < 2.5]
        def left(p):
            F = self.clear > W + CLOSE
            if p is not None: F &= np.hypot(X[None] - p[0], Y[:, None] - p[1]) > r
            L, _ = label(F); w = L[max(0, a - 12):a + 13, max(0, b - 12):b + 13]; here = np.unique(w[w > 0]); G = np.isin(L, here[np.argsort(-np.bincount(L.ravel())[here])][:1]) if len(here) else np.zeros_like(F); return np.array([(G & k).sum() for k in near])
        now = left(None); bad = [p[2] < .3 and bool((left(p) < .75 * now - 10).any()) for p in P]; self.grid(); return [p for p, k in zip(P, bad) if not k] + [p for p, k in zip(P, bad) if k]

    def set_aside(self, item, names, deep):
        """Takes these things out of the way, each to a free level place near by; one for which there is none stays in the other hand. None, or why not; what doesn't come goes into `stuck`."""
        for i in names:
            if self.aside.count(i) > 1 or i not in self.items: self.stuck.add(i); return f"{i} is in the way again"
            here = self.points(i).mean(0); after = [self.points(k).mean(0) for k in self.after if k != i]; ok = lambda p, far: all(math.dist(p[:2], c[:2]) > (.25 if p[2] > .3 else far) for c in after) and not self.behind(p); P = [p for _, p in self.stages(i, here, 40) if ok(p, 1.1)]; P = self.out_of_the_way(i, P, after)
            if i in self.lies: aside = np.ptp(self.points(i), 0)[:2].max() / 2 + W + SPARE; beside = lambda p: p[2] > .3 or np.linalg.norm(self.lane - p[:2], axis=1).min() > aside; P = [p for p in P if beside(p)] + [p for _, p in self.stages(i, self.at()[:2], 60, {self.room(*self.at()[:2])}) if beside(p)]      # beside its way, on this side of the door too
            self.aside.append(i); r = self.pick(i, clear=deep - 1)
            for _ in range(2):      # it may itself be in or behind what is shut
                if r["ok"] or not r.get("open_first") or any(self.held(s) for s in ARMS) or not self.open(r["open_first"][0])["ok"]: break
                r = self.pick(i, clear=deep - 1)
            if not r["ok"]: self.aside.remove(i); self.stuck.add(i); return f"{i} is in the way, and: {r['reason']}"
            s = r["hand"]
            if self.stow(s): continue
            for k in (0, 8, 16):
                if P[k:k + 8] and self.held(s) and self.place(np.array(P[k:k + 8]), s)["ok"]: break
            if self.pair and i not in self.alone and self.m.body_subtreemass[self.body(i)] < MOST:      # before both arms it is in the way in a narrow room: down again, and with one, which carries it closer
                self.goal["lift"] = self.reach("left")[0] - .12; self.rates["lift"] = .06
                t = self.d.time
                while not self.stands(i) and self.d.time - t < 3: self.step()
                self.goal["lift"] = float(self.d.ctrl[self.act["lift"]]); self.rates["lift"] = LIFT["speed"]; self.let_both(); self.back(.15); self.tuck(); self.alone.add(i); r = self.pick(i, clear=deep - 1)
                if not r["ok"]: self.aside.remove(i); self.stuck.add(i); return f"{i} is in the way, and: {r['reason']}"
                s = r["hand"]
                for k in (0, 8, 16):
                    if P[k:k + 8] and self.held(s) and self.place(np.array(P[k:k + 8]), s)["ok"]: break
            if self.held(s) and (np.ptp(self.points(i), 0).max() > .4 or self.m.body_subtreemass[self.body(i)] > 1.5):      # with something big in one hand the other gets nowhere: down with it near by
                Q = [p for _, p in self.stages(i, self.d.xpos[self.base], 60) if ok(p, .8)]; Q = self.out_of_the_way(i, Q, after)
                for k in (0, 10, 20):
                    if Q[k:k + 10] and self.held(s) and self.place(np.array(Q[k:k + 10]), s)["ok"]: break
                if self.held(s): self.stuck.add(i); self.let_both() if self.pair else self.let(s); self.back(.15); self.tuck(); return f"there is no place for {i}"
            if all(self.held(k) for k in ARMS): self.let(s); self.back(.15); self.tuck(); return f"there is no place for {i}"
        return None

    # --- both hands ---------------------------------------------------------------------------------------------------

    def two(self, item):
        """two_round() again and again, till one is found."""
        for k in range(10):
            n = 0
            for c in self.two_round(item, k): n += 1; yield c
            if n > 2 or self.shut_out is None: return

    def two_round(self, item, seed, most=60000):
        """Where to stand and how to hold both arms to take an item from two sides of its middle of mass, the lift at one height for both: dicts like those of stances(), with q, ready, P, R, off, via, wide, how and kind for each arm."""
        self.shut_out = None; H = self.takes(item, share=.5); more = self.takes(item, True if not seed else seed + 1, share=.5)
        if H is None and more is None: return
        H = more if H is None else H if more is None else {k: np.concatenate([H[k], more[k]]) for k in H}; P, R = H["P"], H["R"]; into = np.where(np.isin(H["grip"], OVER)[:, None], -R[:, :, 2], R[:, :, 0]); m = self.d.subtree_com[self.body(item)] if item not in self.soft else self.points(item).mean(0); kg = float(self.m.body_subtreemass[self.body(item)]) + sum(float(self.m.body_mass[b]) for b in self.riders(item) - set(self.family(item))); fam = self.family(item); rng = np.random.default_rng(self.luck * 100 + seed)
        D = (P[:, None] - P[None])[..., :2]; h = np.hypot(D[..., 0], D[..., 1]) + 1e-9; t = ((m[:2] - P[None, :, :2]) * D).sum(2) / h ** 2; off = np.abs(D[..., 0] * (m[1] - P[None, :, 1]) - D[..., 1] * (m[0] - P[None, :, 0])) / h; f = np.stack([D[..., 1], -D[..., 0]], 2) / h[..., None]      # left minus right; f: forward, across it
        ok = (h > .24) & (h < 1.15) & (np.abs(t - .5) < .22) & (off < .12) & (np.einsum("ik,ijk->ij", into[:, :2], f) > -.35) & (np.einsum("jk,ijk->ij", into[:, :2], f) > -.35); I, J = np.where(ok)
        if not len(I): return
        self.shut_out = 0; c = H["cost"][I] + H["cost"][J] + 3 * off[I, J] + np.abs(t[I, J] - .5) + .7 * np.abs(P[I, 2] - P[J, 2]) + .4 * (H["how"][I] != H["how"][J]) + .5 * rng.random(len(I)); k = np.argsort(c)[:4000]; k = np.tile(k, max(1, most // len(k))); I, J, c = I[k], J[k], c[k]; N = len(I); F = f[I, J]; mid = (P[I, :2] + P[J, :2]) / 2
        a = np.arctan2(F[:, 1], F[:, 0]) + rng.uniform(-.5, .5, N) * (rng.random(N) < .7); a = self.turn_of(a) * 2 * math.pi / TURNS; far = rng.uniform(.22, .85 + .25 * (seed > 0), N); cs, sn = np.cos(a), np.sin(a); side = rng.uniform(-.12, .12, N) * (1 + (seed > 0)); B = np.stack([mid[:, 0] - far * cs - side * sn, mid[:, 1] - far * sn + side * cs, a], 1); self.grid(); go = self.reach_of_floor(); dock = np.full(N, np.nan); on = np.ones(N, bool)
        for b in np.arange(0, .85, .05): x, y = B[:, 0] - b * cs, B[:, 1] - b * sn; on &= self.look_up(self.may, x, y, a); dock[on & np.isnan(dock) & self.look_up(go, x, y, a)] = b
        k = ~np.isnan(dock); I, J, c, B, dock = (v[k] for v in (I, J, c, B, dock))
        if not len(I): return
        lo, hi = self.span["left"][:, 0]; zs = (P[I, 2] + P[J, 2]) / 2; lift = np.clip(zs - self.foot - self.root["left"][2] + rng.uniform(-.45, .65, len(I)), lo, hi - .1); cs, sn = np.cos(B[:, 2]), np.sin(B[:, 2]); M = np.zeros((len(I), 3, 3)); M[:, 0, 0] = M[:, 1, 1] = cs; M[:, 0, 1] = sn; M[:, 1, 0] = -sn; M[:, 2, 2] = 1; o = np.c_[B[:, :2], np.full(len(I), .002)]; good = np.ones(len(I), bool); Q, Q2 = {}, {}
        for s, n in (("left", I), ("right", J)):
            u, a1 = self.ik(s, np.einsum("nij,nj->ni", M, P[n] - o), M @ R[n], lift, H["grip"][n]); v, a2 = self.ik(s, np.einsum("nij,nj->ni", M, P[n] + H["off"][n] - o), M @ R[n], lift, H["grip"][n]); fit = a1 & a2 & (np.abs(u - v)[:, :, 1:].max(2) < 1.7); e = np.where(fit, np.abs(u[:, :, 4:]).sum(2), 99.); b = e.argmin(1); good &= fit.any(1); Q[s], Q2[s] = u[np.arange(len(n)), b], v[np.arange(len(n)), b]; c = c + .05 * e.min(1)
        w = np.where(good)[0]; w = w[np.argsort(c[w] + .15 * np.hypot(*(B[w, :2] - self.at()[:2]).T) + .2 * dock[w])][:6000]; self.shut_out = len(w)
        if not len(w): return
        low, h_, full, still = self.field(P.mean(0), ())
        for s, n in (("left", I), ("right", J)):
            for F, q, links in ((full, Q, ("upper", "fore", "wrist")), (full, Q2, ("hand", "palm", "fore", "wrist"))):
                if len(w): w = w[self.has_room(s, q[s][w], B[w], links, H["grip"][n[w]], F, low, h_)]
        used = collections.Counter(); self.checks = 0; self.block = collections.Counter(); weigh, self.weigh = self.weigh, 0.
        try:
            for k in w:
                n = dict(left=int(I[k]), right=int(J[k])); key = n["left"], n["right"]
                if used[key] > 2 or used["all"] > 500: continue
                used[key] += 1; used["all"] += 1; base = tuple(B[k]); ok = True
                for s in ARMS: self.kind[s] = int(H["grip"][n[s]])
                r = self.hands["right"]; wide = H["wide"][n["right"]]
                for q in (Q2, Q):
                    also = {**dict(zip(self.adr["right"][1:].tolist(), q["right"][k][1:])), **dict(zip(r.q.tolist(), r.joints(2 * wide, self.kind["right"])))}; ok = ok and self.free_at("left", q["left"][k], base, fam if q is Q and any(H["how"][n[s]] for s in ARMS) else (), H["wide"][n["left"]], also=also)
                    if not ok: break
                if ok and not (all(bears(self.pm, self.d2, s, kg / 2, P[n[s]], True) < .95 for s in ARMS) and steady(self.pm, self.d2, kg, m) > .03): ok = False; self.hits = {"its weight"}
                if not ok: self.block.update(self.hits); continue
                self.weigh = weigh; yield dict(base=base, dock=float(dock[k]), lift=float(lift[k]), kind=dict(self.kind), q={s: Q[s][k] for s in ARMS}, ready={s: Q2[s][k] for s in ARMS}, **{v: {s: H[v][n[s]] for s in ARMS} for v in ("P", "R", "off", "via", "wide", "how")}); self.weigh = 0.
        finally: self.weigh = weigh

    def reach_both(self, to, steps=8, slow=.5, until=None):
        """Both hands along straight lines at once, the lift standing still: to: {arm: (p, R)}; until: {arm: when it is there already}."""
        a = {s: self.hand(s)[0] for s in to}; done = set(); aim = {s: np.zeros(3) for s in to}
        for t in [*np.linspace(0, 1, steps + 1)[1:], 1, 1, 1]:
            secs = .05
            for s, (p, R) in to.items():
                if s in done: continue
                if t == 1: aim[s] = np.clip(aim[s] + (p - self.hand(s)[0]) * (np.linalg.norm(p - self.hand(s)[0]) < .04), -.05, .05)
                seed = self.reach(s); x, y, b = self.at(); o = self.d.qpos[self.free:self.free + 3]; M = self.d.xmat[self.base].reshape(3, 3); Q, ok = self.ik(s, ((a[s] + (np.asarray(p) - a[s]) * t + aim[s] - o) @ M)[None], (M.T @ R)[None], seed[:1]); Q = Q[0][ok[0]]
                if not len(Q): return False
                q = Q[np.abs(Q - seed)[:, 1:].max(1).argmin()]
                if np.abs(q - seed)[1:].max() > .9: return False
                secs = max(secs, np.abs(q - seed)[1:].max() / 1.4 / slow)
                for j, v, u in zip(JOINTS, q[1:], seed[1:]): self.goal[f"{s}-{j}"] = v; self.rates[f"{s}-{j}"] = max(abs(v - u) / secs, 1e-3)
            self.settle(secs + 1.5); done |= {s for s in to if until and s in until and until[s]()}
            if len(done) == len(to): break
        return all(s in done or np.linalg.norm(p - self.hand(s)[0]) < .025 for s, (p, _) in to.items())

    def let_both(self, off=None):
        """Both hands let go, and go back the way they came."""
        self.pair = None; self.heavy = False; h = {s: self.hand(s) for s in ARMS}
        for s in ARMS: self.pinch(s); self.holding[s] = None; self.hands[s].press = 0.; self.hands[s].goal = min(2 * OPEN, self.fingers(s) + .04) if not self.kind[s] else self.hands[s].goal
        self.settle(1.5); self.reach_both({s: (h[s][0] + (off[s] if off else -.12 * self.into(s)), h[s][1]) for s in ARMS}, 5)

    def pick_both(self, item):
        """Takes an item with both hands and lifts it."""
        kg = float(self.m.body_subtreemass[self.body(item)]); why = "no two sides of it that both hands get at"; self.tuck(); self.weigh = kg; tries = 0
        for c in self.two(item):
            tries += 1
            if tries > 6: break
            x, y, a = c["base"]; d = c["dock"]; self.goal["lift"] = min(c["lift"], TRAVEL); self.rates["lift"] = LIFT["speed"]; r = self.stand(c["base"], d); fam = self.family(item)
            if not r["ok"]: why = "on the way: " + r["reason"]; self.back(.1); self.tuck(); continue
            ready = True
            for s in sorted(ARMS, key=lambda s: -np.abs(c["ready"][s][1])):      # one after the other: folded, the hands have no room for both rods
                if ready: self.kind[s] = c["kind"][s]; self.grip(s, 2 * c["wide"][s]); ready = self.move(s, c["ready"][s], wide=c["wide"][s])
            if not ready: why = "no free way for both arms to it"; self.tuck(); self.back(max(d, .1)); self.tuck(); continue
            P, R, off, via, how = (c[k] for k in ("P", "R", "off", "via", "how"))
            if any(v.any() for v in via.values()): self.reach_both({s: (P[s] + via[s], R[s]) for s in ARMS})
            meets = {s: (lambda s=s: self.seal(s, item)) if how[s] == 2 else (lambda s=s: any(self.near_hand[s][u] and v in fam for g in self.d.contact.geom[:self.d.ncon] for u, v in (self.m.geom_bodyid[g], self.m.geom_bodyid[g][::-1]))) for s in ARMS if how[s]}; there = self.reach_both({s: (P[s] + (.012 if how[s] else 0) * R[s][:, 0], R[s]) for s in ARMS}, 12, .4, meets)
            if any(not f() for f in meets.values()) or not there: why = "the hands don't get hold of it"; self.let_both(off); self.back(max(d, .15)); self.tuck(); continue
            for s in ARMS:
                if how[s] == 0: self.grip(s, 0, float(np.clip(9.8 * kg / 2 * 2., 15, jaws.FORCE["jaw"])))
                if how[s]: self.pinch(s, item)
            self.ride[item] = self.riders(item); self.holding = dict.fromkeys(ARMS, item); self.pair = item; self.heavy = True; M = self.d.xmat[self.body(item)].reshape(3, 3).copy(); self.lain[item] = M, math.atan2(M[1, 0], M[0, 0]); self.run(.6); z = self.points(item).mean(0)[2]; self.goal["lift"] = min(self.reach("left")[0] + .14, float(self.span["left"][1, 0])); self.rates["lift"] = .06; self.settle(8); self.rates["lift"] = LIFT["speed"]
            if not all(self.held(s) for s in ARMS) or self.points(item).mean(0)[2] - z < .07:
                why = "it slipped out of both hands while lifting"; self.goal["lift"] = c["lift"]; self.rates["lift"] = .08; self.settle(6); self.let_both(off); self.back(max(d, .15)); self.tuck(); continue
            q = self.reach("left"); x, y, a = self.at(); far = max(d, .2)
            if all(self.free_at("left", q, (x - b * math.cos(a), y - b * math.sin(a), a)) for b in np.arange(.05, far + .01, .05)): self.back(far)
            if all(self.held(s) for s in ARMS): return dict(ok=True, reason=None, hand="left", both=True, **self.where())
            why = "it slipped out of both hands"; self.let_both(); self.tuck()
        return dict(ok=False, reason=why, in_the_way=[i for i, _ in self.block.most_common(5)], tried=tries, **self.where())

    def place_both(self, target, yaw=None):
        """Sets down what both hands hold: the arms stay as they are, the base brings it over its place and the lift lowers it."""
        i = self.pair; S, _ = self.goals(target, i); O = self.points(i); foot = np.r_[(O[:, :2].min(0) + O[:, :2].max(0)) / 2, O[:, 2].min()]; x, y, a = self.at(); q = self.reach("left"); M = self.d.xmat[self.body(i)]; own = math.atan2(M[3], M[0]); self.grid(); go = self.reach_of_floor(); C = []
        if not len(S): return dict(ok=False, reason="no free level place on it big enough")
        for k, p in enumerate(S):
            for t in (np.arange(TURNS) * 2 * math.pi / TURNS if yaw is None else np.atleast_1d(yaw) - own):
                b = spin(t)[:2, :2] @ (np.array([x, y]) - foot[:2]) + p[:2]; h = turned(a + t); lift = q[0] + p[2] + .012 - foot[2]
                if not self.span["left"][0, 0] <= lift <= self.span["left"][1, 0] - .08: continue
                for d in np.arange(0, .85, .05):
                    u, v = b[0] - d * math.cos(h), b[1] - d * math.sin(h)
                    if not self.look_up(self.may, u, v, h): break
                    if self.look_up(go, u, v, h): C.append((.05 * k + .1 * math.dist(b, (x, y)) + .3 * d + .05 * abs(turned(t)), len(C), (*b, h), d, lift, p)); break
        why = "no free floor from which both arms reach it"
        for _, _, base, d, lift, p in sorted(C, key=lambda c: c[:2])[:60]:
            up = np.r_[lift + .07, q[1:]]; back = (base[0] - d * math.cos(base[2]), base[1] - d * math.sin(base[2]), base[2])
            if not all(self.free_at("left", np.r_[l, q[1:]], b, rub={self.body(target)} if isinstance(target, str) else ()) for l, b in ((lift + .07, back), (lift + .07, base), (lift + .004, base))): self.block.update(self.hits); continue
            self.goal["lift"] = max(lift + .07, min(q[0], TRAVEL)); self.rates["lift"] = .12; self.settle(8); r = self.stand(base, d)
            if not r["ok"]: why = "on the way: " + r["reason"]; continue
            self.goal["lift"] = lift + .02; self.settle(6); self.rates["lift"] = .03; self.goal["lift"] = lift - .03; t = self.d.time
            while not self.stands(i) and self.d.time - t < 4: self.step()
            self.goal["lift"] = float(self.d.ctrl[self.act["lift"]]); met = self.stands(i); self.rates["lift"] = LIFT["speed"]; self.run(.2); self.let_both(); self.back(max(.15, d)); self.tuck(); self.run(.5); O = self.points(i); off = np.r_[(O[:, :2].min(0) + O[:, :2].max(0)) / 2, O[:, 2].min()] - p; ok = met and np.hypot(*off[:2]) < .08 and abs(off[2]) < .03
            return dict(ok=bool(ok), reason=None if ok else "it didn't stay where it was set down", put=i, spot=rnd(p, 2), **self.where())
        return dict(ok=False, reason=why, in_the_way=[i for i, _ in self.block.most_common(5)], **self.where())

    def ways(self, item, H, arms, but=()):
        """Of the places to stand and hold it those to which the arm has a free way."""
        fam = self.family(item); self.lost = 0
        for c in self.stances(H, arms, but, by=(set() if self.gentle else self.light - fam) | (fam if item in self.soft else set()), rounds=1 if self.behind(item) else 4):
            s, n = c["s"], c["n"]; self.kind[s] = c["kind"]; x, y, a = c["base"]; d = c["dock"] if c["early"] else 0; path = self.plan(s, np.r_[min(c["q"][0], TRAVEL), self.rest[s]], c["ready"], (x - d * math.cos(a), y - d * math.sin(a), a), fam if H["how"][n] == 1 else (), 5000, wide=H["wide"][n])
            if path: yield c
            else:
                self.lost += 1; self.block.update(self.hits)
                if self.lost > 5: return

    def from_tray(self, item, H, arms):
        """How to take it from the robot's own tray, where the robot stands."""
        fam = self.family(item); at = self.at()
        for n in np.argsort(H["cost"])[:200]:
            for s in arms:
                self.kind[s] = int(H["grip"][n]); P, R = H["P"][n], H["R"][n]; w = H["wide"][n]; q = next((q for q in self.solves(s, P, R) if self.free_at(s, q, None, fam, w)), None); r = q is not None and next((r for r in self.solves(s, P + H["off"][n], R, seed=q) if self.free_at(s, r, None, fam if H["how"][n] == 1 else (), w)), None)
                if q is not None and r is not None and self.plan(s, np.r_[min(q[0], TRAVEL), self.rest[s]], r, None, (), 5000, wide=w): return dict(base=at, dock=0., s=s, q=q, ready=r, n=int(n), early=False, kind=self.kind[s])

    def goes(self, item, H, J, c):
        """Whether, held as in c, it can be put there: a place to stand from which arm and item touch nothing."""
        n = c["n"]; self.load = (c["s"], item, H["P"][n], H["R"][n]); J = {k: v[J["n"] == n] for k, v in J.items()}; go = next(self.stances(dict(J, n=np.arange(len(J["n"]))), (c["s"],), self.family(item), rounds=2), None); self.load = None; return go and dict(go, yaw=J["yaw"][go["n"]])

    def both(self, item, H, to, yaw, arms):
        """Of the ways to hold an item those with which a hand has room where it is and where it is to go, and the places there; or None."""
        fam = self.family(item); J = self.puts(item, H, to, yaw)
        if J is None: return None
        keep = sorted(self.roomy(J, arms, fam) & self.roomy(dict(H, n=np.arange(len(H["P"]))), arms, ()))
        if not keep: return None
        J = {k: v[np.isin(J["n"], keep)] for k, v in J.items()}; J["n"] = np.searchsorted(keep, J["n"]); return {k: v[keep] for k, v in H.items()}, J

    def take(self, item, c, p, R, off, wide, how, via):
        """One try: there, in, hold, out again. None, or why not."""
        s, dock, (x, y, a) = c["s"], c["dock"], c["base"]; self.kind[s] = c["kind"]; fam = self.family(item); near = fam if how in (1, 3) else (); self.goal["lift"] = min(c["q"][0], TRAVEL); self.rates["lift"] = LIFT["speed"]
        r = self.drive(x - dock * math.cos(a), y - dock * math.sin(a), a) if c["early"] else self.stand(c["base"], dock)
        if not r["ok"]: self.back(.1); return "on the way: " + r["reason"]
        self.settle(6); self.kind[s] = c["kind"]; self.grip(s, 2 * wide)
        def out(why, back=True):
            self.let(s, 2 * wide)
            if back: self.straight(s, p + via, R, 2) if via.any() else None; self.straight(s, p + off, R, 3)
            if dock: self.back(dock)
            self.tuck(); return why
        if c["early"]:
            if not self.move(s, c["ready"], near, wide=wide): return out("no free way for the arm to it", False)
            r = self.creep(x, y, a)
            if not r["ok"]: return out("on the way: " + r["reason"], False)
        else:
            ready = next((q for q in self.solves(s, p + off, R, seed=c["ready"]) if self.free_at(s, q, None, near, wide)), None)
            if ready is None or not self.move(s, ready, near, wide=wide): return out("no free way for the arm to it", False)
        self.trim(s, p + off, R); on = (lambda: any(self.name[a].startswith(s) and b in fam or self.name[b].startswith(s) and a in fam for a, b in self.m.geom_bodyid[self.d.contact.geom[:self.d.ncon]])) if how == 1 else (lambda: self.seal(s, item)) if how == 2 else None
        if how == 3:      # coax(): via is how far it is to slide
            touch = lambda: any(self.name[a].startswith(s) and b in fam or self.name[b].startswith(s) and a in fam for a, b in self.m.geom_bodyid[self.d.contact.geom[:self.d.ncon]]); w = -off - .12 * np.array([*R[:2, 0], min(R[2, 0], 0)]); w = w / np.linalg.norm(w)
            if self.straight(s, p, R) and self.straight(s, p + .015 * w, R, 10, .4, touch) and touch(): h = self.hand(s)[0] + .006 * w; self.straight(s, h, R, 2, .4); self.straight(s, h + via, R, 12, .5); self.straight(s, self.hand(s)[0] - .02 * w, R, 2)
            via = 0 * via; return out("slid")
        spot = self.d.xpos[self.body(item)].copy()
        if via.any(): self.straight(s, p + via, R)
        there = self.straight(s, p + (0 if not how else .012) * R[:, 0], R, 6 if not how else 14, .5, on)
        if not how and not there and np.linalg.norm(p - self.hand(s)[0]) > .025: return out("the hand can't go straight in" + (": it touches " + ", ".join(sorted(self.touched())) if self.touched() else ""))
        if how == 1 and not on(): self.grip(s, 0, 0)      # thin cloth goes in between the jaws and touches neither
        if how == 1 and not on(): self.grip(s, 2 * wide); self.straight(s, p + .035 * R[:, 0], R, 8, .4, on); on() or self.grip(s, 0, 0)
        if how and not on(): return out("the jaws don't touch it" if how == 1 else "the cup finds no flat side to seal on")
        kg = float(self.m.body_subtreemass[self.body(item)]); force = np.clip(9.8 * kg * (1.2 + np.linalg.norm(self.d.subtree_com[self.body(item)] - p) / .04), 12, jaws.FORCE["jaw"])      # by its weight, and by how far out it is held
        if how < 2: self.grip(s, 0, force if how == 0 else 0)
        if how: self.pinch(s, item)
        elif not self.has(s, item): return out("the jaws closed on nothing")
        M = self.d.xmat[self.body(item)].reshape(3, 3).copy(); self.lain[item] = M, math.atan2(M[1, 0], M[0, 0]); self.ride[item] = self.riders(item); self.holding[s] = item; self.heavy = kg > 2.5 or any(i and self.m.body_subtreemass[self.body(i)] > 2.5 for i in self.holding.values()); self.run(.5); look = lambda: (self.points(item).mean(0), self.hand(s)[0]); lay, h0 = look(); self.away(s, R, off)
        if not self.held(s): return out("it slipped out while lifting", False)
        x, y, a = self.at(); q = self.reach(s); far = max(dock, .2)      # back with it as it is, if that sweeps nothing along; else it is drawn in first
        if all(self.free_at(s, q, (x - b * math.cos(a), y - b * math.sin(a), a)) for b in np.arange(.05, far + .01, .05)): self.back(far)
        elif not self.leave(s):
            if np.linalg.norm(self.hand(s)[0] - p) < .015: self.back(.05); return out("held, but there is no free way out with it", False)
            self.carry(s); self.back(far)
        self.tuck(); still = lambda far, up: self.held(s) and (now := look()[0], at := self.d.xpos[self.body(item)]) and min(np.linalg.norm(now - lay), np.linalg.norm(at - spot)) < far and min(now[2] - lay[2], at[2] - spot[2]) < up; short = lambda: still(.35, .06)      # by its middle and by its own origin: a cloth that swings round the hand moves the one and not the other
        if short() and np.linalg.norm(look()[0] - lay) > .1: self.leave(s)      # out of its place but still before it: on with it
        h, _ = self.hand(s)
        if self.held(s) and h[2] - p[2] < .05 and np.linalg.norm(h - p) < .35: return out("held, but there is no free way out with it", False)
        if self.held(s) and np.linalg.norm((now := look()[0]) - lay) < .4 and now[2] - lay[2] < .08: self.back(.25)      # well clear of where it was
        if self.held(s) and (now := look()[0])[2] - lay[2] < .08 and np.linalg.norm(now - lay) < .4 and self.free_at(s, (q := self.reach(s)) + np.r_[.09, 0 * q[1:]]): self.goal["lift"] = q[0] + .09; self.settle(3)      # no floor behind it: up with it
        if short(): self.leave(s)
        if short(): self.carry(s); self.back(.25); short() and self.leave(s)      # drawn in to its body, and off with it
        if still(.33, .055): return out("held, but there is no free way out with it", False)
        leans = lambda: item not in self.soft and any(u in fam and not self.mine[v] and v not in fam and v not in self.ride[item] for g in self.d.contact.geom[:self.d.ncon] for u, v in (self.m.geom_bodyid[g], self.m.geom_bodyid[g][::-1])) and (now := look()[0])[2] - lay[2] < .05 and np.linalg.norm(now - lay) < .4
        if self.held(s) and leans():      # it came along, but still lies or leans on something: clear of that too
            self.leave(s); self.settle(2)
            if self.held(s) and leans(): return out("held, but there is no free way out with it", False)
        now, h1 = look()      # what its camera sees: the thing must have come along with the hand
        if self.held(s) and np.linalg.norm(now - lay) < .2: return out("held, but there is no free way out with it", False)      # it backed off by 20 cm or more: what still is where it was hangs on something
        if self.held(s) and (np.linalg.norm(now - lay) < .2 and now[2] - lay[2] < .06 or np.linalg.norm(now - h1) > np.linalg.norm(lay - h0) + .1): return out("it slid out of the hand", False)
        if not self.held(s): return "it slipped out"
        for b in fam: g = slice(self.m.body_geomadr[b], self.m.body_geomadr[b] + self.m.body_geomnum[b]); self.m.geom_conaffinity[g] |= 4 * (self.m.geom_contype[g] > 0); self.m.body_conaffinity[b] |= 4; self.tells[5][b] |= 4      # cloth passes through doors and drawers in free.xml, as clothes in a shut closet do; from now on a drawer has to carry it
        return None

    def away(self, s, R, off):
        """What was just taken, out from among its neighbours: up, a little up and back out, towards the robot, or the way the hand came, whichever is free."""
        fam = self.family(self.holding[s]); on = {b for g in self.d.contact.geom[:self.d.ncon] for a, b in (self.m.geom_bodyid[g], self.m.geom_bodyid[g][::-1]) if a in fam}; h, _ = self.hand(s); x = self.into(s); f = self.hand(s)[1][:, 0]; f = unit(f * (1, 1, 0)) if np.hypot(*f[:2]) > .5 else f; best = []; b = self.at(); y = np.r_[unit(np.array(b[:2]) - h[:2]), 0]
        for way, push in [(w, k) for k in (set(), self.light, *([set(range(self.m.nbody))] if self.holding[s] in self.soft else [])) for w in ([(0, 0, .1)], [(0, 0, .02), -.2 * x + (0, 0, .02)], [-.2 * x], [(0, 0, .04), -.12 * x + (0, 0, .06)], [(0, 0, .03), .25 * y + (0, 0, .03)], [off * .5, off], [-.32 * f], [-.2 * f], [(0, 0, .015), -.25 * f + (0, 0, .015)], [(0, 0, .05)], [(0, 0, .02)])]:
            q = self.reach(s); path = []; last = np.zeros(3)
            for v in map(np.array, way):
                n = max(1, round(np.linalg.norm(v - last) / .025))
                for k in range(1, n + 1):
                    t = self.solve(s, h + last + (v - last) * k / n, R, seed=q, tries=0)
                    if t is None or np.abs(t - q)[1:7].max() > .9 or not self.free_at(s, t, by=push & self.light, rub=on | push): break
                    path.append(t); q = t
                else: last = v; continue
                break
            else: best = path; break
            if len(path) > len(best): best = path
        else:
            if self.holding[s] not in self.soft and self.tilt_out(s): return
        for q in best: self.send(s, q, .5)

    def tilt_out(self, s, most=2500):
        """What is held, out over a rim and under what is above it, as a bottle comes out of a fridge's door: towards the robot, up and tilting, on the shortest way that touches nothing. Whether there is one."""
        h, R = self.hand(s); i = self.holding[s]; O = self.points(i); low = np.r_[(O.min(0)[:2] + O.max(0)[:2]) / 2, O[:, 2].min()]; fam = self.family(i); G = self.m.geom_bodyid[self.d.contact.geom[:self.d.ncon]].reshape(-1, 2); on = {int(v) for A in (G, G[:, ::-1]) for u, v in A if u in fam}; up = np.array([0, 0, 1.]); D = .015, .01, math.radians(7.5)
        for a in sorted(np.arange(8) * math.pi / 4, key=lambda a: -math.cos(a - math.atan2(*(np.array(self.at()[:2]) - low[:2])[::-1])))[:3]:
            y = np.array([math.cos(a), math.sin(a), 0]); z = np.cross(up, y); seen = {(0, 0, 0): (None, self.reach(s))}; heap = [(0., 0, (0, 0, 0))]; tried = 0
            while heap and tried < most // 3:
                _, g, k = heapq.heappop(heap)
                if k[0] * D[0] >= .15:
                    way = []
                    while k: way.append(seen[k][1]); k = seen[k][0]
                    for q in way[::-1][1:]: self.send(s, q, .4)
                    return self.held(s)
                for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 0), (1, 1, 1), (0, 1, 1), (1, -1, 0), (0, 0, -1), (-1, 0, 0), (0, -1, 0), (1, 0, -1), (-1, 0, 1)):
                    w = tuple(np.add(k, v).tolist())
                    if w in seen or not -3 <= w[0] <= 12 or not -1 <= w[1] <= 14 or not -4 <= w[2] <= 12: continue
                    tried += 1; t = w[2] * D[2]; T = np.outer(up, up) * math.cos(t) + np.outer(y, y) * math.cos(t) + np.outer(z, z) + (np.outer(y, up) - np.outer(up, y)) * math.sin(t); q = self.solve(s, low + T @ (h - low) + w[0] * D[0] * y + w[1] * D[1] * up, T @ R, seed=seen[k][1], tries=0)
                    if q is None or np.abs(q - seen[k][1])[1:7].max() > .6 or not self.free_at(s, q, by=set() if self.gentle else self.light, rub=on if np.abs(w).sum() < 4 else ()): continue
                    seen[w] = k, q; heapq.heappush(heap, (g + 1 + 2 * max(0, 10 - w[0]), g + 1, w))
        return False

    def leave(self, s, far=.25, most=1500):
        """Away with what it holds, the arm as it is: the base slides and the lift rises or sinks on the shortest way that touches nothing until it is `far` off. Whether there is one."""
        q = self.reach(s); x, y, a = self.at(); c, n = math.cos(a), math.sin(a); fam = self.family(self.holding[s]) if self.holding[s] else {b for b in range(self.m.nbody) if self.name[b].startswith(s)}; G = self.m.geom_bodyid[self.d.contact.geom[:self.d.ncon]].reshape(-1, 2); on = {int(v) for A in (G, G[:, ::-1]) for u, v in A if u in fam}; lo, hi = self.span[s][:, 0]; self.grid(); self.reach_of_floor(); D, Z = .05, .04; floor = {b for b in range(self.m.nbody) if self.name[b].startswith(("floor", "dining-floor"))}; stood = bool(on & floor); on |= floor if stood else set()      # what stood on the floor may slide on it
        where = lambda k: (x + D * (k[0] * c - k[1] * n), y + D * (k[0] * n + k[1] * c), a)
        for push in (set(), self.light, *([set(range(self.m.nbody))] if self.holding[s] in self.soft else [])):      # what is soft may rub along anything on its way out
            seen = {(0, 0, 0): None}; heap = [(0., 0, (0, 0, 0))]; tried = 0
            while heap and tried < most:
                _, g, k = heapq.heappop(heap)
                if math.hypot(*k[:2]) * D >= far:
                    way = []
                    while k: way.append(k); k = seen[k]
                    way = way[::-1]; way = [w for i, w in enumerate(way[1:], 1) if i == len(way) - 1 or tuple(np.subtract(way[i + 1], w)) != tuple(np.subtract(w, way[i - 1]))]
                    for w in way:
                        self.goal["lift"] = q[0] + Z * w[2]; self.rates["lift"] = .12; caught = not self.settle(4)
                        if caught or not self.creep(*where(w))["ok"] and math.hypot(*self.lean()) > .1: self.goal["lift"] = q[0]; self.settle(3); self.rates["lift"] = LIFT["speed"]; return False      # it hangs on something: down again before the robot tips
                    self.rates["lift"] = LIFT["speed"]; return True
                for v in ((-1, 0, 0), (0, 0, 1), (0, 1, 0), (0, -1, 0), (0, 0, -1), (1, 0, 0)):
                    w = tuple(np.add(k, v).tolist())
                    if w in seen or abs(w[0]) > 12 or abs(w[1]) > 12 or not lo <= q[0] + Z * w[2] <= hi or w[2] > 12 or stood and w[2] < 0: continue
                    tried += 1; b = where(w)
                    if (w[:2] != (0, 0) and not self.look_up(self.may, *map(np.float64, b))) or not self.free_at(s, np.r_[q[0] + Z * w[2], q[1:]], b, by=push & self.light, rub=(on | push) if np.abs(w).sum() < 3 else floor | push if stood else push): continue
                    seen[w] = k; heapq.heappush(heap, (g + 1 + max(0, far / D - math.hypot(*w[:2])), g + 1, w))
        return False

    def no_reach(self, item):
        """Why no hand gets to an item, in words that say what to do about it."""
        if b := self.shut_off(item): return dict(reason="shut on the way there: " + ", ".join(b) + "; open it first", open_first=b)
        if self.lies: return dict(reason="lying in the way there: " + ", ".join(self.lies), in_the_way=self.lies)
        if b := self.behind(item): return dict(reason="behind or in what is shut: " + ", ".join(b) + "; open it first", open_first=b)
        P = self.points(item); lo, hi = P.min(0), P.max(0); c = self.near_end(item); far, mine = self.floors(c); arm = LONG + .25 + np.hypot(*self.root["left"][:2]); top = self.foot + self.root["left"][2] + self.span["left"][1, 0] + .75 * LONG
        if (far < arm).any() and not (far[mine] < arm).any():
            wide = [i for i, v in self.doors(False).items() if v > .1]; big = self.big_shut(); free = lambda D: (lambda f, m: (f[m] < arm - .03).any())(*self.floors(c, {b for i in D + big for b in self.family(i)}))
            if wide and free(wide): d = next(([i] for i in wide if free([i])), wide); self.grid(); return dict(reason="it stands open in the way there: " + ", ".join(d) + "; close it first", close_first=d)
            self.grid()
        if not (far[mine] < arm).any(): return dict(reason=f"no way there that is {200 * (W + SPARE):.0f} cm wide" if (far < arm).any() else f"the nearest floor it can stand on is {far.min():.2f} m from it and the arm reaches {arm:.2f} m")
        if lo[2] > top: return dict(reason=f"too high: it stands at {lo[2]:.2f} m and the hand gets to about {top:.1f} m")
        return dict(reason="the arm can't get to it without touching something", in_the_way=[i for i, _ in self.block.most_common(5)])

    def near_end(self, item):
        """The middle of a thing; of a long one a place a hand's breadth in from its end that is nearest to where the robot gets."""
        O = self.points(item, 7); c = (O.min(0) + O.max(0)) / 2
        if np.ptp(O, 0)[:2].max() < .5: return c
        self.grid(); X = self.middles(self.reach_of_floor().any(0)); n = O[np.argmin([np.linalg.norm(X - o[:2], axis=1).min() for o in O])] if len(X) else c; return n + (c - n) * min(1, .08 / max(np.linalg.norm(c - n), 1e-6))

    def floors(self, c, without=()):
        """How far every free cell of the floor is from a point, and which of them it can drive to."""
        self.grid(without); go = self.reach_of_floor().any(0); self.open_floor = self.roomy_floor.any(0) | go; I = np.argwhere(self.open_floor); return np.linalg.norm(self.middles(self.open_floor) - c[:2], axis=1), go[I[:, 0], I[:, 1]]

    def in_sight(self, c, but=()):
        """From which cells of open_floor no wall and no big shut door stands before a point; over a low one an arm gets."""
        X = self.middles(self.open_floor); ok = np.ones(len(X), bool); n = np.where(np.linalg.norm(X - c[:2], axis=1) < 1.6)[0]; t = np.linspace(.03, .97, 48)[:, None, None]; Q = c[:2] + (X[n] - c[:2]) * t
        for i in [*(k for k, v in self.items.items() if v["kind"] == "wall"), *(k for k in self.big_shut() if k not in but)]:
            b = self.body(i); w, d, h = self.items[i]["size"]; o = self.d.xpos[b]; R = self.d.xmat[b].reshape(3, 3)
            if c[2] + .3 < o[2] + h and o[2] < c[2] + (.5 if self.items[i]["kind"] == "slidingpanel" else 0): u = (Q - o[:2]) @ R[:2, :2]; ok[n[((np.abs(u[..., 0]) < w / 2) & (np.abs(u[..., 1]) < d / 2)).any(0)]] = False
        return ok

    def shut_off(self, item, less=0.):
        """The shut doors on the way to the nearest floor from which an item is reached, if it can't get to any without opening one. less: how much nearer than an arm's length it has to be."""
        self.lies = []; c = self.near_end(item); far, mine = self.floors(c); arm = LONG + .25 - less + np.hypot(*self.root["left"][:2])
        if (mine & (far < arm - .03) & self.in_sight(c)).any(): return []
        big = self.big_shut(); gone = {b for i in big for b in self.family(i)}
        for more in (set(), {b for i in self.on_floors() for b in self.riders(i) | self.family(i)}):
            far2, mine2 = self.floors(c, gone | more); near = np.where(mine2 & (far2 < arm + .05) & self.in_sight(c, big))[0]
            if len(near): break
        if not len(near): self.grid(); return []
        x = self.middles(self.open_floor)[near[far2[near].argmin()]]; r = self.no_way(*x)
        if r.get("open_first"): return r["open_first"]
        if r.get("lies"): self.lies = [i for i in r["lies"] if i != item]; return []
        self.floors(c); n = np.linalg.norm(self.middles(self.open_floor) - x, axis=1).argmin(); return [i for i in big if not self.in_sight(c, [k for k in big if k != i])[n]]      # it can stand there, but its arm can't go through

    def big_shut(self): return [i for i in self.doors() if self.items[i]["kind"] in ("flushdoor", "glassdoor", "slidingpanel", "slab", "lockleaf", "paneleaf", "fifthleaf", "fifthglassleaf") and self.items[i]["size"][2] > 1.7]

    def open(self, item, how_far=1.):
        """Opens a door, drawer or sliding leaf by its handle, so far (0 to 1); what has no handle this hand can hold is moved by the simulator, and by_hand says so."""
        return self.swing(item, how_far)

    def close(self, item): return self.swing(item, 0.)

    def swing(self, item, to, but=()):
        """To so far open (0 to 1): by its handle, again from another place if need be, and what is left by the simulator. but: doors not to be swung out of its way."""
        m = self.m; J = self.doors(False)
        if f := self.fallen(): return f
        if item not in J: return dict(ok=False, reason="this doesn't open" if item in self.items else "no item has this id; use find", behind=self.behind(item) if item in self.items else [])
        if b := self.behind(item): return dict(ok=False, reason="behind what is shut: " + ", ".join(b) + "; open it first", open_first=b, **self.where())
        self.tuck(); stands = self.was_open(item); to = 1 - to if stands else to; far = lambda q: round(1 - q if stands else q, 2); j = m.joint(item).id; adr, end = m.jnt_qposadr[j], float(np.clip(to, 0, 1)) * m.jnt_range[j][1]; full = m.jnt_range[j][1]; fam = self.family(item); at = lambda: float(self.d.qpos[adr]); start = at(); why = ""; near = lambda: abs(at() - end) < (.3 if end else .1) * full
        def pose(site, v):      # the handle when the door is at v, or its free edge with the shut jaws hooked behind it
            ax, o = self.d.xaxis[j], self.d.xanchor[j]; p, R = self.edge(item, ax, o, *site) if isinstance(site, tuple) else (self.d.site_xpos[site], self.d.site_xmat[site].reshape(3, 3))
            if m.jnt_type[j] == 2: return p + ax * (v - at()), R
            T = np.empty(9); Q = np.empty(4); mujoco.mju_axisAngle2Quat(Q, ax, v - at()); mujoco.mju_quat2Mat(T, Q); T = T.reshape(3, 3); return o + T @ (p - o), T @ R
        if abs(start - end) < .08 * full: return dict(ok=True, reason=None, already=True, open=far(start / full), **self.where())
        part = self.inside(item, j, end) if abs(end) > abs(start) else None; self.look = blank = 0
        for _ in range(7):
            if near(): break      # open enough: going back for the rest, the hand dragged a door half shut again
            self.tuck(); r = dict(ok=False, reason="")
            if m.jnt_type[j] == 3 and end > at() > .12 * full: r = self.pull(item, j, end, pose, fam, part, True); self.tuck()
            if not r["ok"] and not near(): r = self.pull(item, j, end, pose, fam, part)
            if not r["ok"]:
                why = r["reason"]; other = next((i for i, _ in self.block.most_common(3) if i in J and i != item and i not in but), None) if why.startswith("the arm can't follow") else None
                if other:      # another door stands in the way of this one: that one first, the other way round
                    but = (*but, item, other); k = m.joint(other).id; v = float(self.d.qpos[m.jnt_qposadr[k]]) / m.jnt_range[k][1]; r = self.swing(other, float((v < .5) != self.was_open(other)), but)
                    if r["ok"]: self.block.clear(); part = self.inside(item, j, end) if abs(end) > abs(start) else None; continue
                if why.startswith("no free floor") or why.startswith("the arm can't follow") and blank > 1: break      # what failed is tried again from where it stands now and by other places, but where nothing was found to try only twice
                self.look += 1; blank += why.startswith("the arm can't follow")
        self.tuck(); hand = abs(at() - start) / abs(end - start); by_hand = near()
        if f := self.fallen(): return f
        if not by_hand:
            was = at(); r = self.assist(j, end, adr, item, part); self.helped += [item] * bool(abs(at() - was) > .02 * full)      # every door the simulator ever moved, whatever for
            why = "; ".join(x for x in (why, r) if x)
        self.tuck(); done = bool(near()); return dict(ok=done, reason=None if done and by_hand else why, by_hand=True if by_hand else f"the first {100 * hand:.0f}%" if hand > .1 else False, open=far(at() / full), **self.where())

    def before(self, s, p, T, q, base=None, by=()): return next((x for x in self.solves(s, p - .09 * T[:, 0], T, base, seed=q) if self.free_at(s, x, base, (), BAR, by)), None)      # the arm 9 cm short of a handle, or None

    def inside(self, item, j, end):
        """The part of the floor before what a door shuts, if the leaf cuts it off once it stands at `end`, and that out of its swing: each (TURNS, rows, columns). Else None."""
        m, d = self.m, self.d; adr = m.jnt_qposadr[j]; now = float(d.qpos[adr])
        if m.jnt_type[j] == 2 or self.items[item]["size"][2] > 1.7: return None
        o = d.xanchor[j][:2].copy(); P = self.points(item)[:, :2]; far = np.linalg.norm(P - o, axis=1).max() + .01; self.grid(); before = self.reach_of_floor().any(0); y0, x0 = np.mgrid[:before.shape[0], :before.shape[1]]; X = np.stack([self.x0 + (x0 + .5) * CELL, self.y0 + (y0 + .5) * CELL], 2)
        try: d.qpos[adr] = 0; mujoco.mj_kinematics(m, d); mid = self.points(item).mean(0)[:2]; d.qpos[adr] = end; mujoco.mj_kinematics(m, d); self.grid(); F = self.spots_free(CLOSE).copy()
        finally: d.qpos[adr] = now; mujoco.mj_kinematics(m, d); self.grid()
        n = np.array([o[1] - mid[1], mid[0] - o[0]]) * np.sign(end * d.xaxis[j][2]); front = mid + .45 * n / np.linalg.norm(n); C, _ = label(F.any(0), np.ones((3, 3))); q = np.linalg.norm(X - front, axis=2); q[C == 0] = 9; k = np.unravel_index(q.argmin(), q.shape)
        if q[k] > .4 or not (part := C == C[k])[before].any() or part[self.cell(*self.at()[:2])] or part[before].mean() > .5: return None
        a = np.arange(TURNS)[:, None, None] * 2 * math.pi / TURNS; v = o - X; f, g = v[..., 0] * np.cos(a) + v[..., 1] * np.sin(a), v[..., 1] * np.cos(a) - v[..., 0] * np.sin(a)
        return part & F, part & F & (np.hypot(np.maximum(np.abs(f) - L, 0), np.maximum(np.abs(g) - W, 0)) > far)

    def edge(self, item, ax, o, up, deep):
        """Where the shut jaws lie behind the free edge of a leaf that stands ajar: `up` its middle, `deep` past the edge, pointing to the hinge."""
        d = self.d; g = max(self.geoms(item), key=lambda g: np.prod(self.half(g)) / self.half(g).min()); A, c, h = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], self.half(g); k = int(np.argmin(h)); n = A[:, k] * -np.sign(A[:, k] @ np.cross(ax, c - o)); t = o - c; t = unit(t - ax * (t @ ax) - n * (t @ n)); z = np.array([0, 0, 1.]); return c - t * (np.abs(A.T @ t) @ h - deep) + n * (h[k] + .015) + up * z, np.stack([t, z, np.cross(t, z)], 1)

    def pull(self, item, j, end, pose, fam, part=None, hook=False):
        """One hold on a handle and as far as the arm follows it. part: as inside() gives it; hook: not by its handle, but with the shut jaws behind its free edge."""
        if part is not None: part = part[0]
        m = self.m; adr = m.jnt_qposadr[j]; now = float(self.d.qpos[adr]); slide = m.jnt_type[j] == 2; sites = [k for k in range(m.nsite) if m.site(k).name.startswith(item + "-handle") and m.site_bodyid[k] == self.body(item)]; BAR_ = 0. if hook else BAR
        if hook: z = float(self.points(item)[:, 2].mean()); tall = self.items[item]["size"][2]; sites = [(u, e) for u in np.arange(-.4, .41, .1) * tall if .15 < z + u < 1.6 for e in (.07, .035)]
        if not sites: return self.draw(item, j, end, fam, part)
        V = np.linspace(now, end, 2 + int(abs(end - now) / (.05 if slide else .12)))[1:]; self.grid(); self.reach_of_floor(); here = self.at(); F, k0 = self.leaving(CLOSE); mine = self.joined(F, k0); mine = mine if part is None else mine & part; C = []; o, leaf = self.d.xanchor[j][:2], self.points(item).mean(0)[:2] - self.d.xanchor[j][:2]; self.block = collections.Counter(); rng = np.random.default_rng(self.look)
        I = np.argwhere(mine); X = np.stack([self.x0 + (I[:, 2] + .5) * CELL, self.y0 + (I[:, 1] + .5) * CELL], 1); B = np.c_[X, I[:, 0] * 2 * math.pi / TURNS]      # the base pulls any way: it may stand beside the handle as well as before it
        for k in sites:
            p, R = pose(k, now); near = np.hypot(*(X - p[:2]).T); Bk = B[(near > .3) & (near < LONG + .4)]; Bk = Bk[rng.permutation(len(Bk))[:3000]]; wrong = (not slide and end > now) & ((Bk[:, :2] - o) @ leaf < .05)      # not on the hinge's side: the open leaf would stand between it and what is inside
            if not len(Bk): continue
            c, z, N = np.cos(Bk[:, 2]), np.sin(Bk[:, 2]), len(Bk); M = np.zeros((N, 3, 3)); M[:, 0, 0] = M[:, 1, 1] = c; M[:, 0, 1] = z; M[:, 1, 0] = -z; M[:, 2, 2] = 1; P = np.einsum("nij,nj->ni", M, p - np.c_[Bk[:, :2], np.full(N, .002)])
            for tilt in (0, .5, -.5, 1., -1.):
                for flip, kind in ((1, 0), (-1, 0)):
                    T = R @ np.array([[math.cos(tilt), -math.sin(tilt), 0], [math.sin(tilt), math.cos(tilt), 0], [0, 0, 1.]]) @ np.diag([1., flip, flip])
                    for s in ARMS:
                        if self.holding[s]: continue
                        _, ok = self.ik(s, P, M @ T, rng.uniform(*self.span[s][:, 0], N), kind); cost = .3 * abs(tilt) + .1 * np.hypot(*(Bk[:, :2] - here[:2]).T) + .5 * np.abs(np.hypot(P[:, 0] - self.root[s][0], P[:, 1] - self.root[s][1]) - .4) + .7 * wrong + .3 * rng.random(N)
                        for n in np.where(ok.any(1))[0][np.argsort(cost[ok.any(1)])[:25]]: C.append((cost[n], len(C), tuple(Bk[n]), s, k, T, R, kind))
        if not C: return dict(ok=False, reason="no free floor before its handle")
        best = (0,); by = fam; C = sorted(C, key=lambda c: c[:2])[:150]
        for (_, _, base, s, k, T, R0, kind), walk in [(c, w) for w in ((False,) if slide else (False, True)) for c in C[:40 if w else 150]]:
            if walk and best[0] >= .85 * len(V): break
            self.kind[s] = kind; p, _ = pose(k, now); q = next((q for q in self.solves(s, p, T, base, tries=4) if self.free_at(s, q, base, (), BAR_, by)), None)
            if q is None: self.block.update(self.hits); continue
            got = [(q, T, base)]; v0 = now
            for v in V:
                p, R = pose(k, v)
                if slide:
                    o = (p - pose(k, now)[0])[:2]; b = (base[0] + o[0], base[1] + o[1], base[2])
                    if not self.room(*b[:2]) or not self.free_at(s, q, b, (), None, by, {adr: v}): break
                    got.append((q, T, base)); continue
                old = got[-1]; nxt = None; a = old[2]
                for give in (0, .15, -.15, .3, -.3):      # the hand may turn about the bar
                    U = spin(give) @ old[1]; lean = math.acos(np.clip(U[:, 0] @ R[:, 0], -1, 1))
                    if lean > 1.25: continue
                    n = self.solve(s, p, U, a, seed=old[0], tries=0)
                    if n is not None and np.abs(n - old[0])[1:7].max() < .8 and self.free_at(s, n, a, (), None, by, {adr: v}): nxt = (n, U, a); break
                if nxt is None and walk and (w := self.walk_on(s, a, old[0], (pose(k, v0)[0], old[1]), (p, spin(0) @ old[1]), None, by, {adr: v0}, {adr: v}, part)): nxt = (w[1], old[1], w[0])
                if nxt is None: break
                got.append(nxt); v0 = v
            if len(got) - 1 > best[0] and (near := self.before(s, pose(k, now)[0], T, q, base, by)) is not None and self.plan(s, np.r_[q[0], self.rest[s]], near, base, (), 3000, wide=BAR_, by=by): best = (len(got) - 1, base, s, k, got, kind)
            if best[0] >= len(V): break
        if best[0] < max(1, (.25 if slide or hook or now > .12 * end else .14) * len(V)): return dict(ok=False, reason="the arm can't follow its handle from any free floor" + (" (in the way: " + ", ".join(i for i, _ in self.block.most_common(4)) + ")" if self.block else ""))
        n, base, s, k, got, self.kind[best[2]] = best; q, T, _ = got[0]; self.goal["lift"] = q[0]; self.settle(25); r = self.drive(*base)
        if not r["ok"]: return dict(ok=False, reason="on the way: " + r["reason"])
        p, _ = pose(k, now); before = p - .09 * T[:, 0]; self.grip(s, 2 * BAR_); ready = self.before(s, p, T, q, None, by)
        if ready is None or not self.move(s, ready, wide=BAR_, by=by): return dict(ok=False, reason="no free way for the arm to its handle")
        if not self.straight(s, p, T) and np.linalg.norm(p - self.hand(s)[0]) > .028: return dict(ok=False, reason="the hand can't get round its handle")      # on a knob the fingertips meet the door first
        if not hook: self.grip(s, 0, 60.)
        if not hook and self.fingers(s) < .003: self.straight(s, before, T, 3); return dict(ok=False, reason="the fingers closed on nothing")
        base0 = np.array(self.at())
        for v, (q, U, a) in zip(V[:n], got[1:]):
            if not slide and math.dist(a[:2], self.at()[:2]) + abs(turned(a[2] - self.at()[2])) > .05 and not self.walk(s, a): break
            P, R = pose(k, v + .06 * hook)      # what only pushes goes a little ahead of the leaf
            if slide:
                to = base0[:2] + (P - pose(k, now)[0])[:2]; t = self.d.time
                while np.hypot(*(e := to - np.array(self.at()[:2]))) > .01 and self.d.time - t < 3: v_ = e * min(3, .2 / np.hypot(*e)); c, z = math.cos(self.at()[2]), math.sin(self.at()[2]); self.step(c * v_[0] + z * v_[1], np.clip(3 * turned(base0[2] - self.at()[2]), -.5, .5), c * v_[1] - z * v_[0])
            else:
                x = next((x for give in (0, .15, -.15, .3, -.3, .45, -.45) if (x := self.solve(s, P, spin(give) @ U, seed=self.reach(s), tries=0)) is not None and np.abs(x - self.reach(s))[1:7].max() < 1), None)
                if x is None: break
                self.send(s, x, .8)
            if not hook and self.fingers(s) < .003 or abs(float(self.d.qpos[adr]) - v) > (.08 if slide else .35): break
        self.stop(); self.run(.2); self.grip(s, 2 * BAR_); h, H = self.hand(s); self.straight(s, h - .1 * H[:, 0], H, 5); self.back(.12); return dict(ok=bool((float(self.d.qpos[adr]) - now) * np.sign(end - now) > .1 * m.jnt_range[j][1]), reason="it slipped off the handle")

    def walk_on(self, s, a, q, then, now, wide, by, before, after, part=None):
        """Where to go from a, close by, so that the hand can stay as it was (`then`) on the way and get to `now` there: (base, joints) or None. before, after: how the door stands; part: the floor to stay on, where the open leaf won't shut it out."""
        for d, k, w in sorted(itertools.product((.08, .16, .26), range(8), (0, .35, -.35)), key=lambda x: x[0] + .1 * abs(x[2])) + [(0, 0, .35), (0, 0, -.35)]:
            b = (a[0] + d * math.cos(k * math.pi / 4), a[1] + d * math.sin(k * math.pi / 4), a[2] + w)
            if not self.look_up(self.may if part is None else self.may & part, *map(np.float64, b)): continue
            m = self.solve(s, *then, b, seed=q, tries=0)
            if m is None or np.abs(m - q)[1:7].max() > 1.2 or not self.free_at(s, m, b, (), wide, by, before): continue
            n = self.solve(s, *now, b, seed=m, tries=0)
            if n is not None and np.abs(n - m)[1:7].max() < .8 and self.free_at(s, n, b, (), wide, by, after): return b, n

    def walk(self, s, to):
        """The base goes to a place close by while the hand stays where it is, on what it holds."""
        h, H = self.hand(s); t = self.d.time; k = 0; names = ["lift"] + [f"{s}-{j}" for j in JOINTS]; ok = True
        while self.d.time - t < 5:
            x, y, a = self.at(); e = np.array([to[0] - x, to[1] - y]); w = turned(to[2] - a); far = np.hypot(*e)
            if far < .015 and abs(w) < .03: break
            if k % 15 == 0:
                q = self.solve(s, h, H, seed=self.reach(s), tries=0)
                if q is None or np.abs(q - self.reach(s))[1:7].max() > .8: ok = False; break
                for n, v in zip(names, q): self.goal[n] = v; self.rates[n] = LIFT["speed"] if n == "lift" else 1.2
            k += 1; v = e * min(2.5, .12 / max(far, 1e-6)); c, z = math.cos(a), math.sin(a); self.step(c * v[0] + z * v[1], np.clip(2 * w, -.35, .35), c * v[1] - z * v[0])
        self.stop(); return ok

    def draw(self, item, j, end, fam, part=None):
        """A door or drawer without a handle by the cup on its front, as far as the arm follows it, or for a drawer the base. The hand turns with the leaf, as the cup does."""
        m, d = self.m, self.d; adr = m.jnt_qposadr[j]; now = float(d.qpos[adr]); slide = m.jnt_type[j] == 2; ax, o = d.xaxis[j].copy(), d.xanchor[j].copy(); b = self.body(item); area = lambda g: (lambda R, h: max((np.prod(h) / h[k] for k in range(3) if not slide or abs(R[:, k] @ ax) > .9), default=0) if not slide or h.min() > .02 or abs(R[:, np.argmin(h)] @ ax) > .3 or abs(R[2, np.argmin(h)]) > .7 else np.prod(h) / h.min())(d.geom_xmat[g].reshape(3, 3), self.half(g)); L = [g for g in self.geoms(item) if area(g) > .8 * max(map(area, self.geoms(item)))]; to = ax if slide else np.cross(ax, d.geom_xpos[L[0]] - o); g = max(L, key=lambda g: d.geom_xpos[g] @ to + np.abs(d.geom_xmat[g].reshape(3, 3).T @ to) @ self.half(g)); A, c, h = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g].copy(), self.half(g)      # a thin sheet beside the way it slides is a pane, but a level one is the drawer's floor
        opens = ax if slide else np.cross(ax, c - o); pane = slide and abs(A[:, np.argmin(h)] @ ax) < .3; k = int(np.argmin(h)) if not slide or pane else int(np.argmax(np.abs(A.T @ ax))); n = A[:, k] * (np.sign(A[:, k] @ opens) if not pane else 1); u, v = (A[:, x] * h[x] for x in range(3) if x != k)      # n: the way its front looks
        out = []; add = lambda how, p, x, y, cost: out.append((how, p, np.stack([x, y, np.cross(x, y)], 1), cost + .6 * (not big), big))
        for n, a in itertools.product((n, -n) if pane or not slide and abs(now) > .3 else (n,), np.linspace(-.9, .9, 7)):      # one that stands ajar by its inner side too, and a pane that slides by either
            for e in np.linspace(-.8, .8, 7):
                p = c + n * h[k] + a * u + e * v + .002 * n; lever = 0 if slide else np.linalg.norm(np.cross(ax, p - o)) / self.items[item]["size"][0]
                if not slide and (lever < .55 or min(np.linalg.norm(u) * (1 - abs(a)), np.linalg.norm(v) * (1 - abs(e))) < CUP["small"] + .001) or slide and min(np.linalg.norm(u) * (1 - abs(a)), np.linalg.norm(v) * (1 - abs(e))) < CUP["small"] or p[2] > 1.8: continue
                big = min(np.linalg.norm(u) * (1 - abs(a)), np.linalg.norm(v) * (1 - abs(e))) > HOLDS[2][0] + .002      # room for the large cup, which holds four times as hard
                for t in np.arange(8) * math.pi / 4: w = math.cos(t) * unit(u) + math.sin(t) * unit(v); add(1, p, -n, w, .5 * (1 - lever)); np.cross(-n, w)[2] > -.3 and add(2, p, -n, w, .5 * (1 - lever) + .05)
        if not out: return dict(ok=False, reason="its front gives the cup no hold")
        grip = np.array([x[0] for x in out]); P = np.array([x[1] for x in out]); R = np.array([x[2] for x in out]); over = np.isin(grip, OVER)[:, None]; via = np.where(over, -.03 * R[:, :, 0], 0); H = dict(how=np.full(len(P), 2), grip=grip, P=P, R=R, wide=np.full(len(P), .02), cost=np.array([x[3] for x in out]), big=np.array([x[4] for x in out]), via=via, off=np.where(over, via + .1 * R[:, :, 2], -.1 * R[:, :, 0])); ok = self.fits(H, set(), False); H = {x: y[ok] for x, y in H.items()}
        V = np.linspace(now, end, 2 + int(abs(end - now) / (.04 if slide else .08)))[1:]; best = (0,); self.block = collections.Counter()
        def turned_to(v): 
            if slide: return np.eye(3), ax * (v - now)
            T = np.empty(9); Q = np.empty(4); mujoco.mju_axisAngle2Quat(Q, ax, v - now); mujoco.mju_quat2Mat(T, Q); T = T.reshape(3, 3); return T, o - T @ o
        C = list(itertools.islice(self.stances(H, part=part), 30)) if len(H["P"]) else []
        for c, walk in [(c, w) for w in ((False,) if slide else (False, True)) for c in C[:12 if w else 30]]:      # first from where it stands, then walking along with the leaf
            if walk and best[0] >= .85 * len(V): break
            s, i, base = c["s"], c["n"], c["base"]; self.kind[s] = c["kind"]; f = np.array([math.cos(base[2]), math.sin(base[2])]); along = ax[:2] @ f if slide else 0; q = c["q"]; got = []; a = base; v0 = now
            for v in V:
                T, t = turned_to(v)
                if abs(along) > .995: a = (base[0] + t[0], base[1] + t[1], base[2]); nxt = q if self.room(*a[:2]) else None
                else: 
                    nxt = self.solve(s, T @ H["P"][i] + t, T @ H["R"][i], a, seed=q, tries=0)
                    if nxt is not None and (np.abs(nxt - q)[1:7].max() > .8 or not self.free_at(s, nxt, a, (), .02, fam, {adr: v})): nxt = None
                    if nxt is None and walk: T0, t0 = turned_to(v0); a, nxt = self.walk_on(s, a, q, (T0 @ H["P"][i] + t0, T0 @ H["R"][i]), (T @ H["P"][i] + t, T @ H["R"][i]), .02, fam, {adr: v0}, {adr: v}, part) or (a, None)
                if nxt is None or slide and (np.abs(nxt - q)[1:7].max() > .8 or not self.free_at(s, nxt, a, (), .02, fam, {adr: v})): self.block.update(self.hits); break
                got.append((nxt, a)); q = nxt; v0 = v
            if len(got) > best[0]: best = (len(got), c, along, got)
            if best[0] == len(V): break
        if best[0] < max(1, .2 * len(V)): return dict(ok=False, reason="the arm can't follow its front from any free floor" + (" (in the way: " + ", ".join(i for i, _ in self.block.most_common(4)) + ")" if self.block else ""))
        n, c, along, got = best; s, i = c["s"], c["n"]; p, R, off, via = (H[x][i] for x in ("P", "R", "off", "via")); self.goal["lift"] = min(c["q"][0], TRAVEL); r = self.stand(c["base"], c["dock"])
        if not r["ok"]: return dict(ok=False, reason="on the way: " + r["reason"])
        self.settle(6); self.kind[s] = c["kind"]; self.grip(s, .04); ready = next((q for q in self.solves(s, p + off, R, seed=c["ready"]) if self.free_at(s, q, None, (), .02)), None)
        if ready is None or not self.move(s, ready): return dict(ok=False, reason="no free way for the arm to its front")
        self.trim(s, p + off, R)
        if via.any(): self.straight(s, p + via, R)
        self.straight(s, p + .012 * R[:, 0], R, 14, .5, lambda: self.seal(s, item) > H["big"][i])
        if not self.seal(s, item): self.let(s); return dict(ok=False, reason="the cup finds no hold on its front")
        self.pinch(s, item); self.ease(s); at0 = self.at(); h0, H0 = self.hand(s); f = np.array([math.cos(at0[2]), math.sin(at0[2])])
        for v, (q, a) in zip(V[:n], got):
            T, t = turned_to(v)
            if not slide and math.dist(a[:2], self.at()[:2]) + abs(turned(a[2] - self.at()[2])) > .05 and not self.walk(s, a): break
            if abs(along) > .995:
                want = t[:2] @ f; t0 = d.time
                while abs(e := want - (np.array(self.at()[:2]) - at0[:2]) @ f) > .01 and d.time - t0 < 3 and self.pinched(s): self.step(np.clip(3 * e, -.15, .15), 0)
            elif (x := self.solve(s, T @ h0 + t, T @ H0, seed=self.reach(s), tries=0)) is None or np.abs(x - self.reach(s))[1:7].max() > 1: break
            else: self.send(s, x, .5)
            if not self.pinched(s): break
        self.stop(); self.run(.1); lost = not self.pinched(s); self.let(s); self.back(.12); return dict(ok=abs(float(d.qpos[adr]) - now) > .1 * m.jnt_range[j][1], reason="the cup came off its front" if lost else "it stuck")

    def assist(self, j, end, adr, item, part=None):
        """The simulator moves the door gently, with the robot near and out of its swing: for what this hand can't hold."""
        m = self.m; o = self.d.xanchor[j]; c = self.points(item).mean(0); wide = 0 if m.jnt_type[j] == 2 else self.items[item]["size"][0] + L + .05; self.grid(); here = self.at(); X = self.middles(self.reach_of_floor().any(0)); q = np.linalg.norm(X - o[:2], axis=1); near = np.linalg.norm(X - c[:2], axis=1) < 1.6; mine = self.d.geom_xpos[self.mine[self.m.geom_bodyid]][:, :2]; out = wide and wide - L + np.linalg.norm(mine - here[:2], axis=1).max() + .05; X = X[near & (q > (out if (near & (q > out)).any() else wide))]      # its folded hands clear too, if there is such a place
        if not wide: P = self.points(item)[:, :2]; u = self.d.xaxis[j][:2]; w = np.array([-u[1], u[0]]); X = X[((X @ u) > (P @ u).max() + max(0, end - float(self.d.qpos[adr])) + L) | ((X @ w) > (P @ w).max() + L) | ((X @ w) < (P @ w).min() - L)]      # out of a drawer's way
        if not len(X) and np.linalg.norm(c[:2] - here[:2]) > 1.6: return "no floor within 1.6 m of it, clear of its swing, that can be reached"
        if part is not None and (part[1] & self.may).any(): I = np.argwhere(part[1] & self.may); X = np.stack([self.x0 + (I[:, 2] + .5) * CELL, self.y0 + (I[:, 1] + .5) * CELL], 1); n = np.argmin(np.linalg.norm(X - here[:2], axis=1) + .1 * np.abs(np.sin((I[:, 0] * 2 * math.pi / TURNS - here[2]) / 2))); self.drive(*X[n], I[n, 0] * 2 * math.pi / TURNS)
        elif len(X):
            x, y = X[np.argmin(np.linalg.norm(X - c[:2], axis=1) + .2 * np.linalg.norm(X - here[:2], axis=1))]; r = self.drive(x, y)
            if not r["ok"] and np.linalg.norm(c[:2] - self.at()[:2]) > 1.6: return r["reason"]
        k = m.jnt_dofadr[j]; t = last = self.d.time; best = abs(end - self.d.qpos[adr]); most = 40 if m.jnt_type[j] == 2 else 15; pace = .3 if m.jnt_type[j] == 2 else .9
        while (e := end - self.d.qpos[adr]) and abs(e) > .01 and self.d.time - t < 12 and self.d.time - last < 1.5:
            I = 1 / max(m.dof_invweight0[k], 1e-6); self.d.qfrc_applied[k] = np.clip(20 * I * (np.clip(3 * e, -pace, pace) - self.d.qvel[k]) + .5 * np.sign(e), -most, most); self.step()
            if abs(e) < best - .01: best, last = abs(e), self.d.time
        self.d.qfrc_applied[k] = 0; self.run(.3); return "the simulator moved it" if abs(end - self.d.qpos[adr]) < .1 * m.jnt_range[j][1] else "something stops it: " + ", ".join(self.against(item) or ["?"])

    def against(self, item):
        """What a door or drawer stands against."""
        F = self.family(item); return sorted({self.name[y] for (a, b), z in zip(self.m.geom_bodyid[self.d.contact.geom[:self.d.ncon]], self.d.contact.dist[:self.d.ncon]) for x, y in ((a, b), (b, a)) if x in F and y not in F and z < 0 and self.name[y] != self.items[item].get("on") and not self.mine[y]})

    def turns(self, at, a=0, by=2 * math.pi):
        """Whether it can turn there from a by so much with what it holds without sweeping anything along."""
        s = next((s for s in ARMS if self.held(s)), None); return not s or all(self.free_at(s, self.reach(s), (*at, a + t)) for t in np.arange(1, max(1, round(abs(by) / .25)) + 1) * math.copysign(.25, by))

    def back(self, far):
        """Straight back from what it stood at; forward if less than 0."""
        x, y, _ = self.at(); t = self.d.time; at = self.base_hits()
        while math.hypot(self.at()[0] - x, self.at()[1] - y) < abs(far) and self.d.time - t < 3 and not self.base_hits() - at: self.step(-math.copysign(.2, far))
        self.stop()

    def come_free(self):
        """Off what lies against its base, as what slipped out of a hand does: on the map it would be walled in by it. The shortest straight way, any side, to where it can drive again; if it drags it along, by another side."""
        tried = []
        for _ in range(4):
            self.grid()
            if self.reach_of_floor().sum() > 300: return
            x, y, a = self.at(); by = {b for g in self.d.contact.geom[:self.d.ncon] for u, b in (self.m.geom_bodyid[g], self.m.geom_bodyid[g][::-1]) if self.mine[u] and b in self.loose and not self.mine[b]}; roomy = self.roomy_floor.copy(); self.grid(by); may = self.spots_free(CLOSE); D = np.arange(.03, .61, .03); best = None
            for t in [t for t in np.arange(16) * math.pi / 8 if all(math.cos(t - u) < .5 for u in tried)]:
                X, Y = x + D * math.cos(a + t), y + D * math.sin(a + t); A = np.full(len(D), a); n = int(np.argmin(np.r_[self.look_up(may, X, Y, A), False])); k = np.where(self.look_up(roomy, X, Y, A)[:n])[0]
                if len(k) and (best is None or k[0] < best[0]): best = k[0], t
            self.grid()
            if best is None: return
            tried.append(best[1]); was = self.d.time; hits = self.base_hits()
            while math.hypot(self.at()[0] - x, self.at()[1] - y) < D[best[0]] + .02 and self.d.time - was < 5 and not self.base_hits() - hits: self.step(.2 * math.cos(best[1]), 0., .2 * math.sin(best[1]))
            self.stop()

    def base_hits(self): return {self.name[b] for a, b in [(x, y) for g in self.d.contact.geom[:self.d.ncon] for x, y in (self.m.geom_bodyid[g], self.m.geom_bodyid[g][::-1])] if a == self.base and not self.mine[b] and self.top(b) > .05}

    def spots(self, target, item, near=None):
        """Free level places on an item, big enough for what is held, the middle first."""
        P = self.points(target); lo, hi = P.min(0), P.max(0); O = self.points(item); r = np.ptp(O[:, :2], 0).max() / 2 + .02; fam = self.family(target); out = []; g = np.zeros(1, np.int32); group = np.array([0, 0, 0, 1, 0, 0], np.uint8); mine = self.body(item); high = hi[2] + .35
        def under(x, y):
            z = high
            for _ in range(6):
                f = mujoco.mj_ray(self.m, self.d, np.array([x, y, z]), np.array([0, 0, -1.]), group, 1, -1, g)
                if f < 0: return None, None
                b = self.m.geom_bodyid[g[0]]; z -= f
                if b == mine or self.mine[b]: z -= .001; continue
                return z, b
            return None, None
        for x in np.arange(lo[0] + r, hi[0] - r + .001, .06):
            for y in np.arange(lo[1] + r, hi[1] - r + .001, .06):
                H = [under(x + r * a, y + r * b) for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (.7, .7), (-.7, .7), (.7, -.7), (-.7, -.7))]
                if all(b in fam for _, b in H) and np.ptp([z for z, _ in H]) < .006: out.append((x, y, H[0][0]))
        here = self.at() if near is None else near; return sorted(out, key=lambda s: math.hypot(s[0] - here[0], s[1] - here[1]) + .5 * math.hypot(s[0] - (lo[0] + hi[0]) / 2, s[1] - (lo[1] + hi[1]) / 2))

    def goals(self, to, item):
        """The places meant by `to`, as (n, 3), and whether it is dropped there: a point; or an item, on which they are the free level spots, or over the middle of its opening if it is a bin, a bag or a box deeper than 12 cm, over a waste bin where it is still deepest."""
        if not isinstance(to, str): return np.atleast_2d(np.asarray(to, float)), False
        P = self.points(to); lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2; g = np.zeros(1, np.int32); O = np.sort(np.ptp(self.points(item), 0)[:2]); deep = []
        if self.items[to]["kind"] == "drawer" and self.drops(item): return self.over(to, item), True
        for x, y in ((0, 0), (.3, 0), (-.3, 0), (0, .3), (0, -.3)):
            z = hi[2] + .001; p = np.array([c[0] + x * (hi - lo)[0], c[1] + y * (hi - lo)[1], z]); f = mujoco.mj_ray(self.m, self.d, p, np.array([0, 0, -1.]), np.array([0, 0, 0, 1, 0, 0], np.uint8), 1, -1, g); deep.append(f if f >= 0 else 9)
        if self.items[to]["kind"] == "meshbin" and max(deep) > .05 and (O < np.sort((hi - lo)[:2]) - .01).all():      # with something in it already: to where it is deepest, as far aside as the thing has room
            e = np.ptp(self.points(item), 0)[:2] / 2; most = np.maximum(0, (hi - lo)[:2] * .42 - e); at = np.array(((0, 0), (.3, 0), (-.3, 0), (0, .3), (0, -.3))) * (hi - lo)[:2]; k = np.argsort(-np.round(deep, 2), kind="stable"); return np.array([[*(c[:2] + np.clip(at[j], -most, most)), hi[2] + .01] for j in k if deep[j] > .05]), True
        if .12 < min(deep) and max(deep) < hi[2] - lo[2] + .03 and self.items[to]["kind"] != "drawer" and (O < np.sort((hi - lo)[:2]) - .01).all(): return np.array([[*c[:2], hi[2] + .01]]), True
        return np.array(self.spots(to, item)[:12]).reshape(-1, 3), False

    def drops(self, item):
        """Whether it does it no harm to be let fall into a drawer: what is soft, and what is small and light, a slip of paper or a card."""
        return item in self.soft or self.m.body_subtreemass[self.body(item)] < .15 and max(self.items[item]["size"]) < .25 and min(self.items[item]["size"]) < .04

    def over(self, drawer, item):
        """Where to let go of something over an open drawer, so that it falls in and lies no higher than its rim, or, if it may fall (drops) and there is no such place, may slide in or lie on the others: (n, 3), the likeliest first, its foot just over the rim or over what lies in there already. What is small goes to the sides, so that room is left for what is big."""
        P = self.points(drawer); lo, hi = P.min(0), P.max(0); I = self.points(item); size = np.ptp(I, 0); e = size[:2] / 2; fam = self.family(item); g = np.zeros(1, np.int32); group = np.array([0, 0, 0, 1, 0, 0], np.uint8); C = []; step = .03
        def height(x, y):      # of what is met from half a metre over the rim
            z = hi[2] + .5; f = mujoco.mj_ray(self.m, self.d, np.array([x, y, z]), np.array([0, 0, -1.]), group, 1, -1, g); return z - f if f >= 0 and self.m.geom_bodyid[g[0]] not in fam else -9
        X = np.arange(lo[0] + .02, hi[0] - .01, step); Y = np.arange(lo[1] + .02, hi[1] - .01, step); Z = np.array([[height(x, y) for y in Y] for x in X]); small = e[0] * e[1] * 4 < np.prod((hi - lo)[:2]) / 8; edge = .04 if small else .02
        for x in X[1:-1]:
            for y in Y[1:-1]:
                z = Z[np.ix_(abs(X - x) <= e[0] + .01, abs(Y - y) <= e[1] + .01)]; out = max(0, lo[0] + edge - x + e[0], x + e[0] - hi[0] + edge) + max(0, lo[1] + edge - y + e[1], y + e[1] - hi[1] + edge); high = max(0, z.max() + size[2] - hi[2] - .02)      # how far it would lie over the sides, and stand out
                if out < .01 and lo[2] - .01 < z.min() and high == 0: C.append((x, y, hi[2] + .01, z.max() - lo[2]))
                elif self.drops(item) and lo[2] - .01 < Z[np.argmin(abs(X - x)), np.argmin(abs(Y - y))] < hi[2] + .02 and z.max() < hi[2] + .12: C.append((x, y, max(z.max(), hi[2]) + .01, 9 + 3 * high + 2 * out + z.max() - lo[2]))
        if not C: return np.zeros((0, 3))
        C = np.array(C); C = C[C[:, 3] < 9] if (C[:, 3] < 9).any() else C; C = C[np.argsort(C[:, 3] + (-.1 if small else .1) * np.linalg.norm(C[:, :2] - (lo + hi)[:2] / 2, axis=1))]; out = []
        for c in C:      # all over it: what lies on the bed's edge or before it may hang over a part
            if all(np.linalg.norm(c[:2] - o[:2]) > .11 for o in out): out.append(c[:3])
        return np.array(out[:16])

    def place(self, target, hand=None, yaw=None):
        """Puts down what it holds on an item, lets it fall into one that is a bin, a bag or an open box, or sets it with the middle of its foot at (x, y, z). yaw: the item's own, in the scene, that it may end with (one or some); any if left out."""
        if self.pair: return self.place_both(target, yaw)
        s = hand or next((k for k in ARMS if self.held(k)), None)
        if not s or not self.held(s): return dict(ok=False, reason="nothing is held")
        i = self.holding[s]
        if isinstance(target, str) and target not in self.items: return dict(ok=False, reason="no item has this id; use find")
        if isinstance(target, str) and target in self.doors() and self.items[target]["kind"] == "drawer": return dict(ok=False, reason="shut: " + target + "; open it first", open_first=[target], **self.where())
        S, drop = self.goals(target, i)
        if not len(S): return dict(ok=False, reason="no free level place on it big enough")
        if b := self.behind(S[0]): return dict(ok=False, reason="behind or in what is shut: " + ", ".join(b) + "; open it first", open_first=b, **self.where())
        why = "no free floor from which the arm reaches it"; bad = []; M = lambda: self.d.xmat[self.body(i)].reshape(3, 3); self.block = collections.Counter()
        for tries in range(1, 5):
            self.tuck(); h, R = self.hand(s); level = self.lain[i][0] @ M().T      # it comes down lying as it lay when it was taken, however it has tilted in the hand since
            H = dict(P=h[None], R=R[None], wide=np.full(1, min(self.fingers(s) / 2, OPEN)), how=np.zeros(1, int), cost=np.zeros(1), grip=np.full(1, self.kind[s])); J = self.puts(i, H, S, yaw, level); full = self.full
            if J is None and (d := self.swung()): return dict(ok=False, reason="it swung back over its place: " + ", ".join(d) + "; open it first", open_first=d, **self.where())
            if J is None: return dict(ok=False, reason="something stands there" if full else "there is no room for the hand there, as it holds it", in_the_way=sorted(full), **self.where())
            go = spare = None; lost = 0; across = unit(np.cross((0, 0, 1.), R[:, 0])) if abs(R[2, 0]) < .95 else R[:, 1]
            for askew in (False, True):      # a few degrees askew, or let go a little higher, does it no harm and may be what the hand needs
                if askew:
                    J = None
                    turn = lambda t: (Q := np.empty(4), W := np.empty(9), mujoco.mju_axisAngle2Quat(Q, across, t), mujoco.mju_quat2Mat(W, Q), W.reshape(3, 3))[-1]
                    for t, high, L in [(t, h, level @ turn(t)) for t in (.06, -.06, .12, -.12, 0) for h in (.012, .025)] + [(.2, h, np.eye(3)) for h in (.02, .1, .2) if i in self.soft]:      # what is soft may also be let go as it hangs, from a little higher
                        K = self.puts(i, H, S, yaw, L, high)
                        if K is not None and len(K["P"]): K["cost"] += .15 + 2 * abs(t) + 4 * high; J = {k: np.concatenate([J[k], K[k]]) for k in J} if J else K
                if J is None or not len(J["P"]): continue
                J = {k: v[[all(np.linalg.norm(p - q) + np.linalg.norm(o - u) > .02 for q, u in bad) for p, o in zip(J["P"], J["off"])]] for k, v in J.items()}; J["n"] = np.arange(len(J["P"])); lost = 0
                for c in itertools.chain(() if askew else self.from_there(J, s, self.thought.pop(i, None)), self.stances(J, (s,), rounds=8)):
                    x, y, a = c["base"]; d = c["dock"]
                    if lost < 8 and not self.turns((x - d * math.cos(a), y - d * math.sin(a))): spare = spare or (c, J); lost += 1; continue      # rather where it sweeps nothing along as it turns
                    if self.plan(s, self.reach(s), c["ready"], (x - d * math.cos(a), y - d * math.sin(a), a), most=4000): go = c; break
                    lost += 1; self.block.update(self.hits)
                    if lost > 30: break
                if go is None and spare: c, J = spare; x, y, a = c["base"]; d = c["dock"]; go = c if self.plan(s, self.reach(s), c["ready"], (x - d * math.cos(a), y - d * math.sin(a), a), most=4000) else None
                if go is not None: break
            if go is None: why = "no free way for the arm to it" if lost else why; break
            p, T, up, n = (J[k][go["n"]] for k in ("P", "R", "off", "t")); bad.append((p, up)); r = self.drive(x - d * math.cos(a), y - d * math.sin(a), a)
            if not r["ok"]: why = "on the way: " + r["reason"]; continue
            q = next((q for q in self.solves(s, p + up - d * np.array([math.cos(a), math.sin(a), 0]), T, seed=go["ready"]) if self.free_at(s, q)), None)
            if q is None or not self.move(s, q): why = "no free way for the arm to it"; self.back(.1); continue
            if d and not (r := self.creep(x, y, a))["ok"]: why = "on the way: " + r["reason"]; self.back(d); continue
            self.trim(s, p + up, T)
            if not self.straight(s, p, T, 6) and np.linalg.norm(p - self.hand(s)[0]) > .03: why = "no free way for the arm to it"; self.straight(s, p + up, T, 4); self.back(max(.15, d)); continue
            if not self.held(s): return dict(ok=False, reason="it was lost on the way", **self.where())
            if not drop: self.straight(s, p - (0, 0, .025), T, 12, .3, lambda: self.stands(i))
            met = self.stands(i); self.run(.2); self.let(s, self.fingers(s) + .03); h, H_ = self.hand(s); clear = self.straight(s, h - .1 * self.into(s), H_, 6, .4); self.back(max(.2 if clear else .3, d)); self.tuck(); self.run(.5)
            O = self.points(i)
            if drop: B = self.points(target); inside = bool((B.min(0)[:2] < O.mean(0)[:2]).all() and (O.mean(0)[:2] < B.max(0)[:2]).all() and O[:, 2].min() < B[:, 2].max() - .03); return dict(ok=inside, reason=None if inside else "it fell beside it or lies on its rim", put=i, **self.where())
            fell = i not in self.soft and (M() @ self.lain[i][0].T)[2, 2] < .87 or abs(O[:, 2].min() - S[n][2]) > .03 or np.linalg.norm((O[:, :2].min(0) + O[:, :2].max(0)) / 2 - S[n][:2]) > .08      # what a camera sees: tipped by 30 degrees, on another height, or 8 cm off
            return dict(ok=met and not fell, reason="it fell over, off or rolled away after it was let go" if fell else None if met else "nothing was felt under it when it was let go", put=i, spot=rnd(S[n], 2), **self.where())
        return dict(ok=False, reason=why, tried=tries, in_the_way=[i for i, _ in self.block.most_common(5)], **self.where())

    def stow(self, s):
        """What is held onto the tray, upright as it was taken, beside what is there already: where it stands, or on the nearest floor where its elbow has room. Whether it is on it."""
        i = self.holding[s]
        if self.soft_or_big(i): return False
        self.tuck(); x, y, a = self.at(); h, R = self.hand(s); level = self.lain[i][0] @ self.d.xmat[self.body(i)].reshape(3, 3).T; O = self.points(i) @ level.T; low = np.r_[(O.min(0)[:2] + O.max(0)[:2]) / 2, O[:, 2].min()]; Q, P0, R0 = O - low, level @ h - low, level @ R; home = spin(-a)
        full = [(q.min(0), q.max(0)) for b in self.tray for q in [((self.points(self.name[b]) - (x, y, 0)) @ home.T)[:, :2]]]; slots = []
        for t in np.arange(8) * math.pi / 4:
            q = Q @ spin(t).T; half = np.ptp(q[:, :2], 0) / 2 + .006
            slots += [(u, v, t) for u in np.arange(TRAY["back"] + half[0], TRAY["front"] - half[0] + .001, .03) for v in np.arange(-TRAY["out"] + half[1], TRAY["out"] - half[1] + .001, .03) if all(u + half[0] < l[0] or u - half[0] > g[0] or v + half[1] < l[1] or v - half[1] > g[1] for l, g in full)]
        if not slots: return False
        slots = [slots[k] for k in np.random.default_rng(0).permutation(len(slots))[:150]]; slots.sort(key=lambda g: g[0]); self.grid(); X = np.argwhere(self.reach_of_floor()[::2]) * (2, 1, 1); B = np.c_[self.x0 + (X[:, 2] + .5) * CELL, self.y0 + (X[:, 1] + .5) * CELL, X[:, 0] * 2 * math.pi / TURNS]; roomy = np.minimum(self.clear[X[:, 1], X[:, 2]], .6); far = np.hypot(*(B[:, :2] - (x, y)).T); B = B[np.argsort(far + .05 * np.abs((B[:, 2] - a + math.pi) % (2 * math.pi) - math.pi) - 3 * roomy)]; bases = [(x, y, a)]
        for b in B:
            if len(bases) > 20: break
            if all(math.dist(b[:2], c[:2]) > .15 or abs(turned(b[2] - c[2])) > .7 for c in bases): bases.append(tuple(b))
        z = float(self.d.xpos[self.base][2]) + BASE["high"] + .008
        for bx, by, ba in bases:
            for u, v, t in slots:
                T = spin(ba + t); P = T @ P0 + (bx + u * math.cos(ba) - v * math.sin(ba), by + u * math.sin(ba) + v * math.cos(ba), z); H = T @ R0; base = bx, by, ba; q = next((q for q in self.solves(s, P, H, base, tries=1) if self.free_at(s, q, base)), None)
                r = q is not None and next((r for r in self.solves(s, P + (0, 0, .1), H, base, seed=q, tries=1) if self.free_at(s, r, base)), None)
                if q is None or r is None or not self.plan(s, self.reach(s), r, base, most=3000): continue
                if math.dist((bx, by), (x, y)) > .01 and not self.drive(bx, by, ba)["ok"]: break
                x, y, a = self.at(); g = spin(a - ba); P = g @ (P - (bx, by, 0)) + (x, y, 0); H = g @ H
                if not self.move(s, r): break
                self.trim(s, P + (0, 0, .1), H); self.straight(s, P, H, 8, .5); fam = self.family(i); on = lambda: any({int(self.m.geom_bodyid[k]) for k in g} & fam and {int(self.m.geom_bodyid[k]) for k in g} & (self.tray | {self.base}) for g in self.d.contact.geom[:self.d.ncon])
                if not self.held(s): return False
                self.straight(s, P - (0, 0, .015), H, 6, .3, on); self.run(.2); self.let(s, self.fingers(s) + .03); h, H = self.hand(s); self.straight(s, h - .1 * self.into(s), H, 6, .4); self.tuck(); self.run(.3); self.aboard(); return self.body(i) in self.tray
        return False

    def soft_or_big(self, i): s = np.ptp(self.points(i), 0); return i in self.soft and max(s) > .2 or max(s[:2]) > .3 or s[2] > .27 or self.m.body_subtreemass[self.body(i)] > 3

    def from_there(self, J, s, c):
        """The place to stand that was thought of when it was picked, if from there it can be done as it is held now."""
        if not c: return
        self.grid(); x, y, a = c["base"]; b = (x - c["dock"] * math.cos(a), y - c["dock"] * math.sin(a), a)
        for n in np.argsort(J["cost"])[:60]:
            P, R, o = J["P"][n], J["R"][n], J["off"][n]; q = next((q for q in self.solves(s, P, R, c["base"], seed=c["q"]) if self.free_at(s, q, c["base"])), None); r = q is not None and next((r for r in self.solves(s, P + o, R, c["base"], seed=q) if np.abs(r - q)[1:7].max() < 1.6 and self.free_at(s, r, c["base"]) and self.free_at(s, r, b)), None)
            if q is not None and r is not None and all((m := self.solve(s, P + o * t, R, c["base"], seed=q, tries=0)) is not None and self.free_at(s, m, c["base"]) for t in (.35, .7)): yield dict(c, q=q, ready=r, n=int(n), early=True); return

    def stands(self, item):
        """Whether something carries it from below: a contact that pushes it up."""
        fam = self.family(item); m, d = self.m, self.d
        for c in range(d.ncon):
            a, b = m.geom_bodyid[d.contact.geom[c]]
            if (a in fam) != (b in fam) and not self.mine[b if a in fam else a] and abs(d.contact.frame[c][2]) > .5 and d.contact.dist[c] < 0: return True
        return False

    def move_hand(self, hand, x, y, z, approach=None):
        """The grip of one arm to a point, the base standing still; approach: the way the hand points, as (x, y, z)."""
        _, R = self.hand(hand); a = unit(approach) if approach is not None else R[:, 0]; side = np.cross((0, 0, 1.), a) if abs(a[2]) < .95 else R[:, 1]; side = unit(side - a * (side @ a)); q = self.solve(hand, (x, y, z), np.stack([a, side, np.cross(a, side)], 1), seed=self.reach(hand))
        if q is None: return dict(ok=False, reason="out of reach from here", **self.where())
        clear = self.free_at(hand, q); hits = sorted(self.hits); done = self.move(hand, q); p, _ = self.hand(hand); return dict(ok=bool(done), reason=None if done else "no free way there" if clear else "there it would touch " + ", ".join(hits), hand_at=rnd(p), off_by=round(float(np.linalg.norm(p - (x, y, z))), 3), touching=sorted(self.touched()))

    def set_gripper(self, hand, width):
        """The jaws so far apart, 0 to 0.16 m."""
        w = self.grip(hand, width); self.holding[hand] = self.holding[hand] if w > width + .003 and width < .15 else None; return dict(ok=True, fingers_open=round(w, 3), stopped_by_something=w > width + .003)

    def nudge(self, forward=0., turn=0., lift=0., left=0.):
        """A small move of the base (forward and to its left in m, turn in rad) and the shoulders (m), without looking for a way."""
        self.goal["lift"] = float(np.clip(self.goal["lift"] + lift, *self.span["left"][:, 0])); self.rates["lift"] = LIFT["speed"]; self.settle(25)
        if turn: self.face(self.at()[2] + turn)
        x, y, a = self.at(); t = last = self.d.time; was = self.base_hits(); far = math.hypot(forward, left); gone, best = 0, 0      # what it stands against already doesn't stop it, or it could never back off
        while far > .005 and gone < far and self.d.time - t < 12 and self.d.time - last < 1 and not self.base_hits() - was:
            v = float(np.clip(2 * (far - gone), .06, .3)) / far; self.step(v * forward, 0, v * left); gone = math.dist((x, y), self.at()[:2])
            if gone > best + .005: best, last = gone, self.d.time
        self.stop(); hit = sorted(self.touched(but={b for s in ARMS if self.holding[s] for b in self.family(self.holding[s])})); return dict(ok=not hit, reason="touching " + ", ".join(hit) if hit else None, **self.where())

    # --- looking ------------------------------------------------------------------------------------------------------

    def sight(self):
        """The model with all that is only seen, as things are now: loaded when first looked at."""
        if not hasattr(self, "whole"): self.whole = mujoco.MjModel.from_xml_path(str(self.file)); self.whole.opt.enableflags = 0; self.shows = mujoco.MjData(self.whole)
        self.shows.qpos[:] = self.d.qpos; mujoco.mj_kinematics(self.whole, self.shows); mujoco.mj_comPos(self.whole, self.shows); mujoco.mj_camlight(self.whole, self.shows); return self.whole, self.shows

    def look(self, turn=0.):
        """The picture of its camera, after turning by so much, and which items are in it: how much of the picture each fills."""
        if turn: self.face(self.at()[2] + turn)
        m, d = self.sight()
        if not self.eye: self.eye = mujoco.Renderer(m, 480, 640, max_geom=20000)
        e = self.eye; e.update_scene(d, camera="robot-eyes"); im = Image.fromarray(e.render()); e.enable_segmentation_rendering(); e.update_scene(d, camera="robot-eyes"); g = e.render()[..., 0]; e.disable_segmentation_rendering(); ids, n = np.unique(m.geom_bodyid[g[g >= 0]], return_counts=True); seen = {}
        for b, k in zip(ids, n):
            if not self.mine[b] and self.name[b] in self.items: seen[self.name[b]] = seen.get(self.name[b], 0) + k
        big = [i for i in sorted(seen, key=lambda i: -seen[i]) if seen[i] > 60]; return im, dict(ok=True, **self.where(), visible=[dict(id=i, name=self.items[i]["name"], of_picture=round(seen[i] / 307200, 3), at=rnd(self.points(i).mean(0), 2)) for i in big if not self.items[i].get("fixed") or seen[i] > 3000][:30])

    def watch(self):
        """From behind its shoulder, for a film."""
        m, d = self.sight()
        if not hasattr(self, "cam"): self.big = mujoco.Renderer(m, 480, 854, max_geom=20000); self.cam = mujoco.MjvCamera(); self.cam.distance, self.cam.elevation = 2.4, -35
        x, y, a = self.at(); self.cam.lookat[:] = x + .3 * math.cos(a), y + .3 * math.sin(a), .75; self.cam.azimuth = math.degrees(a) - 25; self.big.update_scene(d, self.cam); return Image.fromarray(self.big.render())

    def truth(self, item): b = self.body(item); return dict(at=rnd(self.d.xpos[b]), upright=round(float(self.d.xmat[b][8]), 2), on=sorted({self.name[y] for g in self.d.contact.geom[:self.d.ncon] for x, y in (self.m.geom_bodyid[g], self.m.geom_bodyid[g][::-1]) if x == b and y != b}))
