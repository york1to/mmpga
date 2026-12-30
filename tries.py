"""How it finds out what works: the world is copied, every copy tries the job another way, and the first that comes out right is what happens.

    with Tries() as t: t.do("put", "bed-bottle-gradient", "desk")

A way is another floor to start from and another seed for the planner. "Right" is checked in the copy: the thing is where it should be, nothing else was knocked over, the robot stands upright.
"""
import collections, math, multiprocessing, os, pickle, signal, tempfile, time
from pathlib import Path

import mujoco, numpy as np

import moves
from robot_tools import ARMS, Robot

START = (1.4, -.55, 0.); STARTS = (None, START, (2.9, -.6, 3.14), (-.5, -.6, 0.))      # None: from where it stands
COUNTS = "ntree_awake", "nv_awake", "nbody_awake", "nparent_awake"      # what pickling MjData leaves out: without them only the robot counts as awake
TELLS = "rates", "goal", "v", "holding", "lain", "load", "pair", "ride", "kind", "sucked", "tray", "mine", "aside", "stuck", "after", "gentle", "chance"
FPS = 10


class Copy(Robot):
    """A robot and its home that write down ten times a second where everything is."""
    film = None
    def __init__(self, *a, **k): self.seen = None; super().__init__(*a, **k)

    def step(self, *a, **k):
        super().step(*a, **k); n = round(1 / FPS / self.m.opt.timestep)
        if self.seen is not None and round(self.d.time / self.m.opt.timestep) % n == 0: self.seen.append(self.d.qpos.astype(np.float32))


def state(r):
    """All that a robot and its world are at this moment."""
    r.known = {}; r.__dict__.pop("outline", None); m = r.m; mujoco.mj_forward(m, r.d)
    return pickle.dumps((r.d, [getattr(r.d, k) for k in COUNTS], [getattr(m, k) for k in ("eq_obj2id", "eq_data", "body_contype", "body_conaffinity", "geom_conaffinity")], getattr(r, "tells", None), {k: getattr(r, k) for k in TELLS}, {s: (h.goal, h.press, h.kind) for s, h in r.hands.items()}))


def enter(r, s):
    """And another robot takes it over."""
    m = r.m; d, n, M, tells, a, hands = pickle.loads(s)
    for k, v in zip(COUNTS, n): setattr(d, k, v)
    for k, v in zip(("eq_obj2id", "eq_data", "body_contype", "body_conaffinity", "geom_conaffinity"), M): getattr(m, k)[:] = v
    mujoco.mj_copyData(r.d, m, d); mujoco.mj_forward(m, r.d); r.copied = None; r.known = {}; r.__dict__.pop("outline", None); r.__dict__.update(a)
    for s_, (g, p, k) in hands.items(): h = r.hands[s_]; h.goal, h.press, h.kind = g, p, k
    if tells: r.tells = tells


def upset(r, was, own):
    """What a move did to other things, and how far they went: what fell, was tipped over, or was pushed further than a brush would."""
    far = r.d.xpos - was[0]; size = np.linalg.norm(far, axis=1); tip = (r.d.xmat[:, 6:] * was[1][:, 6:]).sum(1)
    return {i: round(float(size[b]), 2) for b in r.loose if (i := r.name[b]) not in own and (far[b][2] < -.1 or size[b] > (.04 if r.m.body_subtreemass[b] > 9 else .15 if was[0][b][2] > .3 and i not in r.soft else .5) or i not in r.soft and tip[b] < .87 and abs(far[b][2]) > .01)}


ME = TURN = None
def begin(turn): global ME, TURN; TURN = turn; ME = Copy(at=START)


def attempt(job):
    """One way, in this process's own copy; given up as soon as another came out right, or after three minutes of thought."""
    k, file, turn, first, chance, name, args = job; r = ME; t0 = time.process_time()
    class Late(Exception): pass
    def look(*_):
        if TURN.value != turn or time.process_time() - t0 > 180: raise Late
    if TURN.value != turn: return k, "late", None
    enter(r, Path(file).read_bytes()); r.chance = chance; r.seen = []; r.told = {}; was = r.d.xpos.copy(), r.d.xmat.copy(); signal.signal(signal.SIGPROF, look); signal.setitimer(signal.ITIMER_PROF, .3, .3)
    try:
        why, own = None, set()
        if first: o = r.go_to(first[:2], first[2]); why = None if o["ok"] else o["reason"]
        if not why: why, own = moves.DO[name](r, chance, *args)
        r.tuck(); r.run(.5)
        if not why and math.hypot(*r.lean()) > .08: why = "it doesn't stand straight after"
        if not why and (hit := upset(r, was, own | {*r.aside})): why = f"it knocks {hit}"
        return k, why, None if why else (state(r), np.array(r.seen), r.told)
    except Late: return k, "late", None
    except Exception as e: return k, f"{type(e).__name__}: {e}", None
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        for f in ("puts", "takes", "let", "grip", "two", "pick_both"): r.__dict__.pop(f, None)      # what a move had changed of its tools


class Tries:
    def __init__(self, jobs=None, qpos=None):
        """jobs: how many copies (or JOBS=8 in front of the command), three quarters of the cores if not said; qpos: how the home is, if not as it was scanned."""
        jobs = jobs or int(os.environ.get("JOBS", 0)) or max(1, (os.cpu_count() or 2) * 3 // 4); C = multiprocessing.get_context("spawn"); self.turn = C.Value("i", 0); self.dir = tempfile.TemporaryDirectory(); self.pool = C.Pool(jobs, begin, (self.turn,)); self.r = Copy(at=START); self.seen = []
        if qpos is not None: self.set(qpos)
        self.state = state(self.r); self.jobs = jobs; print(f"{jobs} copies of the home", flush=True)

    def set(self, qpos):
        r, d = self.r, self.r.d
        if hasattr(r, "tells"): r.m.body_contype[:], r.m.body_conaffinity[:] = r.tells[4], r.tells[5]      # near() had left out what is far from where the robot was
        mujoco.mj_resetData(r.m, d); d.qpos[:] = qpos; mujoco.mj_forward(r.m, d)
        for n, i in r.motors: r.goal[n] = d.ctrl[i] = d.qpos[r.q[n]]
        was, r.m.opt.sleep_tolerance = r.m.opt.sleep_tolerance, 1e3; r.run(.03); r.m.opt.sleep_tolerance = was      # what lies still was asleep: some of it would slide off, were it woken
        r.tuck(); r.run(1.)

    def do(self, name, *args, chances=6):
        """True if one of the ways came out right; the world is then as that copy left it."""
        t0 = time.time(); self.turn.value += 1; n = self.turn.value; f = Path(self.dir.name) / str(n); f.write_bytes(self.state); why = collections.Counter(); W = [(first, c) for c in range(chances) for first in STARTS]
        for k, bad, out in self.pool.imap_unordered(attempt, [(k, str(f), n, first, c, name, args) for k, (first, c) in enumerate(W)]):
            if bad is None: self.turn.value += 1; self.state, seen, self.told = out; self.seen.append(seen); enter(self.r, self.state); print(f"  {name} {args[:2]}: the robot took {len(seen) / FPS:.0f} s; way {k + 1} of {len(W)}, found in {time.time() - t0:.0f} s, {sum(why.values())} failed before it", flush=True); return True
            if bad != "late": why[bad[:110]] += 1
        print(f"  {name} {args[:2]}: none of {len(W)} ways, {time.time() - t0:.0f} s; {why.most_common(3)}", flush=True); return False

    def __enter__(self): return self
    def __exit__(self, *_): self.turn.value += 1; self.pool.terminate(); self.dir.cleanup()
