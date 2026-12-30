"""The moves: a plain pick and place, and what that can't do: a pan hung by its eye, the floor gone over with the vacuum, a duvet drawn over a bed. Each is DO[name](robot, chance, ...) -> (what went wrong or None, what may have moved)."""
import collections, math

import mujoco
import numpy as np

turn = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.]])
pose = lambda r, i: (r.d.xpos[r.body(i)].copy(), r.d.xmat[r.body(i)].reshape(3, 3).copy())
EYE = {"frying-pan": (.1985, .049), "saucepan": (.1795, .126)}      # along the handle to where the eye's top bears, and how high the handle's end is over the pan's foot
HANDLE = {"frying-pan": .049, "saucepan": .117}
VAC = "dyson-pencilvac"


def put(r, chance, item, to):
    """A thing taken and set down on another: a piece of furniture, a drawer, a bin."""
    o = r.pick(item, to=to, clear=chance % 2)
    if not o["ok"]: return f"pick: {o['reason']}", {item}
    o = r.place(to, hand=o["hand"]); return None if o["ok"] else f"place: {o['reason']}", {item}


def aimed(r, item, p, R, offs, cost=0):
    """From here on puts() knows one place for this item: its body at p, turned to R, coming in from one of these offs."""
    own = type(r).puts.__get__(r)
    def puts(i, H, to, yaw=None, level=None, high=.012):
        if i != item: return own(i, H, to, yaw, np.eye(3) if level is None else level, high)
        r.full = set(); x, M = pose(r, i); T = R @ M.T; n = len(H["P"]); P = (H["P"] - x) @ T.T + p; Q = np.einsum("ij,njk->nik", T, H["R"]); out = []
        for k, off in enumerate(offs): out.append(dict(P=P, R=Q, off=np.tile(np.asarray(off, float), (n, 1)), via=0 * P, wide=H["wide"], how=H["how"], grip=H["grip"], cost=H["cost"] + .05 * k, n=np.arange(n), t=np.zeros(n, int), yaw=np.zeros(n)))
        J = {k: np.concatenate([o[k] for o in out]) for k in out[0]}; ok = r.fits(J, r.family(i), False); return {k: v[ok] for k, v in J.items()} if ok.any() else None
    r.puts = puts


def bring(r, s, item, p, R, steps=5, slow=.35):
    """The held thing itself to a place: the hand goes where it must for how the thing sits in it now."""
    v, M = pose(r, item); h, H = r.hand(s); T = R @ M.T; return r.straight(s, p + T @ (h - v), T @ H, steps, slow)


def foot(r, item, p, R): x, M = pose(r, item); O = (r.points(item) - x) @ M @ R.T + p; return np.r_[(O[:, :2].min(0) + O[:, :2].max(0)) / 2, O[:, 2].min()]


def grips(r, item, n=6000, seed=0):
    """Ways to take a pan's handle from under it and from the side, as takes() gives them: from above the hand would be in the wall once it hangs."""
    g = np.random.default_rng(seed); x, M = pose(r, item); far, up = EYE[item]; s = g.uniform(far - .125, far - .015, n); f = np.radians(g.uniform(-14, 14, n)); l = g.uniform(-.35, .35, n); X = np.stack([np.sin(l), np.sin(f) * np.cos(l), np.cos(f) * np.cos(l)], 1); Y = np.cross((1., 0, 0), X); Y /= np.linalg.norm(Y, axis=1)[:, None]; Y *= g.choice((-1, 1), n)[:, None]
    low = np.where(s < far - .055, HANDLE[item], up); P = np.stack([s, 0 * s, low], 1) - X * g.uniform(-.004, .016, n)[:, None]; R = M @ np.stack([X, Y, np.cross(X, Y)], 2); return dict(P=x + P @ M.T, R=R, off=-.09 * R[:, :, 0], via=0 * P, wide=np.full(n, .022), how=np.zeros(n, int), grip=np.zeros(n, int), cost=np.abs(s - far + .07) * 3)


def hung(r, item, hook):
    H = r.d.xpos[r.body(hook)]; bears, up = EYE[item]; return H + (0, up + .001, r.items[hook]["size"][2] * .24 + .004 - bears), np.stack([(0, 0, 1.), (-1., 0, 0), (0, -1., 0)], 1)


def hang(r, chance, item, hook, first=None):
    """The pan by its eye on the hook, its handle up and its foot to the room. first: (x, y, z, yaw) where it is set down before, so that a hand gets under its handle."""
    H = r.d.xpos[r.body(hook)].copy(); r.gentle = True
    if first:
        o = r.pick(item, to=np.array(first[:3]), yaw=first[3], clear=0); o = o["ok"] and r.place(np.array(first[:3]), hand=o.get("hand"), yaw=first[3]) or o
        if not o["ok"]: return f"first {item}: {o['reason']}", {item}
        r.tuck(); r.run(.5)
    p, R = hung(r, item, hook); r.pick_both = lambda i: dict(ok=False, reason="it takes one hand to hang it"); r.two = lambda i: None; own = type(r).takes.__get__(r)
    def takes(i, *a, **k):
        if i != item: return own(i, *a, **k)
        W = grips(r, item, seed=chance); x, M = pose(r, item); T = R @ M.T; ok = r.fits(W, r.family(item)); W = {k: v[ok] for k, v in W.items()}
        if not ok.any(): return None
        J = dict(W, P=(W["P"] - x) @ T.T + p, R=np.einsum("ij,njk->nik", T, W["R"]), off=np.tile((0, .04, .045), (ok.sum(), 1))); ok = r.fits(J, r.family(item), False); return {k: v[ok] for k, v in W.items()} if ok.any() else None
    r.takes = takes; aimed(r, item, p, R, [(0, .035, .04), (0, .05, .055), (0, .03, .035)]); at = foot(r, item, p, R)
    o = r.pick(item, to=at, yaw=0., clear=0)
    if not o["ok"]: return f"pick {item}: {o['reason']}", {item}
    let = type(r).let.__get__(r)
    def careful(s, *a):
        if r.holding[s] == item:
            x, M = pose(r, item)
            if np.linalg.norm(x - p) > .004 or np.trace(M.T @ R) < 2.99:
                q = r.hand(s); bring(r, s, item, x + (0, 0, .03), M, 3); bring(r, s, item, p + (0, .035, .04), R, 5); bring(r, s, item, p + (0, .035, .04), R, 2); bring(r, s, item, p + (0, .0, .02), R, 5); bring(r, s, item, p + (0, 0, .002), R, 4); r.run(.3)
                x, M = pose(r, item)
        return let(s, *a)
    r.let = careful; r.lain[item] = R.copy(), 0.; o = r.place(at, hand=o["hand"], yaw=0.); r.run(1.5); x, M = pose(r, item); v = np.linalg.norm(r.d.cvel[r.body(item)])
    if any(r.held(s) for s in ("left", "right")): return f"it is still in the hand: {o.get('reason')}", {item}
    eye = x + M @ (EYE[item][0] + .003, 0, EYE[item][1]); return (None if eye[2] > H[2] and abs(eye[0] - H[0]) < .02 and x[2] < H[2] and v < .3 else f"it doesn't hang: off by {np.round(x - p, 2).tolist()}, {o.get('reason')}"), {item}


def vacuum(r, chance, lanes):
    """lanes: (x, y) of the base one after the other, the robot looking to -x and the head before it on the floor; then onto its dock, as it stands on it in the model, however it stood before."""
    own = {VAC}; r.d2.qpos[:] = r.m.qpos0; mujoco.mj_kinematics(r.m, r.d2); b = r.body(VAC); p0, R0 = r.d2.xpos[b].copy(), r.d2.xmat[b].reshape(3, 3).copy(); r.copied = None; O = r.points(VAC); at = foot(r, VAC, p0, R0); front = -R0[:, 1] * (1, 1, 0); front /= np.linalg.norm(front); own_takes = type(r).takes.__get__(r)
    def takes(i, *a, **k):      # by its tube, where one holds it
        H = own_takes(i, *a, **k)
        if i != VAC or H is None: return H
        ok = (H["P"][:, 2] > .6) & (H["P"][:, 2] < 1.1) & (np.abs(H["R"][:, 2, 0]) < .35) & (H["how"] == 0); return {k: v[ok] for k, v in H.items()} if ok.any() else None
    r.takes = takes; aimed(r, VAC, p0 + (0, 0, .002), R0, [.16 * front + (0, 0, .02), .22 * front + (0, 0, .03), .12 * front + (0, 0, .015)])
    grip = type(r).grip.__get__(r); seen = []; r.grip = lambda s, w, press=0.: (seen.append(r.at()), grip(s, w, press))[1]; o = r.pick(VAC, to=at, yaw=0., clear=0); del r.grip
    if not o["ok"]: return f"pick: {o['reason']}", own
    s = o["hand"]; a = math.pi; x0, y0 = lanes[0]; o = r.go_to((x0, y0), a)
    if not o["ok"]: return f"to the first lane: {o['reason']}", own
    x, y, b = r.at(); h, H = r.hand(s); v, M = pose(r, VAC); G = M.T @ (h - v), M.T @ H; best = None
    for far, e, V in [(f, e, turn(b + k * math.pi / 2)) for k in (-1, 1) for f in (.6, .55, .65, .5, .7, .45) for e in (0., .06, -.06, .12, -.12)]:
        if 1:
            c, z = math.cos(b), math.sin(b); w = np.array([x + c * far - z * e, y + z * far + c * e, .002]); high = w + (0, 0, .06); q = next((q for q in r.solves(s, high + V @ G[0], V @ G[1]) if r.free_at(s, q)), None)
            if q is not None and r.solve(s, w + V @ G[0], V @ G[1], seed=q, tries=0) is not None and r.move(s, q): best = far, e, w, V; break
        if best: break
    if not best: return "no way to hold it to the floor", own
    far, e, w, V = best
    r.straight(s, w + V @ G[0], V @ G[1], 8, .4); v, M = pose(r, VAC)
    if v[2] > .03 or M[2, 2] < .97: return f"it doesn't come down: {np.round(v, 2).tolist()}, {M[2, 2]:.2f} upright", own
    for k, (x, y) in enumerate(lanes[1:]):
        o = r.creep(x, y, a, 40., .32); v, M = pose(r, VAC)
        if not o["ok"]: return f"lane {k}: {o['reason']}", own
        if not r.held(s): return f"lane {k}: it slipped out", own
        if M[2, 2] < .97 or v[2] > .05: return f"lane {k}: it stands at {np.round(v, 2).tolist()}, {M[2, 2]:.2f} upright", own
    h, H = r.hand(s); r.straight(s, h + (0, 0, .08), H, 4, .5); r.tuck(); why = None; bx, by, ba = seen[-1]
    for dx, dy, da in ((0, 0, 0), (.03, 0, 0), (-.03, 0, 0), (0, .04, 0), (0, 0, .1), (0, 0, -.1)):
        o = r.go_to((bx + dx, by + dy), ba + da)
        if not o["ok"]: why = o["reason"]; continue
        v, M = pose(r, VAC); h, H = r.hand(s); g = M.T @ (h - v), M.T @ H; E, T = p0 + (0, 0, .002) + R0 @ g[0], R0 @ g[1]
        for far in (.2, .16, .24, .12):
            off = far * front + (0, 0, .025); q = next((q for q in r.solves(s, E + off, T) if r.free_at(s, q)), None); why = "the arm has no room before the dock"
            if q is not None and r.move(s, q): why = None; break
        if not why: break
    if why: return f"back: {why}", own
    for k in range(5):      # before the fork, until it is in line with it to 3 mm
        ok = bring(r, s, VAC, p0 + off, R0, 3); r.run(.2); e = pose(r, VAC)[0] - p0 - off
        if abs(e[0]) < .003 and abs(e[2]) < .01: break
    if abs(e[0]) > .006: return f"back: {e[0]:.3f} out of line with its dock", own
    for f_ in (.66, .33, 0.): bring(r, s, VAC, p0 + off * (f_, f_, 1), R0, 4)
    bring(r, s, VAC, p0 + (0, 0, .001), R0, 4); r.run(.3); v, M = pose(r, VAC); r.let(s, r.fingers(s) + .03); h, H = r.hand(s); r.straight(s, h - .1 * r.into(s), H, 6, .4); r.back(.25); r.tuck(); r.run(1.); v, M = pose(r, VAC); off = float(np.linalg.norm(v - p0))
    return (None if off < .012 and M[2, 2] > .999 and not r.held(s) else f"it isn't straight on its dock: off by {off:.3f}"), own


def tug(r, chance, at, to):
    """The duvet's edge taken between the fingers at one place, lifted, drawn along by the robot driving with it, and let go at another. The duvet itself is worked out afterwards from where the hand went (duvet.py): the arm doesn't feel it."""
    at, to = np.array(at, float), np.array(to, float); at[2] = max(at[2], .43); g = np.random.default_rng(chance); d = to - at; best = None; r.grid(); why = collections.Counter(); up = max(.62, at[2] + .16)
    def Rot(t, f, k): X = np.array([math.cos(f) * math.cos(t), math.sin(f) * math.cos(t), -math.sin(t)]); Y = np.array([-math.sin(f), math.cos(f), 0.]) * k; return np.stack([X, Y, np.cross(X, Y)], 1)
    a = math.pi / 2; ways = [(s, t, f, k, x, y) for s in ("left", "right") for t in (35, 50, 65, 20) for f in (90, 70, 110) for k in (1, -1) for x in (0, .2, -.2, .35, -.35) for y in (-.08, -.12, -.2)]; g.shuffle(ways)
    for s, t, f, k, x, y in ways:
        s, x, y = str(s), float(x), float(y); R = Rot(math.radians(float(t)), math.radians(float(f)), float(k)); b = (at[0] + x, y, a); by = np.array([np.clip(b[1] + min(d[1], .1), -.6, -.08) - b[1]]); q = r.solve(s, at - .08 * R[:, 0], R, base=b)
        if q is None: why['far'] += 1; continue
        if r.way(b[0], b[1], a) is None: why['way'] += 1; continue
        rest = np.array([0, d[1] - by[0], 0]); ok = True; p = at.copy()
        for w in (at, at + (0, 0, up - at[2]), at + rest + (0, 0, up - at[2]), at + rest + (0, 0, to[2] - at[2])):
            for u in np.linspace(.25, 1, 4):
                q = r.solve(s, p + (w - p) * u, R, base=b, seed=q, tries=0)
                if q is None: ok = False; break
            if not ok: break
            p = w
        if ok: best = s, R, b, by[0], rest; break
        why['draw'] += 1
    if not best: return f"no arm gets there: {dict(why)}", set()
    s, R, b, by, rest = best; o = r.go_to(b[:2], a)
    if not o["ok"]: return f"to the bed: {o['reason']}", set()
    r.grip(s, .07); pre = at - .08 * R[:, 0]; q = next((q for q in r.solves(s, pre, R) if r.free_at(s, q)), None)
    if q is None or not r.move(s, q): return "the arm gets no way to it", set()
    r.straight(s, at, R, 4, .5); h, H = r.hand(s)
    if np.linalg.norm(h - at) > .045: return f"the hand is off by {np.round(h - at, 2).tolist()}", set()
    r.grip(s, 0.); shut = len(r.seen); h, H = r.hand(s); r.straight(s, h + (0, 0, up - h[2]), R, 4, .5)
    h, H = r.hand(s); r.straight(s, h + rest, R, 4, .4); x, y, _ = r.at(); h, H = r.hand(s); o = r.creep(x + to[0] - h[0], y + to[1] - h[1], a, 20., .25)
    h, H = r.hand(s); r.straight(s, np.array([to[0], to[1], to[2]]), R, 5, .4); h, H = r.hand(s); off = np.linalg.norm(h - to)
    if off > .06: return f"let go {np.round(h - to, 2).tolist()} off, {o.get('reason')}", set()
    r.told = dict(hand=s, shut=shut, let=len(r.seen)); r.grip(s, .08); r.run(.4); h, H = r.hand(s); r.straight(s, h + (0, -.03, .10), R, 3, .5); return None, set()


DO = dict(put=put, hang=hang, vacuum=vacuum, tug=tug)
