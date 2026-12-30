"""Watch it find out how: many copies of the home, in each the same job tried another way, and the first that comes out right.

    uv run demo.py put headphones=-1.14,-.14,.714  a thing to a place in metres; =desk would be: somewhere on the desk. Names are in home/scene.json
    uv run demo.py pan                             the frying pan by its eye on a hook
    uv run demo.py bed                             the bed made, pull by pull
    uv run demo.py vacuum                          the vacuum off its dock, over the floor, and back

pan, bed and vacuum begin where the recorded run was at that moment. What came out goes to demo.npz: uv run replay.py demo.npz --speed 4
"""
import sys

import numpy as np

from run import Run, save
from tries import Tries

LANES = [[2.6, -.66], [.25, -.66], [.25, -.44], [1.15, -.44], [1.15, -.26], [.25, -.26]]      # where the vacuum goes: (x, y) of the base


def bed(t, most=9):
    """Pull by pull: 60 guesses at what a few pulls would do, the best one done by the robot, and how the duvet lies then is where the next begins."""
    import duvet as dv
    r = t.r; S = dv.fresh(); boxes = []; cloth = [(0, S["x"].astype(np.float32))]
    for i in ("bed-pillow-grey", "bed-pillow-striped"):
        for g in r.geoms(i):
            x = r.d.geom_xpos[g]; s = np.abs(r.d.geom_xmat[g].reshape(3, 3)) @ r.m.geom_size[g]
            if x[2] > .35: boxes.append([*(x - s), *(x + s)])
    boxes = dv.world(boxes); print(f"the duvet's points are {100 * dv.off(S):.0f} cm from where they should be", flush=True)
    for n in range(most):
        G = [g for g in t.pool.map(dv.think, [(S, k, boxes, [], max(2, 6 - n), n) for k in range(60)]) if g[0]]; G.sort(key=lambda g: min(f + .006 * k for k, f in enumerate(g[1]))); now = dv.off(S)
        if not G or min(G[0][1][1:]) > now - .004: break      # no pull makes it better
        for (k, at, to), _ in G[:6]:
            if t.do("tug", np.round(at, 3).tolist(), np.round(to, 3).tolist(), chances=4): break
        else: break
        Q = t.seen[-1]; o = t.told; begun = sum(map(len, t.seen[:-1])); site = r.hands[o["hand"]].sites[r.kind[o["hand"]]]; way = []; d = r.d2
        for q in Q[o["shut"]:]: d.qpos[:] = q; dv.mujoco.mj_kinematics(r.m, d); way.append(d.site_xpos[site].copy())
        if n >= 2: S["stay"][:] = 0
        X = dv.follow(S, dict(k=k, way=way, let=o["let"] - o["shut"]), boxes); cloth += [(begun + o["shut"] + f, x) for f, x in enumerate(X) if f < len(way)]; cloth[-1] = cloth[-1][0], X[-1]; print(f"pull {n + 1}: {100 * dv.off(S):.0f} cm", flush=True)
    return cloth


def goal(a): i, to = a.split("="); return i, [float(v) for v in to.split(",")] if "," in to else to


def main():
    what, *a = sys.argv[1:] or ["-h"]
    if what not in ("put", "pan", "bed", "vacuum") or what == "put" and "=" not in "".join(a): sys.exit(__doc__)
    q = None if what == "put" else (run := Run()).at(run.marks[what])
    with Tries(qpos=q) as t:
        t.seen.append(t.r.d.qpos[None].astype(np.float32)); cloth = ()
        if what == "bed": cloth = bed(t); ok = len(t.seen) > 1
        else: ok = t.do("put", *goal(a[0])) if what == "put" else t.do("hang", "frying-pan", "hook-brush", chances=15) if what == "pan" else t.do("vacuum", LANES, chances=15)
        if ok: save("demo.npz", np.concatenate(t.seen), cloth); print("uv run replay.py demo.npz --speed 4")
    sys.exit(not ok)


if __name__ == "__main__": main()
