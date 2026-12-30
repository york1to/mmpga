"""The two sums the planner spends most of its time on, compiled (numba): the arm's joints for a place of the hand, and whether an arm stands clear in the map of distances.

The same answers as in numpy, one candidate after another: a candidate is given up at the first ball that has no room, where numpy worked out all balls of all of them.
"""
import math

import numpy as np
from numba import njit


@njit(cache=True, error_model="numpy")
def inverse(p, R, tip, CHAIN, HAND, lo, hi):
    """robot.inverse, which says what it is; tip: (N, 3)."""
    N = len(p); Q = np.zeros((N, 8, 6)); ok = np.ones((N, 8), np.bool_); pi = math.pi; two_pi = 2 * pi
    d = CHAIN[1, 0] + CHAIN[2, 0] + CHAIN[3, 0] + CHAIN[4, 0]; L1 = CHAIN[2, 1]; L2 = math.hypot(CHAIN[3, 1], CHAIN[3, 2]); g = math.atan2(CHAIN[3, 2], CHAIN[3, 1]); W = np.zeros(3); H = np.zeros((3, 3)); one_way = (1., -1.)
    for n in range(N):
        t0, t1, t2 = tip[n, 0] - CHAIN[5, 1], tip[n, 1], tip[n, 2]
        for i in range(3):
            W[i] = p[n, i] - (R[n, i, 0] * t0 + R[n, i, 1] * t1 + R[n, i, 2] * t2)
            for k in range(3): H[i, k] = R[n, i, 0] * HAND[k, 0] + R[n, i, 1] * HAND[k, 1] + R[n, i, 2] * HAND[k, 2]
        ax, ay_, az = R[n, 0, 0], R[n, 1, 0], R[n, 2, 0]; turn = math.atan2(W[1], W[0]); wide = math.acos(min(1., max(-1., d / max(math.hypot(W[0], W[1]), 1e-6)))); j = 0
        for one in one_way:
            t = turn + one * wide; c, s = math.cos(t), math.sin(t); y = -s * W[0] + c * W[1] - CHAIN[1, 1]; z = W[2] - CHAIN[0, 2] - CHAIN[1, 2]; ay = -s * ax + c * ay_; b = math.asin(min(1., max(-1., -c * ax - s * ay_)))
            for two in one_way:
                q5 = b if two == 1 else pi - b; A = math.atan2(-two * az, -two * ay); cA, sA = math.cos(A), math.sin(A); py, pz = y - CHAIN[4, 1] * cA, z - CHAIN[4, 1] * sA; D = (py * py + pz * pz - L1 * L1 - L2 * L2) / (2 * L1 * L2)
                c5, s5 = math.cos(q5), math.sin(q5)      # the first column of rot(t, z) rot(A, x) rot(-q5, z), with H: only what q6 is read from
                m0, m1, m2 = c * c5 + s * cA * s5, s * c5 - c * cA * s5, -sA * s5
                q6 = -math.atan2(m0 * H[0, 2] + m1 * H[1, 2] + m2 * H[2, 2], m0 * H[0, 0] + m1 * H[1, 0] + m2 * H[2, 0]); fits = abs(D) <= 1; bow = math.acos(min(1., max(-1., D)))
                for three in one_way:
                    B = three * bow; q2 = (math.atan2(pz, py) - math.atan2(L2 * math.sin(B), L1 + L2 * math.cos(B))) % two_pi; q3 = -((g - B) % two_pi); q = Q[n, j]
                    q[0] = (-t + pi) % two_pi - pi; q[1] = q2; q[2] = q3; q[3] = (q2 + q3 - A + pi) % two_pi - pi; q[4] = (q5 + pi) % two_pi - pi; q[5] = (q6 + pi) % two_pi - pi; good = fits
                    for i in range(6): good = good and lo[i] - 1e-9 <= q[i] <= hi[i] + 1e-9
                    ok[n, j] = good; j += 1
    return Q, ok


@njit(cache=True, error_model="numpy")
def clear(Q, B, balls, link, first, palm, kind, foot, seat, S, CHAIN, AXIS, WAY, HAND, F, lo, h):
    """Which of N postures (Q: the lift and six joints, robot at B) have room for all their balls in the map F, whose cell (0, 0, 0) begins at lo.

    balls: (m, 4), middle and radius in the frame of their link; link: which joint moves each, 6 for the hand; first: how many of the last ones are the palm's, whose middles are palm[kind[n]]."""
    N = len(Q); out = np.ones(N, np.bool_); P = np.zeros((7, 3)); T = np.zeros((7, 3, 3)); a = np.zeros((3, 3)); m = len(balls); last = -1
    for k in link: last = max(last, k)
    nx, ny, nz = F.shape
    for n in range(N):
        p0 = p1 = p2 = 0.; a[:] = 0; a[0, 0] = a[1, 1] = a[2, 2] = 1
        for i in range(min(last, 5) + 1):
            x, y, z = CHAIN[i]; p0 += a[0, 0] * x + a[0, 1] * y + a[0, 2] * z; p1 += a[1, 0] * x + a[1, 1] * y + a[1, 2] * z; p2 += a[2, 0] * x + a[2, 1] * y + a[2, 2] * z; t = WAY[i] * Q[n, 1 + i]; c, s = math.cos(t), math.sin(t); u, v = (AXIS[i] + 1) % 3, (AXIS[i] + 2) % 3
            for r in range(3): e, f = a[r, u], a[r, v]; a[r, u] = e * c + f * s; a[r, v] = f * c - e * s
            P[i, 0], P[i, 1], P[i, 2] = p0, p1, p2; T[i] = a
        if last == 6:
            P[6] = P[5]
            for r in range(3):
                for k in range(3): T[6, r, k] = a[r, 0] * HAND[0, k] + a[r, 1] * HAND[1, k] + a[r, 2] * HAND[2, k]
        cb, sb = math.cos(B[n, 2]), math.sin(B[n, 2]); up = foot + Q[n, 0] + .002
        for i in range(m):
            if i < first: x, y, z = balls[i, 0], balls[i, 1], balls[i, 2]
            else: w = palm[kind[n], i - first]; x, y, z = w[0], w[1], w[2]
            k = link[i]; A = T[k]; e = P[k, 0] + A[0, 0] * x + A[0, 1] * y + A[0, 2] * z; f = P[k, 1] + A[1, 0] * x + A[1, 1] * y + A[1, 2] * z; g = P[k, 2] + A[2, 0] * x + A[2, 1] * y + A[2, 2] * z
            x = S[0, 0] * e + S[0, 1] * f + S[0, 2] * g + seat[0]; y = S[1, 0] * e + S[1, 1] * f + S[1, 2] * g + seat[1]; z = S[2, 0] * e + S[2, 1] * f + S[2, 2] * g + seat[2]
            X = int((B[n, 0] + cb * x - sb * y - lo[0]) / h); Y = int((B[n, 1] + sb * x + cb * y - lo[1]) / h); Z = int((up + z - lo[2]) / h)
            if 0 <= X < nx and 0 <= Y < ny and 0 <= Z < nz and not F[X, Y, Z] > balls[i, 3] - .01: out[n] = False; break
    return out


@njit(cache=True, error_model="numpy")
def inside(y0, y1, y2, r, P, R, S, round_):
    """How deep a ball stands in a box, or in a cylinder: below nought if it doesn't touch it."""
    a, b, c = y0 - P[0], y1 - P[1], y2 - P[2]; u = abs(a * R[0, 0] + b * R[1, 0] + c * R[2, 0]); v = abs(a * R[0, 1] + b * R[1, 1] + c * R[2, 1]); w = abs(a * R[0, 2] + b * R[1, 2] + c * R[2, 2]) - S[2]
    if round_: u = math.hypot(u, v) - S[0]; v = -1.
    else: u -= S[0]; v -= S[1]
    e, f, g = max(u, 0.), max(v, 0.), max(w, 0.); most = max(u, w) if round_ else max(u, v, w); return r - math.sqrt(e * e + f * f + g * g) - min(most, 0.)


@njit(cache=True, error_model="numpy")
def hand_at(p, R, off, X, Y):
    """The hand's balls X, held at p as R, moved by off: into Y."""
    for i in range(len(X)):
        for k in range(3): Y[i, k] = p[k] + off[k] + R[k, 0] * X[i, 0] + R[k, 1] * X[i, 1] + R[k, 2] * X[i, 2]


@njit(cache=True, error_model="numpy")
def too_deep(P, R, off, X, rad, G, Rg, S, round_):
    """For Robot.too_deep: X (N, balls, 3), the hand's balls for each way to hold, in the grip's axes; G, Rg, S: the boxes."""
    N, m = X.shape[:2]; out = np.zeros(N); Y = np.zeros((m, 3)); none = np.zeros(3)
    for n in range(N):
        for two in range(2):
            hand_at(P[n], R[n], off[n] if two else none, X[n], Y); lo = np.array([Y[:, k].min() for k in range(3)]) - rad.max(); hi = np.array([Y[:, k].max() for k in range(3)]) + rad.max()
            for g in range(len(G)):
                away = False
                for k in range(3): reach = abs(Rg[g, k, 0]) * S[g, 0] + abs(Rg[g, k, 1]) * S[g, 1] + abs(Rg[g, k, 2]) * S[g, 2]; away = away or G[g, k] - reach > hi[k] or G[g, k] + reach < lo[k]
                if away: continue
                for i in range(m): out[n] = max(out[n], inside(Y[i, 0], Y[i, 1], Y[i, 2], rad[i], G[g], Rg[g], S[g], round_[g]))
    return out


@njit(cache=True, error_model="numpy")
def fits(P, R, off, X, rad, G, Rg, S, round_, gives):
    """For Robot.fits: whether the hand's balls are free of the boxes, and how far what `gives` (loose, not the item's own) is pushed aside, up to 35 mm in all."""
    N, m = X.shape[:2]; ok = np.ones(N, np.bool_); push = np.zeros(N); Y = np.zeros((m, 3)); mid = np.zeros(3); most = rad.max()
    for n in range(N):
        hand_at(P[n], R[n], off[n], X[n], Y); far = 0.
        for k in range(3): mid[k] = (Y[:, k].min() + Y[:, k].max()) / 2
        for i in range(m): far = max(far, (Y[i, 0] - mid[0]) ** 2 + (Y[i, 1] - mid[1]) ** 2 + (Y[i, 2] - mid[2]) ** 2)
        around = math.sqrt(far) + most
        for g in range(len(G)):
            a, b, c = mid[0] - G[g, 0], mid[1] - G[g, 1], mid[2] - G[g, 2]; apart = 0.
            for k in range(3): apart += max(abs(a * Rg[g, 0, k] + b * Rg[g, 1, k] + c * Rg[g, 2, k]) - S[g, k], 0.) ** 2
            if not apart < around ** 2: continue
            deep = -1e9
            for i in range(m):
                deep = max(deep, inside(Y[i, 0], Y[i, 1], Y[i, 2], rad[i], G[g], Rg[g], S[g], round_[g]))
                if not gives[g] and deep >= .002: break
            if gives[g]:
                push[n] += max(deep, 0.)
                if not push[n] < .035: ok[n] = False
            elif not deep < .002: ok[n] = False
            if not ok[n]: break
    return ok, push


@njit(cache=True, error_model="numpy")
def fill(full, P, R, H, reach, lo, h):
    """For Robot.fields: marks the cells whose middle lies in one of these boxes."""
    n = full.shape; a = np.zeros(3, np.int64); b = np.zeros(3, np.int64); e = np.zeros(3)
    for g in range(len(P)):
        for k in range(3): a[k] = max(int((P[g, k] - reach[g, k] - lo[k]) / h - 1), 0); b[k] = min(int((P[g, k] + reach[g, k] - lo[k]) / h + 1) + 1, n[k]); e[k] = max(H[g, k], h * .5)
        for i in range(a[0], b[0]):
            x = i * h + lo[0] + h / 2 - P[g, 0]
            for j in range(a[1], b[1]):
                y = j * h + lo[1] + h / 2 - P[g, 1]
                for k in range(a[2], b[2]):
                    z = k * h + lo[2] + h / 2 - P[g, 2]
                    if abs(x * R[g, 0, 0] + y * R[g, 1, 0] + z * R[g, 2, 0]) <= e[0] and abs(x * R[g, 0, 1] + y * R[g, 1, 1] + z * R[g, 2, 1]) <= e[1] and abs(x * R[g, 0, 2] + y * R[g, 1, 2] + z * R[g, 2, 2]) <= e[2]: full[i, j, k] = True


@njit(cache=True, error_model="numpy")
def likeliest(wrist, S, cost, toll, up, lo, hi, far, luck, seed, most):
    """For Robot.look_round: of all pairs of a hold n and a place b the `most` cheapest from which the arm is long enough: (n, b). By a heap, since the table of all of them takes a quarter of a gigabyte."""
    np.random.seed(seed); C = np.full(most, np.inf); N = np.zeros(most, np.int64); B = np.zeros(most, np.int64); order = np.argsort(toll)
    for n in range(len(wrist)):
        z = max(0., wrist[n, 2] - up - hi, up + lo - wrist[n, 2]); room = far * far - z * z
        if room < 0: continue
        for b in order:
            c = cost[n] + toll[b]
            if c >= C[0]: break      # and so all after it
            d2 = (wrist[n, 0] - S[b, 0]) ** 2 + (wrist[n, 1] - S[b, 1]) ** 2
            if d2 > room: continue
            c += .3 * abs(math.sqrt(d2) - .45)
            if c >= C[0]: continue
            c += luck * np.random.random()
            if c >= C[0]: continue
            i = 0      # it takes the dearest one's place, and sinks to its own
            while True:
                k = 2 * i + 1
                if k >= most: break
                if k + 1 < most and C[k + 1] > C[k]: k += 1
                if C[k] <= c: break
                C[i], N[i], B[i] = C[k], N[k], B[k]; i = k
            C[i], N[i], B[i] = c, n, b
    k = np.isfinite(C); return N[k], B[k], C[k]


@njit(cache=True, error_model="numpy")
def wheels(v, u, w, at, x, y, radius):
    """robot.wheels, for one step."""
    to, speed = np.empty(4), np.empty(4)
    for i in range(4):
        a, b = v - w * (y if i % 2 == 0 else -y), u + w * (x if i < 2 else -x); fast = np.hypot(a, b); t = math.atan2(b, a) if fast > 1e-4 else at[i]; least = np.inf; k = 0
        for j in range(5):
            c = t + (j - 2) * np.pi; far = abs(c - at[i]) + 9 * (abs(c) > 3.5)
            if far < least: least = far; k = j
        to[i] = t + (k - 2) * np.pi; speed[i] = (1 if k % 2 == 0 else -1) * fast * max(0., math.cos(to[i] - at[i])) ** 3 / radius
    return to, speed


@njit(cache=True, error_model="numpy")
def finger(ctrl, act, qpos, q, v, bias, applied, limit, now, goal, rate, held, kept, kind, rod, out, most, stiff):
    """The rest of hand.Hand.step, for one step: what the five motors of a hand are told. Returns how wide it is meant to be now."""
    now += min(max(goal - now, -rate), rate); to = (now / 2, now / 2, rod, np.pi / 2 * (kind == 2), 0.); a, b, r, t, _ = to
    if held: a, b = kept[0], kept[1]
    elif goal < now + 1e-6: a, b = max(a, qpos[q[0]] - most / stiff), max(b, qpos[q[1]] - most / stiff)      # it shuts on something with no more than this
    if kind == 2 and qpos[q[2]] < out - .02: t = 0.      # it tilts once it is out, and straightens before it goes in
    if kind == 0 and qpos[q[3]] > .1: r = out
    for i, (x, step) in enumerate(((a, .001), (b, .001), (r, .0004), (t, .006), (r / 2, .0002))):
        c = ctrl[act[i]]; ctrl[act[i]] = c + min(max(x - c, -step), step); applied[v[i]] = min(max(bias[v[i]], -20.), 20.)
    for i in (0, 1): limit[act[i], 0], limit[act[i], 1] = -most, most
    return now
