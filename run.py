"""A run as it is kept in a file: where every joint was, ten times a second. The robot's joints are kept as steps, the things' only when they change."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


class Run:
    def __init__(self, file=HERE / "run.npz"):
        z = dict(np.load(file)); self.fps = int(z["fps"]); self.start = z["start"]; self.robot = np.vstack([z["robot0"], z["robot0"] + np.cumsum(z["robot"], 0, dtype=np.int64)]) / 1e4; self.n = len(self.robot)
        self.key = z["joint"].astype(np.int64) * self.n + z["frame"]; o = np.argsort(self.key, kind="stable"); self.key, self.value = self.key[o], z["value"][o]; self.free = len(self.start) - self.robot.shape[1]; self.marks = {k[3:]: int(v) for k, v in z.items() if k.startswith("at_")}
        self.cloth_frame, self.cloth = z.get("cloth_frame", np.zeros(0, int)), z.get("cloth", np.zeros((0, 61 * 51, 3), np.int16)) / 2000

    def at(self, k):
        """All joints at frame k, as MuJoCo's qpos."""
        q = self.start.astype(float); j = np.arange(self.free); i = np.searchsorted(self.key, j * self.n + k, "right") - 1; ok = i >= 0; ok[ok] = self.key[i[ok]] // self.n == j[ok]; q[j[ok]] = self.value[i[ok]]; q[self.free:] = self.robot[k]; return q

    def duvet(self, k):
        """The points of the duvet at frame k, or None before it was first pulled."""
        i = np.searchsorted(self.cloth_frame, k, "right") - 1
        if i < 0: return None
        j = min(i + 1, len(self.cloth) - 1); a, b = self.cloth_frame[[i, j]]; f = (k - a) / (b - a) if b > a else 0; return self.cloth[i] * (1 - f) + self.cloth[j] * f


def save(file, Q, cloth=(), fps=10):
    """Q: qpos, one row for each time; cloth: (frame, points)."""
    Q = np.asarray(Q); free = Q.shape[1] - 38; R = np.round(Q[:, free:].astype(float) * 1e4).astype(np.int64); D = np.diff(R, axis=0).astype(np.int32); F, J = np.nonzero(np.abs(np.diff(Q[:, :free], axis=0)) > 1e-5); more = dict(cloth_frame=np.array([f for f, _ in cloth], np.int32), cloth=np.round(np.array([x for _, x in cloth]) * 2000).astype(np.int16)) if len(cloth) else {}
    np.savez_compressed(file, fps=fps, start=Q[0].astype(np.float32), robot0=R[0], robot=D, frame=(F + 1).astype(np.int32), joint=J.astype(np.int16), value=Q[F + 1, J].astype(np.float32), **more)
