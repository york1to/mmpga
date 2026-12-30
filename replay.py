"""Watch a run in MuJoCo's viewer.

    uv run replay.py                          the whole run, 60 times as fast
    uv run replay.py --at bed --speed 4       from the pan, the bed or the vacuum on, or from a minute: --at 120
    uv run replay.py my.npz                   a run of demo.py
    uv run replay.py --at 288 --picture a.png one picture, no window

On a Mac the viewer needs mjpython: uv run mjpython replay.py
"""
import argparse, os, sys, time

if sys.platform == "linux" and "--picture" in sys.argv: os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco, numpy as np

from run import HERE, Run

SHAPE = (61, 51)


def skin(X, half=.016):
    """The duvet's points as a closed surface with a thickness."""
    X = np.asarray(X, float).reshape(*SHAPE, 3); n = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12; a, b = SHAPE; d = np.minimum(np.minimum(*np.ogrid[:a, :b]), np.minimum(*np.ogrid[a - 1:-1:-1, b - 1:-1:-1])); t = half * np.sqrt(np.clip(d / 2, .04, 1))[..., None]; return np.concatenate([X + n * t, X - n * t]).reshape(-1, 3), np.concatenate([n, -n]).reshape(-1, 3)


def faces():
    a, b = SHAPE; n = a * b; I = np.arange(n).reshape(a, b); q = lambda p, r, s, t: np.concatenate([np.stack([p, r, s], -1).reshape(-1, 3), np.stack([p, s, t], -1).reshape(-1, 3)]); top = q(I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]); rim = np.r_[I[:, 0], I[-1, 1:], I[-2::-1, -1], I[0, -2::-1]]; return np.concatenate([top, top[:, ::-1] + n, q(rim[:-1], rim[1:], rim[1:] + n, rim[:-1] + n)])


class Show:
    def __init__(self, run):
        self.run = run; s = mujoco.MjSpec.from_file(str(HERE / "home/robot.xml")); self.cloth = len(run.cloth) > 0
        if self.cloth:
            s.add_mesh(name="cloth", uservert=skin(run.cloth[0])[0].ravel(), userface=faces().ravel(), smoothnormal=True, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL); s.worldbody.add_geom(name="cloth", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="cloth", contype=0, conaffinity=0, group=2, rgba=[.592, .541, .518, 1], mass=0)
        m = self.m = s.compile(); self.d = mujoco.MjData(m); m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1080; self.old = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == "bed-duvet" and m.geom_group[g] == 2]; self.tint = m.geom_rgba[self.old].copy()
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name.startswith(("ceiling", "lamp-main", "lamp-kitchen", "downlight", "smoke-alarm", "speaker", "fan-", "kitchen-hood")): m.geom_rgba[g, 3] = 0
        self.look(mujoco.MjvCamera())

    def look(self, cam): cam.lookat[:] = 1.7, -.3, .5; cam.distance, cam.azimuth, cam.elevation = 7.6, 90, -78; self.cam = cam; return cam

    def set(self, k):
        """Everything as at frame k. True if the duvet changed its shape."""
        k = min(max(int(k), 0), self.run.n - 1); self.d.qpos[:] = self.run.at(k); mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d); mujoco.mj_camlight(self.m, self.d)
        if not self.cloth: return False
        m = self.m; X = self.run.duvet(k); g = m.geom("cloth").id; m.geom_rgba[g, 3] = X is not None; m.geom_rgba[self.old, 3] = 0 if X is not None else self.tint[:, 3]
        if X is None: return False
        i = m.mesh("cloth").id; a, n = m.mesh_vertadr[i], m.mesh_vertnum[i]; R = self.d.geom_xmat[g].reshape(3, 3); P, N = skin(X); m.mesh_vert[a:a + n] = (P - self.d.geom_xpos[g]) @ R; m.mesh_normal[m.mesh_normaladr[i]:][:n] = N @ R; return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("run", nargs="?", default=HERE / "run.npz"); p.add_argument("--at", default="0", help="minutes, or pan, bed, vacuum"); p.add_argument("--speed", type=float, default=60); p.add_argument("--picture"); a = p.parse_args()
    run = Run(a.run); k = run.marks[a.at] if a.at in run.marks else int(float(a.at) * 60 * run.fps); s = Show(run)
    if a.picture:
        from PIL import Image
        s.set(k); r = mujoco.Renderer(s.m, 1080, 1920); o = mujoco.MjvOption(); o.geomgroup[:] = 1, 1, 1, 0, 0, 0; r.update_scene(s.d, s.cam, o); Image.fromarray(r.render()).save(a.picture); return
    from mujoco import viewer
    with viewer.launch_passive(s.m, s.d, show_left_ui=False, show_right_ui=False) as v:
        v.opt.geomgroup[:] = 1, 1, 1, 0, 0, 0; s.look(v.cam); t0 = time.time()
        while v.is_running():
            now = k + (time.time() - t0) * a.speed * run.fps
            with v.lock(): soft = s.set(now)
            if soft: v.update_mesh(s.m.mesh("cloth").id)
            v.sync(); time.sleep(1 / 60)


if __name__ == "__main__": main()
