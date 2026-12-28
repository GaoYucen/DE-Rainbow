"""UDSTA instances, positive assignment constraints, and dual-candidate observations."""

import ctypes as ct
from pathlib import Path

import numpy as np

lib = ct.CDLL(str(Path(__file__).resolve().with_name("features.so")))
I, P = ct.c_int, ct.c_void_p
lib.extract_dual.argtypes = [I, I, I, I] + [P] * 9 + [I, P, P]
lib.extract_dual.restype = I
lib.extract_beam.argtypes = [I, I, I, I, I, I] + [P] * 9 + [I, P, P]
lib.extract_beam.restype = I

FEAT_DIM = 20
DEFAULT_KU = 5
DEFAULT_KD = 5


def distance(work, pts, geo):
    x = np.vstack((pts, work))
    if not geo:
        diff = x[:, None, :] - pts[None, :, :]
        return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    # longitudes first, distances in kilometres
    a, b = np.radians(x).T
    h = np.sin((b[:, None] - b[: len(pts)]) / 2) ** 2
    h += (
        np.cos(b[:, None])
        * np.cos(b[: len(pts)])
        * np.sin((a[:, None] - a[: len(pts)]) / 2) ** 2
    )
    return 12742.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


class World:
    def __init__(self, work, pts, p, beta, rc, geo=False):
        self.m, self.n = len(work), len(pts)
        self.p = np.ascontiguousarray(p, dtype=np.float64)
        self.beta = np.ascontiguousarray(beta, dtype=np.float64)
        self.orig = np.array(rc, np.int32, order="C", copy=True)
        if (
            not self.m
            or not self.n
            or self.p.shape != (self.n,)
            or self.beta.shape != (self.m,)
            or self.orig.shape != (self.m,)
            or work.shape != (self.m, 2)
            or pts.shape != (self.n, 2)
            or any(not np.isfinite(a).all() for a in (self.p, self.beta, work, pts))
            or (self.orig < 0).any()
            or (self.beta < 0).any()
            or (self.p < 0).any()
            or self.orig.sum() > 2**30
            or (self.m + self.n) * self.n >= 2**31
        ):
            raise ValueError("invalid instance dimensions or values")
        self.dist = np.ascontiguousarray(distance(work, pts, geo), dtype=np.float64)
        if not np.isfinite(self.dist).all():
            raise ValueError("nonfinite distance")
        self.u = self.order = self.by_dist = None
        if (self.beta == self.beta[0]).all():
            self.u = np.ascontiguousarray(self.p - self.beta[0] * self.dist)
            self.order = np.argsort(-self.u, kind="stable", axis=1).astype(
                "int32", order="C"
            )
            self.by_dist = np.argsort(
                np.where(self.u > 0, self.dist, np.inf), kind="stable", axis=1
            ).astype("int32", order="C")
        self._pairs_buf = np.empty((self.m * (DEFAULT_KU + DEFAULT_KD), 2), np.int32)
        self._feat_buf = np.empty((self.m * (DEFAULT_KU + DEFAULT_KD), FEAT_DIM), np.float32)
        self.reset()

    def reset(self):
        self.rc = self.orig.copy()
        self.pos = np.arange(self.n, self.n + self.m, dtype=np.int32)
        self.used = np.zeros(self.n, np.uint8)
        self.income = self.cost = 0.0
        self.routes = []

    def observe(
        self,
        extended=True,
        variant="both",
        ku=DEFAULT_KU,
        kd=DEFAULT_KD,
        beam_horizon=0,
    ):
        """Return candidate (worker, task) pairs and 20-dim dual-embedding features."""
        cap = self.m * (ku + kd)
        if len(self._pairs_buf) < cap:
            self._pairs_buf = np.empty((cap, 2), np.int32)
            self._feat_buf = np.empty((cap, FEAT_DIM), np.float32)
        buffers = (
            self.dist,
            self.p,
            self.u,
            self.order,
            self.by_dist,
            self.beta,
            self.pos,
            self.rc,
            self.used,
        )
        if beam_horizon > 0:
            size = lib.extract_beam(
                self.m,
                self.n,
                ku,
                kd,
                beam_horizon,
                3,
                *(None if a is None else a.ctypes.data for a in buffers),
                len(self.routes),
                self._pairs_buf.ctypes.data,
                self._feat_buf.ctypes.data,
            )
        else:
            size = lib.extract_dual(
                self.m,
                self.n,
                ku,
                kd,
                *(None if a is None else a.ctypes.data for a in buffers),
                len(self.routes),
                self._pairs_buf.ctypes.data,
                self._feat_buf.ctypes.data,
            )
        pairs = self._pairs_buf[:size].copy()
        x = self._feat_buf[:size].copy()
        if variant == "coverage":
            x[:, [13, 14, 15, 19]] = 0.0
        elif variant == "utility":
            x[:, [12, 16, 17, 18]] = 0.0
        elif variant != "both":
            raise ValueError(variant)
        return pairs, x

    def step(self, w, j):
        if not (
            0 <= w < self.m and 0 <= j < self.n and self.rc[w] > 0 and not self.used[j]
        ):
            raise ValueError("invalid assignment")
        cost = self.beta[w] * self.dist[self.pos[w], j]
        r = self.p[j] - cost
        if not r > 0:
            raise ValueError("nonpositive utility")
        self.income += self.p[j]
        self.cost += cost
        self.routes.append((int(w), int(j), float(r)))
        self.pos[w] = j
        self.used[j] = 1
        self.rc[w] -= 1
        return r

    def greedy(self, method):
        workers = np.flatnonzero(self.rc)
        tasks = np.flatnonzero(self.used == 0)
        if not len(workers) or not len(tasks):
            return None
        d = self.dist[np.ix_(self.pos[workers], tasks)]
        u = self.p[tasks] - self.beta[workers, None] * d
        if not (u > 0).any():
            return None
        if method == "UP":
            i, j = np.unravel_index(u.argmax(), u.shape)
        elif method == "DisGreedy":
            i, j = np.unravel_index(np.where(u > 0, d, np.inf).argmin(), u.shape)
        elif method == "PftGreedy":
            j = np.where((u > 0).any(0), self.p[tasks], -np.inf).argmax()
            i = np.where(u[:, j] > 0, d[:, j], np.inf).argmin()
        else:
            raise ValueError(method)
        return workers[i], tasks[j]

    def fast_greedy(self, name):
        self.reset()
        if name not in ("UP", "Dis", "Pft"):
            raise ValueError(name)
        if self.order is None:
            while (
                move := self.greedy(
                    {"Dis": "DisGreedy", "Pft": "PftGreedy", "UP": "UP"}[name]
                )
            ) is not None:
                self.step(*move)
            return self.routes
        if name == "Pft":
            self.by_profit = np.argsort(-self.p, kind="stable")
        order = self.by_dist if name == "Dis" else self.order
        ptr = np.zeros(len(order), np.int32)
        cursor = 0
        while True:
            workers = np.flatnonzero(self.rc)
            src = self.pos[workers]
            if not len(src) or self.used.all():
                break
            if name == "Pft":
                while cursor < self.n and self.used[self.by_profit[cursor]]:
                    cursor += 1
                left = self.by_profit[cursor:]
                left = left[self.used[left] == 0]
                ok = (self.u[np.ix_(src, left)] > 0).any(0)
                if not ok.any():
                    break
                j = left[ok.argmax()]
                w = workers[
                    np.where(self.u[src, j] > 0, self.dist[src, j], np.inf).argmin()
                ]
            else:
                j = order[src, ptr[src]]
                while True:
                    ix = np.flatnonzero(self.used[j])
                    if not len(ix):
                        break
                    t = src[ix]
                    ptr[t] += 1
                    j[ix] = order[t, ptr[t]]
                uv = self.u[src, j]
                if uv.max() <= 0:
                    break
                k = (
                    np.where(uv > 0, self.dist[src, j], np.inf).argmin()
                    if name == "Dis"
                    else uv.argmax()
                )
                w, j = workers[k], j[k]
            self.step(w, j)
        return self.routes
