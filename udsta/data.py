"""Seeded data protocols. Geographic inputs are supplied locally by the caller."""

import csv
import random

import numpy as np

PROFILES = ("syn05", "syn12", "syn14", "syn16", "syn_urban", "poisson", "geo", "geo-poisson")


def validate_pool(pool):
    pts, work, p = pool
    for x in (pts, work):
        if (
            x.ndim != 2
            or x.shape[1] != 2
            or not len(x)
            or not np.isfinite(x).all()
            or (abs(x) > [180, 90]).any()
        ):
            raise ValueError("expected finite longitude, latitude pairs")
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("expected nonnegative finite profits")
    return pool


def read_pool(file):
    with np.load(file, allow_pickle=False) as z:
        return validate_pool(tuple(z[k].astype(float) for k in ("pts", "work", "p")))


def prepare(spots, orders, out):
    """Extract coordinate and amount pools, discarding IDs and timestamps."""
    pts, work, p = [], [], []
    with spots.open(newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        next(rows)
        for row in rows:
            x, y = float(row[2]), float(row[3])
            if not (-120 <= x <= -110 and 30 <= y <= 40):
                continue
            v = int(row[5])
            if 10 <= v < 100:
                pts.append((x, y))
            if v > 100:
                work.append((x, y))
    with orders.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            p.append(float(row[7]))
    validate_pool(tuple(np.array(a) for a in (pts, work, p)))
    with out.open("xb") as f:
        np.savez_compressed(f, pts=pts, work=work, p=p)


def draw(profile, seed, m=60, n=1000, c=10, pool=None):
    if profile not in PROFILES or min(m, n, c) < 1:
        raise ValueError("invalid profile or size")
    geo = profile.startswith("geo")
    if geo and pool is None:
        raise ValueError("geographic data require --pool")
    if profile == "syn_urban":
        r = np.random.default_rng(seed)
        base = np.array(
            [[gx, gy] for gx in (60.0, 200.0, 340.0) for gy in (60.0, 200.0, 340.0)]
        )
        centers = base + r.uniform(-14.0, 14.0, base.shape)
        n_hubs, hub_std, min_w_dist = 9, 5.0, 42.0
        n_local = int(round(n * 0.51))
        n_sub = int(round(n * 0.14))
        n_hub = n - n_local - n_sub

        local_pts = r.uniform(0.0, 400.0, (n_local, 2))
        local_p = r.uniform(0.47, 0.80, n_local)

        sub_pts = []
        while len(sub_pts) < n_sub:
            cand = r.uniform(0.0, 400.0, (max(n_sub * 2, 16), 2))
            dmin = np.linalg.norm(
                cand[:, None, :] - centers[None, :, :], axis=2
            ).min(axis=1)
            ok = cand[dmin >= min_w_dist * 0.85]
            sub_pts.extend(ok[: n_sub - len(sub_pts)])
        sub_pts = np.array(sub_pts[:n_sub], dtype=np.float64)
        sub_p = r.uniform(1.75, 4.43, n_sub)

        cid = r.integers(0, n_hubs, n_hub)
        hub_pts = np.clip(
            centers[cid] + r.normal(0.0, hub_std, (n_hub, 2)), 0.0, 400.0
        )
        hub_p = r.uniform(1.86, 2.82, n_hub)

        pts = np.vstack([local_pts, sub_pts, hub_pts])
        p = np.concatenate([local_p, sub_p, hub_p])

        work = []
        while len(work) < m:
            cand = r.uniform(0.0, 400.0, (max(m * 3, 16), 2))
            dmin = np.linalg.norm(
                cand[:, None, :] - centers[None, :, :], axis=2
            ).min(axis=1)
            ok = cand[(dmin >= min_w_dist) & (dmin <= 98.0)]
            work.extend(ok[: m - len(work)])
        work = np.array(work[:m], dtype=np.float64)
        beta = np.full(m, 0.0585, dtype=np.float64)
        return {
            "pts": pts,
            "work": work,
            "p": p,
            "rc": np.full(m, c, np.int32),
            "beta": beta,
            "geo": False,
        }
    if profile.endswith("poisson"):
        r = np.random.default_rng(seed)
        if geo:
            pts, work, p = [
                r.choice(a, size=size, replace=True) for a, size in zip(pool, [n, m, n])
            ]
        else:
            pts = r.uniform(0, 400, (n, 2))
            p = r.random(n) * np.repeat(
                [1, 5, 10], [n // 2, n // 3, n - n // 2 - n // 3]
            )
            work = r.uniform(0, 400, (m, 2))
        beta = r.poisson(0.5 if geo else 0.1, m).astype(float)
    else:
        r = random.Random(seed)
        if geo:
            pts, work, p = [
                np.array([a[int(r.random() * len(a))] for _ in range(size)])
                for a, size in zip(pool, [n, m, n])
            ]
        else:

            def xy(size):
                return np.array(
                    [[r.random() * 400, r.random() * 400] for _ in range(size)]
                )

            pts = xy(n)
            p = np.array(
                [
                    r.random() * (1 if i < n // 2 else 5 if i < n // 2 + n // 3 else 10)
                    for i in range(n)
                ]
            )
            work = xy(m)
        beta = np.full(m, 0.5 if geo else int(profile[-2:]) / 100)
    return {
        "pts": pts,
        "work": work,
        "p": p,
        "rc": np.full(m, c, np.int32),
        "beta": beta,
        "geo": geo,
    }
