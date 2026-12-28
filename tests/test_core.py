"""Small, data-free tests of the model, transition, replay and accounting contracts."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from udsta.agents import Network, project
from udsta.audit import audit, length
from udsta.data import draw, prepare, read_pool
from udsta.experiment import load, predict, save
from udsta.world import FEAT_DIM, World


def line():
    return {
        "work": np.array([[0.0, 0.0]]),
        "pts": np.array([[3.0, 4.0], [6.0, 8.0], [20.0, 20.0]]),
        "p": np.array([6.0, 8.0, 1.0]),
        "rc": np.array([2]),
        "beta": np.array([1.0]),
        "geo": False,
    }


class Accounting(unittest.TestCase):
    def test_moves_change_origin(self):
        d = line()
        env = World(**d)
        self.assertEqual(env.step(0, 0), 1.0)
        self.assertEqual(env.step(0, 1), 3.0)
        self.assertEqual(
            audit(d, env.routes),
            {"assigned": 2, "gross": 14.0, "cost": 10.0, "net": 4.0, "upper": 14.0},
        )
        with self.assertRaises(ValueError):
            env.step(0, 2)

    def test_corrupt_routes(self):
        d = line()
        for route in [
            [],
            [(0, 0, 1.0)],
            [(0, 0, 1.0), (0, 0, 6.0)],
            [(0, 1, -2.0)],
            [(0, 0, 1.0), (0, 1, 4.0)],
            [(0, 0, float("nan"))],
            [(-1, 0, 1.0)],
            [(0, -1, 1.0)],
        ]:
            with self.assertRaises(ValueError):
                audit(d, route)
        with self.assertRaises(ValueError):
            audit(dict(d, rc=[1]), [(0, 0, 1.0), (0, 1, 3.0)])
        d["p"][0] = 5.0
        self.assertEqual(audit(d, [])["net"], 0.0)
        with self.assertRaises(ValueError):
            World(**d).step(0, 0)

    def test_geo_axes(self):
        self.assertAlmostEqual(
            length((0.0, 0.0), (1.0, 0.0), True), 6371 * math.pi / 180
        )
        d = line()
        d.update(geo=True, beta=np.array([0.001]))
        e = World(**d)
        self.assertAlmostEqual(e.dist[3, 0], length(d["work"][0], d["pts"][0], True))
        audit(d, e.fast_greedy("UP"))

    def test_staircase_and_rates(self):
        for case in ("syn05", "syn12", "syn14", "poisson"):
            d = draw(case, 41001)
            self.assertTrue((d["p"] < np.repeat([1, 5, 10], [500, 333, 167])).all())
            self.assertTrue(np.all((d["pts"] >= 0) & (d["pts"] < 400)))
            self.assertTrue(np.array_equal(d["p"], draw(case, 41001)["p"]))
        self.assertEqual((draw("poisson", 100001)["beta"] == 0).sum(), 55)

    def test_local_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = [Path(tmp) / k for k in ("spots", "orders", "pool.npz")]
            a.write_text(
                "id,a,lon,lat,b,visits\n"
                + "".join(f"0,0,-115,33,0,{x}\n" for x in (9, 10, 99, 100, 101))
            )
            b.write_text("0,0,0,0,0,0,0,5.5\n")
            prepare(a, b, c)
            pool = read_pool(c)
            self.assertEqual(list(map(len, pool)), [2, 1, 1])
            for profile in ("geo", "geo-poisson"):
                d = draw(profile, 2022, 2, 6, 2, pool)
                audit(d, World(**d).fast_greedy("Dis"))
            with self.assertRaises(FileExistsError):
                prepare(a, b, c)
            with self.assertRaises(ValueError):
                draw("geo", 1)


class Policy(unittest.TestCase):
    def test_fast_and_exhaustive(self):
        for case in ("syn05", "syn12", "poisson"):
            for seed in range(3):
                d = draw(case, seed, 6, 65, 5)
                for name, full in [
                    ("Dis", "DisGreedy"),
                    ("Pft", "PftGreedy"),
                    ("UP", "UP"),
                ]:
                    e = World(**d)
                    fast = e.fast_greedy(name)
                    audit(d, fast)
                    e.reset()
                    while (move := e.greedy(full)) is not None:
                        e.step(*move)
                    self.assertEqual(fast, e.routes)

    def test_dual_embedding(self):
        env = World(**line())
        pairs, x = env.observe()
        self.assertEqual(pairs.tolist(), [[0, 0]])
        self.assertEqual(x.shape, (1, FEAT_DIM))
        # u=1.0, p=6.0, cost=5.0, dist=5.0, next_u1=3.0, chain=3.0
        np.testing.assert_allclose(
            x[0, [0, 1, 2, 3, 4, 13, 18, 19]],
            [0.1, 0.6, 0.5, 0.05, 1.0 / 6.0, 0.3, 0.06, 0.2],
            rtol=1e-5,
        )
        self.assertTrue((env.observe(True, "coverage")[1][:, [13, 14, 15, 19]] == 0).all())
        self.assertTrue((env.observe(True, "utility")[1][:, [12, 16, 17, 18]] == 0).all())

    def test_zero_cost_tie_and_heterogeneous_beta(self):
        d = draw("syn05", 10, 3, 7, 3)
        d["beta"][:] = [0, 0, 1]
        d["p"][:] = 2
        e = World(**d)
        pairs, x = e.observe()
        self.assertTrue(len(pairs) > 0)
        self.assertEqual(x.shape[1], FEAT_DIM)
        e.step(int(pairs[0, 0]), int(pairs[0, 1]))
        self.assertTrue((e.observe()[0][:, 1] != pairs[0, 1]).all())

    def test_projection(self):
        z = np.linspace(0.0, 150.0, 51, dtype=np.float32)
        prob = np.full((3, 51), 1.0 / 51.0, dtype=np.float32)
        target = project(
            prob,
            z,
            np.array([1.5, 160.0, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        )
        np.testing.assert_allclose(target.sum(1), np.ones(3), atol=1e-5)
        np.testing.assert_allclose(target[0, :2], np.array([0.5, 0.5]), atol=1e-5)
        np.testing.assert_allclose(target[2], prob[2], atol=1e-5)
        self.assertAlmostEqual(float(target[1, -1]), 1.0, places=5)

    def test_replay_after_serialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            for m in ("dqn", "rainbow"):
                net = Network(m, seed=1)
                d = draw("syn05", 11, 4, 40, 4)
                env = World(**d)
                f = Path(tmp) / f"{m}.npz"
                save(net, f)
                first = predict(env, net)
                new = predict(env, load(f, m))
                self.assertEqual(first, new)
                audit(d, new)
                self.assertTrue((d["rc"] == 4).all())
