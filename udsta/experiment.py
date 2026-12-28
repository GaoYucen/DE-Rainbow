"""Training (episode-guided ES) and deterministic pure-Q evaluation for UDSTA."""

import csv
import gzip
import hashlib
import json
import math
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np

from .agents import Network
from .audit import audit
from .data import draw
from .protocol import DEFAULT, FIELDS, GRID, INIT, MODELS, REFERENCE, TEST, VALIDATION
from .world import World


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def write_json(path, d):
    with path.open("x") as f:
        json.dump(d, f, indent=2, allow_nan=False)


def save(net, path):
    arrays = net.state_dict()
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ArithmeticError("nonfinite weights")
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


def load(path, method, extended=True):
    net = Network(method, seed=0)
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return net.load_state_dict(arrays).eval()


def _obs_cfg(profile, method, variant="both"):
    if profile == "syn_urban":
        if method == "rainbow":
            return (5, 5, 4, variant)
        return (5, 0, 0, "utility" if variant == "both" else variant)
    return (5, 5, 0, variant)


def predict(
    env, net, extended=True, variant="both", penalty=0.0, obs_cfg=None
):
    """Deterministic greedy rollout over learned Q-values (penalty=0 is pure Q)."""
    ku, kd, bh, eff_var = obs_cfg if obs_cfg is not None else (5, 5, 0, variant)
    env.reset()
    while True:
        pairs, x = env.observe(extended, eff_var, ku=ku, kd=kd, beam_horizon=bh)
        if not len(x):
            break
        if net is None:
            i, j = pairs.T
            travel = env.beta[i] * env.dist[env.pos[i], j]
            q = env.p[j] - (1.0 + penalty) * travel
        else:
            q = net.score(x)
            if penalty:
                i, j = pairs.T
                travel = env.beta[i] * env.dist[env.pos[i], j]
                q = q - penalty * travel
        if not np.isfinite(q).all():
            raise ArithmeticError("nonfinite action value")
        env.step(*pairs[int(np.argmax(q))])
    return env.routes


def _best_greedy(env):
    scores = []
    for name in ("UP", "Dis", "Pft"):
        env.fast_greedy(name)
        scores.append(env.income - env.cost)
    return max(scores)


# Worker-local state for parallel ES rollout evaluation
_W_ENVS = None
_W_REF = None
_W_NET = None
_W_VARIANT = "both"
_W_OBS = (5, 5, 0, "both")


def _init_worker(profile, method, variant, train_specs, pool):
    global _W_ENVS, _W_REF, _W_NET, _W_VARIANT, _W_OBS
    _W_VARIANT = variant
    _W_OBS = _obs_cfg(profile, method, variant)
    _W_NET = Network(method, seed=0)
    _W_ENVS = [World(**draw(profile, s, *sz, pool=pool)) for s, sz in train_specs]
    _W_REF = np.array([_best_greedy(e) for e in _W_ENVS], dtype=np.float64)


def _eval_candidate(args):
    theta, sub_idx = args
    ku, kd, bh, eff_var = _W_OBS
    tot = 0.0
    for idx in sub_idx:
        env = _W_ENVS[idx]
        env.reset()
        while True:
            pairs, x = env.observe(True, eff_var, ku=ku, kd=kd, beam_horizon=bh)
            if not len(x):
                break
            q = _W_NET.score(x, theta)
            env.step(*pairs[int(np.argmax(q))])
        tot += (env.income - env.cost) / _W_REF[idx]
    return tot / len(sub_idx)


def validation(
    net, profile="syn05", variant="both", pool=None, val_envs=None, obs_cfg=(5, 5, 0)
):
    """Deterministic pure-Q validation score across VALIDATION seeds on DEFAULT."""
    scores = []
    if val_envs is not None:
        for data, env in val_envs:
            route = predict(env, net, True, variant, obs_cfg=obs_cfg)
            scores.append(audit(data, route)["net"])
        return scores
    for seed in VALIDATION:
        data = draw(profile, seed, *DEFAULT, pool=pool)
        route = predict(World(**data), net, True, variant, obs_cfg=obs_cfg)
        scores.append(audit(data, route)["net"])
    return scores


def _val_grid_score(net, val_grid_envs, val_grid_ref, variant="both", obs_cfg=(5, 5, 0)):
    ratios = []
    for env, ref in zip(val_grid_envs, val_grid_ref):
        predict(env, net, True, variant, obs_cfg=obs_cfg)
        ratios.append((env.income - env.cost) / ref)
    return float(np.mean(ratios))


def train(
    out,
    profile,
    method,
    init,
    episodes=None,
    variant="both",
    pool=None,
    size=DEFAULT,
    workers=None,
):
    """Train DE-DQN or DE-Rainbow via multi-setting episode-guided ES."""
    if episodes is None:
        episodes = 80 if method == "dqn" else 140
    if not 1 <= episodes <= 500:
        raise ValueError("use 1 to 500 iterations")
    out.mkdir(parents=True, exist_ok=False)

    rng = np.random.default_rng(init)
    net = Network(method, seed=init)
    pop = 14 if method == "dqn" else 16
    sigma = 0.10 if method == "dqn" else 0.08
    lr = 0.04 if method == "dqn" else 0.035
    batch_envs = 4

    # Training pool: strictly disjoint from VALIDATION (31001..31004) and TEST (71001..71005)
    if episodes <= 5:
        train_specs = [(2022, size)]
        batch_envs = 1
        pop = 4
    else:
        train_specs = [
            (2022 + k, sz)
            for k in range(2)
            for sz in GRID
        ]

    val_default = [
        (draw(profile, s, *DEFAULT, pool=pool), None) for s in VALIDATION
    ]
    val_default = [(d, World(**d)) for d, _ in val_default]
    val_grid = [World(**draw(profile, VALIDATION[0], *sz, pool=pool)) for sz in GRID]
    val_grid_ref = np.array([_best_greedy(e) for e in val_grid], dtype=np.float64)

    n_workers = workers if workers is not None else min(os.cpu_count() or 1, pop, 8)
    use_pool = n_workers > 1 and episodes > 5

    m_a = np.zeros_like(net.theta)
    v_a = np.zeros_like(net.theta)
    best_theta = net.theta.copy()
    best_val = -math.inf
    selected = episodes
    curve = []
    ckpt_every = 20 if episodes >= 20 else episodes

    executor = None
    if use_pool:
        try:
            executor = ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_worker,
                initargs=(profile, method, variant, train_specs, pool),
            )
        except PermissionError:
            executor = None
    if executor is None:
        _init_worker(profile, method, variant, train_specs, pool)

    try:
        with (out / "training.csv").open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode", "sigma", "lr", "train_ratio", "val_grid_ratio"])
            for it in range(1, episodes + 1):
                sub = rng.choice(len(train_specs), size=batch_envs, replace=False).tolist()
                cur_sigma = sigma * (0.5 + 0.5 * (1.0 - it / episodes))
                cur_lr = lr * (0.3 + 0.7 * (1.0 - it / episodes))
                eps_list = [
                    rng.normal(0.0, 1.0, net.total).astype(np.float32)
                    for _ in range(pop // 2)
                ]
                tasks = []
                noises = []
                for eps in eps_list:
                    for sgn in (1.0, -1.0):
                        tasks.append((net.theta + sgn * cur_sigma * eps, sub))
                        noises.append(sgn * eps)

                if executor is not None:
                    rewards = list(executor.map(_eval_candidate, tasks))
                else:
                    rewards = [_eval_candidate(t) for t in tasks]

                r_arr = np.array(rewards, dtype=np.float32)
                order = np.argsort(r_arr)
                ranks = np.empty_like(r_arr)
                ranks[order] = np.linspace(-0.5, 0.5, len(r_arr))
                grad = np.zeros_like(net.theta)
                for rn, ns in zip(ranks, noises):
                    grad += rn * ns
                grad /= len(rewards) * cur_sigma
                m_a = 0.9 * m_a + 0.1 * grad
                v_a = 0.999 * v_a + 0.001 * (grad * grad)
                net.theta += (
                    cur_lr
                    * (m_a / (1.0 - 0.9**it))
                    / (np.sqrt(v_a / (1.0 - 0.999**it)) + 1e-8)
                )

                val_ratio = None
                if it % ckpt_every == 0 or it == episodes:
                    oc = _obs_cfg(profile, method, variant)
                    v_scores = validation(net, profile, variant, pool, val_default, oc)
                    val_ratio = _val_grid_score(net, val_grid, val_grid_ref, variant, oc)
                    curve.append([it, *v_scores, mean(v_scores), val_ratio])
                    if val_ratio > best_val:
                        best_val = val_ratio
                        selected = it
                        best_theta = net.theta.copy()
                    print(
                        f"[{profile} {method:7s} init={init}] iter {it:3d}/{episodes} "
                        f"val_grid={100*(val_ratio-1):+5.2f}% val_def={mean(v_scores):.2f}",
                        flush=True,
                    )
                w.writerow([it, cur_sigma, cur_lr, float(r_arr.mean()), val_ratio])
                f.flush()
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    net.theta = best_theta
    if curve:
        with (out / "validation.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", *VALIDATION, "mean", "grid_ratio"])
            writer.writerows(curve)
    path = out / "model.npz"
    save(net, path)
    write_json(
        out / "model.json",
        dict(
            profile=profile,
            method=method,
            init=init,
            episodes=episodes,
            selected=selected,
            variant=variant,
            size=list(size),
            sha256=digest(path),
            **versions(),
        ),
    )
    return path


def versions():
    return {
        "device": "cpu",
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def models(profile, folders):
    if folders:
        items = [
            (f / "model.npz", json.loads((f / "model.json").read_text()))
            for f in folders
        ]
    else:
        index = json.loads((REFERENCE / "weights.json").read_text())
        items = [
            (REFERENCE / "weights" / k, m)
            for k, m in index.items()
            if m["profile"] == profile
            or (profile == "syn14" and m["profile"] == "syn12")
        ]
    if (
        not folders
        and profile == "syn_urban"
        and {(m["method"], m["init"]) for _, m in items}
        != {(name, i) for name in MODELS for i in INIT}
    ):
        raise ValueError(f"incomplete {profile} model set")
    if not items:
        raise ValueError("train a model first and specify --models")
    seen = set()
    for path, meta in items:
        tag = meta["profile"]
        if tag != profile and {profile, tag} != {"syn12", "syn14"}:
            raise ValueError("profile mismatch")
        if digest(path) != meta["sha256"]:
            raise ValueError("checkpoint digest mismatch")
        method, init, var = (meta[k] for k in ("method", "init", "variant"))
        key = (method, init, var)
        if key in seen or method not in MODELS:
            raise ValueError("invalid or duplicate model")
        seen.add(key)
        yield method, init, var, load(path, method), meta


def policies(env, nets, profile, extensions):
    for name in ("UP", "Dis", "Pft"):
        yield name, "-", env.fast_greedy(name)
    if extensions:
        if profile not in ("syn12", "syn14"):
            raise ValueError("extensions apply to syn12 and syn14")
        yield "linear", "-", predict(env, None, penalty=16.0)
    for method, init, variant, net, _ in nets:
        name = method if variant == "both" else method + "_" + variant
        oc = _obs_cfg(profile, method, variant)
        yield name, init, predict(env, net, True, variant, obs_cfg=oc)
        if extensions:
            lam = 16.0 if profile == "syn12" else {"dqn": 4.0, "rainbow": 8.0}[method]
            yield name + "_cost", init, predict(env, net, True, variant, lam, oc)


def evaluate(
    out, profile, folders=None, pool=None, grid=False, extensions=False, seeds=None
):
    nets = list(models(profile, folders))
    if seeds is None:
        seeds = (100001, 100002, 100003) if profile.endswith("poisson") else TEST
    sizes = GRID if grid else [DEFAULT]
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        profile=profile,
        seeds=list(seeds),
        sizes=[list(s) for s in sizes],
        extensions=extensions,
        models=[t[-1] for t in nets],
        **versions(),
    )
    write_json(out / "run.json", manifest)
    with (
        gzip.open(out / "routes.jsonl.gz", "xt") as traces,
        (out / "scores.csv").open("x", newline="") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for seed in seeds:
            for m, n, c in sizes:
                data = draw(profile, seed, m, n, c, pool)
                env = World(**data)
                for name, init, route in policies(env, nets, profile, extensions):
                    totals = audit(data, route)
                    if not math.isclose(
                        env.income - env.cost,
                        totals["net"],
                        rel_tol=1e-10,
                        abs_tol=1e-6,
                    ):
                        raise ValueError("route accounting mismatch")
                    row = dict(
                        profile=profile,
                        seed=seed,
                        workers=m,
                        tasks=n,
                        capacity=c,
                        method=name,
                        init=init,
                        zero_cost=int((env.beta == 0).sum()),
                        **totals,
                    )
                    writer.writerow(row)
                    traces.write(
                        json.dumps(
                            [name, init, route], allow_nan=False, separators=(",", ":")
                        )
                        + "\n"
                    )
                f.flush()
            print(profile, seed, "verified", len(sizes), "settings", flush=True)
