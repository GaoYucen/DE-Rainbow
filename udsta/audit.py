"""Route validation independent of the C++ features and simulation distance matrix."""

import math


def length(x, y, geo):
    if not geo:
        return math.dist(x, y)
    lon, lat, u, v = map(math.radians, (*x, *y))
    h = (
        math.sin((v - lat) / 2) ** 2
        + math.cos(lat) * math.cos(v) * math.sin((u - lon) / 2) ** 2
    )
    return 12742 * math.asin(math.sqrt(min(h, 1.0)))


def audit(data, route):
    pos = list(data["work"])
    left = list(map(int, data["rc"]))
    pts, p, beta, geo = (data[k] for k in ("pts", "p", "beta", "geo"))
    available = set(range(len(p)))
    payments = []
    costs = []
    for w, j, reward in route:
        if (
            type(w) != int
            or type(j) != int
            or not 0 <= w < len(pos)
            or left[w] <= 0
            or j not in available
        ):
            raise ValueError("illegal worker, capacity or repeated task")
        cost = float(beta[w]) * length(pos[w], pts[j], geo)
        net = float(p[j]) - cost
        if not net > 0 or not math.isclose(reward, net, rel_tol=1e-10, abs_tol=1e-7):
            raise ValueError("infeasible or mispriced move")
        costs.append(cost)
        payments.append(float(p[j]))
        available.remove(j)
        pos[w] = pts[j]
        left[w] -= 1
    for w, x in enumerate(pos):
        if left[w] and any(
            p[j] - beta[w] * length(x, pts[j], geo) > 1e-10 for j in available
        ):
            raise ValueError("positive move still available")
    gross, cost = map(math.fsum, (payments, costs))
    upper = math.fsum(sorted(p, reverse=True)[: sum(map(int, data["rc"]))])
    if gross > upper + 1e-7:
        raise ValueError("capacity upper bound exceeded")
    return {
        "assigned": len(route),
        "gross": gross,
        "cost": cost,
        "net": gross - cost,
        "upper": upper,
    }
