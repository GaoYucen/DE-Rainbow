"""Re-run the baseline-only selection on four validation instances."""

from statistics import mean

from .audit import audit
from .data import draw
from .world import World


def screen():
    spread = {}
    print("cost     UP        Pft       Dis        relative range")
    for beta in (0.05, 0.1, 0.12, 0.14):
        values = {k: [] for k in ("UP", "Pft", "Dis")}
        for seed in range(31001, 31005):
            data = draw("syn05", seed)
            data["beta"].fill(beta)
            world = World(**data)
            for name, series in values.items():
                route = world.fast_greedy(name)
                series.append(audit(data, route)["net"])
        v = list(map(mean, values.values()))
        spread[beta] = 1 - min(v) / max(v)
        print(f"{beta:.2f}  {v[0]:9.3f} {v[1]:9.3f} {v[2]:9.3f}   {spread[beta]:.4%}")
    print("selected", min(spread, key=spread.get))


if __name__ == "__main__":
    screen()
