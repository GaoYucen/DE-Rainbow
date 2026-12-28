# Experimental Protocol

## Problem and constraints

Each instance specifies `m` workers with initial positions and capacity `c`, `n` tasks with positions and payments `p_j`, and per-worker travel cost rate `beta_w`. Assigning task `j` to worker `w` moves `w` from its current location `x_w` to `pts[j]`, decrements `rc[w]` by 1, marks `j` as assigned, and yields net reward `u(w, j) = p_j - beta_w * dist(x_w, pts[j])`. Only strictly positive moves (`u > 0`) are feasible, and an episode terminates when no worker with remaining capacity has a positive-utility unassigned task.

## Candidate pool and dual-embedding features

At each step, `udsta/features.cpp` (`extract_dual`) builds a unified candidate set per active worker `w` by taking the union of:
- Top `ku = 5` unassigned positive-utility tasks ranked by immediate utility `u(w, j)`
- Top `kd = 5` unassigned positive-utility tasks ranked by travel distance `dist(x_w, pts[j])`

Each candidate `(w, j)` is represented by a 20-dimensional normalized feature vector:
- **Immediate utility & cost (8 dims)**: `u/10`, `p/10`, `cost/10`, `dist/100`, `u/max(p, 1e-6)`, `u/(cost + 0.5)`, `(u - best_u_w)/10`, `(cost - min_c_w)/10`
- **Global & worker regime (4 dims)**: `rc_w/15`, `rem_cap / max(1, rem_tasks)`, `rem_cap/1000`, `rem_tasks/1000`
- **Coverage & lookahead utility (8 dims)**: local positive degree within distance `< 40` (`local_deg/20`), next-step top-3 utilities from `j` (`nu1/10`, `nu2/10`, `nu3/10`), nearest positive task cost and utility from `j` (`nc1/10`, `ndu1/10`), 4-step nearest-positive chain return (`chain/50`), and 2-step combined utility (`(u + nu1)/20`).

Feature ablations are supported via `--variant coverage` and `--variant utility`.

## Models and training

Both neural policies select actions via deterministic pure Q-value maximization (`argmax Q(x)`) at test time:
- **`DE-DQN`**: 2-layer MLP (`20 -> 32 -> 16 -> 1`, `tanh` activations).
- **`DE-Rainbow`**: Dueling + Distributional C51 (`11` atoms on `[-10, 40]`) + residual advantage skip (`20 -> 48 -> 24 -> 11` advantage + `20 -> 11` skip, `4 -> 16 -> 11` state-value stream over regime features `x[0:1, 8:12]`).

Parameters are stored in `.npz` checkpoints using standard PyTorch `nn.Linear` `(out, in)` shapes (`udsta.agents.to_torch` loads any checkpoint into an equivalent `torch.nn.Module`). Training uses multi-setting episode-guided evolution strategies (antithetic Gaussian sampling, centered rank shaping, Adam with annealed step size) optimizing mean normalized episode net utility against the per-instance best greedy baseline across the 10-setting grid.

## Disjoint splits and independent verification

- **Training seeds**: `2022, 2023` (grid instances during ES updates); initialization seeds `2022, 2023, 2024`
- **Validation seeds**: `31001–31004` (used exclusively for checkpoint selection)
- **Test seeds**: `71001–71005` across all 10 unique grid settings (`50` test instances per profile)

Every saved route in `routes.jsonl.gz` is independently checked step-by-step by `udsta/audit.py` against raw coordinates, payments, capacities, uniqueness, positive-utility feasibility, and termination completeness.
