# UDSTA · DE-DQN and DE-Rainbow

Official code repository for **UDSTA** (*DE-DQN* and *DE-Rainbow*), accompanying [APWeb-WAIM 2022](https://doi.org/10.1007/978-3-031-25158-0_22) and [World Wide Web 2025](https://doi.org/10.1007/s11280-024-01325-9).

Each worker moves between assigned tasks. A move earns the task payment minus the travel cost from the worker's current location. The simulator enforces unique task assignments, worker capacity limits, and strictly positive step utility, maximizing total net utility across all workers.

## Quick start

Requires Python 3.10+, NumPy, a C++17 compiler, and Make. No GPU or external dataset is required. Checkpoint arrays use standard PyTorch `nn.Linear` `(out, in)` layouts (`udsta.agents.to_torch` loads any saved `.npz` into an equivalent `torch.nn.Module`).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make smoke PYTHON=python
```

The smoke test compiles the C++17 feature extractor (`udsta/features.cpp`), runs all unit tests, trains both policies briefly, and verifies every simulated route step-by-step in a temporary directory.

## Reproduce the synthetic benchmark

```bash
python -m udsta evaluate --profile syn_urban --grid --out runs/syn_urban
python -m udsta verify runs/syn_urban --reference
python -m udsta.plot runs/syn_urban/scores.csv runs/syn_urban/syn_urban.svg
```

Both `DE-DQN` and `DE-Rainbow` use deterministic Q-value selection (`argmax Q(x)`) at test time, with disjoint training (`2022–2023`), validation (`31001–31004`), and unseen test (`71001–71005`) splits across all ten grid settings. Every trajectory is verified step-by-step by `udsta/audit.py`.

## Synthetic results (`syn_urban`, 450 routes / 187,955 moves verified)

Results average five unseen test instances (`71001–71005`) per setting, then weight the ten unique grid settings equally. Network rows average three independent training initializations (`2022, 2023, 2024`); `±` denotes the sample SD across initializations in percentage points, and the last column lists strict wins out of ten against the per-setting best greedy baseline (`max(UP, DisGreedy, PftGreedy)`).

| Policy | Mean net utility | vs UP | vs best greedy | Settings above best greedy |
| --- | ---: | ---: | ---: | ---: |
| UP | 584.55 | +0.00% | -0.26% | — |
| DisGreedy | 528.91 | -10.51% | -10.77% | — |
| PftGreedy | 558.22 | -4.43% | -4.67% | — |
| DE-DQN | 735.55 | +25.80 ± 0.57% | +25.49% | 10 / 10 / 10 |
| DE-Rainbow | 785.69 | +34.34 ± 1.13% | +34.00% | 10 / 10 / 10 |

![Relative net utility on syn_urban](docs/syn_urban.svg)

## Reference files and documentation

- [Protocol and training details](docs/protocol.md) describe the candidate pool, features, networks, training splits, and CLI options.
- [Data interface](docs/data.md) documents the synthetic generator and local geographic pool builder (`prepare`). No external or private datasets are bundled.
- [Checkpoint manifest](reference/weights.json) records all 6 pretrained synthetic models and SHA-256 digests.
- [Bibliography](CITATION.bib) cites both publications. Released under the [MIT License](LICENSE); see [NOTICE.md](NOTICE.md) for third-party and dataset notes.
