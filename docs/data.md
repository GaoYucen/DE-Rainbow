# Generating inputs

## Synthetic

For each seed, draw task coordinates, task payments, then initial worker positions. Coordinates are independent uniforms on [0, 400). For n tasks, the first floor(n/2) payments are uniform on [0, 1), the next floor(n/3) on [0, 5), and the remainder on [0, 10). IDs follow the draw order. Every worker gets the capacity specified for the instance.

Fixed-rate uniform benchmarks (`syn05`, `syn12`, `syn14`, `syn16`) use Python `random.Random`. The Poisson benchmark (`poisson`) uses NumPy `default_rng` with an additional vector draw of independent worker rates. The clustered urban benchmark (`syn_urban`) uses a 3×3 multi-hub layout on `[0, 400)^2` with fixed travel cost rate.

## Geographic data supplied by the user

Only process data you have permission to use. No download or network service is involved. Keep inputs, derived pools, geographic models, logs and trajectories outside the repository. The following command expects two local CSV files. Column indices below start at zero.

| Argument | File layout |
| --- | --- |
| --spots | Header followed by venue rows. Columns 2 and 3 are longitude and latitude in degrees. Column 5 is the integer visit count. |
| --orders | No header. Column 7 is a nonnegative monetary amount. |

The geographic experiments use Gowalla venues and the marginal distribution of Chengdu ride amounts from 1 November 2016. The adapter applies a bounding box of longitude −120 to −110 and latitude 30 to 40 inclusive. Task venues have 10–99 visits (inclusive) and worker venues have more than 100 visits. No geographic connection between orders and venues is assumed.

Alternatively supply an NPZ file with finite numeric arrays named `pts` (N by 2), `work` (M by 2), and `p` (L nonnegative values). All pools must be nonempty. Locations are longitude first. Each episode samples independently with replacement from each pool in that order. Two draws at one venue have distinct task IDs. Worker travel uses great-circle distance with radius 6,371 km. The two monetary quantities are interpreted in compatible units.

```bash
python -m udsta prepare --spots ../spots.csv --orders ../orders.csv --out ../pool.npz
python -m udsta train --profile geo --pool ../pool.npz --method dqn --out ../geo-model
python -m udsta evaluate --profile geo --pool ../pool.npz --models ../geo-model --out ../geo-test
python -m udsta verify ../geo-test --pool ../pool.npz
```

Use the same pool in the same order for the entire experiment. Replace geo with geo-poisson throughout for heterogeneous rates. Use rainbow in place of dqn to train the distributional model. All reported reference scores in this repository use synthetic inputs.
