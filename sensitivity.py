"""Sensitivity of the simulated crossovers (final-paper feedback, Dec 2026).

The headline crossovers (519 and 164 months) are estimates under one simulated truth and one
random stream. This script measures how much they move when
  1. only the random seed changes (same truth, two new seeds, 1,000 histories per length);
  2. the truth is set to each half of the real sample (1926-1976, 1976-2026) instead of all of it;
  3. the truth itself is redrawn: 20 block-bootstrap resamples of the real months
     (12-month blocks), 200 histories per length each, giving a spread that reflects
     uncertainty about mu and Sigma.
It also gives paired bootstrap intervals for crossover differences (LW - sample,
shrink+LW - shrink) from the main run in results/final/simulation_draws.csv.

Run: .venv/bin/python sensitivity.py   (writes results/final/sensitivity_*.csv)
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import analysis as an
import baseline as base

KEY = ("sample", "shrink")


def run(lengths, mu, sigma, seed, n_sims):
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(sigma)
    equal = base.sharpe_ratio(np.full(len(mu), 0.1), mu, sigma)
    rows = []
    for t in lengths:
        for _ in range(n_sims):
            weights, _ = an.fit_all(mu + rng.standard_normal((t, len(mu))) @ chol.T)
            rows.append({"length": t, **{m: base.sharpe_ratio(weights[m][0], mu, sigma) - equal for m in an.METHODS}})
    return pd.DataFrame(rows)


def crossovers(draws):
    curve = draws.groupby("length").mean()
    lengths = curve.index.to_numpy()
    return {m: base.crossover_length(lengths, curve[m].to_numpy()) for m in an.METHODS}


# Bootstrap (over histories, paired across methods) intervals for the sample and mean-shrinkage
# crossovers and for their difference.
def crossover_intervals(draws, seed, n_boot=2000):
    rng = np.random.default_rng(seed)
    groups = [g for _, g in draws.groupby("length")]
    lengths = np.array(sorted(draws["length"].unique()))
    idx = [rng.integers(0, len(g), (n_boot, len(g))) for g in groups]
    cross = {}
    for m in ("sample", "shrink"):
        curves = np.column_stack([g[m].to_numpy()[i].mean(axis=1) for g, i in zip(groups, idx)])
        cross[m] = np.array([base.crossover_length(lengths, c) for c in curves])
    out = {}
    for name, values in (("sample", cross["sample"]), ("shrink", cross["shrink"]), ("diff", cross["shrink"] - cross["sample"])):
        out[f"{name}_low"], out[f"{name}_high"] = base.interval(values)
    return out


def paired_differences():
    draws = pd.read_csv(an.OUT / "simulation_draws.csv")
    lengths = np.array(sorted(draws["length"].unique()))
    rng = np.random.default_rng([an.SEED, 99])
    groups = [g for _, g in draws.groupby("length")]
    idx = [rng.integers(0, len(g), (base.N_BOOT, len(g))) for g in groups]
    curves = {m: np.column_stack([g[f"{m}_gap"].to_numpy()[i].mean(axis=1) for g, i in zip(groups, idx)])
              for m in an.METHODS}
    cross = {m: np.array([base.crossover_length(lengths, c) for c in curves[m]]) for m in an.METHODS}
    rows = []
    for a, b in [("lw", "sample"), ("ridge", "sample"), ("shrink_lw", "shrink"), ("shrink", "sample")]:
        d = cross[a] - cross[b]
        low, high = base.interval(d)
        rows.append({"left": a, "right": b, "point": np.nanmedian(d), "low": low, "high": high})
    return pd.DataFrame(rows)


def main():
    excess = base.load_excess_returns()
    values = excess.to_numpy()
    lengths = an.LENGTHS
    jobs, labels = [], []

    mu, sigma = base.true_parameters(excess)
    for seed in (1, 2):
        labels.append(("seed", f"seed {seed}"))
        jobs.append((mu, sigma, [an.SEED, 1000 + seed], 1000))
    half = len(values) // 2
    for name, part in (("1926-1976", values[:half]), ("1976-2026", values[half:])):
        labels.append(("subperiod", name))
        jobs.append((part.mean(axis=0), np.cov(part, rowvar=False), [an.SEED, 2000 + len(labels)], 1000))
    rng = np.random.default_rng([an.SEED, 3000])
    n_blocks = int(np.ceil(len(values) / base.BLOCK_LENGTH))
    for b in range(20):
        starts = rng.integers(0, len(values), n_blocks)
        rows = (starts[:, None] + np.arange(base.BLOCK_LENGTH)).ravel()[: len(values)] % len(values)
        boot = values[rows]
        labels.append(("bootstrap truth", f"draw {b}"))
        jobs.append((boot.mean(axis=0), np.cov(boot, rowvar=False), [an.SEED, 4000 + b], 200))

    results = Parallel(n_jobs=-1, verbose=5)(delayed(run)(lengths, m, s, seed, n) for m, s, seed, n in jobs)
    out = []
    for (kind, name), draws, (m, s, _, n) in zip(labels, results, jobs):
        theta = np.sqrt(m @ np.linalg.solve(s, m))
        equal = base.sharpe_ratio(np.full(len(m), 0.1), m, s)
        out.append({"kind": kind, "name": name, "n_sims": n, "theta": theta, "equal_sharpe": equal,
                    **{f"cross_{k}": v for k, v in crossovers(draws).items()},
                    **(crossover_intervals(draws, [an.SEED, 5000, len(out)]) if n == 1000 else {})})
    table = pd.DataFrame(out)
    table.to_csv(an.OUT / "sensitivity_crossovers.csv", index=False)
    pairs = paired_differences()
    pairs.to_csv(an.OUT / "sensitivity_paired_differences.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))
    boot = table[table["kind"] == "bootstrap truth"]
    for m in an.METHODS:
        col = boot[f"cross_{m}"]
        print(m, "bootstrap truth: median", round(col.median(), 1), "5-95%", np.nanpercentile(col, [5, 95]).round(1),
              "n crossing", col.notna().sum(), "of", len(col))
    print(pairs.round(1).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
