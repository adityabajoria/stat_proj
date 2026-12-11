"""Full simulation grid for the random forest and MLP forecasters (same design as simulation_backtest.py).

Same 18 lengths and the same 1,000 histories per length as simulation_backtest.py (identical random streams),
so every comparison with sample / ridge / shrinkage is paired. Each history: tune by time-ordered
5-fold CV inside the history, forecast, weights = Sigma_hat^-1 forecast, score with true parameters.

Work is split into chunks of 50 histories saved to results/ml_sim_chunks/, so an interrupted
run resumes where it stopped. Takes ~1.5 h on 10 cores.
Run after simulation_backtest.py:  python ml_simulation.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import simulation_backtest as analysis
import portfolio as base
import ml_backtest as ml_models

OUT = analysis.OUT
CHUNKS = OUT / "ml_sim_chunks"
CHUNK = 50
KINDS = ("rf", "mlp")


def run_chunk(kind, length, start, mu, sigma):
    path = CHUNKS / f"{kind}_{length}_{start}.csv"
    if path.exists():
        return
    rng = np.random.default_rng([analysis.SEED, length])  # same stream as analysis.simulate_length
    chol = np.linalg.cholesky(sigma)
    equal = base.sharpe_ratio(np.full(len(mu), 1 / len(mu)), mu, sigma)
    rows = []
    for sim in range(start + CHUNK):
        history = mu + rng.standard_normal((length, len(mu))) @ chol.T  # draw every history to stay in sync
        if sim < start:
            continue
        param = ml_models.tune(kind, history)
        w = np.linalg.solve(np.cov(history, rowvar=False), ml_models.forecast(kind, param, history))
        rows.append({"length": length, "sim": sim, "model": kind, "param": param,
                     "gap": base.sharpe_ratio(w, mu, sigma) - equal})
    pd.DataFrame(rows).to_csv(path, index=False)


def summarize(ml):
    draws = pd.read_csv(OUT / "simulation_draws.csv")
    rng = np.random.default_rng([analysis.SEED, 5])
    lengths = np.array(sorted(ml["length"].unique()))
    rows, crossovers = [], []
    for kind in KINDS:
        boot_curve = []
        for length in lengths:
            run = ml[(ml["model"] == kind) & (ml["length"] == length)].sort_values("sim")
            ref = draws[draws["length"] == length].sort_values("sim")
            assert (run["sim"].to_numpy() == ref["sim"].to_numpy()).all()
            gap = run["gap"].to_numpy()
            resample = rng.integers(0, len(gap), (base.N_BOOT, len(gap)))
            boots = gap[resample].mean(axis=1)
            boot_curve.append(boots)
            row = {"length": length, "method": kind, "gap": gap.mean(), "win_rate": (gap > 0).mean(),
                   "median_param": run["param"].median(), "share_at_grid_max": (run["param"] == ml_models.GRIDS[kind][-1]).mean()}
            row["low"], row["high"] = base.interval(boots)
            for other in ("sample", "ridge"):
                diff = gap - ref[f"{other}_gap"].to_numpy()
                row[f"vs_{other}"] = diff.mean()
                row[f"vs_{other}_low"], row[f"vs_{other}_high"] = base.interval(diff[resample].mean(axis=1))
            rows.append(row)
        summary = pd.DataFrame([r for r in rows if r["method"] == kind])
        crossings = np.array([base.crossover_length(lengths, c) for c in np.column_stack(boot_curve)])
        low, high = base.interval(crossings)
        above = summary.loc[summary["low"] > 0, "length"]
        crossovers.append({"method": kind, "crossover_months": base.crossover_length(lengths, summary["gap"].to_numpy()),
                           "low": low, "high": high, "share_of_bootstraps_crossing": np.isfinite(crossings).mean(),
                           "first_length_interval_above_zero": int(above.min()) if len(above) else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(crossovers)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 30)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    mu, sigma = base.true_parameters(base.load_excess_returns())
    # Longest lengths first so the slow jobs start early.
    jobs = [delayed(run_chunk)(kind, t, s, mu, sigma) for t in sorted(analysis.LENGTHS, reverse=True)
            for kind in KINDS for s in range(0, analysis.N_SIMS, CHUNK)]
    Parallel(n_jobs=-1, verbose=2)(jobs)
    ml = pd.concat([pd.read_csv(p) for p in sorted(CHUNKS.glob("*.csv"))], ignore_index=True)
    ml.to_csv(OUT / "ml_simulation_full_draws.csv", index=False)
    summary, crossovers = summarize(ml)
    summary.to_csv(OUT / "ml_simulation_full_summary.csv", index=False)
    crossovers.to_csv(OUT / "ml_crossovers.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(crossovers.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
