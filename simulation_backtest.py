"""Main experiments: Monte Carlo simulation and rolling backtest for the sample, ridge,
Ledoit-Wolf, mean-shrinkage and mean-shrinkage + Ledoit-Wolf portfolios.

  1. Mean shrinkage (sample means pulled toward their common average, intensity chosen by
     time-ordered CV) and Ledoit-Wolf covariance shrinkage, on a dense grid of history lengths.
  2. A backtest in which every month's weights are rescaled to the same predicted volatility.
  3. Tables for the gap-vs-length figure (drawn by make_figures.py).

Reuses data loading, ridge, folds and bootstrap helpers from portfolio.py.
Run: python simulation_backtest.py   (writes results/*.csv)
"""
import numpy as np
import pandas as pd

import portfolio as base

OUT = base.RESULTS_DIR
SEED = 4020
# Dense grid: every 60 months from 60 to 960, plus two long lengths to show the plateau.
LENGTHS = tuple(range(60, 961, 60)) + (1920, 3840)
WINDOWS = (60, 120, 240)
N_SIMS = 1000
LAMBDAS = np.linspace(0, 1, 21)  # mean-shrinkage intensities: 0 = sample means, 1 = all equal
METHODS = ("sample", "ridge", "lw", "shrink", "shrink_lw")
LABELS = {
    "sample": "Sample", "ridge": "Ridge forecast", "lw": "Ledoit-Wolf covariance",
    "shrink": "Mean shrinkage", "shrink_lw": "Mean shrinkage + Ledoit-Wolf",
}


# Ledoit-Wolf (2004): shrink the ML covariance toward (average variance) x identity.
def ledoit_wolf(history):
    x = history - history.mean(axis=0)
    n, p = x.shape
    s = x.T @ x / n
    target = np.trace(s) / p
    d2 = np.sum((s - target * np.eye(p)) ** 2)
    b2 = sum(np.sum((np.outer(row, row) - s) ** 2) for row in x) / n**2
    intensity = min(b2, d2) / d2
    return intensity * target * np.eye(p) + (1 - intensity) * s, intensity


# Means pulled toward their cross-sectional average by lam (0 = none, 1 = all equal).
def shrink_means(means, lam):
    return (1 - lam) * means + lam * means.mean()


# Pick lam by time-ordered CV: train means on earlier months, score squared error on later ones.
def tune_mean_shrinkage(history):
    errors = np.zeros(len(LAMBDAS))
    for train, valid in base.time_ordered_folds(len(history), base.N_FOLDS):
        means = history[train].mean(axis=0)
        predictions = (1 - LAMBDAS)[:, None] * means + LAMBDAS[:, None] * means.mean()
        errors += ((history[valid][None] - predictions[:, None]) ** 2).mean(axis=(1, 2))
    return LAMBDAS[np.argmin(errors)]


# Every method's weights (and the covariance it predicts risk with) from one history.
def fit_all(history):
    means = history.mean(axis=0)
    sample_cov = np.cov(history, rowvar=False)
    lw_cov, lw_intensity = ledoit_wolf(history)
    forecast, alpha = base.ridge_forecast(history)
    lam = tune_mean_shrinkage(history)
    shrunk = shrink_means(means, lam)
    solve = np.linalg.solve
    weights = {
        "sample": (solve(sample_cov, means), sample_cov),
        "ridge": (solve(sample_cov, forecast), sample_cov),
        "lw": (solve(lw_cov, means), lw_cov),
        "shrink": (solve(sample_cov, shrunk), sample_cov),
        "shrink_lw": (solve(lw_cov, shrunk), lw_cov),
    }
    tuning = {"alpha": alpha, "lambda": lam, "lw_intensity": lw_intensity}
    return weights, tuning


# Monte Carlo at one length; all methods see the same histories (paired comparisons).
def simulate_length(length, mu, sigma):
    rng = np.random.default_rng([SEED, length])
    chol = np.linalg.cholesky(sigma)
    equal_sharpe = base.sharpe_ratio(np.full(len(mu), 1 / len(mu)), mu, sigma)
    records = []
    for sim in range(N_SIMS):
        history = mu + rng.standard_normal((length, len(mu))) @ chol.T
        weights, tuning = fit_all(history)
        row = {"length": length, "sim": sim, **tuning}
        for method, (w, _) in weights.items():
            row[f"{method}_gap"] = base.sharpe_ratio(w, mu, sigma) - equal_sharpe
        plug_in = weights["sample"][0] * length / (length - 1)  # ML-covariance weights for Kan-Zhou
        row["plug_in_mean"], row["plug_in_variance"] = plug_in @ mu, plug_in @ sigma @ plug_in
        records.append(row)
    return pd.DataFrame(records)


# Mean gap vs 1/N and vs the sample portfolio at each length, with bootstrap intervals.
def summarize_simulation(draws, rng):
    rows, boot_curves = [], {m: [] for m in METHODS}
    for length, run in draws.groupby("length"):
        resample = rng.integers(0, len(run), (base.N_BOOT, len(run)))
        for method in METHODS:
            gap = run[f"{method}_gap"].to_numpy()
            boots = gap[resample].mean(axis=1)
            boot_curves[method].append(boots)
            low, high = base.interval(boots)
            vs_sample = gap - run["sample_gap"].to_numpy()
            vs_low, vs_high = base.interval(vs_sample[resample].mean(axis=1))
            rows.append({"length": length, "method": method, "gap": gap.mean(), "low": low, "high": high,
                         "win_rate": (gap > 0).mean(), "vs_sample": vs_sample.mean(),
                         "vs_sample_low": vs_low, "vs_sample_high": vs_high})
    summary = pd.DataFrame(rows)
    lengths = np.array(sorted(draws["length"].unique()))
    crossovers = []
    for method in METHODS:
        curve = summary.loc[summary["method"] == method].sort_values("length")
        crossings = np.array([base.crossover_length(lengths, row) for row in np.column_stack(boot_curves[method])])
        low, high = base.interval(crossings)
        above = curve.loc[curve["low"] > 0, "length"]
        crossovers.append({"method": method, "crossover_months": base.crossover_length(lengths, curve["gap"].to_numpy()),
                           "low": low, "high": high, "share_of_bootstraps_crossing": np.isfinite(crossings).mean(),
                           "first_length_interval_above_zero": int(above.min()) if len(above) else np.nan})
    return summary, pd.DataFrame(crossovers)


# Rolling backtest: fit on the last `window` months, earn the next month. Raw and vol-scaled returns.
def rolling_backtest(excess, window):
    returns = excess.to_numpy()
    equal = np.full(returns.shape[1], 1 / returns.shape[1])
    records = []
    for t in range(window, len(returns)):
        history = returns[t - window : t]
        weights, tuning = fit_all(history)
        row = {"month": excess.index[t], "1/N": equal @ returns[t], **tuning}
        sample_cov = weights["sample"][1]
        row["1/N_scaled"] = equal @ returns[t] / np.sqrt(equal @ sample_cov @ equal)
        for method, (w, cov) in weights.items():
            row[f"{method}_raw"] = w @ returns[t]
            row[f"{method}_raw_weight_sum"] = w.sum()
            # Positive rescaling to one unit of predicted (monthly) volatility: no sign flips.
            row[method] = w @ returns[t] / np.sqrt(w @ cov @ w)
        records.append(row)
    return pd.DataFrame(records).set_index("month")


# Realized Sharpe of each column minus a reference column, with paired 12-month block bootstrap.
def summarize_backtest(backtest, window, rng):
    indices = base.block_indices(len(backtest), rng)
    pairs = [(m, "1/N") for m in METHODS] + [(f"{m}_raw", "1/N") for m in ("sample", "ridge")]
    pairs += [(m, "sample") for m in METHODS[1:]] + [("1/N_scaled", "1/N")]
    rows = []
    for left, right in pairs:
        a, b = backtest[left].to_numpy(), backtest[right].to_numpy()
        gap = base.monthly_sharpe(a) - base.monthly_sharpe(b)
        low, high = base.interval(base.monthly_sharpe(a[indices]) - base.monthly_sharpe(b[indices]))
        rows.append({"window": window, "left": left, "right": right, "first_month": str(backtest.index[0]),
                     "months_scored": len(backtest), "left_sharpe": base.monthly_sharpe(a),
                     "right_sharpe": base.monthly_sharpe(b), "gap": gap, "low": low, "high": high,
                     "tie": bool(low <= 0 <= high)})
    return pd.DataFrame(rows)


# Concentration of realized returns: share of the raw portfolio's squared return from its top 5% months.
def concentration(backtest, window):
    rows = []
    for method in ("sample", "ridge"):
        sums = backtest[f"{method}_raw_weight_sum"].abs()
        squared = np.sort(backtest[f"{method}_raw"].to_numpy() ** 2)[::-1]
        top = int(np.ceil(0.05 * len(squared)))
        rows.append({"window": window, "method": method, "weight_sum_min": sums.min(), "weight_sum_median": sums.median(),
                     "weight_sum_max": sums.max(), "top5pct_share_of_squared_returns": squared[:top].sum() / squared.sum()})
    return rows


def tuning_summary(values, label, name):
    q25, q50, q75 = np.percentile(values, [25, 50, 75])
    return {"setting": label, "parameter": name, "q25": q25, "median": q50, "q75": q75}


def main():
    pd.set_option("display.width", 250, "display.max_columns", 30)
    OUT.mkdir(parents=True, exist_ok=True)
    excess = base.load_excess_returns()
    mu, sigma = base.true_parameters(excess)

    draws = pd.concat([simulate_length(t, mu, sigma) for t in LENGTHS], ignore_index=True)
    draws.to_csv(OUT / "simulation_draws.csv", index=False)
    summary, crossovers = summarize_simulation(draws, np.random.default_rng([SEED, 1]))
    check = base.kan_zhou_check(draws, mu, sigma)

    tuning_rows = []
    for t, run in draws.groupby("length"):
        for name in ("lambda", "lw_intensity", "alpha"):
            tuning_rows.append(tuning_summary(run[name], f"simulation T={t}", name))

    backtests, conc = [], []
    for window in WINDOWS:
        bt = rolling_backtest(excess, window)
        bt.to_csv(OUT / f"backtest_returns_{window}.csv")
        backtests.append(summarize_backtest(bt, window, np.random.default_rng([SEED, 2, window])))
        conc += concentration(bt, window)
        for name in ("lambda", "lw_intensity", "alpha"):
            tuning_rows.append(tuning_summary(bt[name], f"real window={window}", name))

    tables = {"simulation_summary": summary, "crossovers": crossovers, "kan_zhou_check": check,
              "backtest_summary": pd.concat(backtests, ignore_index=True), "raw_weight_concentration": pd.DataFrame(conc),
              "tuning": pd.DataFrame(tuning_rows)}
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
