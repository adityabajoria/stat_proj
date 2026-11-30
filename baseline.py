from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURE_PATH = ROOT / "baseline.png"

SEED = 4020
LENGTHS = (60, 240, 960, 3840)
WINDOWS = (60, 120)
N_SIMS = 1000
N_BOOT = 5000
N_FOLDS = 5
BLOCK_LENGTH = 12
ALPHAS = np.logspace(-2, 4, 13)
COMPARISONS = [
    ("sample", "1/N"),
    ("ridge", "1/N"),
    ("ridge", "sample"),
    ("sample_unit_risk", "1/N"),
    ("ridge_unit_risk", "1/N"),
    ("ridge_unit_risk", "sample_unit_risk"),
]

BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
STYLES = {"sample": (BLUE, "o", "Sample mean-variance"), "ridge": (ORANGE, "s", "Ridge forecast")}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlelocation": "left", "axes.titlesize": 12, "axes.titlecolor": INK,
})


# Read the first dated table in a Ken French CSV (value-weighted monthly for the industry file).
def read_first_table(path):
    lines = path.read_text().splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith(","))
    end = next(i for i in range(header + 1, len(lines)) if not lines[i].strip())
    table = pd.read_csv(path, skiprows=header, nrows=end - header - 1, index_col=0, skipinitialspace=True)
    table.index = pd.PeriodIndex(table.index.astype(str), freq="M", name="month")
    return table


# Build the months-by-industries table of returns minus the T-bill rate.
def load_excess_returns():
    industries = read_first_table(DATA_DIR / "10_Industry_Portfolios.csv").replace([-99.99, -999.0], np.nan)
    risk_free = read_first_table(DATA_DIR / "F-F_Research_Data_Factors.csv")["RF"]
    excess = industries.sub(risk_free.reindex(industries.index), axis=0)
    full_range = pd.period_range(excess.index[0], excess.index[-1], freq="M")
    if excess.isna().any().any() or not excess.index.equals(full_range):
        raise ValueError("returns contain gaps or missing values")
    return excess


# The full-sample mean and covariance, treated as the truth in the simulation.
def true_parameters(excess):
    return excess.mean().to_numpy(), excess.cov().to_numpy()


# Sharpe ratio of fixed weights under a given mean and covariance.
def sharpe_ratio(weights, mu, sigma):
    return weights @ mu / np.sqrt(weights @ sigma @ weights)


# Mean-variance weights: inverse covariance times mean, not normalized.
def mean_variance_weights(mean, cov):
    return np.linalg.solve(cov, mean)


# Rescale weights to one unit of estimated risk (sensitivity check only).
def unit_risk(weights, cov):
    return weights / np.sqrt(weights @ cov @ weights)


# Forward-chaining folds: always train on earlier rows and validate on later ones.
def time_ordered_folds(n_rows, n_folds):
    size = n_rows // (n_folds + 1)
    edges = [n_rows - (n_folds - i) * size for i in range(n_folds + 1)]
    return [(np.arange(edges[i]), np.arange(edges[i], edges[i + 1])) for i in range(n_folds)]


# Ridge predictions for every alpha at once, standardizing with training data only.
def ridge_predictions(x_train, y_train, x_new, alphas):
    center, scale = x_train.mean(axis=0), x_train.std(axis=0)
    y_center = y_train.mean(axis=0)
    u, s, vt = np.linalg.svd((x_train - center) / scale, full_matrices=False)
    shrink = s / (s**2 + len(x_train) * alphas[:, None])
    coefficients = shrink[:, :, None] * (u.T @ (y_train - y_center))
    return y_center + ((x_new - center) / scale @ vt.T) @ coefficients


# Tune alpha by time-ordered CV, then forecast next month from the latest month.
def ridge_forecast(history):
    x, y = history[:-1], history[1:]
    errors = np.zeros(len(ALPHAS))
    for train, valid in time_ordered_folds(len(x), N_FOLDS):
        predictions = ridge_predictions(x[train], y[train], x[valid], ALPHAS)
        errors += ((predictions - y[valid]) ** 2).mean(axis=(1, 2))
    alpha = ALPHAS[np.argmin(errors)]
    return ridge_predictions(x, y, history[-1:], np.array([alpha]))[0, 0], alpha


# Fit both portfolios from one history; shared by the simulation and the backtest.
def fit_portfolios(history):
    cov = np.cov(history, rowvar=False)
    forecast, alpha = ridge_forecast(history)
    return mean_variance_weights(history.mean(axis=0), cov), mean_variance_weights(forecast, cov), cov, alpha


# Monte Carlo: draw fake histories, fit on each, score against the true parameters.
def simulate_length(length, mu, sigma, n_sims, rng):
    chol = np.linalg.cholesky(sigma)
    equal_sharpe = sharpe_ratio(np.full(len(mu), 1 / len(mu)), mu, sigma)
    records = []
    for sim in range(n_sims):
        history = mu + rng.standard_normal((length, len(mu))) @ chol.T
        sample, ridge, _, alpha = fit_portfolios(history)
        plug_in = sample * length / (length - 1)
        records.append({
            "length": length,
            "sim": sim,
            "sample_gap": sharpe_ratio(sample, mu, sigma) - equal_sharpe,
            "ridge_gap": sharpe_ratio(ridge, mu, sigma) - equal_sharpe,
            "alpha": alpha,
            "plug_in_mean": plug_in @ mu,
            "plug_in_variance": plug_in @ sigma @ plug_in,
        })
    return pd.DataFrame(records)


# Rolling backtest: fit on the past window, then earn the next real month.
def rolling_backtest(excess, window):
    returns = excess.to_numpy()
    records = []
    for t in range(window, len(returns)):
        sample, ridge, cov, alpha = fit_portfolios(returns[t - window : t])
        records.append({
            "month": excess.index[t],
            "1/N": returns[t].mean(),
            "sample": sample @ returns[t],
            "ridge": ridge @ returns[t],
            "sample_unit_risk": unit_risk(sample, cov) @ returns[t],
            "ridge_unit_risk": unit_risk(ridge, cov) @ returns[t],
            "alpha": alpha,
        })
    return pd.DataFrame(records).set_index("month")


# Resample the runs with replacement and return the mean of each resample.
def bootstrap_means(values, rng):
    return values[rng.integers(0, len(values), (N_BOOT, len(values)))].mean(axis=1)


# 95% percentile interval.
def interval(samples):
    return np.nanpercentile(samples, [2.5, 97.5])


# Interpolate (on log length) where a gap curve first crosses zero.
def crossover_length(lengths, gaps):
    logs = np.log(lengths)
    for i in range(len(lengths) - 1):
        if gaps[i] < 0 <= gaps[i + 1]:
            return float(np.exp(logs[i] - gaps[i] / (gaps[i + 1] - gaps[i]) * (logs[i + 1] - logs[i])))
    return np.nan


# Mean gaps with paired bootstrap intervals, plus each method's crossover length.
def summarize_simulation(draws, rng):
    lengths = sorted(draws["length"].unique())
    rows, curves = [], {"sample": [], "ridge": []}
    for length in lengths:
        run = draws[draws["length"] == length]
        gaps = {
            "sample - 1/N": run["sample_gap"].to_numpy(),
            "ridge - 1/N": run["ridge_gap"].to_numpy(),
            "ridge - sample": (run["ridge_gap"] - run["sample_gap"]).to_numpy(),
        }
        for label, values in gaps.items():
            samples = bootstrap_means(values, rng)
            low, high = interval(samples)
            standard_error = values.std(ddof=1) / np.sqrt(len(values))
            rows.append({"length": length, "comparison": label, "mean": values.mean(),
                         "standard_error": standard_error, "low": low, "high": high})
            if label.endswith("1/N"):
                curves[label.split()[0]].append(samples)
    summary = pd.DataFrame(rows)
    crossovers = []
    for method, boot_curve in curves.items():
        curve = summary.loc[summary["comparison"] == f"{method} - 1/N", "mean"].to_numpy()
        crossings = np.array([crossover_length(lengths, row) for row in np.column_stack(boot_curve)])
        low, high = interval(crossings)
        crossovers.append({"method": method, "crossover_months": crossover_length(lengths, curve), "low": low,
                           "high": high, "share_of_bootstraps_crossing": np.isfinite(crossings).mean()})
    return summary, pd.DataFrame(crossovers)


# How many standard errors the simulated average sits from a formula value.
def z_score(values, target):
    return (values.mean() - target) / (values.std(ddof=1) / np.sqrt(len(values)))


# Compare the simulated plug-in portfolio with the Kan-Zhou closed-form moments.
def kan_zhou_check(draws, mu, sigma):
    theta_squared = mu @ np.linalg.solve(sigma, mu)
    n = len(mu)
    equal_sharpe = sharpe_ratio(np.full(n, 1 / n), mu, sigma)
    rows = []
    for t, run in draws.groupby("length"):
        mean = t / (t - n - 2) * theta_squared
        variance = t**2 * (t - 2) / ((t - n - 1) * (t - n - 2) * (t - n - 4)) * (theta_squared + n / t)
        utility = run["plug_in_mean"] - run["plug_in_variance"] / 2
        rows.append({
            "length": t,
            "mean_formula": mean,
            "mean_simulated": run["plug_in_mean"].mean(),
            "mean_z": z_score(run["plug_in_mean"], mean),
            "variance_formula": variance,
            "variance_simulated": run["plug_in_variance"].mean(),
            "variance_z": z_score(run["plug_in_variance"], variance),
            "utility_formula": mean - variance / 2,
            "utility_simulated": utility.mean(),
            "utility_z": z_score(utility, mean - variance / 2),
            "sharpe_gap_moment_ratio": mean / np.sqrt(variance) - equal_sharpe,
            "sharpe_gap_simulated": run["sample_gap"].mean(),
        })
    return pd.DataFrame(rows)


# Circular block bootstrap: row numbers made of 12-month chunks, shared by all portfolios.
def block_indices(n_rows, rng):
    starts = rng.integers(0, n_rows, (N_BOOT, int(np.ceil(n_rows / BLOCK_LENGTH))))
    return ((starts[:, :, None] + np.arange(BLOCK_LENGTH)) % n_rows).reshape(N_BOOT, -1)[:, :n_rows]


# Realized monthly Sharpe ratio of a return series.
def monthly_sharpe(returns):
    return returns.mean(axis=-1) / returns.std(axis=-1, ddof=1)


# Sharpe gaps between portfolios with block-bootstrap intervals; a tie means 0 is inside.
def summarize_backtest(backtest, window, rng):
    indices = block_indices(len(backtest), rng)
    rows = []
    for left, right in COMPARISONS:
        a, b = backtest[left].to_numpy(), backtest[right].to_numpy()
        low, high = interval(monthly_sharpe(a[indices]) - monthly_sharpe(b[indices]))
        rows.append({"window": window, "comparison": f"{left} - {right}", "first_month": str(backtest.index[0]),
                     "months_scored": len(backtest), "left_sharpe": monthly_sharpe(a), "right_sharpe": monthly_sharpe(b),
                     "gap": monthly_sharpe(a) - monthly_sharpe(b), "low": low, "high": high, "tie": bool(low <= 0 <= high)})
    return pd.DataFrame(rows)


# Summarize which penalties cross-validation chose.
def alpha_summary(alphas, label):
    q25, q75 = np.percentile(np.log10(alphas), [25, 75])
    return {"setting": label, "median_alpha": float(np.median(alphas)), "log10_alpha_q25": float(q25),
            "log10_alpha_q75": float(q75), "share_at_largest_alpha": float(np.mean(alphas == ALPHAS[-1]))}


# Left panel: simulated Sharpe gap against history length, with the Kan-Zhou overlay.
def plot_simulation(axis, summary, check):
    for method, (color, marker, label) in STYLES.items():
        curve = summary[summary["comparison"] == f"{method} - 1/N"]
        axis.fill_between(curve["length"], curve["low"], curve["high"], color=color, alpha=0.18, linewidth=0)
        axis.plot(curve["length"], curve["mean"], color=color, marker=marker, linewidth=2, markersize=6,
                  markeredgecolor=SURFACE, label=label)
    axis.scatter(check["length"], check["sharpe_gap_moment_ratio"], marker="D", s=52, facecolors="none",
                 edgecolors=INK, linewidths=1.2, zorder=5, label="Kan-Zhou moments")
    axis.axhline(0, color=MUTED, linewidth=1.2, linestyle="--")
    axis.annotate("1/N", (LENGTHS[0], 0), xytext=(2, 5), textcoords="offset points", color=MUTED)
    axis.set_xscale("log")
    axis.set_xticks(LENGTHS, [f"{length:,}" for length in LENGTHS])
    axis.minorticks_off()
    axis.set(xlabel="Months of history", ylabel="True monthly Sharpe minus 1/N's",
             title="Simulation: 1,000 runs per length")
    axis.legend(frameon=False, loc="lower right")


# Right panel: real-data Sharpe gaps with block-bootstrap intervals.
def plot_backtest(axis, backtests):
    positions = {60: 1, 120: 0}
    for window, center in positions.items():
        for (method, (color, marker, _)), offset in zip(STYLES.items(), (0.13, -0.13)):
            row = backtests[(backtests["window"] == window) & (backtests["comparison"] == f"{method} - 1/N")].iloc[0]
            y = center + offset
            axis.plot([row["low"], row["high"]], [y, y], color=color, linewidth=2)
            axis.plot(row["gap"], y, marker=marker, color=color, markersize=8, markeredgecolor=SURFACE)
            axis.annotate(f"{row['gap']:+.3f}", (row["high"], y), xytext=(6, 0), textcoords="offset points",
                          va="center", color=INK, fontsize=9)
    axis.axvline(0, color=MUTED, linewidth=1.2, linestyle="--")
    axis.set_yticks(list(positions.values()), [f"{window}-month window" for window in positions])
    axis.set_ylim(-0.6, 1.6)
    axis.margins(x=0.16)
    axis.grid(False, axis="y")
    axis.set(xlabel="Realized monthly Sharpe minus 1/N's", title="Real data: rolling windows, 12-month block bootstrap")


# Run everything: reproduce the Sharpes, simulate, backtest, save tables and the figure.
def main():
    pd.set_option("display.width", 220, "display.max_columns", 30)
    RESULTS_DIR.mkdir(exist_ok=True)
    excess = load_excess_returns()
    mu, sigma = true_parameters(excess)
    best_sharpe = np.sqrt(mu @ np.linalg.solve(sigma, mu))
    equal_sharpe = sharpe_ratio(np.full(len(mu), 1 / len(mu)), mu, sigma)
    print(f"months={len(excess)} assets={excess.shape[1]} range={excess.index[0]}..{excess.index[-1]}")
    print(f"missing={int(excess.isna().sum().sum())} best_sharpe={best_sharpe:.3f} equal_sharpe={equal_sharpe:.3f}")

    streams = np.random.SeedSequence(SEED).spawn(len(LENGTHS) + len(WINDOWS) + 1)
    rngs = [np.random.default_rng(stream) for stream in streams]
    draws = pd.concat([simulate_length(t, mu, sigma, N_SIMS, rngs[i]) for i, t in enumerate(LENGTHS)], ignore_index=True)
    summary, crossovers = summarize_simulation(draws, rngs[len(LENGTHS)])
    check = kan_zhou_check(draws, mu, sigma)

    backtests = []
    alpha_rows = [alpha_summary(draws.loc[draws["length"] == t, "alpha"].to_numpy(), f"simulation T={t}") for t in LENGTHS]
    for i, window in enumerate(WINDOWS, start=len(LENGTHS) + 1):
        backtest = rolling_backtest(excess, window)
        backtest.to_csv(RESULTS_DIR / f"backtest_returns_{window}.csv")
        backtests.append(summarize_backtest(backtest, window, rngs[i]))
        alpha_rows.append(alpha_summary(backtest["alpha"].to_numpy(), f"real window={window}"))
    backtests = pd.concat(backtests, ignore_index=True)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    plot_simulation(axes[0], summary, check)
    plot_backtest(axes[1], backtests)
    figure.savefig(FIGURE_PATH, dpi=200)

    draws.to_csv(RESULTS_DIR / "simulation_draws.csv", index=False)
    tables = {"simulation_summary": summary, "crossovers": crossovers, "kan_zhou_check": check,
        "backtest_summary": backtests, "ridge_alpha": pd.DataFrame(alpha_rows)}
    for name, table in tables.items():
        table.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
