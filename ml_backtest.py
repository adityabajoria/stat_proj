"""Nonlinear ML forecasters (random forest, MLP) vs ridge, the linear baseline forecaster.

Each model forecasts next month's 10 industry excess returns from this month's 10 returns
(the same inputs and output as ridge); the forecast replaces the sample mean in Sigma^-1 mu.

  Backtest (main): rolling windows 60/120/240, volatility-scaled weights, paired with simulation_backtest.py's
                   backtest months. Hyperparameters retuned every 12 months by time-ordered 5-fold CV
                   inside the window; models refit every month on the window only.
  Simulation (check): first 200 histories at T = 120 and 480 (identical to simulation_backtest.py's draws),
                   tuned by the same CV inside each history, scored with the true parameters.

Run after simulation_backtest.py:  python ml_backtest.py   (writes results/ml_*.csv)
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

import simulation_backtest as analysis
import portfolio as base

OUT = analysis.OUT
SEED = analysis.SEED
GRIDS = {
    "rf": [3, 10, 30, 100],          # min_samples_leaf; 100 = (nearly) one leaf = predict the training mean
    "mlp": [0.1, 1.0, 10.0, 100.0],  # L2 penalty (weight decay)
}
RETUNE_EVERY = 12
SIM_LENGTHS = (120, 480)
SIM_HISTORIES = 200


def make_model(kind, param):
    if kind == "rf":
        return RandomForestRegressor(n_estimators=100, min_samples_leaf=param, max_features=0.33,
                                     random_state=SEED, n_jobs=1)
    return MLPRegressor(hidden_layer_sizes=(16,), alpha=param, solver="lbfgs", max_iter=1000, random_state=SEED)


# Fit on (x_train -> y_train) and predict x_new. Inputs and outputs standardized with training data only.
def fit_predict(kind, param, x_train, y_train, x_new):
    x_mean, x_std = x_train.mean(axis=0), x_train.std(axis=0)
    y_mean, y_std = y_train.mean(axis=0), y_train.std(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = make_model(kind, param).fit((x_train - x_mean) / x_std, (y_train - y_mean) / y_std)
    return y_mean + y_std * model.predict((x_new - x_mean) / x_std)


# Time-ordered CV (same folds as ridge): pick the grid value with the lowest validation squared error.
def tune(kind, history):
    x, y = history[:-1], history[1:]
    errors = np.zeros(len(GRIDS[kind]))
    for train, valid in base.time_ordered_folds(len(x), base.N_FOLDS):
        for j, param in enumerate(GRIDS[kind]):
            errors[j] += ((fit_predict(kind, param, x[train], y[train], x[valid]) - y[valid]) ** 2).mean()
    return GRIDS[kind][int(np.argmin(errors))]


# Forecast next month from the last month of the history, with a given hyperparameter.
def forecast(kind, param, history):
    return fit_predict(kind, param, history[:-1], history[1:], history[-1:])[0]


# One window length of the backtest for one model.
def backtest_model(kind, returns, index, window):
    rows, param = [], None
    for k, t in enumerate(range(window, len(returns))):
        history = returns[t - window : t]
        if k % RETUNE_EVERY == 0:
            param = tune(kind, history)
        f = forecast(kind, param, history)
        cov = np.cov(history, rowvar=False)
        w = np.linalg.solve(cov, f)
        rows.append({"month": str(index[t]), "window": window, "model": kind, "param": param,
                     "return": w @ returns[t] / np.sqrt(w @ cov @ w),
                     "sq_error": ((returns[t] - f) ** 2).sum(),
                     "sq_error_mean": ((returns[t] - history.mean(axis=0)) ** 2).sum()})
    return pd.DataFrame(rows)


# Ridge's forecast errors on the same months (for out-of-sample R^2; ridge retuned monthly as in simulation_backtest.py).
def ridge_errors(returns, index, window):
    rows = []
    for t in range(window, len(returns)):
        history = returns[t - window : t]
        f, _ = base.ridge_forecast(history)
        rows.append({"month": str(index[t]), "window": window, "model": "ridge",
                     "sq_error": ((returns[t] - f) ** 2).sum(),
                     "sq_error_mean": ((returns[t] - history.mean(axis=0)) ** 2).sum()})
    return pd.DataFrame(rows)


def simulate(kind, length, mu, sigma):
    rng = np.random.default_rng([SEED, length])  # same stream as analysis.simulate_length
    chol = np.linalg.cholesky(sigma)
    equal = base.sharpe_ratio(np.full(len(mu), 1 / len(mu)), mu, sigma)
    rows = []
    for sim in range(SIM_HISTORIES):
        history = mu + rng.standard_normal((length, len(mu))) @ chol.T
        param = tune(kind, history)
        w = np.linalg.solve(np.cov(history, rowvar=False), forecast(kind, param, history))
        rows.append({"length": length, "sim": sim, "model": kind, "param": param,
                     "gap": base.sharpe_ratio(w, mu, sigma) - equal})
    return pd.DataFrame(rows)


def paired_interval(a, b, indices):
    gap = base.monthly_sharpe(a) - base.monthly_sharpe(b)
    low, high = base.interval(base.monthly_sharpe(a[indices]) - base.monthly_sharpe(b[indices]))
    return gap, low, high


def summarize_backtest(ml):
    rows, r2_rows = [], []
    for window, block in ml.groupby("window"):
        main = pd.read_csv(OUT / f"backtest_returns_{window}.csv")
        series = {"1/N": main["1/N"].to_numpy(), "sample": main["sample"].to_numpy(), "ridge": main["ridge"].to_numpy()}
        for kind in ("rf", "mlp"):
            series[kind] = block[block["model"] == kind]["return"].to_numpy()
        indices = base.block_indices(len(main), np.random.default_rng([SEED, 3, window]))
        for left in ("ridge", "rf", "mlp"):
            for right in ("1/N", "sample", "ridge"):
                if left == right:
                    continue
                gap, low, high = paired_interval(series[left], series[right], indices)
                rows.append({"window": window, "left": left, "right": right, "left_sharpe": base.monthly_sharpe(series[left]),
                             "gap": gap, "low": low, "high": high, "tie": bool(low <= 0 <= high)})
        for kind, errs in block.groupby("model"):
            if "sq_error" not in errs or errs["sq_error"].isna().all():
                continue
            e, e0 = errs["sq_error"].to_numpy(), errs["sq_error_mean"].to_numpy()
            boots = 1 - e[indices].sum(axis=1) / e0[indices].sum(axis=1)
            low, high = base.interval(boots)
            r2_rows.append({"window": window, "model": kind, "r2_oos": 1 - e.sum() / e0.sum(), "low": low, "high": high})
    return pd.DataFrame(rows), pd.DataFrame(r2_rows)


def summarize_simulation(sim):
    draws = pd.read_csv(OUT / "simulation_draws.csv")
    rng = np.random.default_rng([SEED, 4])
    rows = []
    for (length, kind), run in sim.groupby(["length", "model"]):
        run = run.sort_values("sim")
        ref = draws[(draws["length"] == length) & (draws["sim"] < SIM_HISTORIES)].sort_values("sim")
        resample = rng.integers(0, len(run), (base.N_BOOT, len(run)))
        gaps = {"1/N": run["gap"].to_numpy(),
                "sample": run["gap"].to_numpy() - ref["sample_gap"].to_numpy(),
                "ridge": run["gap"].to_numpy() - ref["ridge_gap"].to_numpy()}
        for right, values in gaps.items():
            low, high = base.interval(values[resample].mean(axis=1))
            rows.append({"length": length, "model": kind, "vs": right, "mean": values.mean(), "low": low, "high": high})
        rows.append({"length": length, "model": kind, "vs": "median_param", "mean": run["param"].median()})
    # Reference rows: sample and ridge on the same 200 histories.
    for length in SIM_LENGTHS:
        ref = draws[(draws["length"] == length) & (draws["sim"] < SIM_HISTORIES)]
        for method in ("sample", "ridge"):
            values = ref[f"{method}_gap"].to_numpy()
            low, high = base.interval(values[rng.integers(0, len(values), (base.N_BOOT, len(values)))].mean(axis=1))
            rows.append({"length": length, "model": method, "vs": "1/N", "mean": values.mean(), "low": low, "high": high})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 250, "display.max_columns", 30)
    excess = base.load_excess_returns()
    returns, index = excess.to_numpy(), excess.index
    mu, sigma = base.true_parameters(excess)

    jobs = [delayed(backtest_model)(kind, returns, index, w) for kind in ("rf", "mlp") for w in analysis.WINDOWS]
    jobs += [delayed(ridge_errors)(returns, index, w) for w in analysis.WINDOWS]
    jobs += [delayed(simulate)(kind, t, mu, sigma) for kind in ("rf", "mlp") for t in SIM_LENGTHS]
    results = Parallel(n_jobs=-1, verbose=5)(jobs)
    n_bt = 3 * len(analysis.WINDOWS)
    ml = pd.concat(results[:n_bt], ignore_index=True)
    sim = pd.concat(results[n_bt:], ignore_index=True)
    ml.to_csv(OUT / "ml_backtest_returns.csv", index=False)
    sim.to_csv(OUT / "ml_simulation_draws.csv", index=False)

    comparisons, r2 = summarize_backtest(ml)
    params = (ml.dropna(subset=["param"]).groupby(["window", "model"])["param"]
              .agg(lambda p: p.value_counts().to_dict()).reset_index())
    tables = {"ml_backtest_summary": comparisons, "ml_forecast_r2": r2, "ml_simulation_summary": summarize_simulation(sim),
              "ml_chosen_params": params}
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
