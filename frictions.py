"""Exposure and turnover of the backtest portfolios (no costs are charged in the backtest).

Gross exposure = sum |w| (fraction of capital in industry positions, long plus short); net = sum w;
short share = months with at least one short position. Turnover = sum |w_t - w_{t-1}| (ignores drift
from returns). Break-even cost: the one-way cost per unit traded that would erase each method's
(scaled) average return advantage over 1/N is not meaningful since none beats 1/N; we report the
Sharpe reduction from an illustrative 10 bp per unit turnover instead.
Run: .venv/bin/python frictions.py  (writes results/final/frictions.csv)
"""
import numpy as np
import pandas as pd

import analysis as an
import baseline as base

excess = base.load_excess_returns()
r = excess.to_numpy()
rows = []
for W in an.WINDOWS:
    weights = {m: [] for m in an.METHODS}
    rets = {m: [] for m in an.METHODS}
    for t in range(W, len(r)):
        fits, _ = an.fit_all(r[t - W:t])
        for m, (w, cov) in fits.items():
            w = w / np.sqrt(w @ cov @ w)
            weights[m].append(w)
            rets[m].append(w @ r[t])
    eq = np.full(10, 0.1)
    for m in ("1/N",) + an.METHODS:
        if m == "1/N":
            w = np.tile(eq, (len(r) - W, 1)); ret = r[W:] @ eq
        else:
            w = np.array(weights[m]); ret = np.array(rets[m])
        turn = np.abs(np.diff(w, axis=0)).sum(axis=1)
        cost = np.r_[0, turn] * 0.10  # 10 bp = 0.10 percent per unit traded (returns are in percent)
        rows.append({"window": W, "method": m, "gross_median": np.median(np.abs(w).sum(1)),
                     "gross_p95": np.percentile(np.abs(w).sum(1), 95), "net_median": np.median(w.sum(1)),
                     "share_months_with_short": (w < 0).any(1).mean(), "turnover_median": np.median(turn),
                     "sharpe": base.monthly_sharpe(ret), "sharpe_after_10bp": base.monthly_sharpe(ret - cost)})
out = pd.DataFrame(rows)
out.to_csv(an.OUT / "frictions.csv", index=False)
print(out.round(3).to_string(index=False))
