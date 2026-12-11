# How Much Data Does an Optimized Portfolio Need to Beat 1/N?

A mean–variance portfolio is optimal when expected returns and covariances are known, but with estimated inputs it often loses to simply splitting money equally across assets (1/N). We ask:

> **For each way of estimating the inputs, how many months of history does a mean–variance portfolio need before its Sharpe ratio exceeds that of 1/N?**

We study ten U.S. industry portfolios (monthly returns, July 1926 – September 2026) with a Monte Carlo simulation in which the true parameters are known, a sensitivity analysis of the assumed truth, and a rolling backtest on 100 years of real data.

## Main results

Months of history needed to beat 1/N in the Monte Carlo simulation (95% bootstrap intervals):

| Method | Crossover (months) | Change vs. sample |
|---|---|---|
| Sample mean–variance (baseline) | 519 [503, 539] | — |
| Ridge forecast | 559 [535, 578] | +38 |
| Random forest | 1,517 [1,394, 1,657] | +998 |
| Neural network (MLP) | 592 [565, 632] | +73 |
| Ledoit–Wolf covariance | 503 [481, 518] | −16 |
| **Mean shrinkage** | **164 [153, 178]** | **−355** |
| Mean shrinkage + Ledoit–Wolf | 158 [145, 172] | −361 |

- The sample portfolio needs about **43 years** of data. **Shrinking the means** toward their common average cuts this to about **14 years**; covariance shrinkage barely helps, and return forecasting (including flexible ML models) makes it worse.
- These lengths hold for one assumed truth. Under other plausible truths the sample portfolio needs 139–1,020 months, but mean shrinkage consistently needs less.
- On real data, no method significantly beats 1/N in a rolling backtest (before transaction costs), consistent with the simulation.

## Repository structure

```
├── data/                      Ken French data: 10 industry portfolios + risk-free rate
├── portfolio.py               Shared building blocks: data loading, estimators, bootstrap, Kan–Zhou check
├── simulation_backtest.py     Monte Carlo simulation + rolling backtest (sample, ridge, LW, mean shrinkage)
├── ml_backtest.py             Random forest and MLP forecasters: rolling backtest
├── ml_simulation.py           Random forest and MLP forecasters: full Monte Carlo grid
├── sensitivity.py             Sensitivity of the crossovers to the seed and the assumed truth
├── make_figures.py            Figures used in the paper
├── results/                   CSV outputs of every script (all numbers in the paper)
└── paper/                     LaTeX source, figures and compiled PDF
```

## Reproducing the results

Requires Python 3.12+.

```bash
pip install -r requirements.txt

python simulation_backtest.py   # main simulation + backtest          (~2 min)
python ml_backtest.py           # RF / MLP backtest                    (~10 min)
python ml_simulation.py         # RF / MLP simulation grid             (~1.5 h on 10 cores, resumable)
python sensitivity.py           # sensitivity analysis (Table 2)
python make_figures.py          # writes paper/figures/*.png
```

Run the scripts in this order; each later script reads the outputs of `simulation_backtest.py`. All random number generators are seeded.

## Data

Monthly value-weighted returns of 10 U.S. industry portfolios and the one-month Treasury bill rate from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

## Authors

Aditya Bajoria, Mrinaal Mallaiah Shivakumar, Hari Raman · ESE 4020, University of Pennsylvania

[Paper (PDF)](paper/paper.pdf) · [5-minute video](https://drive.google.com/file/d/1KYxD-33fUI4gqlN2MlagGmv18mRRRn9r/view?usp=sharing)
