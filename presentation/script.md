# 5-minute script: How much data does a smart portfolio need?

About 20 seconds per slide. All numbers are from the paper.

---

**1. Title** (10 s)
We're asking how much past data a mean–variance portfolio needs before it beats simply splitting your money equally.

**2. Simple vs. smart** (25 s)
1/N gives each industry a weight of 1/N, so 0.1 each, with nothing to estimate. Markowitz mean–variance sets w-hat = Σ-hat inverse times μ-hat, using the estimated mean returns and covariance matrix. Our research question: how many months of data does it need to beat 1/N, and can statistical and machine-learning estimators reduce that number?

**3. Data** (15 s)
We use 10 value-weighted U.S. industry portfolios from the Ken French Data Library: 1,203 months, from 1926 to 2026. Excess return is the industry return minus the one-month T-bill rate. That gives a 1,203 × 10 matrix.

**4. μ and Σ** (20 s)
The inputs are the mean vector μ-hat (the average of the monthly returns) and the sample covariance matrix Σ-hat. The means are small and similar, 0.54% to 0.90%. The industries are highly correlated, with an average correlation of 0.70.

**5. Sharpe ratio** (20 s)
The Sharpe ratio is expected excess return divided by volatility. For portfolio weights w, it's wᵀμ over the square root of wᵀΣw. For 1/N that's 0.735 over 5.15, which is 0.143. With the true μ and Σ, the best attainable is θ = √(μᵀΣ⁻¹μ) = 0.180.

**6. Method 1: sample** (25 s)
The course baseline plugs the sample mean and sample covariance into w = Σ⁻¹μ. The problem is that the standard error of each mean is σ/√T, about 0.8% with 60 months, which is larger than the means themselves. In this simulated history, Durables shows −0.27% against a true 0.90%. Σ̂⁻¹ magnifies those errors into big long and short bets, so the true Sharpe is 0.073 against 1/N's 0.143.

**7. Methods 2–4: shrinkage** (25 s)
Mean shrinkage pulls every mean toward the common average by λ, chosen with time-ordered cross-validation. At λ = 1 it becomes the minimum-variance portfolio. Ledoit–Wolf shrinks the covariance toward a scaled identity, with an intensity δ from a closed-form formula. Here δ is 0.049, so Σ barely changes. Method 4 combines the two.

**8. Method 5: ML** (20 s)
Here a one-step-ahead forecast replaces μ-hat: multi-output ridge regression, a random forest and an MLP, all tuned with time-ordered cross-validation. The scatter shows the problem: this month's return barely predicts next month's (correlation 0.09).

**9. Monte Carlo** (30 s)
Steps 1–5 show how we get the estimated gap. One: take the full-sample μ and Σ as the truth. Two: simulate T months from a multivariate normal. Three: fit every method on that fake data. Four: score its weights with the true parameters and subtract 1/N's Sharpe; that's the gap g_k. Five: average over 1,000 histories to get g-bar(T). With 60 months, the sample portfolio beats 1/N only 2.2% of the time; with 240 months, 21.6%.

**10. Backtest** (25 s)
On real data, we take the last W months, estimate the weights, and scale them to one unit of predicted volatility. We hold for one month and record R_t = ŵᵀr_t, then slide forward. The realized Sharpe is mean over standard deviation. The gap to 1/N gets a 12-month block-bootstrap confidence interval.

**11. Result 1: gap curves** (20 s)
This is g-bar(T) for every method, with 95% bands. Sample, Ledoit–Wolf and ridge only cross zero after about 40 years. Mean shrinkage crosses after about 14.

**12. How we find the crossover** (25 s)
The crossover T* is where the average gap reaches zero. For the sample portfolio, the gap is −0.0023 at 480 months and +0.0012 at 540. Interpolating in log T gives T* = 519. Repeating this on 5,000 bootstrap resamples gives the interval [503, 539].

**13. Result 2: crossover (main result)** (20 s)
The sample portfolio needs 519 months, about 43 years. Mean shrinkage needs 164 months, about 14 years. Ledoit–Wolf (503) and ridge (559) don't reduce it.

**14. Result 3: real data** (20 s)
On real data, no method significantly beats 1/N in any window. Sample, random forest and MLP are significantly worse at 60 and 120 months. Mean shrinkage plus Ledoit–Wolf comes closest.

**15. Conclusion** (20 s)
The sample portfolio needs about 43 years. Mean shrinkage cuts that by a factor of three, to 14 years. Covariance shrinkage and return forecasting barely move it. On real data, 0 of 21 gaps significantly beat 1/N. The error is in the means, not the covariance. Thank you.

---

**Speaker split:** slides 1–5 / 6–10 / 11–15.
