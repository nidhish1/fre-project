# GARCH(1,1) slide draft

## Slide 1 — Preparing the S&P 500 data

- **Source.** Daily S&P 500 closing levels from FRED, January 2019 through December 2025.
- **Clean the series.** Parse and sort the dates, drop rows with missing closing prices, and check that each date appears once.
- **Calculate daily log returns.** Take the natural log of each close, subtract the log of the previous available close, and multiply by 100 to express the return in percent.
- **Result.** 1,760 closing levels produce **1,759 daily log returns**. The final close of **6,845.50** is the starting index level for the later price simulation.

$$
r_t = 100\ln\left(\frac{S_t}{S_{t-1}}\right)
$$

**Speaker note.** The index closed at 6,896.24 on December 30 and 6,845.50 on December 31, giving a daily log return of approximately **−0.738%**. The notebook also loads a separate three-month Treasury yield series. It uses the December 31 reading of **3.67%** later for option pricing.

[FRED S&P 500 data](https://fred.stlouisfed.org/series/SP500) · [FRED three-month Treasury yield](https://fred.stlouisfed.org/series/DGS3MO)

## Slide 2 — What is GARCH(1,1)?

**GARCH forecasts how much returns may fluctuate.** It updates the variance forecast as new returns arrive.

$$
h_t = \omega + \alpha e_{t-1}^{2} + \beta h_{t-1}
$$

- $\omega$ adds a baseline amount of variance.
- $\alpha$ controls how strongly the forecast responds to yesterday’s squared return surprise.
- $\beta$ controls how much of yesterday’s variance carries forward.

**Speaker note.** A return surprise is the daily return minus the fitted mean. Squaring it means a large move in either direction can raise the next day’s variance forecast. The two `1`s refer to one lag of the squared surprise and one lag of variance. Daily volatility is the square root of daily variance.

## Slide 3 — Fitting GARCH in Python

**What GARCH learns.** From 1,759 daily S&P 500 returns, it estimates a baseline for variance ($\omega$), how strongly variance responds to a return surprise ($\alpha$), and how much prior variance carries forward ($\beta$). It also estimates the average daily return ($\mu$), which it uses to calculate each surprise.

**How it learns.** For each set of trial parameters, the notebook walks through the returns in order and estimates each day’s variance using information available before that day. It scores how likely the observed returns are under those variance estimates. SciPy adjusts the parameters to minimize the negative log-likelihood, which is lower when the observed returns are more likely under the model.

```python
# One optimizer run using the notebook’s likelihood and constraints
fit = minimize(
    neg_loglik, start, method="SLSQP",
    bounds=bounds, constraints=constraints,
)

h = conditional_variance(fit.x)
vol_pct = np.sqrt(252 * h)
```

**Chart.** Show fitted annualized S&P 500 volatility from 2019 through 2025. Highlight the March 2020 peak near **120% annualized volatility**. [Notebook chart](GARCH_options.html#Estimate-GARCH(1,1))

**Speaker note.** Imagine the index dropped 3%. That move is more plausible on a day when the model expected 2% daily volatility than on a day when it expected 0.5%. The score also penalizes forecasting high volatility on quiet days. The excerpt shows one optimizer run. The notebook tries three starting points and keeps the converged fit with the lowest score. The fitted values, **α = 0.162** and **β = 0.803**, imply that the expected effect of a variance shock halves in about **19 trading days**.

## Slide 4 — Simulating future volatility paths

1. **Start together.** Initialize all **120,000 paths** with the same one-day-ahead variance forecast from the final observed return. That corresponds to about **11.29% annualized volatility**.
2. **Draw a shock and update variance.** Each path draws its own standard normal shock $z_t$ each day. Multiply it by today’s daily volatility to get the simulated return surprise, $e_t = \sqrt{h_t}\,z_t$. Plug its square into GARCH to get tomorrow’s variance.
3. **Repeat for 63 trading days.** Each path gets a different sequence of shocks, so the paths start at the same volatility and then diverge.

$$
h_{t+1} = \omega + \alpha h_t z_t^2 + \beta h_t
$$

```python
h = np.full(paths, h_next)
for day in range(steps):
    z = rng.standard_normal(paths)
    vol_examples.append(np.sqrt(252 * h[:shown]))
    h = omega + alpha * h * z**2 + beta * h
```

**Chart.** Show the left panel, “Simulated conditional volatility,” which plots six example paths in annualized percent over 63 trading days. [Notebook chart](GARCH_options.html#Simulate-volatility-and-prices-together)

**Speaker note.** All paths begin with the same forecast because they share the same observed history. The first random shock changes the second day’s variance. A shock of $+2$ or $-2$ contributes the same amount to the next variance because $z_t^2 = 4$ either way. The excerpt shows the volatility portion of the loop. The full notebook also uses each shock to move the index price on that same day.
