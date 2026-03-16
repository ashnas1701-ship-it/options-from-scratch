# Quant Option Pricer

European option pricing in Python using **Black-Scholes** (closed-form) and **Monte Carlo simulation**, with full Greeks output and a reproducible CLI.

No external dependencies beyond the Python standard library — no NumPy, no SciPy.

---

## What it does

Prices European call and put options using two independent methods and compares them:

- **Black-Scholes** — closed-form analytical solution, runs in under 1ms. Outputs price plus all five Greeks (Delta, Gamma, Vega, Theta, Rho).
- **Monte Carlo** — simulates 200,000+ GBM paths under the risk-neutral measure using antithetic variates for variance reduction. Reports price, standard error, and 95% confidence interval.
- **Deviation check** — compares BS vs MC output and flags whether deviation is within 1%.

---

## Why both methods?

Black-Scholes gives an exact answer instantly, but only under its own assumptions (constant volatility, no dividends, log-normal returns). Monte Carlo is slower but more flexible — it can be extended to path-dependent payoffs, stochastic volatility, or jump processes where closed-form solutions don't exist.

Running both on the same inputs and checking agreement is a basic sanity check. If they diverge significantly, something is wrong.

---

## Usage

```bash
python option_pricer.py --spot 100 --strike 105 --rate 0.05 \
    --vol 0.2 --expiry 1.0 --type call --method both --paths 200000
```

**Arguments**

| Argument | Description | Example |
|----------|-------------|---------|
| `--spot` | Current spot price | `100` |
| `--strike` | Strike price | `105` |
| `--rate` | Risk-free rate (annualised) | `0.05` |
| `--vol` | Volatility (annualised) | `0.20` |
| `--expiry` | Time to expiry in years | `1.0` |
| `--type` | `call` or `put` | `call` |
| `--method` | `bs`, `mc`, or `both` | `both` |
| `--paths` | MC simulation paths | `200000` |
| `--seed` | Random seed (reproducibility) | `42` |

---

## Sample output

```
════════════════════════════════════════════════════
  European CALL Option Pricer
════════════════════════════════════════════════════
  Spot      S  = 100.0
  Strike    K  = 105.0
  Rate      r  = 5.00%
  Vol       σ  = 20.00%
  Expiry    T  = 1.0 yr(s)
────────────────────────────────────────────────────

  BLACK-SCHOLES  (0.02 ms)
────────────────────────────────────────────────────
  Price  : 8.0214
  Delta  : 0.5422   (sensitivity to spot)
  Gamma  : 0.0198   (rate of change of delta)
  Vega   : 0.3967   (per 1% vol move)
  Theta  : -0.0172  (daily time decay)
  Rho    : 0.4620   (per 1% rate move)

  MONTE CARLO    (144.0 ms, 200,000 paths)
────────────────────────────────────────────────────
  Price  : 8.0349
  Std Err: 0.031059
  95% CI : [7.9770, 8.0928]
────────────────────────────────────────────────────
  BS vs MC deviation: 0.1688%
  Status : ✓ within 1%
════════════════════════════════════════════════════
```

---

## Implementation notes

- **Normal CDF** implemented via the Abramowitz & Stegun approximation — avoids SciPy dependency
- **Box-Muller transform** used to generate Gaussian random variates for MC
- **Antithetic variates** — for each random draw z, the mirror −z is also simulated, halving variance without doubling compute
- **Seed control** — fixed seed (default 42) makes MC output fully reproducible

---

## Limitations

- European options only (no early exercise)
- No dividends
- Constant volatility (no smile/skew)
- Single time step in MC (terminal price only, not path-dependent)

Extending to American options (binomial tree or Longstaff-Schwartz), dividend-paying underlyings, or path-dependent payoffs (Asian, barrier) would require structural changes.

---

## Files

```
option_pricer.py    # All pricing logic and CLI
requirements.txt    # Empty — stdlib only
```
