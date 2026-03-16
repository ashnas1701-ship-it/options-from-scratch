"""
Quant Option Pricer
====================
European option pricing using Black-Scholes (closed-form) and
Monte Carlo simulation, with Greeks output and CLI interface.

Usage:
    python option_pricer.py --spot 100 --strike 105 --rate 0.05 \
        --vol 0.2 --expiry 1.0 --type call --method both --paths 200000
"""

import argparse
import math
import time
import random


# ─────────────────────────────────────────────
# NORMAL DISTRIBUTION HELPERS (no scipy needed)
# ─────────────────────────────────────────────

def erf(x):
    """Approximation of the error function (Abramowitz & Stegun)."""
    sign = 1 if x >= 0 else -1
    x = abs(x)
    a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
    p = 0.3275911
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * math.exp(-x * x)
    return sign * y


def norm_cdf(x):
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def norm_pdf(x):
    """Standard normal probability density function."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


# ─────────────────────────────────────────────
# BLACK-SCHOLES PRICER
# ─────────────────────────────────────────────

def black_scholes(S, K, r, sigma, T, option_type="call"):
    """
    Price a European option using the Black-Scholes closed-form formula.

    Parameters
    ----------
    S           : float  - Current spot price
    K           : float  - Strike price
    r           : float  - Risk-free rate (annualised, e.g. 0.05 = 5%)
    sigma       : float  - Volatility (annualised, e.g. 0.2 = 20%)
    T           : float  - Time to expiry in years
    option_type : str    - "call" or "put"

    Returns
    -------
    dict with price and Greeks (delta, gamma, vega, theta, rho)
    """
    if T <= 0:
        # At expiry: intrinsic value only
        if option_type == "call":
            return {"price": max(S - K, 0), "delta": 1.0 if S > K else 0.0,
                    "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}
        else:
            return {"price": max(K - S, 0), "delta": -1.0 if S < K else 0.0,
                    "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}

    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    if option_type == "call":
        price = S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
        delta = norm_cdf(d1)
        rho   = K * T * math.exp(-r * T) * norm_cdf(d2) / 100
        theta = (-(S * norm_pdf(d1) * sigma) / (2 * math.sqrt(T))
                 - r * K * math.exp(-r * T) * norm_cdf(d2)) / 365
    else:
        price = K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)
        delta = norm_cdf(d1) - 1
        rho   = -K * T * math.exp(-r * T) * norm_cdf(-d2) / 100
        theta = (-(S * norm_pdf(d1) * sigma) / (2 * math.sqrt(T))
                 + r * K * math.exp(-r * T) * norm_cdf(-d2)) / 365

    gamma = norm_pdf(d1) / (S * sigma * math.sqrt(T))
    vega  = S * norm_pdf(d1) * math.sqrt(T) / 100  # per 1% move in vol

    return {
        "price": round(price, 6),
        "delta": round(delta, 6),
        "gamma": round(gamma, 6),
        "vega":  round(vega,  6),
        "theta": round(theta, 6),
        "rho":   round(rho,   6),
    }


# ─────────────────────────────────────────────
# BOX-MULLER: GAUSSIAN RANDOM NUMBERS
# ─────────────────────────────────────────────

def box_muller_pair(rng):
    """Generate a pair of standard normal samples using Box-Muller transform."""
    while True:
        u1 = rng.random()
        u2 = rng.random()
        if u1 > 0:
            break
    mag = math.sqrt(-2.0 * math.log(u1))
    z0  = mag * math.cos(2.0 * math.pi * u2)
    z1  = mag * math.sin(2.0 * math.pi * u2)
    return z0, z1


# ─────────────────────────────────────────────
# MONTE CARLO PRICER
# ─────────────────────────────────────────────

def monte_carlo(S, K, r, sigma, T, option_type="call", n_paths=200_000, seed=42):
    """
    Price a European option via Monte Carlo simulation (GBM under risk-neutral measure).
    Uses antithetic variates for variance reduction.

    Parameters
    ----------
    n_paths : int  - Number of simulation paths (antithetic doubles this internally)
    seed    : int  - Random seed for reproducibility

    Returns
    -------
    dict with price, standard error, and 95% confidence interval
    """
    rng = random.Random(seed)

    payoffs = []
    half = n_paths // 2  # antithetic: run half, mirror the other half

    for _ in range(half):
        z, z_anti = box_muller_pair(rng)

        # Geometric Brownian Motion terminal price
        ST       = S * math.exp((r - 0.5 * sigma ** 2) * T + sigma * math.sqrt(T) * z)
        ST_anti  = S * math.exp((r - 0.5 * sigma ** 2) * T + sigma * math.sqrt(T) * z_anti)

        if option_type == "call":
            payoffs.append(max(ST      - K, 0))
            payoffs.append(max(ST_anti - K, 0))
        else:
            payoffs.append(max(K - ST,       0))
            payoffs.append(max(K - ST_anti,  0))

    n        = len(payoffs)
    mean     = sum(payoffs) / n
    variance = sum((p - mean) ** 2 for p in payoffs) / (n - 1)
    std_err  = math.sqrt(variance / n)
    discount = math.exp(-r * T)
    price    = discount * mean
    ci_low   = discount * (mean - 1.96 * std_err)
    ci_high  = discount * (mean + 1.96 * std_err)

    return {
        "price":    round(price,   6),
        "std_err":  round(std_err, 6),
        "ci_95":   (round(ci_low, 4), round(ci_high, 4)),
        "paths":    n,
    }


# ─────────────────────────────────────────────
# DEVIATION CHECK
# ─────────────────────────────────────────────

def pct_deviation(bs_price, mc_price):
    if bs_price == 0:
        return float("inf")
    return abs(bs_price - mc_price) / bs_price * 100


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="European Option Pricer — Black-Scholes & Monte Carlo"
    )
    p.add_argument("--spot",   type=float, required=True,  help="Current spot price (S)")
    p.add_argument("--strike", type=float, required=True,  help="Strike price (K)")
    p.add_argument("--rate",   type=float, required=True,  help="Risk-free rate (e.g. 0.05)")
    p.add_argument("--vol",    type=float, required=True,  help="Volatility (e.g. 0.20)")
    p.add_argument("--expiry", type=float, required=True,  help="Time to expiry in years")
    p.add_argument("--type",   type=str,   default="call", choices=["call", "put"],
                   help="Option type: call or put (default: call)")
    p.add_argument("--method", type=str,   default="both",
                   choices=["bs", "mc", "both"],
                   help="Pricing method: bs, mc, or both (default: both)")
    p.add_argument("--paths",  type=int,   default=200_000,
                   help="Monte Carlo paths (default: 200000)")
    p.add_argument("--seed",   type=int,   default=42,
                   help="Random seed for MC reproducibility (default: 42)")
    return p.parse_args()


def print_separator(char="─", width=52):
    print(char * width)


def print_results(args):
    print()
    print_separator("═")
    print(f"  European {args.type.upper()} Option Pricer")
    print_separator("═")
    print(f"  Spot      S  = {args.spot}")
    print(f"  Strike    K  = {args.strike}")
    print(f"  Rate      r  = {args.rate:.2%}")
    print(f"  Vol       σ  = {args.vol:.2%}")
    print(f"  Expiry    T  = {args.expiry} yr(s)")
    print_separator()

    bs_result = None
    mc_result = None

    # ── Black-Scholes ──
    if args.method in ("bs", "both"):
        t0 = time.perf_counter()
        bs_result = black_scholes(args.spot, args.strike, args.rate,
                                  args.vol, args.expiry, args.type)
        t1 = time.perf_counter()
        print(f"\n  BLACK-SCHOLES  ({(t1-t0)*1000:.2f} ms)")
        print_separator()
        print(f"  Price  : {bs_result['price']:.4f}")
        print(f"  Delta  : {bs_result['delta']:.4f}   (sensitivity to spot)")
        print(f"  Gamma  : {bs_result['gamma']:.4f}   (rate of change of delta)")
        print(f"  Vega   : {bs_result['vega']:.4f}   (per 1% vol move)")
        print(f"  Theta  : {bs_result['theta']:.4f}   (daily time decay)")
        print(f"  Rho    : {bs_result['rho']:.4f}   (per 1% rate move)")

    # ── Monte Carlo ──
    if args.method in ("mc", "both"):
        t0 = time.perf_counter()
        mc_result = monte_carlo(args.spot, args.strike, args.rate,
                                args.vol, args.expiry, args.type,
                                n_paths=args.paths, seed=args.seed)
        t1 = time.perf_counter()
        print(f"\n  MONTE CARLO    ({(t1-t0)*1000:.1f} ms, {mc_result['paths']:,} paths)")
        print_separator()
        print(f"  Price  : {mc_result['price']:.4f}")
        print(f"  Std Err: {mc_result['std_err']:.6f}")
        print(f"  95% CI : [{mc_result['ci_95'][0]:.4f}, {mc_result['ci_95'][1]:.4f}]")

    # ── Deviation ──
    if bs_result and mc_result:
        dev = pct_deviation(bs_result["price"], mc_result["price"])
        print_separator()
        print(f"  BS vs MC deviation: {dev:.4f}%")
        status = "✓ within 1%" if dev < 1.0 else "✗ exceeds 1%"
        print(f"  Status : {status}")

    print_separator("═")
    print()


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    # Input validation
    errors = []
    if args.spot   <= 0: errors.append("--spot must be positive")
    if args.strike <= 0: errors.append("--strike must be positive")
    if args.vol    <= 0: errors.append("--vol must be positive")
    if args.expiry <= 0: errors.append("--expiry must be positive")
    if args.rate   <  0: errors.append("--rate cannot be negative")
    if args.paths  < 1000: errors.append("--paths must be at least 1000")

    if errors:
        for e in errors:
            print(f"  Error: {e}")
        exit(1)

    print_results(args)
