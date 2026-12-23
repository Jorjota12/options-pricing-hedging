"""Implied volatility solver for European options (Newton-Raphson with Brent fallback)."""

import numpy as np
from scipy.optimize import brentq
from black_scholes import bs_price, bs_vega


def _no_arbitrage_bounds(S, K, T, r, option):
    #Return strict lower and upper no-arbitrage price bounds for a European option.

    disc_K = K * np.exp(-r * T)
    if option == "call":
        return max(S - disc_K, 0.0), float(S)
    return max(disc_K - S, 0.0), float(disc_K)


def implied_volatility(
    market_price,
    S,
    K,
    T,
    r,
    option="call",
    tol=1e-8,
    max_iter=100,
    initial_guess=0.2,
    vol_bounds=(1e-6, 5.0),
):
    """Invert Black-Scholes to recover implied volatility from a market price."""

    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    if T <= 0:
        raise ValueError("T must be strictly positive")

    lower, upper = _no_arbitrage_bounds(S, K, T, r, option)
    if not (lower < market_price < upper):
        raise ValueError(
            f"market_price={market_price:.6f} is outside no-arbitrage bounds "
            f"({lower:.6f}, {upper:.6f}) for a European {option}."
        )

    vol_min, vol_max = vol_bounds
    sigma = float(initial_guess)

    # Newton-Raphson using analytical Vega
    for _ in range(max_iter):
        price = bs_price(S, K, T, r, sigma, option)
        diff = price - market_price
        if abs(diff) < tol:
            return float(sigma)

        vega = bs_vega(S, K, T, r, sigma)
        if vega < 1e-8:
            break  # Brent when Vega is too small

        sigma_new = sigma - diff / vega
        if not (vol_min < sigma_new < vol_max):
            break  # Step jumped outside valid domain, switch to Brent
        sigma = sigma_new

    # Bracketed fallback via Brent's method
    def objective(vol):
        return bs_price(S, K, T, r, vol, option) - market_price

    if objective(vol_min) * objective(vol_max) > 0:
        raise ValueError(
            f"Implied volatility lies outside search bracket {vol_bounds}."
        )
    return float(brentq(objective, vol_min, vol_max, xtol=tol, maxiter=max_iter))