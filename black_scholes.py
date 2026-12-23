"""Black-Scholes pricing and Greeks for European options (no dividends).
S: current price of the underlying
K: strike
T: time to maturity, in years
r: continuously compounded risk-free rate
sigma: annualised volatility of the underlying
"""

import numpy as np
from scipy.stats import norm


def _validate_option(option):
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")


def _validate_T(T):
    if np.any(np.asarray(T) < 0):
        raise ValueError("T must be non-negative")


def _d1_d2(S, K, T, r, sigma):
    """Compute:
    d1 = [ln(S/K) + (r + sigma^2/2) T] / (sigma sqrt(T))
    d2 = d1 - sigma sqrt(T)
    """
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def bs_price(S, K, T, r, sigma, option="call"):
    # Black-Scholes price of a European call or put.
    _validate_option(option)
    _validate_T(T)
    if T == 0:
        payoff = np.maximum(S - K, 0.0) if option == "call" else np.maximum(K - S, 0.0)
        return float(payoff) if np.ndim(payoff) == 0 else payoff

    d1, d2 = _d1_d2(S, K, T, r, sigma)
    disc = np.exp(-r * T)  
    if option == "call":
        return S * norm.cdf(d1) - K * disc * norm.cdf(d2)
    return K * disc * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_delta(S, K, T, r, sigma, option="call"):
    # Delta (dV/dS)
    _validate_option(option)
    _validate_T(T)
    if T == 0:
        call_delta = np.where(S > K, 1.0, np.where(S < K, 0.0, 0.5))
        res = call_delta if option == "call" else call_delta - 1.0
        return float(res) if np.ndim(res) == 0 else res

    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.cdf(d1) if option == "call" else norm.cdf(d1) - 1.0


def bs_gamma(S, K, T, r, sigma):
    # Gamma (d2V/dS2), identical for calls and puts
    _validate_T(T)
    if T == 0:
        return 0.0 if np.ndim(S) == 0 else np.zeros_like(S, dtype=float)

    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def bs_vega(S, K, T, r, sigma):
    # Vega (dV/dsigma) per unit volatility, identical for calls and puts
    _validate_T(T)
    if T == 0:
        return 0.0 if np.ndim(S) == 0 else np.zeros_like(S, dtype=float)

    d1, _ = _d1_d2(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T)


def bs_theta(S, K, T, r, sigma, option="call"):
    # Theta (dV/dt), annualized
    _validate_option(option)
    _validate_T(T)
    if T == 0:
        return 0.0 if np.ndim(S) == 0 else np.zeros_like(S, dtype=float)

    d1, d2 = _d1_d2(S, K, T, r, sigma)
    first = -S * norm.pdf(d1) * sigma / (2.0 * np.sqrt(T))
    disc = np.exp(-r * T)
    if option == "call":
        return first - r * K * disc * norm.cdf(d2)
    return first + r * K * disc * norm.cdf(-d2)


def bs_rho(S, K, T, r, sigma, option="call"):
    # Rho (dV/dr)
    _validate_option(option)
    _validate_T(T)
    if T == 0:
        return 0.0 if np.ndim(S) == 0 else np.zeros_like(S, dtype=float)

    _, d2 = _d1_d2(S, K, T, r, sigma)
    disc = np.exp(-r * T)
    if option == "call":
        return K * T * disc * norm.cdf(d2)
    return -K * T * disc * norm.cdf(-d2)