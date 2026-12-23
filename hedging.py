#Monte Carlo simulation of discrete delta-hedging for short European options

import numpy as np
from black_scholes import bs_delta, bs_price


def simulate_gbm_paths(S0, T, mu, sigma, n_steps, n_paths, seed=42):
    """Simulate Geometric Brownian Motion paths using the exact log-normal step.

    S_(t+dt) = S_t * exp((mu - 0.5 * sigma^2) * dt + sigma * sqrt(dt) * Z)
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z

    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = S0
    paths[:, 1:] = S0 * np.exp(np.cumsum(log_returns, axis=1))
    return paths


def simulate_delta_hedge(
    S0,
    K,
    T,
    r,
    sigma,
    n_steps,
    n_paths=5000,
    option="call",
    tc_rate=0.0,
    mu=None,
    sigma_hedge=None,
    seed=42,
):
    """Simulate self-financing discrete delta-hedging P&L with optional transaction costs.

Set sigma_hedge != sigma to test volatility misspecification, or mu != r for
real-world drift.
"""
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    if tc_rate < 0:
        raise ValueError("tc_rate must be >= 0")

    mu = r if mu is None else mu
    sigma_hedge = sigma if sigma_hedge is None else sigma_hedge
    dt = T / n_steps
    growth = np.exp(r * dt)

    paths = simulate_gbm_paths(S0, T, mu, sigma, n_steps, n_paths, seed=seed)

    # Initial hedge at t = 0
    V0 = bs_price(S0, K, T, r, sigma_hedge, option)
    delta = np.full(n_paths, bs_delta(S0, K, T, r, sigma_hedge, option), dtype=float)
    total_tc = tc_rate * np.abs(delta) * S0
    cash = V0 - delta * S0 - total_tc

    # Rebalance at intermediate dates
    for i in range(1, n_steps):
        S_t = paths[:, i]
        tau = T - i * dt
        cash *= growth

        new_delta = bs_delta(S_t, K, tau, r, sigma_hedge, option)
        trade = new_delta - delta
        step_tc = tc_rate * np.abs(trade) * S_t

        cash -= trade * S_t + step_tc
        total_tc += step_tc
        delta = new_delta

    # Settle option payoff and close stock position at T
    S_T = paths[:, -1]
    cash *= growth
    closing_tc = tc_rate * np.abs(delta) * S_T
    total_tc += closing_tc

    payoff = np.maximum(S_T - K, 0.0) if option == "call" else np.maximum(K - S_T, 0.0)
    pnl = cash + delta * S_T - closing_tc - payoff

    return {
        "pnl": pnl,
        "total_tc": total_tc,
        "option_price": float(V0),
    }


def summarize_pnl(pnl, alpha=0.05):
    # Return mean, std, and historical VaR/CVaR (reported as positive losses)
    var = -np.percentile(pnl, 100.0 * alpha)
    tail = pnl[pnl <= -var]
    cvar = -float(np.mean(tail)) if tail.size > 0 else float(var)
    return {
        "mean": float(np.mean(pnl)),
        "std": float(np.std(pnl, ddof=1)),
        "var_95": float(var),
        "cvar_95": float(cvar),
    }