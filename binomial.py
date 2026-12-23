#CRR binomial tree for European and American options.

import numpy as np


def crr_price(S, K, T, r, sigma, n=500, option="call", american=False):
    """
    Price a European or American option using an n-step CRR binomial tree.  
    Uses u = exp(sigma * sqrt(dt)), d = 1 / u, and risk-neutral up-probability
    p = (exp(r * dt) - d) / (u - d), solved via backward induction.
    """
   
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    if n < 1:
        raise ValueError("n must be >= 1")

    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(r * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(
            "Risk-neutral probability outside (0,1): increase n or check inputs."
        )
    disc = np.exp(-r * dt)
    sign = 1.0 if option == "call" else -1.0

    # Node j at step i has j up-moves and i-j down-moves: S * u^j * d^(i-j)
    j = np.arange(n + 1)
    S_T = S * u**j * d ** (n - j)
    values = np.maximum(sign * (S_T - K), 0.0)

    for i in range(n - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
        if american:
            S_i = S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1))
            values = np.maximum(values, sign * (S_i - K))
    return float(values[0])
