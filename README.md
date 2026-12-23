# Options Pricing & Discrete Delta-Hedging Engine

A Python library for pricing European and American options, computing analytical Greeks, solving implied volatility, and simulating discrete-time delta-hedging P&L under proportional transaction costs.

---

## Overview

This repository implements the core quantitative pipeline for vanilla equity derivatives from scratch using NumPy and SciPy:

1. **Analytical Pricing & Greeks (`black_scholes.py`):** Closed-form Black-Scholes-Merton prices and first/second-order sensitivities ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho$) for European options without dividends, vectorized over NumPy arrays.
2. **Binomial Tree Valuation (`binomial.py`, `convergence.py`):** Recombining Cox-Ross-Rubinstein (CRR) tree supporting both European and American early-exercise payoffs, with numerical convergence analysis against Black-Scholes.
3. **Implied Volatility Solver (`implied_vol.py`):** Hybrid root-finding solver combining Newton-Raphson (using analytical Vega) with a bracketed Brent fallback (`brentq`) and strict no-arbitrage bound checks.
4. **Monte Carlo Delta-Hedging Simulator (`hedging.py`, `hedging_analysis.py`):** Self-financing discrete hedging engine under exact Geometric Brownian Motion (GBM) paths, measuring replication error, transaction-cost drag, and tail risk ($\text{VaR}_{95\%}$, $\text{CVaR}_{95\%}$).

---

## 1. Pricing Models & Convergence

### Black-Scholes-Merton (European Options)
Under a Geometric Brownian Motion $dS_t = \mu S_t\,dt + \sigma S_t\,dW_t$ with constant risk-free rate $r$ and volatility $\sigma$, European call and put prices are:

$$C = S\,N(d_1) - K e^{-rT} N(d_2), \qquad P = K e^{-rT} N(-d_2) - S\,N(-d_1)$$

where:

$$d_1 = \frac{\ln(S/K) + \left(r + \frac{1}{2}\sigma^2\right)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

Boundary conditions at maturity ($T = 0$) are handled explicitly to return intrinsic payoffs and limiting deltas without division-by-zero errors.

### Cox-Ross-Rubinstein (CRR) Binomial Tree
To value American options where early exercise can be optimal, $[0, T]$ is discretized into $n$ steps of size $\Delta t = T/n$ with:

$$u = e^{\sigma\sqrt{\Delta t}}, \qquad d = \frac{1}{u}, \qquad p = \frac{e^{r\Delta t} - d}{u - d}$$

Backward induction evaluates $V_i = e^{-r\Delta t}\left(p V_{\text{up}} + (1 - p) V_{\text{down}}\right)$, taking $\max(V_i, \text{intrinsic payoff})$ at each node when `american=True`. For European contracts, the discrete tree converges to Black-Scholes at rate $O(1/n)$ with the characteristic even/odd step oscillation around the strike:

![CRR Convergence to Black-Scholes](crr_convergence.png)

---

## 2. Implied Volatility Solver

Given an observed option price $V_{\text{mkt}}$, `implied_volatility` solves $f(\sigma) = V_{\text{BS}}(S, K, T, r, \sigma) - V_{\text{mkt}} = 0$:

- **No-Arbitrage Validation:** Rejects prices outside the strict theoretical bounds $\left(\max(S - Ke^{-rT}, 0),\, S\right)$ for calls and $\left(\max(Ke^{-rT} - S, 0),\, Ke^{-rT}\right)$ for puts.
- **Fast Path (Newton-Raphson):** Iterates $\sigma_{k+1} = \sigma_k - \frac{f(\sigma_k)}{\mathcal{V}(\sigma_k)}$ for quadratic convergence near the money.
- **Robust Fallback (Brent's Method):** Automatically switches to `scipy.optimize.brentq` over `[vol_min, vol_max]` whenever $\mathcal{V} < 10^{-8}$ (deep OTM/ITM contracts) or a Newton step exits the valid domain.

---

## 3. Discrete Delta-Hedging Simulation

`hedging.py` simulates a short European option hedged dynamically across $N$ equally spaced rebalancing dates over $[0, T]$ using exact log-normal GBM increments:

$$S_{t+\Delta t} = S_t \exp\left(\left(\mu - \frac{1}{2}\sigma^2\right)\Delta t + \sigma\sqrt{\Delta t}\,Z\right), \qquad Z \sim \mathcal{N}(0, 1)$$

At each date $t_i$, the cash account accrues interest at rate $r$, the hedge ratio is updated to $\Delta_i$, and a proportional transaction cost $\text{tc\_rate} \cdot \vert{}\Delta_i - \Delta_{i-1}\vert{} \cdot S_{t_i}$ is deducted.

### Results: Rebalancing Frequency vs. Transaction Costs
Short ATM call with $S_0 = K = 100$, $T = 1$, $r = 0.05$, $\sigma = 0.20$ across **5,000 Monte Carlo paths** (`seed=42`):

| Scenario | Rebalancing | Mean P&L | Std P&L | VaR 95% | CVaR 95% | Avg. TC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **0 bps TC** | Weekly (52) | $-0.0149$ | $0.9379$ | $1.5547$ | $2.2486$ | $0.0000$ |
| **0 bps TC** | Every 3 days (84) | $-0.0117$ | $0.7310$ | $1.1972$ | $1.7026$ | $0.0000$ |
| **0 bps TC** | Daily (252) | $+0.0042$ | $0.4402$ | $0.7080$ | $1.0150$ | $0.0000$ |
| **10 bps TC** | Weekly (52) | $-0.3743$ | $0.9551$ | $1.9989$ | $2.7078$ | $0.3506$ |
| **10 bps TC** | Every 3 days (84) | $-0.4316$ | $0.7518$ | $1.6941$ | $2.2389$ | $0.4096$ |
| **10 bps TC** | Daily (252) | $-0.6317$ | $0.4848$ | $1.5121$ | $1.8741$ | $0.6203$ |

![Delta-Hedging P&L Distribution](hedging_pnl.png)

**Key Takeaways:**
- **Without transaction costs**, hedging P&L remains unbiased ($\text{mean} \approx 0$) and standard deviation scales as $O(1/\sqrt{N})$: moving from weekly to daily rebalancing cuts replication volatility by more than half ($0.9379 \to 0.4402$, matching $\sqrt{252/52} \approx 2.20$).
- **With 10 bps transaction costs**, increasing rebalancing frequency still reduces variance and tail risk ($\text{CVaR}_{95\%}$ drops from $2.71$ to $1.87$), but cumulative trading costs rise from $0.35$ to $0.62$ (~6% of the initial option premium), shifting expected P&L further negative.

---

## 4. Verification & Test Suite

`run_tests.py` validates mathematical invariants across all modules:
- Exact Black-Scholes benchmark values and put-call parity ($C - P = S - Ke^{-rT}$).
- Analytical Greeks ($\Delta, \Gamma, \mathcal{V}, \Theta, \rho$) verified against central finite differences.
- CRR tree convergence to Black-Scholes for calls and puts.
- Zero early-exercise premium for American calls on non-dividend-paying stocks, and strictly positive early-exercise premium for American puts.
- Implied volatility recovery across moneyness/volatility regimes, deep OTM Brent fallback, and rejection of arbitrage-violating prices.
- Delta-hedging error contraction with rebalancing frequency, negative P&L drift under transaction costs, and exact call/put hedging P&L equivalence under zero costs.

---

## 5. Project Structure & How to Run

```text
.
├── black_scholes.py      # Analytical Black-Scholes pricing & Greeks
├── binomial.py           # CRR binomial tree (European & American)
├── implied_vol.py        # Newton-Raphson + Brent implied volatility solver
├── hedging.py            # Monte Carlo discrete delta-hedging engine
├── convergence.py        # Generates crr_convergence.png
├── hedging_analysis.py   # Generates hedging_pnl.png and risk metrics
├── demo.py               # Quick CLI summary of prices, Greeks, and CRR values
├── run_tests.py          # Full verification test suite
└── requirements.txt      # Dependencies (numpy, scipy, matplotlib)
```

### Setup & Execution

```bash
pip install -r requirements.txt

# Run full test suite
python run_tests.py

# Run quick pricing & Greeks demo
python demo.py

# Regenerate plots
python convergence.py
python hedging_analysis.py
```

---

## 6. Limitations & Future Work

- **Volatility Dynamics:** Extend beyond constant-volatility GBM to local volatility (Dupire) or stochastic volatility models (Heston) to capture market skew and smile.
- **Optimal Hedging Under Friction:** Implement Leland's volatility adjustment or Whalley-Wilmott no-trade bands to hedge only when delta drift exceeds a threshold rather than on a fixed calendar schedule.
- **Dividend Yields:** Generalize pricing, Greeks, and CRR parameters to handle continuous dividend yields $q$ and discrete cash dividends.

---

## Author

- **Jorge Simón Gutiérrez** — BSc in Mathematical Engineering, Universidad Francisco de Vitoria
