import numpy as np
from black_scholes import bs_price, bs_delta, bs_gamma, bs_vega, bs_theta, bs_rho
from binomial import crr_price
from implied_vol import implied_volatility
from hedging import simulate_delta_hedge, summarize_pnl

S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.20


def close(a, b, tol):
    return abs(a - b) < tol


def test_known_value():
    assert close(bs_price(S, K, T, R, SIG, "call"), 10.4506, 1e-4)


def test_put_call_parity():
    for k in (80.0, 100.0, 120.0):
        c = bs_price(S, k, T, R, SIG, "call")
        p = bs_price(S, k, T, R, SIG, "put")
        assert close(c - p, S - k * np.exp(-R * T), 1e-10)


def test_greeks_match_finite_differences():
    h = 1e-4
    for opt in ("call", "put"):
        f = lambda s=S, t=T, r=R, sg=SIG: bs_price(s, K, t, r, sg, opt)
        assert close(bs_delta(S, K, T, R, SIG, opt), (f(s=S + h) - f(s=S - h)) / (2 * h), 1e-6)
        assert close(bs_gamma(S, K, T, R, SIG), (f(s=S + h) - 2 * f() + f(s=S - h)) / h**2, 1e-5)
        assert close(bs_vega(S, K, T, R, SIG), (f(sg=SIG + h) - f(sg=SIG - h)) / (2 * h), 1e-5)
        assert close(bs_rho(S, K, T, R, SIG, opt), (f(r=R + h) - f(r=R - h)) / (2 * h), 1e-5)
        assert close(bs_theta(S, K, T, R, SIG, opt), -(f(t=T + h) - f(t=T - h)) / (2 * h), 1e-5)


def test_crr_converges_to_black_scholes():
    for opt in ("call", "put"):
        exact = bs_price(S, K, T, R, SIG, opt)
        e50 = abs(crr_price(S, K, T, R, SIG, 50, opt) - exact)
        e1000 = abs(crr_price(S, K, T, R, SIG, 1000, opt) - exact)
        assert e1000 < 5e-3 and e1000 < e50


def test_american_call_equals_european_call_without_dividends():
    eu = crr_price(S, K, T, R, SIG, 500, "call", american=False)
    am = crr_price(S, K, T, R, SIG, 500, "call", american=True)
    assert close(eu, am, 1e-8)


def test_american_put_has_early_exercise_premium():
    eu = crr_price(S, K, T, R, SIG, 500, "put", american=False)
    am = crr_price(S, K, T, R, SIG, 500, "put", american=True)
    assert am > eu + 1e-3


def test_invalid_option_type():
    for fn in (lambda: bs_price(S, K, T, R, SIG, "straddle"),
               lambda: crr_price(S, K, T, R, SIG, 10, "straddle")):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("should have raised ValueError")

def test_implied_vol_recovers_sigma():
    for opt in ("call", "put"):
        for k in (80.0, 100.0, 120.0):
            for true_sig in (0.10, 0.25, 0.60):
                mkt = bs_price(S, k, T, R, true_sig, opt)
                iv = implied_volatility(mkt, S, k, T, R, opt)
                assert close(iv, true_sig, 1e-6)


def test_implied_vol_deep_otm_fallback():
    # At sigma=0.20, Vega is ~2.44e-9 (< 1e-8), forcing the Brent fallback
    mkt = bs_price(100.0, 200.0, 0.25, 0.05, 0.60, "call")
    iv = implied_volatility(mkt, 100.0, 200.0, 0.25, 0.05, "call")
    assert close(iv, 0.60, 1e-6)


def test_implied_vol_rejects_arbitrage_prices():
    for bad_price, opt in ((0.0, "call"), (105.0, "call"), (5.0, "call"), (100.0, "put")):
        try:
            implied_volatility(bad_price, 100.0, 90.0, 1.0, 0.05, opt)
        except ValueError:
            continue
        raise AssertionError(f"should have raised ValueError for {opt} price={bad_price}")  

def test_delta_hedge_error_shrinks_with_frequency():
    weekly = summarize_pnl(simulate_delta_hedge(S, K, T, R, SIG, 52, n_paths=2000, seed=42)["pnl"])
    daily = summarize_pnl(simulate_delta_hedge(S, K, T, R, SIG, 252, n_paths=2000, seed=42)["pnl"])
    assert abs(daily["mean"]) < 0.05
    assert daily["std"] < weekly["std"] * 0.6


def test_delta_hedge_transaction_costs_reduce_mean_pnl():
    no_tc = simulate_delta_hedge(S, K, T, R, SIG, 252, n_paths=2000, tc_rate=0.0, seed=42)
    with_tc = simulate_delta_hedge(S, K, T, R, SIG, 252, n_paths=2000, tc_rate=0.001, seed=42)
    assert with_tc["pnl"].mean() < no_tc["pnl"].mean() - 0.3
    assert with_tc["total_tc"].mean() > 0.3


def test_delta_hedge_call_put_parity_zero_tc():
    call_pnl = simulate_delta_hedge(S, K, T, R, SIG, 100, n_paths=500, option="call", tc_rate=0.0, seed=7)["pnl"]
    put_pnl = simulate_delta_hedge(S, K, T, R, SIG, 100, n_paths=500, option="put", tc_rate=0.0, seed=7)["pnl"]
    assert np.allclose(call_pnl, put_pnl, atol=1e-10)

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print("\nALL TESTS PASSED")
