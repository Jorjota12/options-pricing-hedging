# Quick check of Black-Scholes prices, Greeks, and CRR tree values
from black_scholes import bs_price, bs_delta, bs_gamma, bs_vega, bs_theta, bs_rho
from binomial import crr_price

S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.20

print("=== Black-Scholes ===")
print(f"Call: {bs_price(S, K, T, R, SIG, 'call'):.4f}")
print(f"Put : {bs_price(S, K, T, R, SIG, 'put'):.4f}")

print("\n=== Greeks (call) ===")
print(f"Delta: {bs_delta(S, K, T, R, SIG, 'call'):.4f}")
print(f"Gamma: {bs_gamma(S, K, T, R, SIG):.4f}")
print(f"Vega : {bs_vega(S, K, T, R, SIG):.4f}")
print(f"Theta: {bs_theta(S, K, T, R, SIG, 'call'):.4f}")
print(f"Rho  : {bs_rho(S, K, T, R, SIG, 'call'):.4f}")

print("\n=== CRR tree (European call) ===")
for n in (10, 50, 200, 1000):
    print(f"n={n:5d}: {crr_price(S, K, T, R, SIG, n, 'call'):.4f}")

print("\n=== European vs American put (n=500) ===")
eu = crr_price(S, K, T, R, SIG, 500, "put", american=False)
am = crr_price(S, K, T, R, SIG, 500, "put", american=True)
print(f"European : {eu:.4f}")
print(f"American : {am:.4f}  (early-exercise premium: {am - eu:.4f})")
