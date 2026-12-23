"""Compare discrete delta-hedging P&L across rebalancing frequencies and transaction costs."""
from pathlib import Path

import matplotlib.pyplot as plt

from hedging import simulate_delta_hedge, summarize_pnl

S0, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.20
N_PATHS = 5000
FREQUENCIES = [
    ("Weekly (52)", 52),
    ("Every 3 days (84)", 84),
    ("Daily (252)", 252),
]
SCENARIOS = [
    ("Zero transaction costs", 0.0),
    ("10 bps transaction costs", 0.001),
]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

for ax, (title, tc_rate) in zip(axes, SCENARIOS):
    print(f"\n=== {title} ===")
    for label, steps in FREQUENCIES:
        res = simulate_delta_hedge(
            S0, K, T, R, SIG, steps, n_paths=N_PATHS, tc_rate=tc_rate, seed=42
        )
        stats = summarize_pnl(res["pnl"])
        print(
            f"{label:18s} | mean={stats['mean']:+.4f} | std={stats['std']:.4f} "
            f"| VaR95={stats['var_95']:.4f} | CVaR95={stats['cvar_95']:.4f} "
            f"| avg_tc={res['total_tc'].mean():.4f}"
        )
        ax.hist(
            res["pnl"],
            bins=60,
            density=True,
            alpha=0.45,
            label=f"{label} (std={stats['std']:.2f})",
        )

    ax.axvline(0.0, color="k", ls="--", lw=1.0)
    ax.set_title(title)
    ax.set_xlabel("Final hedging P&L")
    ax.legend()

axes[0].set_ylabel("Density")
fig.suptitle("Short ATM Call Delta-Hedging P&L Distribution (5,000 GBM paths)")
fig.tight_layout()
fig.savefig(Path(__file__).parent / "hedging_pnl.png", dpi=150)
print("\nSaved hedging_pnl.png next to this file")
plt.show()