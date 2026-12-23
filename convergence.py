"""Plot CRR binomial tree convergence to Black-Scholes and save crr_convergence.png."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from black_scholes import bs_price
from binomial import crr_price

S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.20

steps = np.arange(5, 401, 5)
exact = bs_price(S, K, T, R, SIG, "call")
tree = [crr_price(S, K, T, R, SIG, int(n), "call") for n in steps]
error = np.abs(np.array(tree) - exact)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(steps, tree, label="CRR tree")
ax[0].axhline(exact, color="k", ls="--", label=f"Black-Scholes = {exact:.4f}")
ax[0].set_xlabel("Number of steps n")
ax[0].set_ylabel("Call price")
ax[0].set_title("CRR price vs Black-Scholes")
ax[0].legend()

ax[1].loglog(steps, error)
ax[1].set_xlabel("Number of steps n")
ax[1].set_ylabel("|CRR - BS|")
ax[1].set_title("Absolute error (log-log)")

fig.tight_layout()
fig.savefig(Path(__file__).parent / "crr_convergence.png", dpi=150)
print(f"BS price: {exact:.6f}  |  CRR (n=400): {tree[-1]:.6f}")
print("Saved crr_convergence.png next to this file")
plt.show()
