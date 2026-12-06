"""Fig. S1 of Online Resource 2 (file Fig6.pdf): profiles for omega = 0, 0.3, 0.5, 0.8 (delta = 0.05, N = 1920); run run_pkc.py first."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ink, grid = "#333333", "#e5e5e5"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.edgecolor": "#888888",
                     "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
cols = {"0.0": "#111111", "0.3": "#84b9f3", "0.5": "#338ced", "0.8": "#1757ac"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
for k, lam in enumerate(["36", "2.5"]):
    for om, col in cols.items():
        xi, s, c, T = np.loadtxt(f"results/pk_l{lam}_o{om}_d0.05_N1920.dat").T
        ls = "--" if om == "0.0" else "-"
        lab = f"ω = {float(om):g}" + (" (Pₖ independent of c)" if om == "0.0" else "")
        ax[k].plot(xi, s, color=col, lw=2, ls=ls, label=lab)
        ax[k].plot(xi, c, color=col, lw=1, ls=":")
    ax[k].set_xlim(0, 2.5)
    ax[k].set_ylim(0, 1.02)
    ax[k].set_xlabel("ξ = x / √(α²t)")
    ax[k].grid(color=grid, lw=0.6)
    ax[k].spines[["top", "right"]].set_visible(False)
    ax[k].set_title(f"({'ab'[k]}) λ = {lam} W/(m K)", fontsize=10, color=ink)
ax[0].set_ylabel("s (solid), c/c⁰ (dotted)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("../figures/Fig6.pdf")
