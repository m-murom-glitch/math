import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results/results_N4000.json"))
p = R["params"]
x = np.array(R["x"]); h = x[1] - x[0]
runs = R["runs"]
taus = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
s = p["v"] * (p["cin"] - p["cstar"]) / (p["m"] * (p["cin"] - p["cstar"]) + 1)
a0 = np.array(runs["0.0"]["a"]); c0 = np.array(runs["0.0"]["c"])

rows = []
for t in taus:
    r = runs[str(t)]
    a = np.array(r["a"]); c = np.array(r["c"])
    rows.append(dict(tau=t, W=r["x10"] - r["x90"], Wth=np.log(9) * s * t,
                     dx=r["x50"] - runs["0.0"]["x50"],
                     ea=np.sum(np.abs(a - a0)) * h, ec=np.sum(np.abs(c - c0)) * h, dev=r["dev"]))

def rate(key):
    t = np.array([r["tau"] for r in rows if r["tau"] >= 0.005]); y = np.array([r[key] for r in rows if r["tau"] >= 0.005])
    return np.polyfit(np.log(t), np.log(y), 1)[0]

rates = {k: rate(k) for k in ["W", "ea", "ec", "dev", "dx"]}
json.dump(dict(rows=rows, rates=rates, s=s, x50_0=runs["0.0"]["x50"]), open("results/table.json", "w"), indent=1)
for r in rows: print(r)
print(rates, "s =", s)

ink, grid = "#333333", "#e5e5e5"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.edgecolor": "#888888",
                     "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})

# Figure A: profiles
seq = {0.1: "#84b9f3", 0.02: "#338ced", 0.005: "#1757ac"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for t, col in seq.items():
    r = runs[str(t)]
    ax[0].plot(x, r["a"], color=col, lw=2, label=f"τ = {t}")
    ax[1].plot(x, r["c"], color=col, lw=2, label=f"τ = {t}")
ax[0].plot(x, a0, color="#111111", lw=1.5, ls="--", label="τ = 0 (Stefan-type limit)")
ax[1].plot(x, c0, color="#111111", lw=1.5, ls="--", label="τ = 0 (Stefan-type limit)")
ax[0].set_xlim(0.15, 0.40); ax[0].set_ylim(-0.03, 1.05)
ax[0].set_xlabel("x"); ax[0].set_ylabel("adsorbed concentration a")
ax[1].set_xlim(0, 0.6); ax[1].set_ylim(0.4, 1.02)
ax[1].axhline(p["cstar"], color="#999999", lw=0.8, ls=":")
ax[1].text(0.59, p["cstar"] + 0.01, "c*", ha="right", va="bottom", color=ink)
ax[1].set_xlabel("x"); ax[1].set_ylabel("dissolved concentration c")
for a_ in ax:
    a_.grid(color=grid, lw=0.6); a_.spines[["top", "right"]].set_visible(False)
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=8, loc="lower center", ncol=4)
ax[0].set_title("(a) adsorbed amount", fontsize=10, color=ink)
ax[1].set_title("(b) dissolved concentration", fontsize=10, color=ink)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("../figures/Fig4.pdf")

# Figure B: rates
cat = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
fig, ax = plt.subplots(figsize=(4.6, 3.4))
t = np.array([r["tau"] for r in rows])
series = [("W", "front width W (a: 0.9→0.1)", "o"), ("ea", "‖a^τ − a^0‖_{L¹} at t = t_f", "s"),
          ("dev", "∫∫|a_eq − a| (deviation from equilibrium)", "^"), ("ec", "‖c^τ − c^0‖_{L¹} at t = t_f", "D")]
for (k, lab, mk), col in zip(series, cat):
    # â, ĉ: solution of the limit problem tau = 0 (notation of Table S6 of Online Resource 2)
    lab = lab.replace("‖a^τ − a^0‖_{L¹}", "‖a − â‖₁").replace("‖c^τ − c^0‖_{L¹}", "‖c − ĉ‖₁")
    ax.loglog(t, [r[k] for r in rows], marker=mk, ms=6, lw=2, color=col, label=lab,
              markeredgecolor="white", markeredgewidth=0.8)
ax.loglog(t, np.log(9) * s * t, color="#111111", lw=1, ls="--", label="ln 9 · uₐ · τ (prediction)")
ax.set_xlabel("relaxation time τ"); ax.set_ylabel("error / width")
ax.grid(color=grid, lw=0.6, which="both"); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig("../figures/Fig5.pdf")
