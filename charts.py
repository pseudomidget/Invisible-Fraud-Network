"""Preview charts (PNG) so the repo shows results before anyone opens Tableau."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TAB, IMG = ROOT / "outputs" / "tableau", ROOT / "outputs" / "charts"
IMG.mkdir(parents=True, exist_ok=True)
NAVY, BLUE, RED, GREY, AMBER = "#0A1B3D", "#2C64F0", "#E0474C", "#C9D3E6", "#F0A020"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9AA7C2", "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY})

# 1. network map
nodes = pd.read_csv(TAB / "network_nodes.csv")
edges = pd.read_csv(TAB / "network_edges.csv")
cl = pd.read_csv(TAB / "cluster_summary.csv")
flagged = set(cl[cl.cluster_flagged].cluster_id)
fig, ax = plt.subplots(figsize=(12, 8.5))
for _, e in edges.groupby("edge_id"):
    col = RED if e.cluster_id.iat[0] in flagged else GREY
    ls = "--" if e.edge_type.iat[0] == "money" else "-"
    ax.plot(e.x, e.y, color=col, lw=0.6, alpha=.45, ls=ls, zorder=1)
for fl, g in nodes.groupby(nodes.cluster_id.isin(flagged)):
    ax.scatter(g.x, g.y, s=30 + g.pagerank * 9000, c=RED if fl else "#8FA3C8",
               edgecolors="white", linewidths=.6, zorder=2)
for c in cl.itertuples():
    g = nodes[nodes.cluster_id == c.cluster_id]
    if len(g):
        ax.text(g.x.mean(), g.y.max() + .05, f"{c.cluster_id}  risk {c.cluster_risk:.2f}", ha="center",
                fontsize=9, color=RED if c.cluster_flagged else "#5B6B8C", weight="bold" if c.cluster_flagged else None)
ax.set_title("Account network: red = flagged fraud cluster, node size = PageRank (hub accounts)\n"
             "solid lines = shared device/IP, dashed = money flow", loc="left", color=NAVY, fontsize=12)
ax.axis("off")
fig.tight_layout(); fig.savefig(IMG / "network_map.png", dpi=150); plt.close(fig)

# 2. detection method comparison
m = json.loads((ROOT / "outputs" / "metrics.json").read_text())
keys = ["rules_only (>=1 flag)", "ml_only (top 3%)", "network_only (flagged cluster)", "blended (High band)"]
labels = ["Rules only", "ML only\n(Isolation Forest)", "Network only\n(NetworkX)", "Blended"]
P = [m[k]["precision"] for k in keys]; R = [m[k]["recall"] for k in keys]
fig, ax = plt.subplots(figsize=(10, 5))
x = range(len(keys))
b1 = ax.bar([i - .2 for i in x], P, .38, color=BLUE, label="Precision (alerts that were real fraud)")
b2 = ax.bar([i + .2 for i in x], R, .38, color=NAVY, label="Recall (fraud accounts caught)")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .02, f"{b.get_height():.0%}", ha="center", fontsize=10, color=NAVY)
ax.set_xticks(list(x)); ax.set_xticklabels(labels); ax.set_ylim(0, 1.15); ax.set_yticks([])
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.set_title("Each method alone is noisy or blind. Combined, they catch 93% of fraud with 92% precision.",
             loc="left", color=NAVY, fontsize=12)
fig.tight_layout(); fig.savefig(IMG / "method_comparison.png", dpi=150); plt.close(fig)

# 3. risk score distribution
acc = pd.read_csv(TAB / "account_risk.csv")
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.hist(acc.risk_score, bins=60, color=BLUE)
ax.axvline(.25, color=AMBER, ls="--"); ax.axvline(.45, color=RED, ls="--")
ax.text(.26, ax.get_ylim()[1] * .85, "Review", color=AMBER); ax.text(.46, ax.get_ylim()[1] * .85, "High risk", color=RED)
ax.set_yscale("log"); ax.set_xlabel("Blended risk score"); ax.set_ylabel("Accounts (log scale)")
ax.set_title(f"{(acc.risk_band=='High').sum()} of {len(acc):,} accounts land in the High band", loc="left", color=NAVY)
fig.tight_layout(); fig.savefig(IMG / "risk_distribution.png", dpi=150); plt.close(fig)
print("charts saved")
