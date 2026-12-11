"""
Invisible Fraud Network: detection pipeline

  1. Load raw CSVs into SQLite
  2. Build behaviour features + rule flags in SQL      (sql/features.sql)
  3. Score every account with an Isolation Forest       (unsupervised ML)
  4. Build an account graph in NetworkX and find rings  (shared devices/IPs + money flows)
  5. Blend into one risk score, evaluate against hidden labels
  6. Export Tableau-ready CSVs + preview charts

Labels are ONLY used in step 5 to measure how well detection worked.
"""
import sqlite3
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"
TAB = OUT / "tableau"
TAB.mkdir(parents=True, exist_ok=True)

# ---------- 1. load into SQLite ----------
con = sqlite3.connect(ROOT / "data" / "fraud.db")
for t in ["accounts", "devices", "transactions"]:
    pd.read_csv(RAW / f"{t}.csv").to_sql(t, con, if_exists="replace", index=False)
con.execute("CREATE INDEX IF NOT EXISTS ix_tx_sender ON transactions(sender, ts)")
con.execute("CREATE INDEX IF NOT EXISTS ix_tx_recv ON transactions(receiver)")
con.execute("CREATE INDEX IF NOT EXISTS ix_dev ON devices(device_id)")
con.execute("CREATE INDEX IF NOT EXISTS ix_ip ON devices(ip)")

# ---------- 2. SQL features + rules ----------
con.executescript((ROOT / "sql" / "features.sql").read_text())
feat = pd.read_sql("SELECT * FROM account_features", con)
rules = pd.read_sql("SELECT * FROM rule_flags", con)
flag_cols = [c for c in rules.columns if c.startswith("flag_")]
rules["rule_hits"] = rules[flag_cols].sum(axis=1)
df = feat.merge(rules, on="account_id")

# ---------- 3. Isolation Forest ----------
num_cols = ["account_age_days", "txns_sent", "amount_sent", "txns_received", "amount_received",
            "unique_senders", "unique_receivers", "micro_txns", "night_ratio", "cashout_amount",
            "fast_forwards", "max_txns_per_hour", "accts_sharing_device", "accts_sharing_ip"]
X = RobustScaler().fit_transform(np.log1p(df[num_cols].clip(lower=0)))
iso = IsolationForest(n_estimators=300, contamination=0.03, random_state=7).fit(X)
raw = -iso.score_samples(X)
df["ml_score"] = (raw - raw.min()) / (raw.max() - raw.min())

# ---------- 4. network ----------
dev = pd.read_csv(RAW / "devices.csv")
tx = pd.read_csv(RAW / "transactions.csv", parse_dates=["ts"])

G = nx.Graph()
G.add_nodes_from(df.account_id)
# shared-infrastructure edges
for key, kind in [("device_id", "device"), ("ip", "ip")]:
    for _, grp in dev.groupby(key):
        accs = sorted(set(grp.account_id))
        # an IP shared by >15 accounts is a college/office/public network, not a fraud link
        limit = 15 if kind == "ip" else 50
        if 1 < len(accs) <= limit:
            for a, b in combinations(accs, 2):
                w = G[a][b]["weight"] + 1 if G.has_edge(a, b) else 1
                G.add_edge(a, b, weight=w, kind=kind)
# money edges between accounts (p2p)
p2p = tx[tx.receiver_type == "p2p"].groupby(["sender", "receiver"]).agg(n=("amount", "size"),
                                                                     amt=("amount", "sum")).reset_index()
M = nx.DiGraph()
for r in p2p.itertuples():
    M.add_edge(r.sender, r.receiver, n=r.n, amt=r.amt)

# seeds: accounts that already look suspicious on their own
seeds = set(df.loc[(df.rule_hits >= 1) | (df.ml_score >= df.ml_score.quantile(.97)), "account_id"])
# expand seeds one hop through shared infra, keep money edges only between suspicious accounts
H = nx.Graph()
for s in seeds:
    H.add_node(s)
    for nb in G.neighbors(s):
        H.add_edge(s, nb, **G[s][nb])
for u, v, d in M.edges(data=True):
    if u in H and v in H:
        if H.has_edge(u, v):
            H[u][v]["weight"] += 1
        else:
            H.add_edge(u, v, weight=1, kind="money")

comms = nx.community.louvain_communities(H, weight="weight", seed=3)
comms = [c for c in comms if len(c) >= 4]
pr = nx.pagerank(H, weight="weight") if H.number_of_edges() else {}

df["cluster_id"] = ""
clusters = []
score_map = df.set_index("account_id")
for i, c in enumerate(sorted(comms, key=len, reverse=True), 1):
    cid = f"C{i:02d}"
    sub = H.subgraph(c)
    members = score_map.loc[list(c)]
    infra_edges = sum(1 for *_, d in sub.edges(data=True) if d.get("kind") in ("device", "ip"))
    money_edges = sum(1 for *_, d in sub.edges(data=True) if d.get("kind") == "money")
    # cycles in money flow = round-tripping
    msub = M.subgraph(c)
    has_cycle = int(any(True for _ in nx.simple_cycles(msub, length_bound=20))) if msub.number_of_edges() else 0
    new_min_kyc = ((members.account_age_days <= 120) & (members.kyc_level == "min")).mean()
    risk = (0.30 * members.ml_score.mean()
            + 0.25 * min(members.rule_hits.mean() / 2, 1)
            + 0.20 * new_min_kyc
            + 0.15 * nx.density(sub) ** 0.5
            + 0.10 * has_cycle)
    hub = max(c, key=lambda a: pr.get(a, 0))
    clusters.append(dict(cluster_id=cid, size=len(c), density=round(nx.density(sub), 3),
                         infra_links=infra_edges, money_links=money_edges, money_loop=has_cycle,
                         new_min_kyc_share=round(new_min_kyc, 2),
                         total_inflow=round(members.amount_received.sum(), 0),
                         total_cashout=round(members.cashout_amount.sum(), 0),
                         hub_account=hub, cluster_risk=round(risk, 3)))
    df.loc[df.account_id.isin(c), "cluster_id"] = cid
cl = pd.DataFrame(clusters)
cl["cluster_flagged"] = cl.cluster_risk >= 0.45

# ---------- 5. blended score + evaluation ----------
crisk = cl.set_index("cluster_id").cluster_risk
df["cluster_risk"] = df.cluster_id.map(crisk).fillna(0)
df["rule_score"] = (df.rule_hits / 3).clip(upper=1)
df["risk_score"] = (0.35 * df.rule_score + 0.30 * df.ml_score + 0.35 * df.cluster_risk).round(3)
df["risk_band"] = pd.cut(df.risk_score, [-1, .25, .45, 1.1], labels=["Low", "Review", "High"]).astype(str)
df["pagerank"] = df.account_id.map(pr).fillna(0).round(5)

lab = pd.read_csv(RAW / "labels.csv")
ev = df.merge(lab, on="account_id")


def prf(pred, true):
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    return dict(tp=tp, fp=fp, fn=fn, precision=round(p, 3), recall=round(r, 3),
                f1=round(2 * p * r / (p + r), 3) if p + r else 0)


truth = ev.is_fraud.astype(bool)
metrics = {
    "rules_only (>=1 flag)": prf(ev.rule_hits >= 1, truth),
    "ml_only (top 3%)": prf(ev.ml_score >= ev.ml_score.quantile(.97), truth),
    "network_only (flagged cluster)": prf(ev.cluster_id.isin(cl[cl.cluster_flagged].cluster_id), truth),
    "blended (High band)": prf(ev.risk_band == "High", truth),
}
# ring-level recall: how many real rings were found as a cluster
rings = lab[lab.ring_id.str.startswith("R")].ring_id.unique()
ring_hits = {}
for r in rings:
    mem = ev[ev.ring_id == r]
    top = mem.cluster_id.replace("", np.nan).dropna()
    ring_hits[r] = dict(size=len(mem), caught_in_flagged_cluster=int(
        mem.cluster_id.isin(cl[cl.cluster_flagged].cluster_id).sum()),
        main_cluster=top.mode().iat[0] if len(top) else None)
metrics["rings"] = ring_hits
metrics["dataset"] = dict(accounts=len(df), transactions=len(tx), true_fraud=int(truth.sum()),
                          clusters_found=len(cl), clusters_flagged=int(cl.cluster_flagged.sum()))
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

# ---------- 6. Tableau exports ----------
reason_names = {"flag_card_testing": "Card testing", "flag_mule_passthrough": "Mule pass-through",
                "flag_shared_infra": "Shared device/IP", "flag_new_high_inflow": "New acct, high inflow",
                "flag_cashout": "Cash-out", "flag_velocity": "High velocity"}
df["top_reasons"] = df[flag_cols].apply(
    lambda r: ", ".join(reason_names[c] for c in flag_cols if r[c]) or "-", axis=1)
keep = ["account_id", "city", "kyc_level", "account_age_days", "cluster_id", "risk_score", "risk_band",
        "rule_hits", "top_reasons", "ml_score", "cluster_risk", "pagerank"] + num_cols[1:] + flag_cols
df[keep].sort_values("risk_score", ascending=False).to_csv(TAB / "account_risk.csv", index=False)
cl.to_csv(TAB / "cluster_summary.csv", index=False)

# network edges + node positions (Tableau draws networks from x/y + path order)
flagged = set(df.loc[df.cluster_id.isin(cl.cluster_id), "account_id"])
S = H.subgraph(flagged)
pos = nx.spring_layout(S, weight="weight", seed=11, k=0.35, iterations=120)
nodes = pd.DataFrame([dict(account_id=n, x=round(p[0], 4), y=round(p[1], 4)) for n, p in pos.items()])
nodes = nodes.merge(df[["account_id", "cluster_id", "risk_score", "risk_band", "pagerank"]], on="account_id")
nodes.to_csv(TAB / "network_nodes.csv", index=False)
rows = []
for i, (u, v, d) in enumerate(S.edges(data=True)):
    for order, n in ((1, u), (2, v)):
        rows.append(dict(edge_id=i, path_order=order, account_id=n, x=pos[n][0], y=pos[n][1],
                         edge_type=d.get("kind"), weight=d.get("weight", 1),
                         cluster_id=df.loc[df.account_id == u, "cluster_id"].iat[0]))
pd.DataFrame(rows).to_csv(TAB / "network_edges.csv", index=False)

# daily alert trend
tx["date"] = tx.ts.dt.date
hi = set(df.loc[df.risk_band == "High", "account_id"])
daily = tx.assign(high_risk=tx.sender.isin(hi) | tx.receiver.isin(hi)).groupby("date").agg(
    txns=("txn_id", "size"), high_risk_txns=("high_risk", "sum"),
    high_risk_amount=("amount", lambda s: s[tx.loc[s.index, "sender"].isin(hi) | tx.loc[s.index, "receiver"].isin(hi)].sum()))
daily.reset_index().to_csv(TAB / "daily_alerts.csv", index=False)

print(json.dumps({k: v for k, v in metrics.items() if k != "rings"}, indent=1))
print("rings:", json.dumps(ring_hits))
print(cl.to_string(index=False))
