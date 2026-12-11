# Invisible Fraud Network
### Fraud detection and network intelligence on payment data

Single fraudulent accounts are easy to spot. **Fraud rings are not.** Each account in a ring can look almost normal on its own: a little extra money coming in, a shared phone, a late-night payment. The pattern only shows up when you look at the accounts *together*.

This project builds a detection pipeline that combines **SQL behaviour rules**, an **unsupervised ML model** and **network analysis** to find both lone fraudsters and coordinated rings in ~60,000 transactions across ~4,900 accounts.

![Network map](outputs/charts/network_map.png)
<img width="1800" height="1275" alt="network_map" src="https://github.com/user-attachments/assets/1f40035a-4c86-4a17-bde7-c9d230ee9f13" />

---

## Results

| Method | Precision | Recall | What it's good / bad at |
|---|---|---|---|
| SQL rules only | 30% | 93% | Explainable, but floods analysts with false alarms (gamers, bill-splitters) |
| ML only (Isolation Forest) | 50% | 100% | Catches everything odd, including odd-but-innocent users |
| Network only (NetworkX) | 88% | 80% | Very precise on rings, blind to lone fraudsters |
| **Blended score** | **92%** | **93%** | Best of all three |

- **All 5 hidden fraud rings detected** as flagged clusters (58 of 58 ring accounts)
- **6 false alarms out of 4,800 normal users.** Most are victims who paid into a mule account, so they sit right next to a ring.
- **5 misses:** lone card testers with very few test payments. No ring to expose them, and too little activity to look odd. This is the known blind spot of network methods.

![Method comparison](outputs/charts/method_comparison.png)

---

## How it works

```
raw CSVs ──► SQLite ──► SQL features + rules ──► Isolation Forest ──┐
                                                                     ├──► blended risk score ──► Tableau
         devices + money flows ──► NetworkX graph ──► Louvain rings ─┘
```

**1. Data** (`src/generate_data.py`)
A synthetic fintech dataset (no real customer data). It includes normal users plus realistic noise: shared college/office WiFi, families sharing a phone, mobile gamers making small top-ups, bill-splitters forwarding money, crypto investors. Hidden inside are 5 fraud rings with different playbooks, plus 15 lone fraudsters:

| Ring | Playbook |
|---|---|
| R1, R5 | **Money mules:** victims pay mules, mules forward to a collector within minutes, collector cashes out via gift cards / crypto |
| R2 | **Round-tripping:** money moves in a loop through the ring to fake activity |
| R3 | **Card testing:** bursts of ₹1–10 payments at 2 AM, then one big electronics purchase |
| R4 | **Mixed:** all of the above |

About 25% of mules are *sleeper* accounts: old, fully KYC'd, sometimes on their own phone. They're built to be harder to catch.

**2. SQL features** (`sql/features.sql`)
14 behaviour features per account, each one a known fraud signal:
`fast_forwards` (money out within 60 min of money in), `micro_txns`, `night_ratio`, `max_txns_per_hour`, `cashout_amount`, `accts_sharing_device`, `accts_sharing_ip`, account age, KYC level, inflow/outflow.
Then 6 explainable rule flags: card testing, mule pass-through, shared infra, new account with high inflow, cash-out, velocity.

**3. ML** (`src/pipeline.py`)
An Isolation Forest scores how unusual each account is compared with everyone else. It's unsupervised, so it needs no labels, which matches real life, where confirmed fraud labels arrive weeks later.

**4. Network intelligence** (NetworkX)
- Accounts are linked when they **share a device or IP** or **send money to each other**
- IPs shared by more than 15 accounts are treated as public WiFi and ignored. *(Before this fix, a college network swallowed one ring and rule precision was 9%.)*
- Starting from suspicious seed accounts, the graph expands one hop, and **Louvain community detection** splits it into clusters
- Each cluster gets a risk score from: average ML score, rule hits, share of new low-KYC accounts, density, and whether money flows in a **loop**
- **PageRank** identifies the hub, usually the collector account

**5. Blended score**
`risk = 0.35 × rules + 0.30 × ML + 0.35 × cluster risk` → bands: Low / Review / High

---

## Tableau dashboards

All files in `outputs/tableau/` are ready to connect.

| File | One row per | Use for |
|---|---|---|
| `account_risk.csv` | account | Risk table, reason codes, filters by city/KYC/band |
| `cluster_summary.csv` | cluster | Ring league table: size, inflow, cash-out, loop flag, hub |
| `network_nodes.csv` | account in a cluster | Network map points (x, y) |
| `network_edges.csv` | edge endpoint (2 rows per edge) | Network map lines |
| `daily_alerts.csv` | day | Alert trend over time |

**Dashboard 1: Fraud Overview**
- KPI tiles: accounts scanned, High-risk accounts, rings found, ₹ inflow into flagged rings
- Bar: `top_reasons` split by `risk_band`
- Line: `daily_alerts` → `high_risk_txns` over `date`
- Map: High-risk accounts by `city`

**Dashboard 2: Network Intelligence**
- *Network map:* drag `network_edges.csv` in, set mark type to **Line**, X → `x`, Y → `y`, **Detail** → `edge_id`, **Path** → `path_order`, **Color** → `edge_type`. Then add `network_nodes.csv` as a dual axis with **Circle** marks, **Size** → `pagerank`, **Color** → `risk_band`.
- Cluster table from `cluster_summary.csv`, sorted by `cluster_risk`, with a filter action that highlights the clicked cluster on the map

**Dashboard 3: Account Investigation**
- Parameter-driven account search → shows score breakdown (rules / ML / cluster), reason codes, cluster and peers

---

## Run it

```bash
pip install -r requirements.txt
python src/generate_data.py     # builds data/raw/*.csv
python src/pipeline.py          # SQL + ML + network → outputs/
python src/charts.py            # preview charts
```
Runs in a few seconds on a laptop. Metrics are written to `outputs/metrics.json`.

## Repo structure
```
data/raw/            synthetic accounts, devices, transactions, labels
sql/features.sql     behaviour features + rule flags (SQLite)
src/                 data generator, pipeline, charts
outputs/tableau/     Tableau-ready CSVs
outputs/charts/      PNG previews
outputs/metrics.json evaluation results
```

## Limits and what I'd do next
- **Synthetic data.** Fraud patterns are modelled on public descriptions of mule and card-testing schemes, but real data is messier. Next step: test on a public dataset such as PaySim.
- **Labels are used only for evaluation,** never for detection. With real labels, a supervised model (e.g., gradient boosting on these same features) would likely beat Isolation Forest.
- **Weights are hand-tuned.** In production they'd be tuned on analyst feedback: every confirmed or dismissed alert becomes a training signal.
- **Batch, not real-time.** A live version would update the graph as transactions stream in.
