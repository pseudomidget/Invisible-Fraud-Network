"""
Generate a synthetic fintech dataset with hidden fraud rings.

Creates 4 tables in data/raw/:
  accounts.csv      one row per user account
  devices.csv       which device / IP each account logged in from
  transactions.csv  payments between accounts and merchants
  labels.csv        ground truth (only used to evaluate, never to detect)

Normal users behave like normal users. Hidden among them are fraud rings that
share devices and IPs, open accounts in bursts, send money in loops and test
stolen cards with tiny payments. The job of the pipeline is to find them
without looking at labels.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

N_NORMAL = 4800
START = pd.Timestamp("2026-07-01")
DAYS = 90
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Pune", "Chennai",
          "Kolkata", "Bhubaneswar", "Jaipur", "Lucknow"]
MERCHANT_CATS = ["Grocery", "Food delivery", "Travel", "Electronics", "Fuel",
                 "Utilities", "Fashion", "Gaming", "Gift cards", "Crypto exchange"]

accounts, devices, txns, labels = [], [], [], []
acc_id = 0
dev_id = 0
ip_id = 0


def new_account(created, city, kyc, ring=None, role="normal"):
    global acc_id
    acc_id += 1
    a = f"A{acc_id:05d}"
    accounts.append(dict(account_id=a, created_at=created, city=city,
                         kyc_level=kyc, age_band=RNG.choice(["18-24", "25-34", "35-44", "45+"])))
    labels.append(dict(account_id=a, is_fraud=int(ring is not None),
                       ring_id=ring or "", role=role))
    return a


def ts(day_lo, day_hi, night=False):
    d = START + pd.Timedelta(days=float(RNG.uniform(day_lo, day_hi)))
    hour = RNG.integers(0, 5) if night else RNG.choice(range(8, 23))
    return d.normalize() + pd.Timedelta(hours=int(hour), minutes=int(RNG.integers(0, 60)))


# ---------------- normal users ----------------
normal = []
for _ in range(N_NORMAL):
    created = START - pd.Timedelta(days=int(RNG.integers(30, 900)))
    a = new_account(created, RNG.choice(CITIES), RNG.choice(["full", "full", "min"]))
    normal.append(a)
    # 1-2 own devices, home IP; ~3% share a device with family (legit sharing)
    for _ in range(RNG.integers(1, 3)):
        dev_id += 1
        ip_id += 1
        devices.append(dict(account_id=a, device_id=f"D{dev_id:05d}", ip=f"IP{ip_id:05d}"))

# legit shared devices: families / flatmates (pairs), to make detection non-trivial
for _ in range(70):
    a, b = RNG.choice(normal, 2, replace=False)
    shared = [d for d in devices if d["account_id"] == a][0]
    devices.append(dict(account_id=b, device_id=shared["device_id"], ip=shared["ip"]))

# legit shared networks: college / office WiFi (many normal users on one IP)
for _ in range(25):
    ip_id += 1
    grp = RNG.choice(normal, int(RNG.integers(8, 35)), replace=False)
    for a in grp:
        devices.append(dict(account_id=a, device_id=[d for d in devices if d["account_id"] == a][0]["device_id"],
                            ip=f"IP{ip_id:05d}"))

# legit "noisy" users: mobile gamers (small top-ups), power users, bill-splitters
gamers = RNG.choice(normal, 120, replace=False)
for a in gamers:
    t = ts(0, DAYS, night=RNG.random() < .3)
    for _ in range(RNG.integers(4, 12)):
        txns.append(dict(sender=a, receiver=f"M_Gaming_{RNG.integers(1, 5)}", receiver_type="merchant",
                         category="Gaming", amount=float(RNG.choice([5, 10, 10, 20, 49])), ts=t))
        t += pd.Timedelta(minutes=int(RNG.integers(1, 30)))
splitters = RNG.choice(normal, 150, replace=False)
for a in splitters:
    for _ in range(RNG.integers(1, 5)):
        b, c = RNG.choice(normal, 2, replace=False)
        t = ts(0, DAYS); amt = float(np.round(RNG.uniform(500, 4000), 2))
        txns.append(dict(sender=b, receiver=a, receiver_type="p2p", category="P2P", amount=amt, ts=t))
        txns.append(dict(sender=a, receiver=c, receiver_type="p2p", category="P2P", amount=round(amt*.95, 2),
                         ts=t + pd.Timedelta(minutes=int(RNG.integers(5, 55)))))
crypto_users = RNG.choice(normal, 60, replace=False)
for a in crypto_users:
    for _ in range(RNG.integers(2, 6)):
        txns.append(dict(sender=a, receiver=f"M_Crypto_exchange_{RNG.integers(1, 6)}", receiver_type="merchant",
                         category="Crypto exchange", amount=float(np.round(RNG.uniform(5000, 40000), 2)),
                         ts=ts(0, DAYS, night=RNG.random() < .2)))

# normal transactions
for a in normal:
    n = RNG.poisson(12)
    for _ in range(n):
        if RNG.random() < 0.85:
            cat = RNG.choice(MERCHANT_CATS[:7], p=[.25, .22, .08, .07, .13, .15, .10])
            amt = float(np.round(RNG.lognormal(6.3, 0.9), 2))
            txns.append(dict(sender=a, receiver=f"M_{cat.replace(' ', '_')}_{RNG.integers(1, 40)}",
                             receiver_type="merchant", category=cat, amount=amt,
                             ts=ts(0, DAYS, night=RNG.random() < .04)))
        else:
            b = RNG.choice(normal)
            txns.append(dict(sender=a, receiver=b, receiver_type="p2p", category="P2P",
                             amount=float(np.round(RNG.lognormal(6.8, 1.0), 2)),
                             ts=ts(0, DAYS, night=RNG.random() < .04)))


# ---------------- fraud rings ----------------
def ring_infra(n_dev, n_ip):
    global dev_id, ip_id
    devs, ips = [], []
    for _ in range(n_dev):
        dev_id += 1
        devs.append(f"D{dev_id:05d}")
    for _ in range(n_ip):
        ip_id += 1
        ips.append(f"IP{ip_id:05d}")
    return devs, ips


def make_ring(ring, size, n_dev, n_ip, burst_day, style):
    global dev_id, ip_id
    devs, ips = ring_infra(n_dev, n_ip)
    city = RNG.choice(CITIES)
    members = []
    for i in range(size):
        created = START + pd.Timedelta(days=burst_day + float(RNG.uniform(0, 3)))
        role = "collector" if i == 0 else "mule"
        sleeper = i > 0 and RNG.random() < .25
        if sleeper:   # bought / borrowed old account: looks normal on paper
            created = START - pd.Timedelta(days=int(RNG.integers(200, 800)))
        a = new_account(created, city, "full" if sleeper else "min", ring=ring, role=role)
        members.append(a)
        if sleeper and RNG.random() < .6:   # uses its own phone, no shared device
            dev_id += 1; ip_id += 1
            devices.append(dict(account_id=a, device_id=f"D{dev_id:05d}", ip=f"IP{ip_id:05d}"))
        else:
            for _ in range(RNG.integers(1, 3)):
                devices.append(dict(account_id=a, device_id=RNG.choice(devs), ip=RNG.choice(ips)))
    collector = members[0]
    lo, hi = burst_day + 3, min(burst_day + 25, DAYS)

    if style in ("mule", "mixed"):
        # victims (normal users) pay mules; mules forward to collector fast
        for m in members[1:]:
            for _ in range(RNG.integers(4, 9)):
                v = RNG.choice(normal)
                t = ts(lo, hi)
                amt = float(np.round(RNG.uniform(2000, 9500), 2))
                txns.append(dict(sender=v, receiver=m, receiver_type="p2p", category="P2P", amount=amt, ts=t))
                txns.append(dict(sender=m, receiver=collector, receiver_type="p2p", category="P2P",
                                 amount=round(amt * RNG.uniform(.9, .98), 2),
                                 ts=t + pd.Timedelta(minutes=int(RNG.integers(3, 40)))))
        for _ in range(RNG.integers(5, 10)):
            cat = RNG.choice(["Gift cards", "Crypto exchange"])
            txns.append(dict(sender=collector, receiver=f"M_{cat.replace(' ', '_')}_{RNG.integers(1, 6)}",
                             receiver_type="merchant", category=cat,
                             amount=float(np.round(RNG.uniform(15000, 45000), 2)), ts=ts(lo, hi, night=True)))
    if style in ("loop", "mixed"):
        # round-tripping: money goes around the ring and comes back
        for _ in range(RNG.integers(3, 6)):
            amt = float(np.round(RNG.uniform(5000, 20000), 2))
            t = ts(lo, hi, night=RNG.random() < .5)
            order = list(RNG.permutation(members))
            for x, y in zip(order, order[1:] + order[:1]):
                txns.append(dict(sender=x, receiver=y, receiver_type="p2p", category="P2P", amount=amt, ts=t))
                t += pd.Timedelta(minutes=int(RNG.integers(2, 20)))
    if style in ("card_test", "mixed"):
        # card testing: many tiny payments in short bursts, then one big one
        for m in members:
            t = ts(lo, hi, night=True)
            for _ in range(RNG.integers(8, 16)):
                txns.append(dict(sender=m, receiver=f"M_Gaming_{RNG.integers(1, 5)}", receiver_type="merchant",
                                 category="Gaming", amount=float(RNG.choice([1, 2, 5, 10])), ts=t))
                t += pd.Timedelta(seconds=int(RNG.integers(20, 120)))
            txns.append(dict(sender=m, receiver="M_Electronics_1", receiver_type="merchant",
                             category="Electronics", amount=float(np.round(RNG.uniform(25000, 60000), 2)),
                             ts=t + pd.Timedelta(minutes=10)))
    return members


make_ring("R1", 14, 3, 2, 10, "mule")
make_ring("R2", 9, 2, 1, 30, "loop")
make_ring("R3", 11, 2, 2, 45, "card_test")
make_ring("R4", 18, 4, 3, 55, "mixed")
make_ring("R5", 6, 1, 1, 70, "mule")

# a few lone fraudsters (no ring) - network analysis alone won't catch them
for i in range(15):
    a = new_account(START + pd.Timedelta(days=int(RNG.integers(0, 80))), RNG.choice(CITIES), "min",
                    ring=f"SOLO{i + 1}", role="solo")
    dev_id += 1
    ip_id += 1
    devices.append(dict(account_id=a, device_id=f"D{dev_id:05d}", ip=f"IP{ip_id:05d}"))
    t = ts(5, DAYS, night=True)
    for _ in range(RNG.integers(5, 14)):
        txns.append(dict(sender=a, receiver=f"M_Gaming_{RNG.integers(1, 5)}", receiver_type="merchant",
                         category="Gaming", amount=float(RNG.choice([1, 2, 5, 10])), ts=t))
        t += pd.Timedelta(seconds=int(RNG.integers(15, 90)))

# ---------------- write ----------------
acc = pd.DataFrame(accounts)
dev = pd.DataFrame(devices).drop_duplicates()
tx = pd.DataFrame(txns).sort_values("ts").reset_index(drop=True)
tx.insert(0, "txn_id", [f"T{i:07d}" for i in range(1, len(tx) + 1)])
lab = pd.DataFrame(labels)

acc.to_csv(OUT / "accounts.csv", index=False)
dev.to_csv(OUT / "devices.csv", index=False)
tx.to_csv(OUT / "transactions.csv", index=False)
lab.to_csv(OUT / "labels.csv", index=False)
print(f"accounts={len(acc):,}  device_links={len(dev):,}  transactions={len(tx):,}  "
      f"fraud_accounts={lab.is_fraud.sum()}")
