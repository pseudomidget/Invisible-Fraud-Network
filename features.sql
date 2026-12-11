-- ============================================================
-- Invisible Fraud Network: behaviour features per account
-- Runs on SQLite (also works on PostgreSQL with minor date tweaks)
-- Every feature is a known fraud signal, not a black box.
-- ============================================================

DROP VIEW IF EXISTS account_features;
CREATE VIEW account_features AS
WITH sent AS (
    SELECT sender AS account_id,
           COUNT(*)                                                    AS txns_sent,
           ROUND(SUM(amount), 2)                                       AS amount_sent,
           -- card testing: tiny payments (<= Rs 10)
           SUM(CASE WHEN amount <= 10 THEN 1 ELSE 0 END)               AS micro_txns,
           -- odd hours: midnight to 5 AM
           ROUND(AVG(CASE WHEN CAST(strftime('%H', ts) AS INT) < 5
                          THEN 1.0 ELSE 0 END), 3)                     AS night_ratio,
           -- cash-out channels
           SUM(CASE WHEN category IN ('Gift cards', 'Crypto exchange')
                    THEN amount ELSE 0 END)                            AS cashout_amount,
           COUNT(DISTINCT receiver)                                    AS unique_receivers
    FROM transactions
    GROUP BY sender
),
received AS (
    SELECT receiver AS account_id,
           COUNT(*)                     AS txns_received,
           ROUND(SUM(amount), 2)        AS amount_received,
           COUNT(DISTINCT sender)       AS unique_senders
    FROM transactions
    WHERE receiver_type = 'p2p'
    GROUP BY receiver
),
-- pass-through: money that leaves within 60 minutes of arriving (mule behaviour)
pass_through AS (
    SELECT i.receiver AS account_id, COUNT(DISTINCT i.txn_id) AS fast_forwards
    FROM transactions i
    JOIN transactions o
      ON o.sender = i.receiver
     AND o.ts >  i.ts
     AND o.ts <= datetime(i.ts, '+60 minutes')
     AND o.amount BETWEEN i.amount * 0.85 AND i.amount
    WHERE i.receiver_type = 'p2p'
    GROUP BY i.receiver
),
-- velocity: max transactions sent in any single hour
velocity AS (
    SELECT account_id, MAX(n) AS max_txns_per_hour FROM (
        SELECT sender AS account_id, strftime('%Y-%m-%d %H', ts) AS hr, COUNT(*) AS n
        FROM transactions GROUP BY sender, hr)
    GROUP BY account_id
),
-- shared infrastructure: how many OTHER accounts use the same device / IP
-- IPs used by more than 15 accounts are public/office/college WiFi: ignore them
public_ip AS (
    SELECT ip FROM devices GROUP BY ip HAVING COUNT(DISTINCT account_id) > 15
),
dev_share AS (
    SELECT d1.account_id,
           COUNT(DISTINCT CASE WHEN d2.device_id = d1.device_id THEN d2.account_id END) AS accts_sharing_device,
           COUNT(DISTINCT CASE WHEN d2.ip = d1.ip THEN d2.account_id END)               AS accts_sharing_ip
    FROM devices d1
    JOIN devices d2
      ON (d2.device_id = d1.device_id OR d2.ip = d1.ip)
     AND d2.account_id <> d1.account_id
    WHERE d1.ip NOT IN (SELECT ip FROM public_ip) OR d2.device_id = d1.device_id
    GROUP BY d1.account_id
)
SELECT a.account_id, a.city, a.kyc_level,
       CAST(julianday('2026-09-29') - julianday(a.created_at) AS INT) AS account_age_days,
       COALESCE(s.txns_sent, 0)            AS txns_sent,
       COALESCE(s.amount_sent, 0)          AS amount_sent,
       COALESCE(r.txns_received, 0)        AS txns_received,
       COALESCE(r.amount_received, 0)      AS amount_received,
       COALESCE(r.unique_senders, 0)       AS unique_senders,
       COALESCE(s.unique_receivers, 0)     AS unique_receivers,
       COALESCE(s.micro_txns, 0)           AS micro_txns,
       COALESCE(s.night_ratio, 0)          AS night_ratio,
       COALESCE(s.cashout_amount, 0)       AS cashout_amount,
       COALESCE(p.fast_forwards, 0)        AS fast_forwards,
       COALESCE(v.max_txns_per_hour, 0)    AS max_txns_per_hour,
       COALESCE(ds.accts_sharing_device, 0) AS accts_sharing_device,
       COALESCE(ds.accts_sharing_ip, 0)     AS accts_sharing_ip
FROM accounts a
LEFT JOIN sent s          ON s.account_id = a.account_id
LEFT JOIN received r      ON r.account_id = a.account_id
LEFT JOIN pass_through p  ON p.account_id = a.account_id
LEFT JOIN velocity v      ON v.account_id = a.account_id
LEFT JOIN dev_share ds    ON ds.account_id = a.account_id;


-- ============================================================
-- Rule-based flags: transparent, explainable to a risk analyst
-- ============================================================
DROP VIEW IF EXISTS rule_flags;
CREATE VIEW rule_flags AS
SELECT account_id,
       (micro_txns >= 8)                                   AS flag_card_testing,
       (fast_forwards >= 3)                                AS flag_mule_passthrough,
       (accts_sharing_device >= 3 OR accts_sharing_ip >= 3) AS flag_shared_infra,
       (account_age_days <= 90 AND kyc_level = 'min'
        AND amount_received > 20000)                       AS flag_new_high_inflow,
       (cashout_amount > 50000)                            AS flag_cashout,
       (max_txns_per_hour >= 8)                            AS flag_velocity
FROM account_features;
