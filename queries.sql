-- name: q01_filter
SELECT subscriber_id, name, city, monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    AVG(s.monthly_charges_inr) AS avg_charges_inr,
    100.0 * SUM(s.churned) / COUNT(s.subscriber_id) AS churn_rate_pct
FROM plans p
INNER JOIN subscribers s ON s.plan_id = p.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name
FROM agents a
LEFT JOIN tickets t ON t.agent_id = a.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
WITH billing_subs AS (
    SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
),
router_subs AS (
    SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router'
)
SELECT
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subs
        UNION ALL
        SELECT subscriber_id FROM router_subs
    )) AS n_union_all,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subs
        UNION
        SELECT subscriber_id FROM router_subs
    )) AS n_union,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subs
        INTERSECT
        SELECT subscriber_id FROM router_subs
    )) AS n_intersect,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subs
        EXCEPT
        SELECT subscriber_id FROM router_subs
    )) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH billing_closed AS (
    SELECT subscriber_id, resolution_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
),
sub_stats AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM billing_closed
    GROUP BY subscriber_id
)
SELECT
    subscriber_id,
    n_tickets,
    avg_hours
FROM sub_stats
WHERE avg_hours > (SELECT AVG(resolution_hours) FROM billing_closed)
ORDER BY avg_hours DESC, subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,
        AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
    FROM subscribers
)
SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC;

-- name: q08_usage_trend
WITH monthly_calc AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb, 1) OVER (
            PARTITION BY subscriber_id
            ORDER BY month ASC
        ) AS prev_data_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS avg_3m
    FROM monthly_usage
)
SELECT
    subscriber_id,
    MAX(CASE WHEN month = '2026-10' THEN data_gb END) AS usage_oct_gb,
    MAX(CASE WHEN month = '2026-09' THEN data_gb END) AS usage_sep_gb,
    ROUND(
        CASE
            WHEN MAX(CASE WHEN month = '2026-09' THEN data_gb END) IS NULL
                 OR MAX(CASE WHEN month = '2026-09' THEN data_gb END) = 0
            THEN NULL
            ELSE 100.0 * (
                MAX(CASE WHEN month = '2026-10' THEN data_gb END)
                - MAX(CASE WHEN month = '2026-09' THEN data_gb END)
            ) / MAX(CASE WHEN month = '2026-09' THEN data_gb END)
        END,
        2
    ) AS usage_change_pct,
    ROUND(MAX(CASE WHEN month = '2026-10' THEN avg_3m END), 2) AS usage_3m_avg_gb
FROM monthly_calc
GROUP BY subscriber_id
ORDER BY subscriber_id ASC;

-- name: q09_features
WITH ticket_agg AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        AVG(resolution_hours) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_prio AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
usage_calc AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS avg_3m
    FROM monthly_usage
),
usage_oct AS (
    SELECT
        subscriber_id,
        ROUND(
            CASE
                WHEN MAX(CASE WHEN month = '2026-09' THEN data_gb END) IS NULL
                     OR MAX(CASE WHEN month = '2026-09' THEN data_gb END) = 0
                THEN NULL
                ELSE 100.0 * (
                    MAX(CASE WHEN month = '2026-10' THEN data_gb END)
                    - MAX(CASE WHEN month = '2026-09' THEN data_gb END)
                ) / MAX(CASE WHEN month = '2026-09' THEN data_gb END)
            END,
            2
        ) AS usage_change_pct,
        ROUND(MAX(CASE WHEN month = '2026-10' THEN avg_3m END), 2) AS usage_3m_avg_gb
    FROM usage_calc
    GROUP BY subscriber_id
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    ta.tickets_90d,
    ROUND(ta.avg_resolution_hours, 2) AS avg_resolution_hours,
    hp.high_priority_tickets,
    uc.usage_change_pct,
    uc.usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers s
INNER JOIN plans p ON p.plan_id = s.plan_id
LEFT JOIN ticket_agg ta ON ta.subscriber_id = s.subscriber_id
LEFT JOIN high_prio hp ON hp.subscriber_id = s.subscriber_id
LEFT JOIN usage_oct uc ON uc.subscriber_id = s.subscriber_id
ORDER BY s.subscriber_id ASC;
