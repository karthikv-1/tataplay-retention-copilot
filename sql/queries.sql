-- Q1: Revenue by plan (successful recharges only)
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS distinct_subscribers
FROM recharges AS r
INNER JOIN subscribers AS s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans AS p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue_inr DESC;

-- Q2: Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
   AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3: Ranking subscribers within each city by total successful recharge amount
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_amount_inr
    FROM subscribers AS s
    INNER JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_amount_inr,
    RANK() OVER (PARTITION BY city ORDER BY total_amount_inr DESC) AS rank_val,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_amount_inr DESC) AS dense_rank_val,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_amount_inr DESC, subscriber_id ASC) AS row_num_val
FROM subscriber_totals
ORDER BY city ASC, total_amount_inr DESC, subscriber_id ASC;

-- Q4: Running total of successful recharges for subscriber TP00010
SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
