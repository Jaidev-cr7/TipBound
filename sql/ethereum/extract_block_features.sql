-- TipBound: one row per Ethereum block in the half-open interval [@start_ts, @end_ts).
-- Rendered by src/chainfee/data/sql.py from the *live, inspected* schema.
-- Partition pruning: the block_timestamp filter is applied directly to BOTH table aliases.
-- Precision: all Wei arithmetic is performed in BIGNUMERIC; results are cast to INT64 with
-- SAFE_CAST only after the arithmetic and percentile computation (overflow -> NULL, counted).
WITH blk AS (
  SELECT
    ${blk_number_expr}   AS block_number,
    b.${blk_ts}          AS block_timestamp,
    ${blk_base_fee_big}  AS base_fee_big,
    ${blk_gas_used_i64}  AS gas_used,
    ${blk_gas_limit_i64} AS gas_limit,
    ${blk_tx_count_expr} AS header_transaction_count
  FROM `${dataset}.blocks` AS b
  WHERE b.${blk_ts} >= @start_ts AND b.${blk_ts} < @end_ts
),
rcpt AS (
  SELECT
    ${rc_number_expr} AS block_number,
    ${rc_egp_big}     AS effective_gas_price_big
  FROM `${dataset}.receipts` AS r
  WHERE r.${rc_ts} >= @start_ts AND r.${rc_ts} < @end_ts
),
tips AS (
  SELECT
    rcpt.block_number,
    rcpt.effective_gas_price_big IS NULL AS egp_missing,
    rcpt.effective_gas_price_big - blk.base_fee_big AS tip_big
  FROM rcpt
  JOIN blk USING (block_number)
),
agg AS (
  SELECT
    block_number,
    COUNT(*)                                 AS receipt_count,
    COUNTIF(egp_missing)                     AS missing_effective_gas_price_count,
    COUNTIF(tip_big < 0)                     AS negative_tip_count,
    COUNTIF(tip_big = 0)                     AS zero_tip_count,
    COUNTIF(tip_big > 0)                     AS nonzero_tip_transaction_count,
    COUNTIF(tip_big > 9223372036854775807)   AS tip_int64_overflow_count,
    APPROX_QUANTILES(IF(tip_big > 0, tip_big, NULL), 100) AS q,
    MIN(IF(tip_big > 0, tip_big, NULL))      AS min_pos_tip_big,
    MAX(tip_big)                             AS max_tip_big,
    AVG(IF(tip_big > 0, tip_big, NULL))      AS mean_pos_tip_big
  FROM tips
  GROUP BY block_number
)
SELECT
  blk.block_number,
  blk.block_timestamp,
  SAFE_CAST(blk.base_fee_big AS INT64)                    AS base_fee_per_gas_wei,
  blk.gas_used,
  blk.gas_limit,
  blk.header_transaction_count,
  COALESCE(agg.receipt_count, 0)                          AS transaction_count,
  blk.header_transaction_count - COALESCE(agg.receipt_count, 0) AS missing_receipt_count,
  SAFE_DIVIDE(blk.gas_used, blk.gas_limit)                AS block_fullness,
  SAFE_DIVIDE(agg.zero_tip_count, agg.receipt_count)      AS zero_tip_transaction_share,
  agg.zero_tip_count,
  agg.nonzero_tip_transaction_count,
  agg.negative_tip_count,
  agg.missing_effective_gas_price_count,
  agg.tip_int64_overflow_count,
  SAFE_CAST(agg.min_pos_tip_big AS INT64)                 AS min_positive_tip_wei,
  SAFE_CAST(agg.q[SAFE_OFFSET(10)] AS INT64)              AS p10_tip_wei,
  SAFE_CAST(agg.q[SAFE_OFFSET(25)] AS INT64)              AS p25_tip_wei,
  SAFE_CAST(agg.q[SAFE_OFFSET(50)] AS INT64)              AS p50_tip_wei,
  SAFE_CAST(agg.q[SAFE_OFFSET(75)] AS INT64)              AS p75_tip_wei,
  SAFE_CAST(agg.q[SAFE_OFFSET(90)] AS INT64)              AS p90_tip_wei,
  SAFE_CAST(agg.q[SAFE_OFFSET(95)] AS INT64)              AS p95_tip_wei,
  SAFE_CAST(agg.q[SAFE_OFFSET(99)] AS INT64)              AS p99_tip_wei,
  SAFE_CAST(ROUND(agg.max_tip_big) AS INT64)              AS max_tip_wei,
  SAFE_CAST(ROUND(agg.mean_pos_tip_big) AS INT64)         AS mean_positive_tip_wei
FROM blk
LEFT JOIN agg USING (block_number)
ORDER BY blk.block_number
