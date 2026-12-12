-- TipBound stablecoin extension: daily per-asset gas-consumption statistics on Ethereum.
-- Separates native ETH transfers, USDT ERC-20 transfers and USDC ERC-20 transfers.
-- Assets are identified by verified CONTRACT ADDRESS (lower-case), never by symbol.
-- Rendered by src/chainfee/data/sql.py; window is small by default (see configs) and dry-run first.
-- Only transactions that call the token contract directly (receipt to_address = token contract)
-- AND emit exactly one transfer of that token are used, so gas_used reflects a plain transfer().
WITH tt AS (
  SELECT
    t.${tt_tx_hash} AS transaction_hash,
    LOWER(t.${tt_token}) AS token_address
  FROM `${dataset}.token_transfers` AS t
  WHERE t.${tt_ts} >= @start_ts AND t.${tt_ts} < @end_ts
    AND LOWER(t.${tt_token}) IN UNNEST(@token_addresses)
),
tt_single AS (
  SELECT transaction_hash, ANY_VALUE(token_address) AS token_address
  FROM tt
  GROUP BY transaction_hash
  HAVING COUNT(*) = 1
),
rc AS (
  SELECT
    r.${rc_tx_hash} AS transaction_hash,
    DATE(r.${rc_ts}) AS day,
    LOWER(r.${rc_to}) AS to_address,
    ${rc_gas_used_i64} AS gas_used
  FROM `${dataset}.receipts` AS r
  WHERE r.${rc_ts} >= @start_ts AND r.${rc_ts} < @end_ts
),
erc20 AS (
  SELECT rc.day, tt_single.token_address AS asset_key, rc.gas_used
  FROM tt_single
  JOIN rc USING (transaction_hash)
  WHERE rc.to_address = tt_single.token_address
),
native AS (
  -- Native ETH value transfer to an EOA-style call: empty calldata and non-zero value.
  SELECT DATE(x.${tx_ts}) AS day, 'native_eth' AS asset_key, rc.gas_used
  FROM `${dataset}.transactions` AS x
  JOIN rc ON rc.transaction_hash = x.${tx_hash}
  WHERE x.${tx_ts} >= @start_ts AND x.${tx_ts} < @end_ts
    AND x.${tx_input} = '0x'
    AND ${tx_value_big} > 0
)
SELECT
  day,
  asset_key,
  COUNT(*) AS tx_count,
  APPROX_QUANTILES(gas_used, 100)[SAFE_OFFSET(10)] AS p10_gas_used,
  APPROX_QUANTILES(gas_used, 100)[SAFE_OFFSET(50)] AS p50_gas_used,
  APPROX_QUANTILES(gas_used, 100)[SAFE_OFFSET(90)] AS p90_gas_used,
  AVG(gas_used) AS mean_gas_used
FROM (SELECT * FROM erc20 UNION ALL SELECT * FROM native)
GROUP BY day, asset_key
ORDER BY day, asset_key
