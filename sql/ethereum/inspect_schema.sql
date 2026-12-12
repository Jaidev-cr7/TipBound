-- TipBound: lightweight metadata probes for the Ethereum dataset.
-- Rendered by scripts/inspect_ethereum_schema.py via string.Template.
-- Each statement is dry-run and executed separately with maximum_bytes_billed.

-- @name: latest_block
-- Newest indexed block, restricted to recent partitions (partition pruning on block_timestamp).
SELECT
  MAX(b.${blk_number}) AS max_block_number,
  MAX(b.${blk_ts})     AS max_block_timestamp
FROM `${dataset}.blocks` AS b
WHERE b.${blk_ts} >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL ${lookback_days} DAY);

-- @name: columns
-- Full column list including nested/repeated paths.
SELECT table_name, field_path, data_type
FROM `${dataset}.INFORMATION_SCHEMA.COLUMN_FIELD_PATHS`
WHERE table_name IN ('blocks', 'transactions', 'receipts', 'token_transfers', 'logs', 'decoded_events')
ORDER BY table_name, field_path;

-- @name: partitioning
SELECT table_name, column_name, data_type, is_partitioning_column, clustering_ordinal_position
FROM `${dataset}.INFORMATION_SCHEMA.COLUMNS`
WHERE is_partitioning_column = 'YES' OR clustering_ordinal_position IS NOT NULL
ORDER BY table_name, clustering_ordinal_position;
