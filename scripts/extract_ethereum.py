#!/usr/bin/env python
"""Extract the last N months of per-block Ethereum fee aggregates from BigQuery to Parquet.

Usage:
  python scripts/extract_ethereum.py              # dry-run all chunks, enforce budget, extract
  python scripts/extract_ethereum.py --dry-run    # dry-run only, print estimates
  python scripts/extract_ethereum.py --months 6 --end 2026-12-01T00:00:00
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from chainfee.data.bq import BudgetExceeded, CredentialsMissing
from chainfee.data.extract import run_extraction


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--months", type=int, default=None)
    ap.add_argument("--end", default=None, help="pin the (exclusive) UTC end timestamp")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        out = run_extraction(months=a.months, dry_run_only=a.dry_run, end_override=a.end)
    except CredentialsMissing as e:
        print(f"\nAUTH BLOCKER: {e}", file=sys.stderr)
        return 2
    except BudgetExceeded as e:
        print(f"\nBUDGET BLOCKER: {e}\nIncrease BQ_MAX_BYTES_BILLED / BQ_TOTAL_BYTES_BUDGET only after review.",
              file=sys.stderr)
        return 3
    if a.dry_run:
        print(f"\nRange [{out['start']}, {out['end']})")
        for name, b, reuse in out["chunks"]:
            print(f"  {name}: {'reuse' if reuse else f'{b / 1024**3:.3f} GiB'}")
        print(f"Total estimate: {out['total_dry_run_bytes'] / 1024**3:.3f} GiB")
    else:
        print(json.dumps({k: out[k] for k in ("status", "records", "extraction_start_ts", "extraction_end_ts",
                                               "session_bytes_processed", "session_bytes_billed")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
