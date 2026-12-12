#!/usr/bin/env python
"""Extract recent per-asset gas usage (ETH, USDT, USDC) with dry-run & budget checks."""
from __future__ import annotations

import argparse
import json
import logging
import sys

from chainfee.data.bq import BudgetExceeded, CredentialsMissing
from chainfee.data.token_transfers import extract_token_gas_stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        res = extract_token_gas_stats(days=a.days, dry_run_only=a.dry_run)
    except (CredentialsMissing, BudgetExceeded) as e:
        print(f"BLOCKER: {e}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
