"""Load the processed per-block parquet keeping integer Wei columns as nullable Int64 (no float rounding)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from chainfee.config import PROCESSED_BLOCKS


def load_blocks(path: Path | str = PROCESSED_BLOCKS, columns: list[str] | None = None) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `make extract` first.")
    df = pd.read_parquet(p, columns=columns, dtype_backend="numpy_nullable")
    df["block_timestamp"] = pd.to_datetime(df["block_timestamp"], utc=True)
    return df.sort_values("block_number").reset_index(drop=True)
