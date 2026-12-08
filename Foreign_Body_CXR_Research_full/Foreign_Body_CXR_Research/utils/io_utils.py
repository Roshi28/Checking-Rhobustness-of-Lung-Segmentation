"""CSV / JSON helpers used to make every stage resumable."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def read_csv_if_exists(path) -> pd.DataFrame | None:
    p = Path(path)
    if p.exists() and p.stat().st_size > 0:
        return pd.read_csv(p)
    return None


def append_rows(path, rows: list[dict]) -> None:
    """Append dict rows to a CSV (creating it with a header if needed). Columns of the first write are kept."""
    if not rows:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if p.exists() and p.stat().st_size > 0:
        cols = list(pd.read_csv(p, nrows=0).columns)
        for c in cols:
            if c not in df.columns:
                df[c] = None
        extra = [c for c in df.columns if c not in cols]
        if extra:  # schema grew: rewrite whole file
            old = pd.read_csv(p)
            pd.concat([old, df], ignore_index=True).to_csv(p, index=False)
            return
        df[cols].to_csv(p, mode="a", header=False, index=False)
    else:
        df.to_csv(p, index=False)


def write_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def read_json(path, default=None):
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return default
