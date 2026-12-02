"""
player_meta.py — Cross-verified NBA player identity & position resolution.

Resolves ``personId`` -> ``full_name`` + ``team_abbr`` + ``position`` using a
verified local metadata CSV (``data/player_metadata.csv`` when present) or
falls back safely to ``Player #<personId>`` if unverified or unavailable.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_loading import resolve_data_dir

_DEFAULT_META_NAME = "player_metadata.csv"


def load_player_metadata(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load verified player metadata CSV if available, else return empty DataFrame."""
    d = resolve_data_dir(data_dir)
    candidates = [d / _DEFAULT_META_NAME, d.parent / _DEFAULT_META_NAME]
    for p in candidates:
        if p.exists():
            df = pd.read_csv(p)
            if "personId" in df.columns:
                df["personId"] = df["personId"].astype(int)
            return df
    return pd.DataFrame(
        columns=["personId", "full_name", "team_abbr", "position_group", "height_ft", "verified"]
    )


def format_player_name(
    person_id: int,
    meta_lookup: dict[int, dict],
    *,
    anonymize: bool = False,
) -> str:
    """Return verified player name or safe fallback ``Player #<id>``."""
    if anonymize:
        return f"Player #{int(person_id)}"
    info = meta_lookup.get(int(person_id))
    if info and info.get("verified") and info.get("full_name"):
        return str(info["full_name"])
    return f"Player #{int(person_id)}"
