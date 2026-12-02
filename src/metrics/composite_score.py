"""
composite_score.py — Normalized multi-metric player physicality rankings & percentiles.

Fixes over legacy implementation
--------------------------------
* Normalizes z-scores over players who actually qualified in each component
  (rather than imputing 0 into raw feet before z-scoring, which distorted
  rankings for guards vs. centers).
* Computes empirical percentile ranks (0–100) per component for transparent
  front-office / editorial table display.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_WEIGHTS: dict[str, float] = {
    "screen": 0.25,
    "rebound": 0.25,
    "separation": 0.25,
    "displacement": 0.25,
}


def _zscore_valid(s: pd.Series) -> pd.Series:
    valid = s.dropna()
    if len(valid) < 2:
        return pd.Series(0.0, index=s.index)
    std = float(valid.std())
    if std < 1e-12 or np.isnan(std):
        return pd.Series(0.0, index=s.index)
    return (s - float(valid.mean())) / std


def _pct_rank(s: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=s.index, dtype=float)
    valid = s.dropna()
    if not valid.empty:
        out.loc[valid.index] = valid.rank(pct=True) * 100.0
    return out


def compute_composite(
    screen_scores: pd.DataFrame | None = None,
    rebound_scores: pd.DataFrame | None = None,
    separation_scores: pd.DataFrame | None = None,
    displacement_scores: pd.DataFrame | None = None,
    weights: dict[str, float] | None = None,
    min_component_events: int = 8,
    min_components_for_rank: int = 3,
) -> pd.DataFrame:
    """Merge player metrics and compute z-scores, percentiles, and composite index.

    Note on ``displacement_scores``: smaller defender displacement under contact
    means stronger defensive resistance (holding ground rather than getting
    bumped out of position), so ``z_displacement`` (defensive resistance) is
    inverted (higher = held ground better).
    """
    w = weights or DEFAULT_WEIGHTS
    parts: list[pd.DataFrame] = []

    if screen_scores is not None and not screen_scores.empty:
        s = screen_scores.rename(columns={"screener": "personId"}).copy()
        s = s[s["screens_set"] >= min_component_events]
        if not s.empty:
            parts.append(
                s[["personId", "screens_set", "avg_displacement_ft"]].rename(
                    columns={"avg_displacement_ft": "raw_screen"}
                )
            )

    if rebound_scores is not None and not rebound_scores.empty:
        r = rebound_scores[rebound_scores["rebound_events"] >= min_component_events].copy()
        if not r.empty:
            parts.append(
                r[["personId", "rebound_events", "avg_leverage_score", "rebound_rate"]].rename(
                    columns={"avg_leverage_score": "raw_rebound"}
                )
            )

    if separation_scores is not None and not separation_scores.empty:
        sp = separation_scores.copy()
        if "player_a" in sp.columns and "personId" not in sp.columns:
            sp = sp.rename(columns={"player_a": "personId"})
        sp = sp[sp["events"] >= min_component_events]
        if not sp.empty:
            parts.append(
                sp[["personId", "events", "avg_separation_gained_ft"]].rename(
                    columns={"events": "sep_events", "avg_separation_gained_ft": "raw_separation"}
                )
            )

    if displacement_scores is not None and not displacement_scores.empty:
        d = displacement_scores[displacement_scores["contact_count"] >= min_component_events].copy()
        if not d.empty:
            parts.append(
                d[["personId", "contact_count", "avg_displacement_ft"]].rename(
                    columns={"avg_displacement_ft": "raw_displacement"}
                )
            )

    if not parts:
        return pd.DataFrame(
            columns=[
                "personId", "z_screen", "z_rebound", "z_separation",
                "z_displacement", "physicality_score",
            ]
        )

    merged = parts[0]
    for p in parts[1:]:
        merged = merged.merge(p, on="personId", how="outer")

    # Compute component z-scores & percentiles over active participants, then average
    # across each player's available weighted components (re-normalized by active weight).
    # (raw_col, z_col, pct_col, weight_key, higher_is_better)
    spec = [
        ("raw_screen", "z_screen", "pct_screen", "screen", True),
        ("raw_rebound", "z_rebound", "pct_rebound", "rebound", True),
        ("raw_separation", "z_separation", "pct_separation", "separation", True),
        ("raw_displacement", "z_displacement", "pct_displacement", "displacement", False),
    ]
    num = np.zeros(len(merged), dtype=np.float64)
    den = np.zeros(len(merged), dtype=np.float64)

    for raw, z_col, pct_col, wk, higher_better in spec:
        if raw in merged.columns:
            oriented = merged[raw] if higher_better else -merged[raw]
            z = _zscore_valid(oriented)
            merged[z_col] = z
            merged[pct_col] = _pct_rank(oriented)
            has_val = merged[raw].notna().to_numpy()
            num += np.where(has_val, z.fillna(0.0).to_numpy() * w[wk], 0.0)
            den += np.where(has_val, w[wk], 0.0)
        else:
            merged[z_col] = np.nan
            merged[pct_col] = np.nan

    merged["n_components"] = sum(
        merged[raw].notna().astype(int) if raw in merged.columns else 0
        for raw, _, _, _, _ in spec
    )
    merged["physicality_score"] = np.where(den > 0, num / den, 0.0)
    # Require >= min_components_for_rank when enough multi-role players exist
    if (merged["n_components"] >= min_components_for_rank).any():
        merged = merged[merged["n_components"] >= min_components_for_rank].copy()
    return merged.sort_values("physicality_score", ascending=False).reset_index(drop=True).round(4)
