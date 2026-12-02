"""
kinematics.py — Pairwise approach speed (frame-gap aware) and kinematic summaries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import FRAME_DT_S


def add_rolling_speed(
    df: pd.DataFrame,
    window: int = 3,
    min_periods: int = 1,
) -> pd.DataFrame:
    """Add a ``speed_rolling`` column — rolling mean speed per player."""
    df = df.copy()
    group_cols = ["gameId", "personId"]
    if "period" in df.columns:
        group_cols.append("period")
    df["speed_rolling"] = df.groupby(group_cols, sort=False)["speed"].transform(
        lambda s: s.rolling(window, min_periods=min_periods).mean()
    )
    return df


def compute_approach_speed(
    proximity_df: pd.DataFrame,
    *,
    dt_s: float = FRAME_DT_S,
) -> pd.DataFrame:
    """Compute signed pairwise approach speed (ft/s) across continuous frames.

    Positive = converging (``body_dist`` shrinking); negative = separating.
    Enforces ``frameId.diff() == 2`` (and same ``period`` when present) so
    5-second gaps between event windows do not emit artificial spikes.
    """
    if proximity_df.empty:
        out = proximity_df.copy()
        out["approach_speed"] = np.empty(0, dtype=np.float64)
        return out

    sort_cols = ["gameId", "personId_a", "personId_b"]
    if "period" in proximity_df.columns:
        sort_cols.append("period")
    sort_cols.append("frameId")

    df = proximity_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    gids = df["gameId"].astype(str).to_numpy()
    pa = df["personId_a"].to_numpy()
    pb = df["personId_b"].to_numpy()
    fids = df["frameId"].to_numpy()
    bd = df["body_dist"].to_numpy(dtype=np.float64)

    same_pair = (gids[1:] == gids[:-1]) & (pa[1:] == pa[:-1]) & (pb[1:] == pb[:-1])
    if "period" in df.columns:
        per = df["period"].to_numpy()
        same_pair &= per[1:] == per[:-1]

    cont = same_pair & (np.diff(fids) == 2) & np.isfinite(bd[1:]) & np.isfinite(bd[:-1])
    appr = np.full(len(df), np.nan, dtype=np.float64)
    appr[1:] = np.where(cont, -(bd[1:] - bd[:-1]) / dt_s, np.nan)

    df["approach_speed"] = appr
    return df


def player_kinematics_summary(
    df: pd.DataFrame,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate kinematic metrics per player over an arbitrary grouping."""
    if group_cols is None:
        group_cols = ["gameId", "personId"]
    return (
        df.groupby(group_cols)
        .agg(
            speed_mean=("speed", "mean"),
            speed_max=("speed", "max"),
            speed_std=("speed", "std"),
            accel_mean=("acceleration", "mean"),
            accel_max=("acceleration", "max"),
            accel_min=("acceleration", "min"),
            accel_mag_mean=("accel_mag_ft_s2", "mean") if "accel_mag_ft_s2" in df.columns else ("acceleration", lambda s: np.nan),
            frame_count=("frameId", "count"),
        )
        .reset_index()
    )
