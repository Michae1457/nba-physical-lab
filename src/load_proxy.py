"""
load_proxy.py — Kinematic load proxies around detected contacts (30 Hz).

Uses the Savitzky-Golay planar acceleration magnitude ``accel_mag_ft_s2`` and
``heading_jerk_rad_s`` computed in :mod:`src.preprocessing` (or falls back to
computing them via ``compute_kinematics`` if absent).  Reported units are
explicitly kinematic proxies (ft/s² and ft/s impulse), NOT clinical G-force.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import FRAME_DT_S, compute_kinematics


def add_planar_accel_mag(players: pd.DataFrame) -> pd.DataFrame:
    """Ensure ``accel_mag_ft_s2`` and ``heading_jerk_rad_s`` exist on *players*."""
    if "accel_mag_ft_s2" in players.columns and "heading_jerk_rad_s" in players.columns:
        return players
    return compute_kinematics(players)


def compute_contact_load_features(
    contacts: pd.DataFrame,
    players: pd.DataFrame,
    *,
    window_frames: int = 24,  # ±12 steps = ±0.40 s at 30 Hz
    frame_dt_s: float = FRAME_DT_S,
) -> pd.DataFrame:
    """Summarize peak acceleration, impulse proxy, and heading jerk per contact side."""
    if contacts.empty:
        return pd.DataFrame(
            columns=[
                "contact_row", "gameId", "period", "player_id", "player_role",
                "peak_accel_mag_ft_s2", "mean_accel_mag_ft_s2",
                "impulse_proxy_ft_s", "weighted_impulse_proxy", "peak_heading_jerk_rad_s",
            ]
        )

    pl = add_planar_accel_mag(players).copy()
    pl["gameId"] = pl["gameId"].astype(str)

    # Index by (gameId, personId) for O(1) lookup instead of scanning full DataFrame per contact
    by_gp: dict[tuple[str, int], pd.DataFrame] = {
        (str(k[0]), int(k[1])): grp.sort_values("frameId")
        for k, grp in pl.groupby(["gameId", "personId"], sort=False)
    }

    rows: list[dict] = []
    for ci, c in contacts.iterrows():
        g = str(c["gameId"])
        per = int(c["period"]) if pd.notna(c.get("period")) else -1
        fs = int(c["frameId_start"])
        fe = int(c["frameId_end"])
        f_lo = fs - window_frames
        f_hi = fe + window_frames

        w_appr = float(c.get("pre_peak_closing_speed", c.get("approach_speed", np.nan)))
        w_dur = float(c.get("duration_s", np.nan))

        for role, pid in [("player_a", int(c["player_a"])), ("player_b", int(c["player_b"]))]:
            pgrp = by_gp.get((g, pid))
            if pgrp is None:
                continue

            fids = pgrp["frameId"].to_numpy()
            mask = (fids >= f_lo) & (fids <= f_hi)
            if per >= 0 and "period" in pgrp.columns:
                mask &= pgrp["period"].to_numpy() == per

            sub = pgrp.loc[mask]
            seg = sub["accel_mag_ft_s2"].replace([np.inf, -np.inf], np.nan).dropna()
            hj = sub["heading_jerk_rad_s"].replace([np.inf, -np.inf], np.nan).dropna()

            peak = float(seg.max()) if len(seg) else np.nan
            mean_a = float(seg.mean()) if len(seg) else np.nan
            impulse = float((seg * frame_dt_s).sum()) if len(seg) else np.nan
            peak_hj = float(hj.max()) if len(hj) else np.nan

            weighted = impulse
            if np.isfinite(w_appr) and np.isfinite(impulse):
                weighted = impulse * (1.0 + 0.05 * max(w_appr, 0.0))
            if np.isfinite(w_dur) and np.isfinite(weighted):
                weighted *= 1.0 + 0.1 * min(w_dur, 2.0)

            rows.append(
                {
                    "contact_row": ci,
                    "gameId": g,
                    "period": per,
                    "player_id": pid,
                    "player_role": role,
                    "peak_accel_mag_ft_s2": peak,
                    "mean_accel_mag_ft_s2": mean_a,
                    "impulse_proxy_ft_s": impulse,
                    "weighted_impulse_proxy": weighted if np.isfinite(weighted) else impulse,
                    "peak_heading_jerk_rad_s": peak_hj,
                }
            )

    return pd.DataFrame(rows)


def aggregate_load_by_player_game(
    features_df: pd.DataFrame,
    players: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate impulse proxies per ``(gameId, player_id)`` plus rate per 100 tracked frames."""
    cols = [
        "gameId", "player_id", "n_contact_sides",
        "sum_impulse_proxy_ft_s", "mean_peak_accel_mag_ft_s2",
        "sum_weighted_impulse_proxy", "tracked_frames", "impulse_per_100_frames",
    ]
    if features_df.empty:
        return pd.DataFrame(columns=cols)

    agg = (
        features_df.groupby(["gameId", "player_id"], sort=False)
        .agg(
            n_contact_sides=("impulse_proxy_ft_s", "count"),
            sum_impulse_proxy_ft_s=("impulse_proxy_ft_s", "sum"),
            mean_peak_accel_mag_ft_s2=("peak_accel_mag_ft_s2", "mean"),
            sum_weighted_impulse_proxy=("weighted_impulse_proxy", "sum"),
        )
        .reset_index()
    )

    if players is not None and not players.empty:
        pf = (
            players.assign(gameId=players["gameId"].astype(str))
            .groupby(["gameId", "personId"], sort=False)["frameId"]
            .count()
            .reset_index()
            .rename(columns={"personId": "player_id", "frameId": "tracked_frames"})
        )
        agg = agg.merge(pf, on=["gameId", "player_id"], how="left")
        agg["impulse_per_100_frames"] = np.where(
            agg["tracked_frames"].fillna(0) > 0,
            agg["sum_impulse_proxy_ft_s"] / agg["tracked_frames"] * 100.0,
            np.nan,
        )
    else:
        agg["tracked_frames"] = np.nan
        agg["impulse_per_100_frames"] = np.nan

    return agg
