"""
referee_consistency.py — Event-centric officiating analysis: P(whistle | contact).

Fixes over legacy implementation
--------------------------------
1. Stratifies by ``pre_peak_closing_speed`` (pre-contact convergence intensity)
   instead of signed mean ``approach_speed`` across the contact episode.
2. Supports optional spatial proximity tolerance (``dist_tol_ft``) when PBP
   ``play_loc_x_ft`` / ``play_loc_y_ft`` and contact ``contact_x`` / ``contact_y``
   are available.
3. Supports stratification by ``dominant_zone`` and ``is_on_ball``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _foul_mask(pbp: pd.DataFrame) -> pd.Series:
    if "event_msg_type" not in pbp.columns:
        return pd.Series(False, index=pbp.index)
    return pbp["event_msg_type"] == 6


def _player_overlap(foul_row: pd.Series, player_a: int, player_b: int) -> bool:
    for c in ("person1_id", "player1_id", "person2_id", "player2_id"):
        if c not in foul_row.index:
            continue
        v = foul_row[c]
        if pd.notna(v) and int(v) in (player_a, player_b):
            return True
    return False


def match_events_to_fouls(
    contacts_enriched: pd.DataFrame,
    pbp: pd.DataFrame,
    *,
    delta_t_s: float = 1.5,
    dist_tol_ft: float | None = None,
) -> pd.DataFrame:
    """Attach ``whistle`` (0/1), ``delta_t_nearest_foul``, ``foul_event_num``, ``foul_type``."""
    if contacts_enriched.empty:
        out = contacts_enriched.copy()
        for col in ("whistle", "delta_t_nearest_foul", "foul_event_num", "foul_type"):
            out[col] = np.empty(0)
        return out

    if "gcTime_mid" not in contacts_enriched.columns:
        raise ValueError("contacts_enriched must have gcTime_mid")

    fouls = pbp.loc[_foul_mask(pbp)].copy()
    if fouls.empty:
        out = contacts_enriched.copy()
        out["whistle"] = 0
        out["delta_t_nearest_foul"] = np.nan
        out["foul_event_num"] = np.nan
        out["foul_type"] = None
        return out

    fouls["game_id"] = fouls["game_id"].astype(str)
    if "event_gc_seconds" not in fouls.columns:
        fouls["event_gc_seconds"] = (
            fouls["period_clock_minutes"].fillna(0).astype(float) * 60.0
            + fouls["period_clock_seconds"].fillna(0).astype(float)
        )

    fouls_by_key = {
        (str(k[0]), int(k[1])): grp
        for k, grp in fouls.groupby(["game_id", "period"], sort=False)
    }

    whist, dt_nf, fev, ftype = [], [], [], []
    for _, c in contacts_enriched.iterrows():
        g = str(c["gameId"])
        per = int(c["period"]) if pd.notna(c.get("period")) else -1
        tmid = float(c["gcTime_mid"]) if pd.notna(c["gcTime_mid"]) else np.nan
        pa, pb = int(c["player_a"]), int(c["player_b"])
        cx = c.get("contact_x", np.nan)
        cy = c.get("contact_y", np.nan)

        if not np.isfinite(tmid) or (g, per) not in fouls_by_key:
            whist.append(0); dt_nf.append(np.nan); fev.append(np.nan); ftype.append(None)
            continue

        cand = fouls_by_key[(g, per)]
        cand = cand[
            (cand["event_gc_seconds"] >= tmid - delta_t_s)
            & (cand["event_gc_seconds"] <= tmid + delta_t_s)
        ]

        best_dt = np.inf
        best_row = None
        for _, fr in cand.iterrows():
            if not _player_overlap(fr, pa, pb):
                continue
            if (
                dist_tol_ft is not None
                and pd.notna(cx) and pd.notna(cy)
                and pd.notna(fr.get("play_loc_x_ft")) and pd.notna(fr.get("play_loc_y_ft"))
            ):
                d_xy = np.hypot(float(cx) - float(fr["play_loc_x_ft"]), float(cy) - float(fr["play_loc_y_ft"]))
                if d_xy > dist_tol_ft:
                    continue
            dt = abs(float(fr["event_gc_seconds"]) - tmid)
            if dt < best_dt:
                best_dt = dt
                best_row = fr

        if best_row is None:
            whist.append(0); dt_nf.append(np.nan); fev.append(np.nan); ftype.append(None)
        else:
            whist.append(1)
            dt_nf.append(round(best_dt, 3))
            en = best_row.get("event_num", np.nan)
            fev.append(en if pd.notna(en) else np.nan)
            ftype.append(best_row.get("action_type_description"))

    out = contacts_enriched.copy()
    out["whistle"] = whist
    out["delta_t_nearest_foul"] = dt_nf
    out["foul_event_num"] = fev
    out["foul_type"] = ftype
    return out


def summarize_by_subgroup(
    matched_df: pd.DataFrame,
    *,
    closing_col: str = "pre_peak_closing_speed",
) -> dict[str, pd.DataFrame]:
    """Summarize whistle rate across contact type, zone, on-ball flag, and closing speed."""
    out: dict[str, pd.DataFrame] = {}
    if matched_df.empty or "whistle" not in matched_df.columns:
        return {"overall": pd.DataFrame({"whistle_rate": [], "n": []})}

    w = matched_df["whistle"].astype(float)
    out["overall"] = pd.DataFrame({"whistle_rate": [float(w.mean())], "whistles": [int(w.sum())], "n": [len(matched_df)]})

    for col, key in [
        ("contact_type", "by_contact_type"),
        ("dominant_zone", "by_zone"),
        ("is_on_ball", "by_on_ball"),
    ]:
        if col in matched_df.columns:
            g = matched_df.groupby(col, dropna=False)["whistle"].agg(["mean", "sum", "count"])
            g = g.rename(columns={"mean": "whistle_rate", "sum": "whistles", "count": "n"}).reset_index()
            out[key] = g

    col_spd = closing_col if closing_col in matched_df.columns else "approach_speed"
    if col_spd in matched_df.columns and matched_df[col_spd].notna().sum() >= 8:
        valid = matched_df[matched_df[col_spd].notna()].copy()
        qs = pd.qcut(valid[col_spd].astype(float).rank(method="first"), 4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Fastest)"])
        g2 = (
            valid.assign(closing_quartile=qs)
            .groupby("closing_quartile", observed=False)["whistle"]
            .agg(["mean", "sum", "count"])
            .rename(columns={"mean": "whistle_rate", "sum": "whistles", "count": "n"})
            .reset_index()
        )
        out["by_closing_quartile"] = g2

    return out
