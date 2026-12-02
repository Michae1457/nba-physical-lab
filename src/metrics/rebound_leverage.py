"""
rebound_leverage.py — Box-out positioning & leverage in 5 s pre-rebound windows.

Bug fix over legacy implementation
----------------------------------
Uses ``pre_event_window_mask(gcTime, gc, 5.0)`` (``gc <= gcTime <= gc + 5.0``)
to select frames **preceding** each rebound under NBA's countdown clock, and
ignores team-rebound rows (``person1_type in (2, 3)``) when scoring player
rebound capture rates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loading import pre_event_window_mask

BASKET_POS = np.array([41.75, 0.0], dtype=np.float64)
BASKET_NEG = np.array([-41.75, 0.0], dtype=np.float64)
NEAR_BASKET_FT: float = 12.0


def _dist_nearest_basket(x: float, y: float) -> float:
    return float(
        min(
            np.hypot(x - BASKET_POS[0], y - BASKET_POS[1]),
            np.hypot(x - BASKET_NEG[0], y - BASKET_NEG[1]),
        )
    )


def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "gameId", "period", "event_num", "personId", "rebounder_flag",
            "avg_hip_height", "avg_lean_angle", "avg_stance_width",
            "near_basket_frames", "contact_duration_s", "leverage_score",
        ]
    )


def compute_rebound_leverage(
    players: pd.DataFrame,
    pbp: pd.DataFrame,
    contacts: pd.DataFrame | None = None,
    *,
    window_s: float = 5.0,
) -> pd.DataFrame:
    """Score box-out leverage across 5-second pre-rebound windows."""
    reb_events = pbp[pbp["event_msg_type"] == 4].copy()
    if reb_events.empty or players.empty:
        return _empty()

    pl = players.copy()
    pl["gameId"] = pl["gameId"].astype(str)
    pl_by_gp = {
        (str(k[0]), int(k[1])): grp
        for k, grp in pl.groupby(["gameId", "period"], sort=False)
    }

    contacts_by_g: dict[str, pd.DataFrame] = {}
    if contacts is not None and not contacts.empty:
        cc = contacts.copy()
        cc["gameId"] = cc["gameId"].astype(str)
        contacts_by_g = {str(k): grp for k, grp in cc.groupby("gameId", sort=False)}

    rows: list[dict] = []
    for _, reb in reb_events.iterrows():
        game = str(reb["game_id"])
        period = int(reb["period"])
        if (game, period) not in pl_by_gp:
            continue

        gc = float(reb["event_gc_seconds"])
        p1_type = reb.get("person1_type", 4)
        rebounder = int(reb["person1_id"]) if (pd.notna(reb.get("person1_id")) and p1_type in (4, 5)) else None

        grp = pl_by_gp[(game, period)]
        mask = pre_event_window_mask(grp["gcTime"].to_numpy(dtype=float), gc, window_s=window_s)
        if not np.any(mask):
            continue
        window = grp.loc[mask]
        c_game = contacts_by_g.get(game)

        for pid, pgroup in window.groupby("personId", sort=False):
            mean_x = float(pgroup["x"].mean())
            mean_y = float(pgroup["y"].mean())
            if _dist_nearest_basket(mean_x, mean_y) >= NEAR_BASKET_FT:
                continue

            avg_hip = float(pgroup["hip_height"].mean()) if "hip_height" in pgroup.columns else np.nan
            avg_lean = float(pgroup["lean_angle"].mean()) if "lean_angle" in pgroup.columns else np.nan
            avg_stance = float(pgroup["stance_width"].mean()) if "stance_width" in pgroup.columns else np.nan
            near_frames = len(pgroup)

            contact_dur = 0.0
            if c_game is not None and not c_game.empty:
                fmin, fmax = int(pgroup["frameId"].min()), int(pgroup["frameId"].max())
                cmask = (
                    ((c_game["player_a"] == pid) | (c_game["player_b"] == pid))
                    & (c_game["frameId_end"] >= fmin)
                    & (c_game["frameId_start"] <= fmax)
                )
                contact_dur = float(c_game.loc[cmask, "duration_s"].sum())

            # Lower hip (~2.8-3.4 ft), engaged lean, wider stance, longer box-out contact
            hip_score = (3.2 - avg_hip) if np.isfinite(avg_hip) else 0.0
            lean_score = (avg_lean / 35.0) if np.isfinite(avg_lean) else 0.0
            stance_score = (avg_stance / 2.0) if np.isfinite(avg_stance) else 0.0
            contact_score = min(contact_dur / 1.5, 1.0)

            leverage = 0.30 * hip_score + 0.25 * lean_score + 0.20 * stance_score + 0.25 * contact_score

            rows.append(
                {
                    "gameId": game,
                    "period": period,
                    "event_num": reb.get("event_num", np.nan),
                    "personId": int(pid),
                    "rebounder_flag": int(int(pid) == rebounder) if rebounder is not None else 0,
                    "avg_hip_height": round(avg_hip, 3) if np.isfinite(avg_hip) else np.nan,
                    "avg_lean_angle": round(avg_lean, 3) if np.isfinite(avg_lean) else np.nan,
                    "avg_stance_width": round(avg_stance, 3) if np.isfinite(avg_stance) else np.nan,
                    "near_basket_frames": near_frames,
                    "contact_duration_s": round(contact_dur, 3),
                    "leverage_score": round(leverage, 4),
                }
            )

    if not rows:
        return _empty()
    return pd.DataFrame(rows)


def player_rebound_scores(reb_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate rebound leverage and capture rate per player."""
    if reb_df.empty:
        return pd.DataFrame(
            columns=["personId", "rebound_events", "avg_leverage_score", "rebound_rate"]
        )
    return (
        reb_df.groupby("personId")
        .agg(
            rebound_events=("leverage_score", "count"),
            avg_leverage_score=("leverage_score", "mean"),
            rebound_rate=("rebounder_flag", "mean"),
        )
        .reset_index()
        .round(3)
    )
