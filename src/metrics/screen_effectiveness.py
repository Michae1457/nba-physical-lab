"""
screen_effectiveness.py — Defender displacement & slowdown across screen contacts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import FRAME_DT_S

WINDOW_AFTER_S: float = 1.5
FRAMES_AFTER_ID: int = int(round(WINDOW_AFTER_S / FRAME_DT_S)) * 2  # 90 frameId units (45 steps at 30 Hz)


def _index_players(players: pd.DataFrame) -> dict[tuple[str, int], pd.DataFrame]:
    p = players.copy()
    p["gameId"] = p["gameId"].astype(str)
    return {
        (str(k[0]), int(k[1])): grp.sort_values("frameId")
        for k, grp in p.groupby(["gameId", "personId"], sort=False)
    }


def _nearest_state(
    pgrp: pd.DataFrame | None,
    target_frame: int,
    tol: int = 4,
) -> pd.Series | None:
    if pgrp is None or pgrp.empty:
        return None
    fids = pgrp["frameId"].to_numpy()
    mask = (fids >= target_frame - tol) & (fids <= target_frame + tol)
    if not np.any(mask):
        return None
    sub = pgrp.loc[mask]
    idx = int(np.argmin(np.abs(sub["frameId"].to_numpy() - target_frame)))
    return sub.iloc[idx]


def compute_screen_effectiveness(
    contacts: pd.DataFrame,
    players: pd.DataFrame,
) -> pd.DataFrame:
    """Measure defender displacement & slowdown 1.5 s after each screen contact."""
    cols = [
        "gameId", "period", "frameId_start", "screener", "defender",
        "screen_subtype", "defender_displacement_ft", "defender_speed_reduction_pct",
    ]
    if contacts.empty:
        return pd.DataFrame(columns=cols)

    is_screen = contacts["contact_type"].astype(str).str.contains("screen")
    if "coarse_type" in contacts.columns:
        is_screen = is_screen | (contacts["coarse_type"] == "screen")
    screens = contacts.loc[is_screen]
    if screens.empty:
        return pd.DataFrame(columns=cols)

    by_gp = _index_players(players)
    rows: list[dict] = []

    for _, ev in screens.iterrows():
        game = str(ev["gameId"])
        f_start = int(ev["frameId_start"])
        pa, pb = int(ev["player_a"]), int(ev["player_b"])

        sa = _nearest_state(by_gp.get((game, pa)), f_start)
        sb = _nearest_state(by_gp.get((game, pb)), f_start)
        if sa is None or sb is None:
            continue

        spd_a = float(sa.get("speed", 0.0) or 0.0)
        spd_b = float(sb.get("speed", 0.0) or 0.0)
        if spd_a <= spd_b:
            screener, defender, def_start = pa, pb, sb
        else:
            screener, defender, def_start = pb, pa, sa

        def_after = _nearest_state(by_gp.get((game, defender)), f_start + FRAMES_AFTER_ID)
        if def_after is None:
            continue

        disp = float(np.hypot(def_after["x"] - def_start["x"], def_after["y"] - def_start["y"]))
        s0 = float(def_start.get("speed", np.nan))
        s1 = float(def_after.get("speed", np.nan))
        if np.isfinite(s0) and s0 > 0.5 and np.isfinite(s1):
            red_pct = (s0 - s1) / s0 * 100.0
        else:
            red_pct = np.nan

        rows.append(
            {
                "gameId": game,
                "period": ev.get("period", np.nan),
                "frameId_start": f_start,
                "screener": screener,
                "defender": defender,
                "screen_subtype": str(ev.get("contact_type", "screen")),
                "defender_displacement_ft": round(disp, 3),
                "defender_speed_reduction_pct": round(red_pct, 2) if np.isfinite(red_pct) else np.nan,
            }
        )

    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)


def player_screen_scores(screen_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate average defender displacement per screener."""
    if screen_df.empty:
        return pd.DataFrame(
            columns=["screener", "screens_set", "avg_displacement_ft", "avg_speed_reduction_pct"]
        )
    return (
        screen_df.groupby("screener")
        .agg(
            screens_set=("defender_displacement_ft", "count"),
            avg_displacement_ft=("defender_displacement_ft", "mean"),
            avg_speed_reduction_pct=("defender_speed_reduction_pct", "mean"),
        )
        .reset_index()
        .round(3)
    )
