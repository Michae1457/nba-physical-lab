"""
separation.py — Space gained or lost by the offensive player after contact (30 Hz).

Bug fix over legacy implementation
----------------------------------
The legacy ``player_separation_scores`` arbitrarily assumed ``player_a`` was
always the offensive player.  Here we infer the offensive player from
``offense_team_id`` (joined from possession segmentation) or ball proximity,
and attribute separation specifically to ``offensive_player_id``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics.screen_effectiveness import FRAMES_AFTER_ID, _index_players, _nearest_state


def compute_separation(
    contacts: pd.DataFrame,
    players: pd.DataFrame,
) -> pd.DataFrame:
    """Compute separation gained (ft) 1.5 s after contact start."""
    cols = [
        "gameId", "frameId_start", "offensive_player_id", "defender_id",
        "role_inferred_by", "contact_type",
        "dist_at_start_ft", "dist_after_ft", "separation_gained_ft",
    ]
    if contacts.empty:
        return pd.DataFrame(columns=cols)

    by_gp = _index_players(players)
    has_off = "offense_team_id" in contacts.columns and "teamId" in players.columns
    team_lookup: dict[tuple[str, int], float] = {}
    if has_off:
        tdf = players[["gameId", "personId", "teamId"]].drop_duplicates(subset=["gameId", "personId"])
        for _, tr in tdf.iterrows():
            if pd.notna(tr["teamId"]):
                team_lookup[(str(tr["gameId"]), int(tr["personId"]))] = float(tr["teamId"])

    rows: list[dict] = []
    for _, ev in contacts.iterrows():
        game = str(ev["gameId"])
        f_start = int(ev["frameId_start"])
        f_after = f_start + FRAMES_AFTER_ID
        pa_id, pb_id = int(ev["player_a"]), int(ev["player_b"])

        ga = by_gp.get((game, pa_id))
        gb = by_gp.get((game, pb_id))
        sa0 = _nearest_state(ga, f_start, tol=4)
        sb0 = _nearest_state(gb, f_start, tol=4)
        sa1 = _nearest_state(ga, f_after, tol=6)
        sb1 = _nearest_state(gb, f_after, tol=6)
        if any(s is None for s in (sa0, sb0, sa1, sb1)):
            continue

        # Determine offensive player vs defender
        off_id, def_id, method = pa_id, pb_id, "fallback_pair_order"
        off_tid = ev.get("offense_team_id", np.nan)
        if has_off and pd.notna(off_tid):
            ta = team_lookup.get((game, pa_id))
            tb = team_lookup.get((game, pb_id))
            if ta == float(off_tid) and tb != float(off_tid):
                off_id, def_id, method = pa_id, pb_id, "possession_team"
            elif tb == float(off_tid) and ta != float(off_tid):
                off_id, def_id, method = pb_id, pa_id, "possession_team"
        elif "ballX" in sa0.index and pd.notna(sa0.get("ballX")) and pd.notna(sb0.get("ballX")):
            da_ball = np.hypot(float(sa0["x"]) - float(sa0["ballX"]), float(sa0["y"]) - float(sa0["ballY"]))
            db_ball = np.hypot(float(sb0["x"]) - float(sb0["ballX"]), float(sb0["y"]) - float(sb0["ballY"]))
            if db_ball < da_ball:
                off_id, def_id = pb_id, pa_id
            method = "ball_proximity"

        d0 = float(np.hypot(float(sa0["x"]) - float(sb0["x"]), float(sa0["y"]) - float(sb0["y"])))
        d1 = float(np.hypot(float(sa1["x"]) - float(sb1["x"]), float(sa1["y"]) - float(sb1["y"])))

        rows.append(
            {
                "gameId": game,
                "frameId_start": f_start,
                "offensive_player_id": off_id,
                "defender_id": def_id,
                "role_inferred_by": method,
                "contact_type": str(ev.get("contact_type", "general")),
                "dist_at_start_ft": round(d0, 3),
                "dist_after_ft": round(d1, 3),
                "separation_gained_ft": round(d1 - d0, 3),
            }
        )

    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)


def player_separation_scores(
    sep_df: pd.DataFrame,
    *,
    require_confirmed_offense: bool = False,
) -> pd.DataFrame:
    """Aggregate average separation gained per offensive player."""
    cols = ["personId", "events", "avg_separation_gained_ft"]
    if sep_df.empty:
        return pd.DataFrame(columns=cols)
    df = sep_df
    if require_confirmed_offense and "role_inferred_by" in df.columns:
        df = df[df["role_inferred_by"] == "possession_team"]
        if df.empty:
            return pd.DataFrame(columns=cols)
    return (
        df.groupby("offensive_player_id")
        .agg(
            events=("separation_gained_ft", "count"),
            avg_separation_gained_ft=("separation_gained_ft", "mean"),
        )
        .reset_index()
        .rename(columns={"offensive_player_id": "personId"})
        .round(3)
    )
