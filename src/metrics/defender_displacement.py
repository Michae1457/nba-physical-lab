"""
defender_displacement.py — Court displacement across contact windows (30 Hz).

When ``offense_team_id`` is attached to contacts (via possession join), each
participant is tagged as ``offense`` or ``defense`` so defensive resistance vs.
offensive push can be analyzed separately instead of conflating both sides.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics.screen_effectiveness import FRAMES_AFTER_ID, _index_players, _nearest_state

BASKET_X_POS: float = 41.75
BASKET_X_NEG: float = -41.75


def _nearest_basket(x: float) -> np.ndarray:
    return np.array([BASKET_X_POS if x >= 0 else BASKET_X_NEG, 0.0], dtype=np.float64)


def compute_defender_displacement(
    contacts: pd.DataFrame,
    players: pd.DataFrame,
) -> pd.DataFrame:
    """Compute 1.5 s post-contact displacement decomposed toward basket & laterally."""
    cols = [
        "gameId", "frameId_start", "personId", "role", "side_role",
        "contact_type", "displacement_total_ft",
        "displacement_toward_basket_ft", "displacement_lateral_ft",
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
        off_tid = ev.get("offense_team_id", np.nan)

        for role, pid in [("player_a", int(ev["player_a"])), ("player_b", int(ev["player_b"]))]:
            pgrp = by_gp.get((game, pid))
            s = _nearest_state(pgrp, f_start, tol=2)
            a = _nearest_state(pgrp, f_after, tol=6)
            if s is None or a is None:
                continue

            pos_start = np.array([float(s["x"]), float(s["y"])])
            pos_after = np.array([float(a["x"]), float(a["y"])])
            disp_vec = pos_after - pos_start
            total = float(np.linalg.norm(disp_vec))

            basket = _nearest_basket(float(s["x"]))
            to_basket = basket - pos_start
            to_norm = to_basket / (np.linalg.norm(to_basket) + 1e-9)
            toward = float(np.dot(disp_vec, to_norm))
            lateral = float(np.sqrt(max(total**2 - toward**2, 0.0)))

            side_role = "unknown"
            if has_off and pd.notna(off_tid):
                pt = team_lookup.get((game, pid))
                if pt is not None:
                    side_role = "offense" if pt == float(off_tid) else "defense"

            rows.append(
                {
                    "gameId": game,
                    "frameId_start": f_start,
                    "personId": pid,
                    "role": role,
                    "side_role": side_role,
                    "contact_type": str(ev.get("contact_type", "general")),
                    "displacement_total_ft": round(total, 3),
                    "displacement_toward_basket_ft": round(toward, 3),
                    "displacement_lateral_ft": round(lateral, 3),
                }
            )

    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)


def player_displacement_scores(
    disp_df: pd.DataFrame,
    *,
    side_role: str | None = None,
) -> pd.DataFrame:
    """Aggregate displacement per player (optionally filtered to ``defense`` or ``offense``)."""
    cols = [
        "personId", "contact_count", "avg_displacement_ft",
        "avg_toward_basket_ft", "avg_lateral_ft",
    ]
    if disp_df.empty:
        return pd.DataFrame(columns=cols)
    df = disp_df
    if side_role is not None and "side_role" in df.columns:
        sub = df[df["side_role"] == side_role]
        if not sub.empty:
            df = sub
    return (
        df.groupby("personId")
        .agg(
            contact_count=("displacement_total_ft", "count"),
            avg_displacement_ft=("displacement_total_ft", "mean"),
            avg_toward_basket_ft=("displacement_toward_basket_ft", "mean"),
            avg_lateral_ft=("displacement_lateral_ft", "mean"),
        )
        .reset_index()
        .round(3)
    )
