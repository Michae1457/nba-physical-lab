"""
possession_outcomes.py — NBA PBP possession segmentation with true score-diff PPP.

Bug fixes over legacy implementation
------------------------------------
1. Uses ``actor_team_id`` (from ``person1_type``: 2/4 = home, 3/5 = visitor)
   rather than ``team_id`` on Rebound and Foul rows (where ``team_id`` often
   encodes the shooting/fouled team instead of ``person1``'s own team).
2. Sorts chronologically by ``(-event_gc_seconds, wall_clock_time, event_num)``
   and uses monotonic cumulative ``home_score_clean`` / ``visitor_score_clean``
   to compute true points scored per possession — automatically capturing free
   throws even though ``event_msg_type == 3`` rows are filtered out of PBP.
3. Detects shooting-foul possessions that end on made free throws when the next
   event flips possession without an intervening rebound.
4. Fixes ``assign_possession_id`` to respect countdown clocks via
   ``min(start, end) <= gcTime_mid <= max(start, end)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loading import resolve_actor_team


def _opponent(team: float | None, teams_in_game: set[float]) -> float | None:
    if team is None or len(teams_in_game) != 2:
        return None
    a, b = sorted(teams_in_game)
    return float(b) if float(team) == a else float(a)


def _fg_points(row: dict) -> int:
    ad = str(row.get("action_type_description", "") or "").lower()
    desc = str(row.get("pbp_description", "") or "").lower()
    if "3pt" in ad or "3-pt" in ad or "3pt" in desc:
        return 3
    return 2


def _prepare_pbp(pbp: pd.DataFrame) -> pd.DataFrame:
    df = pbp.copy()
    df["game_id"] = df["game_id"].astype(str)
    if "event_gc_seconds" not in df.columns:
        df["event_gc_seconds"] = (
            df["period_clock_minutes"].fillna(0).astype(float) * 60.0
            + df["period_clock_seconds"].fillna(0).astype(float)
        )

    sort_cols = ["game_id", "period", "event_gc_seconds"]
    asc = [True, True, False]
    if "wall_clock_time" in df.columns:
        sort_cols.append("wall_clock_time")
        asc.append(True)
    if "event_num" in df.columns:
        sort_cols.append("event_num")
        asc.append(True)

    df = df.sort_values(sort_cols, ascending=asc, kind="mergesort").reset_index(drop=True)
    if "actor_team_id" not in df.columns:
        df["actor_team_id"] = resolve_actor_team(df)

    if "home_score_clean" not in df.columns or "visitor_score_clean" not in df.columns:
        if "home_score" in df.columns and "visitor_score" in df.columns:
            h = df.groupby("game_id", sort=False)["home_score"].ffill().fillna(0.0)
            v = df.groupby("game_id", sort=False)["visitor_score"].ffill().fillna(0.0)
            df["home_score_clean"] = h.groupby(df["game_id"], sort=False).cummax()
            df["visitor_score_clean"] = v.groupby(df["game_id"], sort=False).cummax()
        else:
            df["home_score_clean"] = 0.0
            df["visitor_score_clean"] = 0.0

    # Score *after* each row (score columns in NGSS PBP are recorded as pre-event
    # snapshots; next row's clean score captures points from this event + any FTs).
    df["next_h_score"] = df.groupby("game_id", sort=False)["home_score_clean"].shift(-1)
    df["next_v_score"] = df.groupby("game_id", sort=False)["visitor_score_clean"].shift(-1)
    return df


def build_possessions(pbp: pd.DataFrame) -> pd.DataFrame:
    """Segment PBP into offensive possessions with true score-diff points."""
    need = {"game_id", "period", "event_msg_type"}
    miss = need - set(pbp.columns)
    if miss:
        raise ValueError(f"pbp missing required columns: {sorted(miss)}")

    df = _prepare_pbp(pbp)
    df["_row_idx"] = np.arange(len(df), dtype=np.int64)

    out_rows: list[dict] = []

    for (game_id, period), gdf in df.groupby(["game_id", "period"], sort=False):
        recs = gdf.to_dict("records")
        if not recs:
            continue

        # Identify the two team IDs in this game
        teams_in_game: set[float] = set()
        for col in ("home_team_id", "visitor_team_id", "actor_team_id", "team_id"):
            if col in gdf.columns:
                vals = gdf[col].dropna().unique()
                teams_in_game.update(float(x) for x in vals if float(x) > 0)
        if len(teams_in_game) > 2:
            # Prefer home/visitor if present
            hv = {
                float(recs[0][c])
                for c in ("home_team_id", "visitor_team_id")
                if c in recs[0] and pd.notna(recs[0][c])
            }
            if len(hv) == 2:
                teams_in_game = hv

        home_id = float(recs[0]["home_team_id"]) if "home_team_id" in recs[0] and pd.notna(recs[0]["home_team_id"]) else None
        vis_id = float(recs[0]["visitor_team_id"]) if "visitor_team_id" in recs[0] and pd.notna(recs[0]["visitor_team_id"]) else None

        def _team_score(rec: dict, team: float, use_next: bool = False) -> float:
            hk = "next_h_score" if use_next else "home_score_clean"
            vk = "next_v_score" if use_next else "visitor_score_clean"
            h_val = rec.get(hk)
            v_val = rec.get(vk)
            if use_next:
                if pd.isna(h_val):
                    h_val = rec.get("home_score_clean", 0.0)
                if pd.isna(v_val):
                    v_val = rec.get("visitor_score_clean", 0.0)
            if home_id is not None and float(team) == home_id:
                return float(h_val or 0.0)
            if vis_id is not None and float(team) == vis_id:
                return float(v_val or 0.0)
            return 0.0

        poss_num = 0
        offense: float | None = None
        start_row_idx: int | None = None
        start_gc: float | None = None
        start_off_score: float = 0.0
        had_turnover = False
        had_foul_drawn = False
        pending_ft_foul = False

        def emit(end_rec: dict, end_type: str, add_last_fg_pts: int = 0) -> None:
            nonlocal poss_num, offense, start_row_idx, start_gc, start_off_score
            nonlocal had_turnover, had_foul_drawn, pending_ft_foul

            if offense is None or start_row_idx is None or start_gc is None:
                return

            end_ri = int(end_rec["_row_idx"])
            end_gc = float(end_rec["event_gc_seconds"])
            end_off_score = _team_score(end_rec, offense, use_next=True)
            pts = max(0, int(round(end_off_score - start_off_score)))

            # If this is the very last PBP row of the game/period and it was a Made Shot
            # whose score hadn't yet reflected in next_score (e.g. game-ending buzzer), add FG pts.
            if pts == 0 and add_last_fg_pts > 0 and pd.isna(end_rec.get("next_h_score")):
                pts = add_last_fg_pts

            # Sanity clamp for rare stat-correction anomalies across period gaps
            if pts > 6:
                pts = min(pts, 4)

            out_rows.append(
                {
                    "game_id": str(game_id),
                    "period": int(period),
                    "possession_id": poss_num,
                    "offense_team_id": float(offense),
                    "defense_team_id": _opponent(offense, teams_in_game),
                    "start_event_idx": int(start_row_idx),
                    "end_event_idx": end_ri,
                    "start_gc_seconds": float(start_gc),
                    "end_gc_seconds": float(end_gc),
                    "pts_scored": int(pts),
                    "turnover": int(had_turnover),
                    "foul_drawn": int(had_foul_drawn),
                    "possession_end_type": end_type,
                }
            )
            poss_num += 1
            offense = None
            start_row_idx = None
            start_gc = None
            start_off_score = 0.0
            had_turnover = False
            had_foul_drawn = False
            pending_ft_foul = False

        def start_poss(rec: dict, new_offense: float | None) -> None:
            nonlocal offense, start_row_idx, start_gc, start_off_score
            nonlocal had_turnover, had_foul_drawn, pending_ft_foul
            offense = new_offense
            if offense is not None:
                start_row_idx = int(rec["_row_idx"])
                start_gc = float(rec["event_gc_seconds"])
                start_off_score = _team_score(rec, offense, use_next=False)
                had_turnover = False
                had_foul_drawn = False
                pending_ft_foul = False

        for idx_i, r in enumerate(recs):
            mt = int(r["event_msg_type"]) if pd.notna(r["event_msg_type"]) else -1
            actor = float(r["actor_team_id"]) if pd.notna(r.get("actor_team_id")) else None
            ad = str(r.get("action_type_description", "") or "").lower()

            if offense is None:
                init_off = actor
                # If first event of period is a defensive foul, offense is the fouled team
                if mt == 6 and actor is not None and "offensive" not in ad:
                    init_off = _opponent(actor, teams_in_game)
                if init_off is None and teams_in_game:
                    init_off = min(teams_in_game)
                start_poss(r, init_off)
                if offense is None:
                    continue

            # If previous event was a shooting/bonus foul and NOW the opposing team acts
            # (shot, turnover, or defensive foul against them) without a rebound in between,
            # the free throws succeeded and ended the prior possession!
            if pending_ft_foul and mt in (1, 2, 5, 7) and actor is not None and actor != offense:
                prev_rec = recs[idx_i - 1]
                emit(prev_rec, "free_throws")
                start_poss(r, actor)

            # 1. Made field goal -> possession ends (unless an and-one foul immediately follows
            # at the exact same clock, which will fold the FT point via score diff if we hold?
            # Actually, next row's score captures made FG; for and-one, next event at same gc
            # belongs to same possession only if we peek ahead for shooting/personal foul!)
            if mt == 1:
                # Peek ahead: if next event is a foul on the same clock (and-1), keep possession
                # open until after that foul so the FT point is included in this possession.
                is_and1 = False
                if idx_i + 1 < len(recs):
                    nxt = recs[idx_i + 1]
                    nxt_mt = int(nxt["event_msg_type"]) if pd.notna(nxt["event_msg_type"]) else -1
                    nxt_gc = float(nxt["event_gc_seconds"])
                    nxt_ad = str(nxt.get("action_type_description", "") or "").lower()
                    if (
                        nxt_mt == 6
                        and abs(nxt_gc - float(r["event_gc_seconds"])) < 0.5
                        and "shooting" in nxt_ad
                    ):
                        is_and1 = True

                if is_and1:
                    pending_ft_foul = True
                    had_foul_drawn = True
                    continue

                scorer = actor if actor is not None else offense
                emit(r, "made_shot", add_last_fg_pts=_fg_points(r))
                start_poss(r, _opponent(scorer, teams_in_game))
                continue

            # 2. Turnover -> possession ends
            if mt == 5:
                had_turnover = True
                to_team = actor if actor is not None else offense
                emit(r, "turnover")
                start_poss(r, _opponent(to_team, teams_in_game))
                continue

            # 3. Rebound -> defensive rebound ends possession; offensive rebound extends it
            if mt == 4:
                reb_team = actor
                pending_ft_foul = False
                if reb_team is not None and offense is not None and reb_team != offense:
                    emit(r, "defensive_rebound")
                    start_poss(r, reb_team)
                continue

            # 4. Foul -> mark foul drawn or pending free throws
            if mt == 6:
                if "shooting" in ad or "personal take" in ad or "clear path" in ad or "flagrant" in ad:
                    if actor is not None and actor != offense:
                        had_foul_drawn = True
                        pending_ft_foul = True
                elif "offensive" in ad:
                    # Wait for paired Turnover (mt==5), or if none follows, handle gracefully
                    pass
                else:
                    if actor is not None and actor != offense:
                        had_foul_drawn = True
                        # Non-shooting foul in bonus may still produce FTs if next score jumps
                        pending_ft_foul = True
                continue

        # Close trailing period possession
        if offense is not None and recs:
            emit(recs[-1], "period_tail")

    cols = [
        "game_id", "period", "possession_id",
        "offense_team_id", "defense_team_id",
        "start_event_idx", "end_event_idx",
        "start_gc_seconds", "end_gc_seconds",
        "pts_scored", "turnover", "foul_drawn", "possession_end_type",
    ]
    if not out_rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(out_rows)[cols]


def assign_possession_id(
    contacts_enriched: pd.DataFrame,
    possessions_df: pd.DataFrame,
) -> pd.DataFrame:
    """Assign each contact event to its enclosing possession via ``gcTime_mid``.

    Handles countdown clock windows direction-agnostically:
    ``min(start_gc, end_gc) <= gcTime_mid <= max(start_gc, end_gc)``.
    """
    if contacts_enriched.empty:
        out = contacts_enriched.copy()
        out["possession_unassigned"] = pd.Series(dtype=bool)
        return out

    if "gcTime_mid" not in contacts_enriched.columns:
        raise ValueError("contacts_enriched must include gcTime_mid from enrich_contacts_with_time")

    if possessions_df.empty:
        out = contacts_enriched.copy()
        out["possession_unassigned"] = True
        for col in ("possession_id_matched", "offense_team_id", "defense_team_id", "pts_scored", "turnover", "possession_end_type"):
            out[col] = np.nan
        return out

    c = contacts_enriched.copy()
    c["_g"] = c["gameId"].astype(str)
    c["_p"] = c["period"].fillna(-1).astype(int)

    poss = possessions_df.copy()
    poss["_g"] = poss["game_id"].astype(str)
    poss["_p"] = poss["period"].astype(int)
    poss["_lo"] = np.minimum(poss["start_gc_seconds"], poss["end_gc_seconds"])
    poss["_hi"] = np.maximum(poss["start_gc_seconds"], poss["end_gc_seconds"])

    poss_by_key = {
        k: grp.reset_index(drop=True)
        for k, grp in poss.groupby(["_g", "_p"], sort=False)
    }

    pid_matched, off_t, def_t, pts_l, to_l, pet = [], [], [], [], [], []
    for _, row in c.iterrows():
        key = (row["_g"], int(row["_p"]))
        tmid = row["gcTime_mid"]
        if key not in poss_by_key or pd.isna(tmid):
            pid_matched.append(np.nan); off_t.append(np.nan); def_t.append(np.nan)
            pts_l.append(np.nan); to_l.append(np.nan); pet.append(None)
            continue

        pp = poss_by_key[key]
        hit = pp[(pp["_lo"] <= float(tmid)) & (pp["_hi"] >= float(tmid))]
        if hit.empty:
            # Nearest fallback within 0.5 s of a possession boundary
            d_lo = np.abs(pp["_lo"] - float(tmid))
            d_hi = np.abs(pp["_hi"] - float(tmid))
            d_min = np.minimum(d_lo, d_hi)
            best_i = int(d_min.idxmin())
            if float(d_min.loc[best_i]) <= 0.5:
                r0 = pp.loc[best_i]
            else:
                pid_matched.append(np.nan); off_t.append(np.nan); def_t.append(np.nan)
                pts_l.append(np.nan); to_l.append(np.nan); pet.append(None)
                continue
        else:
            r0 = hit.iloc[0]

        pid_matched.append(r0["possession_id"])
        off_t.append(r0.get("offense_team_id"))
        def_t.append(r0.get("defense_team_id"))
        pts_l.append(r0.get("pts_scored"))
        to_l.append(r0.get("turnover"))
        pet.append(r0.get("possession_end_type"))

    c["possession_id_matched"] = pid_matched
    c["offense_team_id"] = off_t
    c["defense_team_id"] = def_t
    c["pts_scored"] = pts_l
    c["turnover"] = to_l
    c["possession_end_type"] = pet
    c["possession_unassigned"] = c["possession_id_matched"].isna()
    return c.drop(columns=["_g", "_p"], errors="ignore")
