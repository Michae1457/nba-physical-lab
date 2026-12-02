#!/usr/bin/env python3
"""
fetch_player_meta.py — Build and cross-verify local player metadata table.

Combines three independent signals for every player observed in the local
skeletal parquets:
  1. Official NBA static player & team IDs (via ``nba_api.stats.static``).
  2. Game-day boxscore rosters from ESPN's public scoreboard/summary API
     (matched on exact ``gameDate`` + team abbreviation + normalized player name)
     to verify team membership and pull official position & jersey number.
  3. Empirical standing head height from the 3D skeletal ``joints.nose``
     (z-coordinate, 90th percentile across frames) as a physical sanity check.

Outputs (gitignored local files under ``data/``):
  - ``data/player_metadata.csv``
  - ``data/player_mapping_audit.csv``
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from nba_api.stats.static import players as nba_players
from nba_api.stats.static import teams as nba_teams

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loading import resolve_data_dir  # noqa: E402
from src.preprocessing import INCHES_TO_FEET, stack_joint_array  # noqa: E402

_TEAM_ABBR_FIX = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
}


def _norm_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s)
    s = re.sub(r"[^a-z]", "", s)
    return s


def _pos_group(pos: str | None) -> str:
    if not pos:
        return "Unknown"
    p = pos.upper().strip()
    if p in ("PG", "SG", "G"):
        return "G"
    if p in ("SF", "PF", "F"):
        return "F"
    if p == "C":
        return "C"
    if "G" in p and "F" in p:
        return "G/F"
    if "F" in p and "C" in p:
        return "F/C"
    return p


def _fetch_espn_rosters_for_dates(dates: list[str]) -> pd.DataFrame:
    """Fetch player rosters (name, team_abbr, pos, jersey, height, weight) for game dates."""
    rows: list[dict] = []
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0"})

    for d_str in sorted(set(dates)):
        ymd = d_str.replace("-", "")
        try:
            sb = sess.get(
                f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={ymd}",
                timeout=10,
            )
            if sb.status_code != 200:
                continue
            for ev in sb.json().get("events", []):
                ev_id = ev.get("id")
                if not ev_id:
                    continue
                sm = sess.get(
                    f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={ev_id}",
                    timeout=10,
                )
                if sm.status_code != 200:
                    continue
                box = sm.json().get("boxscore", {})
                for team_blk in box.get("players", []):
                    t_abbr = team_blk.get("team", {}).get("abbreviation", "")
                    t_abbr = _TEAM_ABBR_FIX.get(t_abbr, t_abbr)
                    for stat_grp in team_blk.get("statistics", []):
                        for ath_entry in stat_grp.get("athletes", []):
                            ath = ath_entry.get("athlete", {})
                            disp = ath.get("displayName", "")
                            pos = (ath.get("position") or {}).get("abbreviation", "")
                            jersey = ath.get("jersey", "")
                            rows.append(
                                {
                                    "gameDate": d_str,
                                    "espn_team_abbr": t_abbr,
                                    "espn_name": disp,
                                    "name_key": _norm_name(disp),
                                    "espn_pos": pos,
                                    "espn_jersey": str(jersey) if jersey else "",
                                }
                            )
        except Exception as exc:
            print(f"Warning: ESPN fetch failed for {d_str}: {exc}")

    if not rows:
        return pd.DataFrame(columns=["gameDate", "espn_team_abbr", "espn_name", "name_key", "espn_pos", "espn_jersey"])
    return pd.DataFrame(rows).drop_duplicates(subset=["gameDate", "espn_team_abbr", "name_key"])


def main() -> int:
    data_dir = resolve_data_dir()
    out_dir = REPO_ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    static_players = {int(p["id"]): p for p in nba_players.get_players()}
    static_teams = {int(t["id"]): t for t in nba_teams.get_teams()}

    parquets = sorted(data_dir.glob("002*.parquet"))
    if not parquets:
        print(f"No 002*.parquet found in {data_dir}", file=sys.stderr)
        return 1

    obs_rows: list[pd.DataFrame] = []
    nose_heights: list[pd.DataFrame] = []
    for p in parquets:
        df = pd.read_parquet(p, columns=["gameId", "gameDate", "teamId", "personId", "joints.nose"])
        df["gameId"] = df["gameId"].astype(str)
        df["gameDate"] = df["gameDate"].astype(str)
        obs = df[["gameId", "gameDate", "teamId", "personId"]].drop_duplicates()
        obs_rows.append(obs)

        nz = stack_joint_array(df["joints.nose"])[:, 2] * INCHES_TO_FEET
        tmp = pd.DataFrame({"personId": df["personId"].astype(int), "nose_z": nz}).dropna()
        nose_heights.append(tmp)

    obs_all = pd.concat(obs_rows, ignore_index=True).drop_duplicates()
    nose_all = pd.concat(nose_heights, ignore_index=True)
    # 90th percentile of nose height approximates standing eye/nose height (~0.35 ft below crown)
    skel_height = (
        nose_all.groupby("personId")["nose_z"]
        .quantile(0.90)
        .add(0.35)
        .round(2)
        .rename("est_height_ft")
    )

    obs_all["team_abbr"] = obs_all["teamId"].astype(int).map(
        lambda tid: static_teams.get(tid, {}).get("abbreviation", str(tid))
    )
    obs_all["static_name"] = obs_all["personId"].astype(int).map(
        lambda pid: static_players.get(pid, {}).get("full_name", "")
    )
    obs_all["name_key"] = obs_all["static_name"].map(_norm_name)

    espn = _fetch_espn_rosters_for_dates(obs_all["gameDate"].unique().tolist())

    merged = obs_all.merge(
        espn,
        left_on=["gameDate", "team_abbr", "name_key"],
        right_on=["gameDate", "espn_team_abbr", "name_key"],
        how="left",
    )

    # Fallback: match on gameDate + name_key if team abbreviation differed
    unmatched_mask = merged["espn_name"].isna() & (merged["name_key"] != "")
    if unmatched_mask.any() and not espn.empty:
        fb = merged.loc[unmatched_mask, ["gameDate", "name_key"]].merge(
            espn.drop_duplicates(subset=["gameDate", "name_key"]),
            on=["gameDate", "name_key"],
            how="left",
        )
        for col in ("espn_team_abbr", "espn_name", "espn_pos", "espn_jersey"):
            merged.loc[unmatched_mask, col] = fb[col].to_numpy()

    merged["espn_confirmed"] = merged["espn_name"].notna() & (merged["espn_team_abbr"] == merged["team_abbr"])

    # Build per-player summary metadata
    audit_path = out_dir / "player_mapping_audit.csv"
    merged.sort_values(["gameId", "team_abbr", "static_name"]).to_csv(audit_path, index=False)

    player_summary_rows: list[dict] = []
    for pid, grp in merged.groupby("personId"):
        pid_int = int(pid)
        sname = grp["static_name"].iloc[0]
        teams_list = sorted(grp["team_abbr"].unique().tolist())
        team_str = "/".join(teams_list)
        espn_pos = grp["espn_pos"].dropna()
        pos_raw = str(espn_pos.mode().iloc[0]) if not espn_pos.empty else ""
        jersey_vals = grp["espn_jersey"].dropna()
        jersey = str(jersey_vals.mode().iloc[0]) if not jersey_vals.empty else ""
        confirmed = bool(grp["espn_confirmed"].any())

        # Note: static NBA ID match is already authoritative; ESPN confirmation
        # proves the exact player played for that exact team on that exact game date.
        verified = bool(sname) and confirmed
        player_summary_rows.append(
            {
                "personId": pid_int,
                "full_name": sname if sname else f"Player #{pid_int}",
                "team_abbr": team_str,
                "position": pos_raw if pos_raw else "Unknown",
                "position_group": _pos_group(pos_raw),
                "jersey": jersey,
                "games_observed": int(grp["gameId"].nunique()),
                "espn_confirmed": confirmed,
                "verified": verified,
            }
        )

    meta_df = pd.DataFrame(player_summary_rows).merge(skel_height, on="personId", how="left")
    meta_path = out_dir / "player_metadata.csv"
    meta_df.sort_values(["team_abbr", "full_name"]).to_csv(meta_path, index=False)

    n_tot = len(meta_df)
    n_static = int((meta_df["full_name"] != "").sum())
    n_espn = int(meta_df["espn_confirmed"].sum())
    print(f"Unique players: {n_tot}")
    print(f"Static NBA ID match: {n_static}/{n_tot}")
    print(f"ESPN game-day boxscore + team confirmed: {n_espn}/{n_tot}")
    unconf = meta_df[~meta_df["espn_confirmed"]]
    if not unconf.empty:
        print("Unconfirmed players:")
        print(unconf[["personId", "full_name", "team_abbr", "games_observed"]].to_string(index=False))
    print(f"Wrote: {meta_path}")
    print(f"Wrote: {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
