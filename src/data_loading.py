"""
data_loading.py — Load and join 3D skeletal tracking data with play-by-play events.

Key NBA clock convention
-----------------------
Both skeletal ``gcTime`` and PBP ``event_gc_seconds`` count **down** within each
period (720.0 -> 0.0 s in regulation; 300.0 -> 0.0 s in OT).  Therefore, frames
in the *W* seconds preceding a PBP event satisfy:

    event_gc_seconds <= gcTime <= event_gc_seconds + W
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_DIR = _REPO_ROOT / "data"


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve the directory holding local tracking parquets and ``pbp.parquet``."""
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("NBA_DATA_DIR")
    if env_dir:
        p = Path(env_dir).expanduser()
        if p.exists():
            return p
    raw_sub = _DEFAULT_DATA_DIR / "raw"
    if raw_sub.exists() and any(raw_sub.glob("*.parquet")):
        return raw_sub
    return _DEFAULT_DATA_DIR


def list_game_ids(data_dir: str | Path | None = None) -> list[str]:
    """Return sorted 10-digit game IDs found in the resolved data directory."""
    d = resolve_data_dir(data_dir)
    return sorted(p.stem for p in d.glob("002*.parquet"))


def pre_event_window_mask(
    gc_time: pd.Series | np.ndarray,
    event_gc_seconds: float,
    window_s: float = 5.0,
) -> pd.Series | np.ndarray:
    """Boolean mask for skeletal frames in the ``window_s`` seconds before an event.

    Because NBA period clocks count down, earlier frames have higher ``gcTime``.
    """
    return (gc_time >= event_gc_seconds) & (gc_time <= event_gc_seconds + window_s)


def load_skeletal(
    game_ids: list[str] | None = None,
    data_dir: str | Path | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load and concatenate per-game skeletal tracking parquet files."""
    d = resolve_data_dir(data_dir)
    if game_ids:
        paths = [d / f"{gid}.parquet" for gid in game_ids]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Skeletal parquet(s) not found: {missing}")
    else:
        paths = sorted(d.glob("002*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No 002*.parquet files found in {d}")

    frames = [pd.read_parquet(p, columns=columns) for p in paths]
    skel = pd.concat(frames, ignore_index=True)
    skel["gameId"] = skel["gameId"].astype(str)
    dedup_cols = [c for c in ("gameId", "period", "personId", "frameId") if c in skel.columns]
    if len(dedup_cols) >= 3:
        skel = skel.drop_duplicates(subset=dedup_cols).reset_index(drop=True)
    return skel


def resolve_actor_team(pbp: pd.DataFrame) -> pd.Series:
    """Infer ``person1``'s true team ID using ``person1_type`` when available.

    In the NGSS PBP feed, ``team_id`` on Rebound and Foul rows often records
    the shooting/fouled team rather than ``person1_id``'s own team.
    ``person1_type`` (2/4 = Home, 3/5 = Visitor) matches skeletal ``teamId``
    100% of the time.
    """
    if (
        "person1_type" in pbp.columns
        and "home_team_id" in pbp.columns
        and "visitor_team_id" in pbp.columns
    ):
        p1t = pbp["person1_type"]
        home_mask = p1t.isin([2, 4])
        vis_mask = p1t.isin([3, 5])
        fallback = pbp["team_id"] if "team_id" in pbp.columns else np.nan
        return pd.Series(
            np.where(
                home_mask,
                pbp["home_team_id"],
                np.where(vis_mask, pbp["visitor_team_id"], fallback),
            ),
            index=pbp.index,
        )
    if "team_id" in pbp.columns:
        return pbp["team_id"]
    return pd.Series(np.nan, index=pbp.index)


def load_pbp(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load ``pbp.parquet``, compute ``event_gc_seconds``, and sort chronologically."""
    d = resolve_data_dir(data_dir)
    pbp_path = d / "pbp.parquet"
    if not pbp_path.exists():
        raise FileNotFoundError(f"pbp.parquet not found at {pbp_path}")

    pbp = pd.read_parquet(pbp_path)
    pbp["game_id"] = pbp["game_id"].astype(str)
    pbp["event_gc_seconds"] = (
        pbp["period_clock_minutes"].fillna(0).astype(float) * 60.0
        + pbp["period_clock_seconds"].fillna(0).astype(float)
    )

    # Sort chronologically within (game_id, period): clock counts down, then wall clock,
    # then event_num (fixes rare out-of-order late-entered event_nums).
    sort_cols = ["game_id", "period", "event_gc_seconds"]
    asc = [True, True, False]
    if "wall_clock_time" in pbp.columns:
        sort_cols.append("wall_clock_time")
        asc.append(True)
    if "event_num" in pbp.columns:
        sort_cols.append("event_num")
        asc.append(True)

    pbp = pbp.sort_values(sort_cols, ascending=asc, kind="mergesort").reset_index(drop=True)
    pbp["actor_team_id"] = resolve_actor_team(pbp)

    # Monotonic score columns per game (handles pre-event score recording & simultaneous tip-ins).
    if "home_score" in pbp.columns and "visitor_score" in pbp.columns:
        h = pbp.groupby("game_id", sort=False)["home_score"].ffill().fillna(0.0)
        v = pbp.groupby("game_id", sort=False)["visitor_score"].ffill().fillna(0.0)
        pbp["home_score_clean"] = h.groupby(pbp["game_id"], sort=False).cummax()
        pbp["visitor_score_clean"] = v.groupby(pbp["game_id"], sort=False).cummax()

    return pbp


def join_skel_pbp(
    skel: pd.DataFrame,
    pbp: pd.DataFrame,
    window_s: float = 5.0,
) -> pd.DataFrame:
    """Attach PBP event context to skeletal frames within ``[event_gc, event_gc + window_s]``."""
    pbp_cols = [
        "game_id",
        "period",
        "event_num",
        "event_msg_type",
        "event_msg_type_description",
        "action_type",
        "action_type_description",
        "pbp_description",
        "event_gc_seconds",
        "play_loc_x_ft",
        "play_loc_y_ft",
        "team_id",
        "actor_team_id",
        "person1_id",
        "person1_type",
        "person2_id",
        "person2_type",
        "person3_id",
    ]
    pbp_slim = pbp[[c for c in pbp_cols if c in pbp.columns]].copy()
    pbp_slim = pbp_slim.rename(columns={"game_id": "_pbp_game_id", "period": "_pbp_period"})

    joined_parts: list[pd.DataFrame] = []
    for (game_id, period), skel_grp in skel.groupby(["gameId", "period"], sort=False):
        pbp_grp = pbp_slim[
            (pbp_slim["_pbp_game_id"] == str(game_id))
            & (pbp_slim["_pbp_period"] == period)
        ]
        if pbp_grp.empty:
            continue

        gc_vals = skel_grp["gcTime"].to_numpy(dtype=float)
        for evt in pbp_grp.to_dict("records"):
            ev_gc = float(evt["event_gc_seconds"])
            mask = pre_event_window_mask(gc_vals, ev_gc, window_s=window_s)
            if not np.any(mask):
                continue
            matched = skel_grp.loc[mask].copy()
            for col, val in evt.items():
                if col in ("_pbp_game_id", "_pbp_period"):
                    continue
                matched[col] = val
            joined_parts.append(matched)

    if not joined_parts:
        return pd.DataFrame()
    return pd.concat(joined_parts, ignore_index=True)
