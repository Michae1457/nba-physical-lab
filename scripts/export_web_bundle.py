#!/usr/bin/env python3
"""
export_web_bundle.py — Build compact static JSON assets for the GitHub Pages web app.

Reads processed pipeline outputs from ``data/pipeline_cache/`` plus raw clip
slices for the 36 curated Film Room replays, sanitizing all NaN/Inf values for
strict JSON compliance.

Outputs under ``web/public/data/``:
  - ``overview.json``
  - ``featured_clips.json``
  - ``threshold_lab.json``
  - ``players_teams.json``
  - ``applications.json``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.static import teams as nba_teams

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.contact_detection import (  # noqa: E402
    DetectionConfig,
    _merge_player_features,
    detect_contacts,
    label_qualifying_frames,
)
from src.contact_time import enrich_contacts_with_time  # noqa: E402
from src.data_loading import list_game_ids, load_pbp, load_skeletal, resolve_data_dir  # noqa: E402
from src.features.body_orientation import compute_body_orientation  # noqa: E402
from src.features.kinematics import compute_approach_speed  # noqa: E402
from src.features.proximity import compute_pairwise_distances  # noqa: E402
from src.metrics.composite_score import compute_composite  # noqa: E402
from src.metrics.defender_displacement import player_displacement_scores  # noqa: E402
from src.metrics.rebound_leverage import player_rebound_scores  # noqa: E402
from src.metrics.screen_effectiveness import player_screen_scores  # noqa: E402
from src.metrics.separation import player_separation_scores  # noqa: E402
from src.physicality_value import (  # noqa: E402
    run_fe_regression,
    run_matched_analysis,
    run_placebo_label_shuffle,
)
from src.player_meta import format_player_name, load_player_metadata  # noqa: E402
from src.preprocessing import FRAME_DT_S, INCHES_TO_FEET, preprocess, stack_joint_array  # noqa: E402
from src.referee_consistency import summarize_by_subgroup  # noqa: E402
from src.validation import (  # noqa: E402
    evaluate_against_manual_labels,
    evaluate_contact_vs_fouls,
    run_2d_vs_3d_ablation,
)

CACHE_DIR = REPO_ROOT / "data" / "pipeline_cache"
WEB_DATA_DIR = REPO_ROOT / "web" / "public" / "data"

# 13 key anatomical landmarks for Canvas skeletal rendering
SKEL_BONE_JOINTS: list[str] = [
    "joints.nose",
    "joints.neck",
    "joints.midHip",
    "joints.lShoulder",
    "joints.rShoulder",
    "joints.lElbow",
    "joints.rElbow",
    "joints.lWrist",
    "joints.rWrist",
    "joints.lHip",
    "joints.rHip",
    "joints.lKnee",
    "joints.rKnee",
]


def _clean(obj):
    """Recursively convert numpy types and NaN/Inf to strict JSON-safe primitives."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return round(val, 4) if math.isfinite(val) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if pd.isna(obj):
        return None
    return obj


def _write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean(payload), allow_nan=False, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    kb = path.stat().st_size / 1024.0
    print(f"  wrote {path.relative_to(REPO_ROOT)} ({kb:.1f} KB)")


def _fmt_jersey(val) -> str:
    if val is None or pd.isna(val):
        return ""
    if isinstance(val, (int, float, np.integer, np.floating)):
        return str(int(val))
    return str(val).strip()


def _fmt_clock(period: int, gc_seconds: float | None) -> str:
    p_str = f"Q{int(period)}" if period <= 4 else f"OT{int(period) - 4}"
    if gc_seconds is None or not math.isfinite(gc_seconds):
        return p_str
    s = max(0.0, float(gc_seconds))
    mins = int(s // 60)
    secs = s - mins * 60
    if s < 60.0:
        return f"{p_str} · {secs:04.1f}s"
    return f"{p_str} · {mins}:{int(secs):02d}"


def _build_overview(
    gids: list[str],
    contacts: pd.DataFrame,
    poss: pd.DataFrame,
    pbp: pd.DataFrame,
    players_all: pd.DataFrame,
    anonymize: bool,
) -> dict:
    team_map = {int(t["id"]): t["abbreviation"] for t in nba_teams.get_teams()}

    games_rows: list[dict] = []
    for gid in gids:
        pc = contacts[contacts["gameId"] == gid]
        pp = poss[poss["game_id"] == gid]
        gpbp = pbp[pbp["game_id"] == gid]
        home_id = int(gpbp["home_team_id"].iloc[0]) if not gpbp.empty else 0
        vis_id = int(gpbp["visitor_team_id"].iloc[0]) if not gpbp.empty else 0
        home_abbr = team_map.get(home_id, str(home_id))
        vis_abbr = team_map.get(vis_id, str(vis_id))
        h_score = int(gpbp["home_score_clean"].max()) if "home_score_clean" in gpbp.columns and not gpbp.empty else 0
        v_score = int(gpbp["visitor_score_clean"].max()) if "visitor_score_clean" in gpbp.columns and not gpbp.empty else 0
        gdate = str(gpbp["game_date"].iloc[0]) if not gpbp.empty else ""
        games_rows.append(
            {
                "gameId": gid,
                "gameDate": gdate,
                "homeAbbr": home_abbr,
                "awayAbbr": vis_abbr,
                "homeScore": h_score,
                "awayScore": v_score,
                "nPossessions": int(len(pp)),
                "nContacts": int(len(pc)),
                "whistleRate": float(pc["whistle"].mean()) if len(pc) else 0.0,
                "meanClosingSpeed": float(pc["pre_peak_closing_speed"].mean()) if len(pc) else 0.0,
            }
        )

    foul_val = evaluate_contact_vs_fouls(contacts, pbp, delta_t_s=1.5, dist_tol_ft=None)
    distinct_players = int(
        pd.concat([contacts["player_a"], contacts["player_b"]]).dropna().nunique()
    )

    type_rows = []
    for ctype, grp in contacts.groupby("contact_type", sort=False):
        type_rows.append(
            {
                "type": str(ctype),
                "coarseType": str(grp["coarse_type"].iloc[0]),
                "count": int(len(grp)),
                "share": float(len(grp) / max(len(contacts), 1)),
                "whistleRate": float(grp["whistle"].mean()),
                "medianDurationS": float(grp["duration_s"].median()),
                "medianClosingSpeed": float(grp["pre_peak_closing_speed"].median()),
            }
        )
    type_rows.sort(key=lambda r: r["count"], reverse=True)

    zone_rows = []
    for zone, grp in contacts.groupby("dominant_zone", sort=False):
        zone_rows.append(
            {
                "zone": str(zone),
                "count": int(len(grp)),
                "share": float(len(grp) / max(len(contacts), 1)),
                "whistleRate": float(grp["whistle"].mean()),
            }
        )
    zone_rows.sort(key=lambda r: r["count"], reverse=True)

    dur = contacts["duration_s"].clip(0, 1.8).dropna().to_numpy()
    d_cnts, d_edges = np.histogram(dur, bins=18, range=(0.0, 1.8))

    cls = contacts["pre_peak_closing_speed"].clip(-2.0, 18.0).dropna().to_numpy()
    c_cnts, c_edges = np.histogram(cls, bins=20, range=(-2.0, 18.0))

    return {
        "anonymized": anonymize,
        "games": games_rows,
        "headline": {
            "gamesAnalyzed": len(gids),
            "totalContacts": int(len(contacts)),
            "contactsPerGame": round(len(contacts) / max(len(gids), 1), 1),
            "medianDurationS": float(contacts["duration_s"].median()),
            "p95DurationS": float(contacts["duration_s"].quantile(0.95)),
            "foulRecall": foul_val["foul_recall"],
            "whistleRate": foul_val["whistle_rate"],
            "distinctPlayers": distinct_players,
            "totalPossessions": int(len(poss)),
            "meanPPP": float(poss["pts_scored"].mean()),
        },
        "contactTypeMix": type_rows,
        "zoneMix": zone_rows,
        "durationHist": {"edges": d_edges.round(2).tolist(), "counts": d_cnts.tolist()},
        "closingHist": {"edges": c_edges.round(2).tolist(), "counts": c_cnts.tolist()},
    }


def _select_featured_clips(
    contacts: pd.DataFrame,
    meta_map: dict[int, dict],
    n_clips: int = 36,
) -> pd.DataFrame:
    """Pick a diverse, high-signal set of clips across types, whistles, and games."""
    c = contacts.copy()
    # Prefer verified players with non-null closing speed and sufficient duration
    c = c[c["pre_peak_closing_speed"].notna() & (c["duration_s"] >= 0.167)].copy()
    c["star_bonus"] = (
        c["player_a"].isin(meta_map).astype(int) + c["player_b"].isin(meta_map).astype(int)
    )
    c["score"] = (
        c["whistle"].fillna(0) * 3.0
        + c["pre_peak_closing_speed"].clip(0, 15) * 0.4
        + c["delta_v_a"].fillna(0).clip(0, 10) * 0.2
        + c["delta_v_b"].fillna(0).clip(0, 10) * 0.2
        + c["star_bonus"] * 0.5
    )

    picks: list[pd.DataFrame] = []
    # Quota per tactical category (both whistled and play-on examples)
    quotas = [
        ("on_ball_screen", 8),
        ("drive", 8),
        ("post_boxout", 7),
        ("handcheck_bump", 5),
        ("off_ball_screen", 4),
        ("body_bump", 4),
    ]
    used_ids: set = set()
    for ctype, q in quotas:
        sub = c[c["contact_type"] == ctype].sort_values("score", ascending=False)
        # Ensure up to half are whistled when available
        w_sub = sub[sub["whistle"] == 1].head(max(1, q // 2))
        nw_sub = sub[sub["whistle"] == 0].head(q - len(w_sub))
        take = pd.concat([w_sub, nw_sub]).drop_duplicates(subset=["gameId", "frameId_start", "player_a", "player_b"])
        for ix, r in take.iterrows():
            key = (r["gameId"], int(r["frameId_start"]), int(r["player_a"]), int(r["player_b"]))
            if key not in used_ids:
                used_ids.add(key)
                picks.append(take.loc[[ix]])

    out = pd.concat(picks, ignore_index=True) if picks else c.head(n_clips)
    return out.head(n_clips).reset_index(drop=True)


def _build_featured_clips(
    contacts: pd.DataFrame,
    pbp: pd.DataFrame,
    meta_map: dict[int, dict],
    anonymize: bool,
    n_clips: int = 36,
) -> list[dict]:
    selected = _select_featured_clips(contacts, meta_map, n_clips=n_clips)
    if selected.empty:
        return []

    data_dir = resolve_data_dir()
    team_map = {int(t["id"]): t["abbreviation"] for t in nba_teams.get_teams()}
    pbp_games = {
        str(k): grp for k, grp in pbp.groupby("game_id", sort=False)
    }

    clips_out: list[dict] = []
    half_pad = 40  # ~1.33 s before/after in frameId units (20 steps each side -> ~3s clip)

    for gid, grp in selected.groupby("gameId", sort=False):
        raw_path = data_dir / f"{gid}.parquet"
        if not raw_path.exists():
            continue

        # Load slightly wider window (+12 frameId) so Savitzky-Golay edges stay valid
        pad_extra = 12
        f_ranges = [
            (int(r["frameId_start"]) - half_pad - pad_extra, int(r["frameId_end"]) + half_pad + pad_extra)
            for _, r in grp.iterrows()
        ]
        f_lo = min(lo for lo, _ in f_ranges)
        f_hi = max(hi for _, hi in f_ranges)

        cols_need = [
            "gameId", "gameDate", "teamId", "personId", "period", "frameId",
            "gcTime", "x", "y", "z", "ballX", "ballY", "ballZ",
        ] + SKEL_BONE_JOINTS

        raw = pd.read_parquet(
            raw_path,
            columns=cols_need,
            filters=[("frameId", ">=", f_lo), ("frameId", "<=", f_hi)],
        )
        raw["gameId"] = raw["gameId"].astype(str)
        raw = raw.drop_duplicates(subset=["gameId", "period", "personId", "frameId"]).reset_index(drop=True)
        # Keep only frames inside exact clip windows before preprocessing
        keep_mask = np.zeros(len(raw), dtype=bool)
        f_arr = raw["frameId"].to_numpy()
        for lo, hi in f_ranges:
            keep_mask |= (f_arr >= lo) & (f_arr <= hi)
        raw = raw.loc[keep_mask].copy()
        if raw.empty:
            continue

        pre = preprocess(raw)
        # Pre-stack 13 joints in feet for fast slice lookup
        joint_mats = {
            jc: stack_joint_array(pre[jc]) for jc in SKEL_BONE_JOINTS if jc in pre.columns
        }
        pre = pre.reset_index(drop=True)
        pre["_row_ix"] = np.arange(len(pre))

        gpbp = pbp_games.get(str(gid), pd.DataFrame())
        home_id = int(gpbp["home_team_id"].iloc[0]) if not gpbp.empty else 0
        vis_id = int(gpbp["visitor_team_id"].iloc[0]) if not gpbp.empty else 0
        home_abbr = team_map.get(home_id, str(home_id))
        vis_abbr = team_map.get(vis_id, str(vis_id))

        for _, ev in grp.iterrows():
            fs = int(ev["frameId_start"])
            fe = int(ev["frameId_end"])
            pa = int(ev["player_a"])
            pb = int(ev["player_b"])
            lo, hi = fs - half_pad, fe + half_pad

            win = pre[(pre["frameId"] >= lo) & (pre["frameId"] <= hi)].copy()
            if win.empty:
                continue

            # Compute exact pair distances inside this short clip window
            win_pairs = compute_approach_speed(
                compute_pairwise_distances(win[win["personId"].isin([pa, pb])], opponent_only=True, joint_eval_body_cutoff=None)
            )
            pair_map = {
                int(pr["frameId"]): pr
                for _, pr in win_pairs.iterrows()
            }

            frames_list: list[dict] = []
            for fid, fgrp in win.groupby("frameId", sort=True):
                fid_int = int(fid)
                gc_val = float(fgrp["gcTime"].iloc[0]) if pd.notna(fgrp["gcTime"].iloc[0]) else None
                bx = fgrp["ballX"].iloc[0]
                by = fgrp["ballY"].iloc[0]
                bz = fgrp["ballZ"].iloc[0]
                ball = (
                    [round(float(bx), 2), round(float(by), 2), round(float(bz), 2)]
                    if pd.notna(bx) and pd.notna(by)
                    else None
                )

                pl_rows = []
                skel_a = None
                skel_b = None
                spd_a = None
                spd_b = None
                for _, pr in fgrp.iterrows():
                    pid_i = int(pr["personId"])
                    tid_i = int(pr["teamId"]) if pd.notna(pr["teamId"]) else 0
                    t_side = 0 if tid_i == home_id else 1
                    pl_rows.append([
                        pid_i,
                        t_side,
                        round(float(pr["x"]), 2),
                        round(float(pr["y"]), 2),
                        round(float(pr["speed"]), 2) if pd.notna(pr["speed"]) else 0.0,
                    ])
                    rix = int(pr["_row_ix"])
                    if pid_i == pa:
                        spd_a = round(float(pr["speed"]), 2) if pd.notna(pr["speed"]) else None
                        skel_a = [
                            [round(float(v), 2) if np.isfinite(v) else None for v in joint_mats[jc][rix]]
                            for jc in SKEL_BONE_JOINTS
                        ]
                    elif pid_i == pb:
                        spd_b = round(float(pr["speed"]), 2) if pd.notna(pr["speed"]) else None
                        skel_b = [
                            [round(float(v), 2) if np.isfinite(v) else None for v in joint_mats[jc][rix]]
                            for jc in SKEL_BONE_JOINTS
                        ]

                p_row = pair_map.get(fid_int)
                frames_list.append(
                    {
                        "fid": fid_int,
                        "gc": round(gc_val, 2) if gc_val is not None else None,
                        "ball": ball,
                        "players": pl_rows,
                        "skelA": skel_a,
                        "skelB": skel_b,
                        "speedA": spd_a,
                        "speedB": spd_b,
                        "bodyDist": round(float(p_row["body_dist"]), 2) if p_row is not None and pd.notna(p_row["body_dist"]) else None,
                        "jointDist": round(float(p_row["joint_dist_min"]), 2) if p_row is not None and pd.notna(p_row["joint_dist_min"]) else None,
                        "armDist": round(float(p_row["arm_to_torso_dist"]), 2) if p_row is not None and pd.notna(p_row["arm_to_torso_dist"]) else None,
                        "torsoDist": round(float(p_row["torso_to_torso_dist"]), 2) if p_row is not None and pd.notna(p_row["torso_to_torso_dist"]) else None,
                        "lowerDist": round(float(p_row["lower_body_dist"]), 2) if p_row is not None and pd.notna(p_row["lower_body_dist"]) else None,
                        "approach": round(float(p_row["approach_speed"]), 2) if p_row is not None and pd.notna(p_row["approach_speed"]) else None,
                        "inContact": fs <= fid_int <= fe,
                    }
                )

            def _p_card(pid: int, side_suffix: str) -> dict:
                info = meta_map.get(pid, {})
                return {
                    "id": pid,
                    "name": format_player_name(pid, meta_map, anonymize=anonymize),
                    "team": info.get("team_abbr", "") if not anonymize else "",
                    "pos": info.get("position_group", "?") if not anonymize else "?",
                    "jersey": _fmt_jersey(info.get("jersey")) if not anonymize else "",
                    "deltaV": ev.get(f"delta_v_{side_suffix}"),
                    "peakAccel": ev.get(f"peak_accel_{side_suffix}"),
                    "speedStart": ev.get(f"speed_{side_suffix}_start"),
                }

            # Roster map for all 10 players appearing in the clip
            roster = {}
            for fr in frames_list:
                for p_entry in fr["players"]:
                    pid_k = int(p_entry[0])
                    if str(pid_k) not in roster:
                        info = meta_map.get(pid_k, {})
                        roster[str(pid_k)] = {
                            "name": format_player_name(pid_k, meta_map, anonymize=anonymize),
                            "jersey": _fmt_jersey(info.get("jersey")) if not anonymize else "",
                            "teamSide": p_entry[1],
                        }

            clips_out.append(
                {
                    "id": f"{gid}_{fs}_{pa}_{pb}",
                    "gameId": str(gid),
                    "gameDate": str(win["gameDate"].iloc[0]) if "gameDate" in win.columns else "",
                    "matchup": f"{vis_abbr} @ {home_abbr}",
                    "homeAbbr": home_abbr,
                    "awayAbbr": vis_abbr,
                    "period": int(ev["period"]) if pd.notna(ev["period"]) else 1,
                    "clockLabel": _fmt_clock(
                        int(ev["period"]) if pd.notna(ev["period"]) else 1,
                        float(ev["gcTime_mid"]) if pd.notna(ev.get("gcTime_mid")) else None,
                    ),
                    "frameStart": fs,
                    "frameEnd": fe,
                    "contactType": str(ev["contact_type"]),
                    "coarseType": str(ev["coarse_type"]),
                    "dominantZone": str(ev["dominant_zone"]),
                    "isOnBall": bool(ev["is_on_ball"]),
                    "whistle": int(ev["whistle"]) if pd.notna(ev.get("whistle")) else 0,
                    "foulType": ev.get("foul_type"),
                    "durationS": ev["duration_s"],
                    "prePeakClosingSpeed": ev["pre_peak_closing_speed"],
                    "minBodyDist": ev["min_body_dist"],
                    "minJointDist": ev["min_joint_dist"],
                    "minArmTorsoDist": ev["min_arm_torso_dist"],
                    "minTorsoTorsoDist": ev["min_torso_torso_dist"],
                    "minLowerDist": ev["min_lower_body_dist"],
                    "playerA": _p_card(pa, "a"),
                    "playerB": _p_card(pb, "b"),
                    "initiatorId": int(ev["initiator_id"]) if pd.notna(ev.get("initiator_id")) else None,
                    "absorberId": int(ev["absorber_id"]) if pd.notna(ev.get("absorber_id")) else None,
                    "roster": roster,
                    "frames": frames_list,
                }
            )

    return clips_out


def _build_threshold_lab(pbp: pd.DataFrame) -> dict:
    """Precompute 2D vs 3D ablation, distribution histograms, and sweep grid on 0022500085."""
    gid = "0022500085"
    data_dir = resolve_data_dir()
    raw = load_skeletal(game_ids=[gid])
    players = compute_body_orientation(preprocess(raw))
    pairs = compute_approach_speed(
        compute_pairwise_distances(players, opponent_only=True, joint_eval_body_cutoff=8.0)
    )
    pbp_g = pbp[pbp["game_id"] == gid].copy()
    labels_path = data_dir / "manual_labels.csv"
    labels = pd.read_csv(labels_path, dtype={"gameId": str}) if labels_path.exists() else None

    ablation_df = run_2d_vs_3d_ablation(pairs, players, pbp=pbp_g, manual_labels=labels)
    if (CACHE_DIR / "ablation_0022500085.parquet").exists():
        ablation_df = pd.read_parquet(CACHE_DIR / "ablation_0022500085.parquet")

    # Attach player features once for fast distribution & sweep
    merged = _merge_player_features(pairs, players)

    # Distributions (filter strictly within domain rather than clipping tail into last bin)
    b_vals = merged["body_dist"].dropna().to_numpy()
    b_vals = b_vals[(b_vals >= 0.0) & (b_vals <= 15.0)]
    b_cnts, b_edges = np.histogram(b_vals, bins=30, range=(0.0, 15.0))

    j_vals = merged["joint_dist_min"].dropna().to_numpy()
    j_vals = j_vals[(j_vals >= 0.0) & (j_vals <= 8.0)]
    j_cnts, j_edges = np.histogram(j_vals, bins=32, range=(0.0, 8.0))

    s_vals = players["speed"].dropna().to_numpy()
    s_vals = s_vals[(s_vals >= 0.0) & (s_vals <= 22.0)]
    s_cnts, s_edges = np.histogram(s_vals, bins=22, range=(0.0, 22.0))

    # Fast vectorized grid sweep across 3 thresholds + pace toggle
    body_grid = [2.4, 2.8, 3.2, 3.6, 4.0]
    joint_grid = [0.75, 0.95, 1.15, 1.35, 1.60]
    speed_grid = [1.0, 1.5, 2.0, 2.5, 3.5]
    pace_grid = [False, True]

    # Pre-index gcTime lookup and sort merged once for ultra-fast run counting
    merged = merged.sort_values(["gameId", "personId_a", "personId_b", "frameId"], kind="mergesort").reset_index(drop=True)
    bd_arr = merged["body_dist"].to_numpy()
    jd_arr = merged["joint_dist_min"].to_numpy()
    sa_arr = merged["speed_a"].fillna(0.0).to_numpy()
    sb_arr = merged["speed_b"].fillna(0.0).to_numpy()
    max_sp = np.maximum(sa_arr, sb_arr)

    ba = merged["bearing_a"].to_numpy(dtype=np.float64)
    bb = merged["bearing_b"].to_numpy(dtype=np.float64)
    appr = merged["approach_speed"].fillna(0.0).to_numpy(dtype=np.float64)
    pace_mask = (
        np.isfinite(ba)
        & np.isfinite(bb)
        & (sa_arr > 3.0)
        & (sb_arr > 3.0)
        & (np.cos(ba - bb) > 0.90)
        & (np.abs(appr) < 1.2)
    )

    fids = merged["frameId"].to_numpy()
    pers = merged["period"].to_numpy() if "period" in merged.columns else np.ones(len(merged))
    pa_arr = merged["personId_a"].to_numpy()
    pb_arr = merged["personId_b"].to_numpy()
    g_arr = merged["gameId"].astype(str).to_numpy()
    gc_arr = merged["gcTime_a"].to_numpy(dtype=np.float64) if "gcTime_a" in merged.columns else np.full(len(merged), np.nan)

    # Precompute pair-break positions on the full table? Better: filter indices on qualifying rows
    valid_labels = labels[labels["label"].isin(["True Contact", "False Positive"])].copy() if labels is not None else pd.DataFrame()
    fouls_g = pbp_g[pbp_g["event_msg_type"] == 6].copy()

    # Precompute foul lookup tuples for fast recall evaluation
    foul_tuples = []
    for _, fr in fouls_g.iterrows():
        pids = {int(p) for p in (fr.get("person1_id"), fr.get("person2_id")) if pd.notna(p) and int(p) > 0}
        if pids:
            foul_tuples.append((int(fr["period"]), float(fr["event_gc_seconds"]), pids))

    label_tuples = []
    for _, lr in valid_labels.iterrows():
        label_tuples.append((int(lr["frameId"]), tuple(sorted([int(lr["personId_a"]), int(lr["personId_b"])])), lr["label"] == "True Contact"))

    sweep_rows: list[dict] = []
    for body_t, joint_t, speed_t, use_pace in product(body_grid, joint_grid, speed_grid, pace_grid):
        qmask = (bd_arr < body_t) & (jd_arr < joint_t) & (max_sp > speed_t)
        if use_pace:
            qmask &= ~pace_mask

        q_idx = np.flatnonzero(qmask)
        if len(q_idx) == 0:
            sweep_rows.append(
                {
                    "body": body_t, "joint": joint_t, "speed": speed_t, "pace": use_pace,
                    "nContacts": 0, "medianDurationS": None, "foulRecall": 0.0, "manualF1": 0.0,
                }
            )
            continue

        qf = fids[q_idx]
        qp = pers[q_idx]
        qpa = pa_arr[q_idx]
        qpb = pb_arr[q_idx]
        qgc = gc_arr[q_idx]

        # Break wherever pair changes, period changes, or frame gap > 4 (1-frame tolerance)
        br = (
            (qpa[1:] != qpa[:-1])
            | (qpb[1:] != qpb[:-1])
            | (qp[1:] != qp[:-1])
            | ((qf[1:] - qf[:-1]) > 4)
        )
        splits = np.flatnonzero(br) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(q_idx)]
        lens = ends - starts
        keep_runs = lens >= 5

        n_c = int(np.sum(keep_runs))
        if n_c == 0:
            sweep_rows.append(
                {
                    "body": body_t, "joint": joint_t, "speed": speed_t, "pace": use_pace,
                    "nContacts": 0, "medianDurationS": None, "foulRecall": 0.0, "manualF1": 0.0,
                }
            )
            continue

        rs = starts[keep_runs]
        re_ = ends[keep_runs] - 1
        ev_fs = qf[rs]
        ev_fe = qf[re_]
        ev_per = qp[rs]
        ev_pa = qpa[rs]
        ev_pb = qpb[rs]
        ev_gc_mid = 0.5 * (qgc[rs] + qgc[re_])
        durs = ((ev_fe - ev_fs) // 2 + 1) * FRAME_DT_S

        # Fast foul recall check
        f_hits = 0
        for per_f, t_f, pids_f in foul_tuples:
            m_ft = (ev_per == per_f) & (np.abs(ev_gc_mid - t_f) <= 1.5)
            if not np.any(m_ft):
                continue
            if len(pids_f) == 2:
                a_f, b_f = sorted(pids_f)
                hit = np.any(m_ft & (((ev_pa == a_f) & (ev_pb == b_f)) | ((ev_pa == b_f) & (ev_pb == a_f))))
            else:
                p0 = next(iter(pids_f))
                hit = np.any(m_ft & ((ev_pa == p0) | (ev_pb == p0)))
            if hit:
                f_hits += 1
        f_recall = f_hits / max(len(foul_tuples), 1)

        # Fast manual F1 check
        tp = fp = fn = 0
        for lf, (la, lb), is_true in label_tuples:
            det = bool(
                np.any(
                    (((ev_pa == la) & (ev_pb == lb)) | ((ev_pa == lb) & (ev_pb == la)))
                    & (ev_fs <= lf + 12)
                    & (ev_fe >= lf - 12)
                )
            )
            if is_true and det:
                tp += 1
            elif not is_true and det:
                fp += 1
            elif is_true and not det:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

        sweep_rows.append(
            {
                "body": body_t,
                "joint": joint_t,
                "speed": speed_t,
                "pace": use_pace,
                "nContacts": n_c,
                "medianDurationS": round(float(np.median(durs)), 3),
                "foulRecall": round(f_recall, 4),
                "manualF1": round(f1, 4),
            }
        )

    return {
        "sampleGameId": gid,
        "ablation": ablation_df.to_dict("records"),
        "distributions": {
            "bodyDist": {"edges": b_edges.round(2).tolist(), "counts": b_cnts.tolist()},
            "jointDist": {"edges": j_edges.round(2).tolist(), "counts": j_cnts.tolist()},
            "speed": {"edges": s_edges.round(2).tolist(), "counts": s_cnts.tolist()},
        },
        "sweepGrid": sweep_rows,
    }


def _build_players_teams(
    contacts: pd.DataFrame,
    players_all: pd.DataFrame,
    load_rollup: pd.DataFrame,
    scr: pd.DataFrame,
    disp: pd.DataFrame,
    sep: pd.DataFrame,
    reb: pd.DataFrame,
    comp: pd.DataFrame,
    poss: pd.DataFrame,
    meta_map: dict[int, dict],
    anonymize: bool,
) -> dict:
    # Base player participation stats from players_all
    pa = contacts[["gameId", "player_a", "contact_type"]].rename(columns={"player_a": "personId"})
    pb = contacts[["gameId", "player_b", "contact_type"]].rename(columns={"player_b": "personId"})
    both = pd.concat([pa, pb], ignore_index=True)

    c_counts = (
        both.groupby("personId")
        .agg(
            totalContacts=("contact_type", "count"),
            screenContacts=("contact_type", lambda s: int(s.str.contains("screen").sum())),
            driveContacts=("contact_type", lambda s: int((s == "drive").sum())),
            boxoutContacts=("contact_type", lambda s: int((s == "post_boxout").sum())),
            handcheckContacts=("contact_type", lambda s: int((s == "handcheck_bump").sum())),
        )
        .reset_index()
    )

    pf = (
        players_all.groupby("personId")
        .agg(
            games=("gameId", "nunique"),
            trackedFrames=("frameId", "count"),
            teamId=("teamId", "first"),
        )
        .reset_index()
    )

    l_agg = (
        load_rollup.groupby("player_id")
        .agg(
            sumImpulse=("sum_impulse_proxy_ft_s", "sum"),
            meanPeakAccel=("mean_peak_accel_mag_ft_s2", "mean"),
        )
        .reset_index()
        .rename(columns={"player_id": "personId"})
    )

    sc_agg = player_screen_scores(scr).rename(columns={"screener": "personId", "screens_set": "screensSet", "avg_displacement_ft": "screenDispFt", "avg_speed_reduction_pct": "screenSlowdownPct"})
    sp_agg = player_separation_scores(sep, require_confirmed_offense=True).rename(columns={"events": "sepEvents", "avg_separation_gained_ft": "avgSepFt"})
    dp_agg = player_displacement_scores(disp, side_role="defense").rename(columns={"contact_count": "defContacts", "avg_displacement_ft": "avgDefDispFt"})
    rb_agg = player_rebound_scores(reb).rename(columns={"rebound_events": "rebEvents", "avg_leverage_score": "avgRebLeverage", "rebound_rate": "reboundRate"})

    df = pf.merge(c_counts, on="personId", how="left")
    df = df.merge(l_agg, on="personId", how="left")
    df = df.merge(sc_agg, on="personId", how="left")
    df = df.merge(sp_agg, on="personId", how="left")
    df = df.merge(dp_agg[["personId", "defContacts", "avgDefDispFt"]], on="personId", how="left")
    df = df.merge(rb_agg, on="personId", how="left")
    df = df.merge(
        comp[["personId", "physicalityScore" if "physicalityScore" in comp.columns else "physicality_score", "pct_screen", "pct_rebound", "pct_separation", "pct_displacement"]]
        if not comp.empty else pd.DataFrame(columns=["personId", "physicality_score", "pct_screen", "pct_rebound", "pct_separation", "pct_displacement"]),
        on="personId",
        how="left",
    )

    df["totalContacts"] = df["totalContacts"].fillna(0).astype(int)
    df["contactsPer100Frames"] = np.where(df["trackedFrames"] > 0, df["totalContacts"] / df["trackedFrames"] * 100.0, 0.0)
    df["impulsePer100Frames"] = np.where(df["trackedFrames"] > 0, df["sumImpulse"].fillna(0.0) / df["trackedFrames"] * 100.0, 0.0)
    df["pctLoad"] = df["impulsePer100Frames"].rank(pct=True) * 100.0

    # Keep players with meaningful tracking presence (>= 500 frames ≈ 16s of live play)
    df = df[df["trackedFrames"] >= 500].copy()

    team_map = {int(t["id"]): t["abbreviation"] for t in nba_teams.get_teams()}
    player_records = []
    for _, r in df.sort_values("totalContacts", ascending=False).iterrows():
        pid = int(r["personId"])
        info = meta_map.get(pid, {})
        t_abbr = info.get("team_abbr") or team_map.get(int(r["teamId"]), str(r["teamId"]))
        player_records.append(
            {
                "personId": pid,
                "name": format_player_name(pid, meta_map, anonymize=anonymize),
                "teamAbbr": t_abbr if not anonymize else "",
                "positionGroup": info.get("position_group", "?") if not anonymize else "?",
                "jersey": _fmt_jersey(info.get("jersey")) if not anonymize else "",
                "estHeightFt": info.get("est_height_ft") if not anonymize else None,
                "games": int(r["games"]),
                "trackedFrames": int(r["trackedFrames"]),
                "totalContacts": int(r["totalContacts"]),
                "contactsPer100Frames": round(float(r["contactsPer100Frames"]), 2),
                "screenContacts": int(r["screenContacts"] or 0),
                "driveContacts": int(r["driveContacts"] or 0),
                "boxoutContacts": int(r["boxoutContacts"] or 0),
                "handcheckContacts": int(r["handcheckContacts"] or 0),
                "sumImpulse": round(float(r["sumImpulse"] or 0.0), 1),
                "impulsePer100Frames": round(float(r["impulsePer100Frames"]), 2),
                "meanPeakAccel": r["meanPeakAccel"],
                "screensSet": int(r["screensSet"]) if pd.notna(r.get("screensSet")) else 0,
                "screenDispFt": r.get("screenDispFt"),
                "screenSlowdownPct": r.get("screenSlowdownPct"),
                "sepEvents": int(r["sepEvents"]) if pd.notna(r.get("sepEvents")) else 0,
                "avgSepFt": r.get("avgSepFt"),
                "defContacts": int(r["defContacts"]) if pd.notna(r.get("defContacts")) else 0,
                "avgDefDispFt": r.get("avgDefDispFt"),
                "rebEvents": int(r["rebEvents"]) if pd.notna(r.get("rebEvents")) else 0,
                "avgRebLeverage": r.get("avgRebLeverage"),
                "reboundRate": r.get("reboundRate"),
                "physicalityScore": r.get("physicality_score"),
                "pctScreen": r.get("pct_screen"),
                "pctRebound": r.get("pct_rebound"),
                "pctSeparation": r.get("pct_separation"),
                "pctDisplacement": r.get("pct_displacement"),
                "pctLoad": round(float(r["pctLoad"]), 1),
            }
        )

    # Team summary across the 14 teams observed
    team_records = []
    # Map each contact's offense/defense team via players_all teamId
    p_team_lut = (
        players_all.groupby(["gameId", "personId"])["teamId"]
        .first()
        .to_dict()
    )
    c_t = contacts.copy()
    c_t["team_a"] = [p_team_lut.get((str(g), int(p))) for g, p in zip(c_t["gameId"], c_t["player_a"])]
    c_t["team_b"] = [p_team_lut.get((str(g), int(p))) for g, p in zip(c_t["gameId"], c_t["player_b"])]

    for tid, t_abbr in sorted(team_map.items(), key=lambda kv: kv[1]):
        t_games = int(players_all[players_all["teamId"] == tid]["gameId"].nunique())
        if t_games == 0:
            continue
        t_contacts = c_t[(c_t["team_a"] == tid) | (c_t["team_b"] == tid)]
        off_poss = poss[poss["offense_team_id"] == float(tid)]
        def_poss = poss[poss["defense_team_id"] == float(tid)]
        off_contacts = c_t[c_t["offense_team_id"] == float(tid)]
        def_whistles = c_t[(c_t["defense_team_id"] == float(tid))]
        team_records.append(
            {
                "teamId": tid,
                "teamAbbr": t_abbr,
                "games": t_games,
                "totalContacts": int(len(t_contacts)),
                "contactsPerGame": round(len(t_contacts) / t_games, 1),
                "screenPerGame": round((t_contacts["coarse_type"] == "screen").sum() / t_games, 1),
                "drivePerGame": round((t_contacts["contact_type"] == "drive").sum() / t_games, 1),
                "offPPP": round(float(off_poss["pts_scored"].mean()), 3) if not off_poss.empty else None,
                "defPPP": round(float(def_poss["pts_scored"].mean()), 3) if not def_poss.empty else None,
                "defWhistleRate": round(float(def_whistles["whistle"].mean()), 4) if not def_whistles.empty else None,
                "offScreenShare": round(
                    float(off_contacts["coarse_type"].eq("screen").sum() / max(len(off_poss), 1)), 3
                ),
            }
        )

    return {"players": player_records, "teams": team_records}


def _build_applications(
    contacts: pd.DataFrame,
    load_feats: pd.DataFrame,
    poss: pd.DataFrame,
    pfeats: pd.DataFrame,
    players_meta_records: list[dict],
) -> dict:
    # 1. Referee consistency
    ref_summ = summarize_by_subgroup(contacts, closing_col="pre_peak_closing_speed")

    def _df_list(key: str) -> list[dict]:
        d = ref_summ.get(key)
        return d.to_dict("records") if d is not None and not d.empty else []

    ref_payload = {
        "overall": _df_list("overall")[0] if _df_list("overall") else {},
        "byType": _df_list("by_contact_type"),
        "byZone": _df_list("by_zone"),
        "byOnBall": _df_list("by_on_ball"),
        "byClosingQuartile": _df_list("by_closing_quartile"),
    }

    # 2. Load proxies
    peaks = load_feats["peak_accel_mag_ft_s2"].dropna().astype(float)
    imps = load_feats["impulse_proxy_ft_s"].dropna().astype(float)
    hi_thr = float(peaks.quantile(0.90)) if not peaks.empty else 0.0

    # Group player load by position group
    pos_df = pd.DataFrame(players_meta_records)
    by_pos = []
    if not pos_df.empty and "positionGroup" in pos_df.columns:
        for pg, grp in pos_df[pos_df["positionGroup"].isin(["G", "F", "C"])].groupby("positionGroup"):
            by_pos.append(
                {
                    "positionGroup": pg,
                    "nPlayers": int(len(grp)),
                    "medianImpulsePer100": round(float(grp["impulsePer100Frames"].median()), 2),
                    "medianContactsPer100": round(float(grp["contactsPer100Frames"].median()), 2),
                    "medianPeakAccel": round(float(grp["meanPeakAccel"].dropna().median()), 2) if grp["meanPeakAccel"].notna().any() else None,
                }
            )

    load_payload = {
        "peakAccelQuantiles": {
            f"q{int(q*100)}": float(peaks.quantile(q)) for q in (0.05, 0.25, 0.50, 0.75, 0.90, 0.95)
        } if not peaks.empty else {},
        "impulseQuantiles": {
            f"q{int(q*100)}": float(imps.quantile(q)) for q in (0.05, 0.25, 0.50, 0.75, 0.90, 0.95)
        } if not imps.empty else {},
        "highImpactThreshold": hi_thr,
        "highImpactShare": float((peaks >= hi_thr).mean()) if not peaks.empty else 0.0,
        "byPositionGroup": by_pos,
    }

    # 3. Possession value across multiple physicality treatments
    treatments_out = {}
    for treat in ("has_screen", "has_on_ball_screen", "has_drive", "has_boxout", "has_contact"):
        if treat not in pfeats.columns:
            continue
        tr_mask = pfeats[treat].astype(bool)
        tr_ppp = float(pfeats.loc[tr_mask, "pts_scored"].mean()) if tr_mask.any() else None
        ct_ppp = float(pfeats.loc[~tr_mask, "pts_scored"].mean()) if (~tr_mask).any() else None
        ma = run_matched_analysis(pfeats, treatment_col=treat, outcome_col="pts_scored")
        fe = run_fe_regression(pfeats, treatment_col=treat, outcome_col="pts_scored")
        pl = run_placebo_label_shuffle(pfeats, treatment_col=treat, outcome_col="pts_scored")
        treatments_out[treat] = {
            "share": float(tr_mask.mean()),
            "nTreated": int(tr_mask.sum()),
            "nControl": int((~tr_mask).sum()),
            "pppTreated": tr_ppp,
            "pppControl": ct_ppp,
            "matched": ma,
            "fe": fe,
            "placebo": pl,
        }

    poss_payload = {
        "totalPossessions": int(len(poss)),
        "meanPPP": float(poss["pts_scored"].mean()),
        "endTypeCounts": {str(k): int(v) for k, v in poss["possession_end_type"].value_counts().items()},
        "treatments": treatments_out,
    }

    return {
        "referee": ref_payload,
        "load": load_payload,
        "possessionValue": poss_payload,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--clips", type=int, default=36)
    parser.add_argument("--anonymize", action="store_true", help="Replace real player names with Player #ID")
    args = parser.parse_args()

    gids = list_game_ids()[: args.games]
    print(f"Exporting static web bundle for {len(gids)} games (anonymize={args.anonymize}) ...")

    players_all = pd.concat(
        [pd.read_parquet(CACHE_DIR / f"{g}_players.parquet") for g in gids],
        ignore_index=True,
    )
    contacts = pd.read_parquet(CACHE_DIR / "all_contacts_enriched.parquet")
    poss = pd.read_parquet(CACHE_DIR / "all_possessions.parquet")
    pfeats = pd.read_parquet(CACHE_DIR / "all_possession_features.parquet")
    load_feats = pd.read_parquet(CACHE_DIR / "all_load_features.parquet")
    load_rollup = pd.read_parquet(CACHE_DIR / "all_load_rollup.parquet")
    scr = pd.read_parquet(CACHE_DIR / "all_screen_events.parquet")
    disp = pd.read_parquet(CACHE_DIR / "all_displacement_events.parquet")
    sep = pd.read_parquet(CACHE_DIR / "all_separation_events.parquet")
    reb = pd.read_parquet(CACHE_DIR / "all_rebound_events.parquet")
    comp = pd.read_parquet(CACHE_DIR / "all_composite_scores.parquet")

    pbp = load_pbp()
    pbp = pbp[pbp["game_id"].isin(gids)].copy()

    meta_df = load_player_metadata()
    meta_map = meta_df.set_index("personId").to_dict("index") if not meta_df.empty else {}

    overview = _build_overview(gids, contacts, poss, pbp, players_all, args.anonymize)
    _write_json(WEB_DATA_DIR / "overview.json", overview)

    clips = _build_featured_clips(contacts, pbp, meta_map, args.anonymize, n_clips=args.clips)
    _write_json(WEB_DATA_DIR / "featured_clips.json", clips)

    tlab = _build_threshold_lab(pbp)
    _write_json(WEB_DATA_DIR / "threshold_lab.json", tlab)

    # Build a clean per-game player table first (uses cached parquets from run_pipeline.py)
    pt = _build_players_teams(
        contacts, players_all, load_rollup, scr, disp, sep, reb, comp, poss, meta_map, args.anonymize
    )
    _write_json(WEB_DATA_DIR / "players_teams.json", pt)

    apps = _build_applications(contacts, load_feats, poss, pfeats, pt["players"])
    _write_json(WEB_DATA_DIR / "applications.json", apps)

    total_mb = sum(p.stat().st_size for p in WEB_DATA_DIR.glob("*.json")) / (1024 * 1024)
    print(f"\nWeb bundle ready in {WEB_DATA_DIR} (total {total_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
