#!/usr/bin/env python3
"""
run_pipeline.py — Run the full 30 Hz + 3D skeletal physicality pipeline across games.

Caches per-game processed artifacts (``players``, ``pairs``, ``contacts``) under
``data/pipeline_cache/`` (gitignored) so subsequent analytics and web-bundle
exports run in seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.contact_detection import DetectionConfig, detect_contacts  # noqa: E402
from src.contact_time import enrich_contacts_with_time  # noqa: E402
from src.data_loading import list_game_ids, load_pbp, load_skeletal, resolve_data_dir  # noqa: E402
from src.features.body_orientation import compute_body_orientation  # noqa: E402
from src.features.kinematics import compute_approach_speed  # noqa: E402
from src.features.proximity import compute_pairwise_distances  # noqa: E402
from src.load_proxy import aggregate_load_by_player_game, compute_contact_load_features  # noqa: E402
from src.metrics.composite_score import compute_composite  # noqa: E402
from src.metrics.defender_displacement import compute_defender_displacement, player_displacement_scores  # noqa: E402
from src.metrics.rebound_leverage import compute_rebound_leverage, player_rebound_scores  # noqa: E402
from src.metrics.screen_effectiveness import compute_screen_effectiveness, player_screen_scores  # noqa: E402
from src.metrics.separation import compute_separation, player_separation_scores  # noqa: E402
from src.physicality_value import (  # noqa: E402
    build_possession_contact_features,
    run_fe_regression,
    run_matched_analysis,
    run_placebo_label_shuffle,
)
from src.possession_outcomes import assign_possession_id, build_possessions  # noqa: E402
from src.player_meta import format_player_name, load_player_metadata  # noqa: E402
from src.preprocessing import preprocess  # noqa: E402
from src.referee_consistency import match_events_to_fouls, summarize_by_subgroup  # noqa: E402
from src.validation import evaluate_against_manual_labels, evaluate_contact_vs_fouls, run_2d_vs_3d_ablation  # noqa: E402

CACHE_DIR = REPO_ROOT / "data" / "pipeline_cache"

SLIM_PLAYER_COLS = [
    "gameId", "gameDate", "teamId", "personId", "period", "frameId",
    "gcTime", "x", "y", "z", "ballX", "ballY", "ballZ",
    "vx", "vy", "speed", "bearing", "acceleration", "accel_mag_ft_s2", "heading_jerk_rad_s",
    "facing_angle", "lean_angle", "stance_width", "hip_height",
]


def process_one_game(
    game_id: str,
    *,
    force: bool = False,
    cfg: DetectionConfig = DetectionConfig(),
) -> dict[str, pd.DataFrame]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p_players = CACHE_DIR / f"{game_id}_players.parquet"
    p_contacts = CACHE_DIR / f"{game_id}_contacts.parquet"

    if not force and p_players.exists() and p_contacts.exists():
        return {
            "players": pd.read_parquet(p_players),
            "contacts": pd.read_parquet(p_contacts),
        }

    t0 = time.time()
    raw = load_skeletal(game_ids=[game_id])
    players = preprocess(raw)
    players = compute_body_orientation(players)
    t1 = time.time()

    pairs = compute_pairwise_distances(players, opponent_only=True, joint_eval_body_cutoff=8.0)
    pairs = compute_approach_speed(pairs)
    t2 = time.time()

    contacts = detect_contacts(pairs, players, config=cfg)
    contacts = enrich_contacts_with_time(contacts, players)
    t3 = time.time()

    slim_cols = [c for c in SLIM_PLAYER_COLS if c in players.columns]
    players_slim = players[slim_cols].copy()
    players_slim.to_parquet(p_players, index=False)
    contacts.to_parquet(p_contacts, index=False)

    print(
        f"  {game_id}: rows={len(players):,} | preproc+ori={t1-t0:.1f}s "
        f"| pairs+appr={t2-t1:.1f}s | detect={t3-t2:.1f}s | contacts={len(contacts)}"
    )
    return {"players": players_slim, "contacts": contacts}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=10, help="Number of games to run")
    parser.add_argument("--force", action="store_true", help="Rebuild cached parquets")
    args = parser.parse_args()

    gids = list_game_ids()[: args.games]
    print(f"Running 30 Hz + 3D pipeline on {len(gids)} games ...")

    players_list: list[pd.DataFrame] = []
    contacts_list: list[pd.DataFrame] = []
    for gid in gids:
        art = process_one_game(gid, force=args.force)
        players_list.append(art["players"])
        contacts_list.append(art["contacts"])

    players_all = pd.concat(players_list, ignore_index=True)
    contacts_all = pd.concat(contacts_list, ignore_index=True)

    pbp = load_pbp()
    pbp = pbp[pbp["game_id"].isin(gids)].copy()

    # 1. Possessions & PPP sanity check
    poss = build_possessions(pbp)
    poss_per_game = poss.groupby("game_id").size().mean()
    mean_ppp = poss["pts_scored"].mean()
    print(f"\n[Possessions] total={len(poss)} | per_game={poss_per_game:.1f} | mean_PPP={mean_ppp:.3f}")
    print("  end types:", poss["possession_end_type"].value_counts().to_dict())

    # 2. Enrich contacts with possession & fouls
    contacts_poss = assign_possession_id(contacts_all, poss)
    contacts_full = match_events_to_fouls(contacts_poss, pbp, delta_t_s=1.5, dist_tol_ft=None)

    print(f"\n[Contacts] total={len(contacts_full)} ({len(contacts_full)/len(gids):.1f}/game)")
    print("  by contact_type:\n", contacts_full["contact_type"].value_counts().to_string())
    print("  by dominant_zone:\n", contacts_full["dominant_zone"].value_counts().to_string())

    # 3. Validation vs PBP fouls + manual labels (on game 0022500085 if present)
    foul_val = evaluate_contact_vs_fouls(contacts_full, pbp, delta_t_s=1.5, dist_tol_ft=None)
    print("\n[Foul Validation]", foul_val)

    data_dir = resolve_data_dir()
    labels_path = data_dir / "manual_labels.csv"
    if labels_path.exists():
        labels = pd.read_csv(labels_path, dtype={"gameId": str})
        m_res = evaluate_against_manual_labels(contacts_full, labels)
        print("[Manual Label Validation]", m_res)

    # 4. Referee consistency summary
    ref_summ = summarize_by_subgroup(contacts_full)
    print("\n[Referee Consistency]")
    for k, df_s in ref_summ.items():
        print(f"  --- {k} ---")
        print(df_s.to_string(index=False))

    # 5. Possession value analysis
    pfeats = build_possession_contact_features(contacts_full, poss)
    for treat in ("has_screen", "has_on_ball_screen", "has_drive"):
        ma = run_matched_analysis(pfeats, treatment_col=treat, outcome_col="pts_scored")
        pl = run_placebo_label_shuffle(pfeats, treatment_col=treat, outcome_col="pts_scored")
        fe = run_fe_regression(pfeats, treatment_col=treat, outcome_col="pts_scored")
        print(f"\n[Possession Value: {treat}] treated={int(pfeats[treat].sum())}/{len(pfeats)}")
        print("  Matched:", {k: round(v, 4) if isinstance(v, float) else v for k, v in ma.items()})
        print("  Placebo:", {k: round(v, 4) if isinstance(v, float) else v for k, v in pl.items()})
        print("  FE OLS:", {k: round(v, 4) if isinstance(v, float) else v for k, v in fe.items()})

    # 6. Load & 4 Player Metrics
    load_feats = compute_contact_load_features(contacts_full, players_all, window_frames=24)
    load_rollup = aggregate_load_by_player_game(load_feats, players_all)
    scr = compute_screen_effectiveness(contacts_full, players_all)
    disp = compute_defender_displacement(contacts_full, players_all)
    sep = compute_separation(contacts_full, players_all)
    reb = compute_rebound_leverage(players_all, pbp, contacts_full)

    comp = compute_composite(
        screen_scores=player_screen_scores(scr),
        rebound_scores=player_rebound_scores(reb),
        separation_scores=player_separation_scores(sep, require_confirmed_offense=True),
        displacement_scores=player_displacement_scores(disp, side_role="defense"),
        min_component_events=8,
        min_components_for_rank=3,
    )
    print(f"\n[Metrics] screens={len(scr)}, disp={len(disp)}, sep={len(sep)}, reb={len(reb)}, composite_players={len(comp)}")

    # Print top 10 physicality leaders with verified player names
    meta_df = load_player_metadata()
    meta_map = meta_df.set_index("personId").to_dict("index") if not meta_df.empty else {}
    if not comp.empty:
        top10 = comp.head(10).copy()
        top10["name"] = top10["personId"].map(lambda pid: format_player_name(int(pid), meta_map))
        top10["pos"] = top10["personId"].map(lambda pid: meta_map.get(int(pid), {}).get("position_group", "?"))
        top10["team"] = top10["personId"].map(lambda pid: meta_map.get(int(pid), {}).get("team_abbr", "?"))
        print("\n[Top 10 Composite Physicality]")
        print(top10[["name", "team", "pos", "physicality_score", "n_components", "pct_screen", "pct_rebound", "pct_separation", "pct_displacement"]].to_string(index=False))

    if not reb.empty:
        from scipy.stats import pointbiserialr
        valid_r = reb.dropna(subset=["leverage_score", "rebounder_flag"])
        if len(valid_r) >= 10:
            r_val, p_val = pointbiserialr(valid_r["rebounder_flag"], valid_r["leverage_score"])
            print(f"\n[Rebound Leverage vs Rebound Capture] r={r_val:.4f}, p={p_val:.4e}, n={len(valid_r)}")

    # Save unified processed summary artifacts locally for export_web_bundle.py
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    contacts_full.to_parquet(CACHE_DIR / "all_contacts_enriched.parquet", index=False)
    poss.to_parquet(CACHE_DIR / "all_possessions.parquet", index=False)
    pfeats.to_parquet(CACHE_DIR / "all_possession_features.parquet", index=False)
    load_feats.to_parquet(CACHE_DIR / "all_load_features.parquet", index=False)
    load_rollup.to_parquet(CACHE_DIR / "all_load_rollup.parquet", index=False)
    scr.to_parquet(CACHE_DIR / "all_screen_events.parquet", index=False)
    disp.to_parquet(CACHE_DIR / "all_displacement_events.parquet", index=False)
    sep.to_parquet(CACHE_DIR / "all_separation_events.parquet", index=False)
    reb.to_parquet(CACHE_DIR / "all_rebound_events.parquet", index=False)
    comp.to_parquet(CACHE_DIR / "all_composite_scores.parquet", index=False)

    # 7. Run 2D vs 3D ablation on one game (0022500085, where manual_labels.csv lives)
    if "0022500085" in gids:
        print("\n[2D vs 3D Ablation on 0022500085]")
        raw_ab = load_skeletal(game_ids=["0022500085"])
        pl_ab = compute_body_orientation(preprocess(raw_ab))
        pr_ab = compute_approach_speed(compute_pairwise_distances(pl_ab, opponent_only=True, joint_eval_body_cutoff=8.0))
        pbp_ab = pbp[pbp["game_id"] == "0022500085"]
        lab_ab = pd.read_csv(labels_path, dtype={"gameId": str}) if labels_path.exists() else None
        abl = run_2d_vs_3d_ablation(pr_ab, pl_ab, pbp=pbp_ab, manual_labels=lab_ab)
        print(abl.to_string(index=False))
        abl.to_parquet(CACHE_DIR / "ablation_0022500085.parquet", index=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
