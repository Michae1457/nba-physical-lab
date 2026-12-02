"""
validation.py — Foul-recall validation, manual-label precision/recall/F1, and 2D vs 3D ablation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.contact_detection import DetectionConfig, detect_contacts
from src.referee_consistency import match_events_to_fouls


def evaluate_contact_vs_fouls(
    contacts_enriched: pd.DataFrame,
    pbp: pd.DataFrame,
    *,
    delta_t_s: float = 1.5,
    dist_tol_ft: float | None = None,
) -> dict:
    """Evaluate contact detector against PBP personal fouls.

    Distinguishes **foul_recall** (share of player-involved PBP fouls matched
    to at least one detected contact within ``±delta_t_s`` and ``dist_tol_ft``)
    from **whistle_rate** (share of detected contacts that drew a foul whistle;
    expected to be ~7–12% because most legal screens & box-outs are play-on).
    """
    fouls = pbp[pbp["event_msg_type"] == 6].copy()
    if fouls.empty or contacts_enriched.empty:
        return {
            "total_fouls": len(fouls),
            "matched_fouls": 0,
            "total_contacts": len(contacts_enriched),
            "whistled_contacts": 0,
            "foul_recall": 0.0,
            "whistle_rate": 0.0,
        }

    if "gcTime_mid" not in contacts_enriched.columns:
        raise ValueError("contacts_enriched must include gcTime_mid")

    fouls["game_id"] = fouls["game_id"].astype(str)
    if "event_gc_seconds" not in fouls.columns:
        fouls["event_gc_seconds"] = (
            fouls["period_clock_minutes"].fillna(0).astype(float) * 60.0
            + fouls["period_clock_seconds"].fillna(0).astype(float)
        )

    matched_df = match_events_to_fouls(
        contacts_enriched, pbp, delta_t_s=delta_t_s, dist_tol_ft=dist_tol_ft
    )
    whistled_contacts = int((matched_df["whistle"] == 1).sum())

    # Foul-side recall (among fouls with at least one identified player on floor)
    c_by_gp = {
        (str(k[0]), int(k[1])): grp
        for k, grp in contacts_enriched.groupby(["gameId", "period"], sort=False)
    }

    matched_fouls = 0
    eval_fouls = 0
    for _, fr in fouls.iterrows():
        p1 = fr.get("person1_id")
        p2 = fr.get("person2_id")
        pids = {int(p) for p in (p1, p2) if pd.notna(p) and int(p) > 0}
        if not pids:
            continue
        eval_fouls += 1
        key = (str(fr["game_id"]), int(fr["period"]))
        cands = c_by_gp.get(key)
        if cands is None or cands.empty:
            continue
        t_foul = float(fr["event_gc_seconds"])
        tm = (cands["gcTime_mid"] >= t_foul - delta_t_s) & (cands["gcTime_mid"] <= t_foul + delta_t_s)
        sub = cands.loc[tm]
        if sub.empty:
            continue
        if len(pids) == 2:
            pa, pb = sorted(pids)
            pair_hit = (
                ((sub["player_a"] == pa) & (sub["player_b"] == pb))
                | ((sub["player_a"] == pb) & (sub["player_b"] == pa))
            )
            hit = bool(pair_hit.any())
        else:
            p0 = next(iter(pids))
            hit = bool(((sub["player_a"] == p0) | (sub["player_b"] == p0)).any())

        if hit and dist_tol_ft is not None and pd.notna(fr.get("play_loc_x_ft")) and pd.notna(fr.get("play_loc_y_ft")):
            fx, fy = float(fr["play_loc_x_ft"]), float(fr["play_loc_y_ft"])
            if "contact_x" in sub.columns and sub["contact_x"].notna().any():
                d = np.hypot(sub["contact_x"] - fx, sub["contact_y"] - fy)
                hit = bool((d <= dist_tol_ft).any())

        if hit:
            matched_fouls += 1

    return {
        "total_fouls": eval_fouls,
        "matched_fouls": matched_fouls,
        "total_contacts": len(contacts_enriched),
        "whistled_contacts": whistled_contacts,
        "foul_recall": round(matched_fouls / max(eval_fouls, 1), 4),
        "whistle_rate": round(whistled_contacts / max(len(contacts_enriched), 1), 4),
    }


def evaluate_against_manual_labels(
    contacts: pd.DataFrame,
    manual_labels: pd.DataFrame,
    *,
    frame_tol: int = 12,
) -> dict:
    """Compute precision, recall, and F1 on human-labeled contact clips.

    Expects ``manual_labels`` with columns: ``gameId, frameId, personId_a,
    personId_b, label`` where ``label`` is ``True Contact`` or ``False Positive``.
    """
    valid = manual_labels[manual_labels["label"].isin(["True Contact", "False Positive"])].copy()
    if valid.empty:
        return {"n_eval": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "precision": np.nan, "recall": np.nan, "f1": np.nan}

    valid["gameId"] = valid["gameId"].astype(str).str.zfill(10)
    contacts_gid = contacts["gameId"].astype(str).str.zfill(10) if not contacts.empty else pd.Series(dtype=str)
    tp = fp = fn = tn = 0

    for _, row in valid.iterrows():
        gid = str(row["gameId"]).zfill(10)
        fid = int(row["frameId"])
        pa, pb = sorted([int(row["personId_a"]), int(row["personId_b"])])
        if contacts.empty:
            detected = False
        else:
            m = (
                (contacts_gid == gid)
                & (
                    ((contacts["player_a"] == pa) & (contacts["player_b"] == pb))
                    | ((contacts["player_a"] == pb) & (contacts["player_b"] == pa))
                )
                & (contacts["frameId_start"] <= fid + frame_tol)
                & (contacts["frameId_end"] >= fid - frame_tol)
            )
            detected = bool(m.any())

        is_true = row["label"] == "True Contact"
        if is_true and detected:
            tp += 1
        elif not is_true and detected:
            fp += 1
        elif is_true and not detected:
            fn += 1
        else:
            tn += 1

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n_eval": len(valid),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def run_2d_vs_3d_ablation(
    pairs: pd.DataFrame,
    players: pd.DataFrame,
    pbp: pd.DataFrame | None = None,
    manual_labels: pd.DataFrame | None = None,
    config_3d: DetectionConfig | None = None,
) -> pd.DataFrame:
    """Compare 2D body-centroid baseline vs. 3D world-space skeletal detector."""
    from src.contact_time import enrich_contacts_with_time

    cfg_3d = config_3d or DetectionConfig()
    cfg_2d_no_pace = DetectionConfig(
        body_dist_thresh=cfg_3d.body_dist_thresh,
        joint_dist_thresh=999.0,  # disable 3D joint constraint
        speed_thresh=cfg_3d.speed_thresh,
        min_contact_frames=cfg_3d.min_contact_frames,
        filter_transition_pace=False,
    )
    cfg_2d_pace = DetectionConfig(
        body_dist_thresh=cfg_3d.body_dist_thresh,
        joint_dist_thresh=999.0,
        speed_thresh=cfg_3d.speed_thresh,
        min_contact_frames=cfg_3d.min_contact_frames,
        filter_transition_pace=True,
    )

    variants = [
        ("2D Body-Only (No Pace Filter)", cfg_2d_no_pace),
        ("2D Body + Pace Filter", cfg_2d_pace),
        ("3D World-Space Skeletal + Pace Filter", cfg_3d),
    ]

    rows: list[dict] = []
    for name, cfg in variants:
        c = detect_contacts(pairs, players, config=cfg)
        rec = {
            "variant": name,
            "n_contacts": int(len(c)),
            "total_contact_frames": int(c["n_frames"].sum()) if not c.empty and "n_frames" in c.columns else 0,
            "median_duration_s": round(float(c["duration_s"].median()), 3) if not c.empty else np.nan,
        }
        if pbp is not None and not c.empty and "gcTime" in players.columns:
            ce = enrich_contacts_with_time(c, players)
            f_res = evaluate_contact_vs_fouls(ce, pbp, delta_t_s=1.5, dist_tol_ft=None)
            rec["foul_recall"] = f_res["foul_recall"]
            rec["whistle_rate"] = f_res["whistle_rate"]
        if manual_labels is not None:
            m_res = evaluate_against_manual_labels(c, manual_labels)
            rec["manual_precision"] = m_res["precision"]
            rec["manual_recall"] = m_res["recall"]
            rec["manual_f1"] = m_res["f1"]
        rows.append(rec)

    return pd.DataFrame(rows)
