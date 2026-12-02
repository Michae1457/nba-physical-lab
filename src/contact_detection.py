"""
contact_detection.py — 3D world-space contact detection & tactical classification.

Fixes over legacy detector
--------------------------
1. Immutable ``DetectionConfig`` dataclass instead of mutating module globals.
2. True 30 Hz timing (``FRAME_DT_S = 1/30``) for duration & pre/post windows.
3. Signed ``cos(bearing_a - bearing_b) > pace_cos_align`` in the transition-pace
   filter (removing ``.abs()`` which accidentally suppressed head-on collisions).
4. Optional gap tolerance (``max_gap_frames``) so single-frame flicker does not
   fragment one physical episode into multiple events.
5. Pre-contact peak closing speed & contact delta-v impulse computed directly
   for every episode (avoiding signed mean cancellation).
6. Ball-proximity + 3D anatomical zone + body-orientation tactical classifier.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.preprocessing import FRAME_DT_S


@dataclass(frozen=True)
class DetectionConfig:
    """Parameters governing frame-level filtering, run grouping, and typing."""

    body_dist_thresh: float = 3.2          # ft — player centers
    joint_dist_thresh: float = 1.15        # ft — world-space 3D min joint dist
    speed_thresh: float = 2.0              # ft/s — at least one player moving (30 Hz)
    min_contact_frames: int = 5            # 5 frames at 30 Hz (~0.167 s)
    max_gap_frames: int = 2                # frameId step <= 4 bridges 1 missing frame

    # Transition-pace filter (same-direction sprint alongside without closing)
    filter_transition_pace: bool = True
    pace_min_speed: float = 3.0            # ft/s
    pace_cos_align: float = 0.90           # signed cos(Δbearing) > 0.90 (~25 deg)
    pace_max_approach: float = 1.2         # ft/s

    # Tactical classification parameters (30 Hz scale)
    screen_speed_low: float = 2.5          # ft/s — stationary / braced screener
    screen_speed_high: float = 4.0         # ft/s — moving defender / cutter
    on_ball_radius_ft: float = 4.5         # ft — ball within 4.5 ft of contact pair
    screen_ball_radius_ft: float = 12.0    # ft — on-ball vs off-ball screen cutoff
    drive_speed_thresh: float = 6.2        # ft/s — attacking speed
    drive_closing_thresh: float = 2.0      # ft/s — pre-contact closing speed
    post_basket_x: float = 30.0            # ft — true paint / low-post x cutoff
    post_basket_y: float = 11.0            # ft — lane / low-block width
    post_max_speed: float = 6.5            # ft/s — distinguish post/boxout from full-speed drive
    post_min_duration_s: float = 0.30      # s
    handcheck_zone_margin_ft: float = 0.25 # arm_to_torso closer than torso_to_torso


DEFAULT_CONFIG = DetectionConfig()


def _merge_player_features(
    pairs: pd.DataFrame,
    players: pd.DataFrame,
) -> pd.DataFrame:
    """Attach per-player kinematics & pose columns onto each side of pair rows."""
    pcols = [
        "gameId", "frameId", "personId",
        "speed", "x", "y", "vx", "vy",
        "bearing", "accel_mag_ft_s2",
        "period", "gcTime",
        "hip_height", "lean_angle", "stance_width", "facing_angle",
    ]
    keep = [c for c in pcols if c in players.columns]
    p = players[keep].drop_duplicates(subset=["gameId", "frameId", "personId"]).copy()
    p["gameId"] = p["gameId"].astype(str)

    out = pairs.copy()
    out["gameId"] = out["gameId"].astype(str)

    for side, pid_col in (("a", "personId_a"), ("b", "personId_b")):
        need_cols = [
            c for c in keep
            if c not in ("gameId", "frameId", "personId")
            and f"{c}_{side}" not in out.columns
        ]
        if not need_cols:
            continue
        sub = p[["gameId", "frameId", "personId"] + need_cols].rename(
            columns={
                "personId": pid_col,
                **{c: f"{c}_{side}" for c in need_cols},
            }
        )
        out = out.merge(sub, on=["gameId", "frameId", pid_col], how="left")

    if "period" not in out.columns:
        if "period_a" in out.columns:
            out["period"] = out["period_a"]
        elif "period_b" in out.columns:
            out["period"] = out["period_b"]

    return out


def transition_pace_mask(
    pairs: pd.DataFrame,
    cfg: DetectionConfig = DEFAULT_CONFIG,
) -> pd.Series:
    """Identify same-direction side-by-side sprints that are not converging.

    Uses signed ``cos(bearing_a - bearing_b)`` so opposite-direction / head-on
    collisions (``cos ≈ -1``) are never falsely suppressed.
    """
    if "bearing_a" not in pairs.columns or "bearing_b" not in pairs.columns:
        return pd.Series(False, index=pairs.index)

    ba = pairs["bearing_a"].to_numpy(dtype=np.float64)
    bb = pairs["bearing_b"].to_numpy(dtype=np.float64)
    sa = pairs["speed_a"].fillna(0.0).to_numpy(dtype=np.float64)
    sb = pairs["speed_b"].fillna(0.0).to_numpy(dtype=np.float64)
    appr = (
        pairs["approach_speed"].fillna(0.0).to_numpy(dtype=np.float64)
        if "approach_speed" in pairs.columns
        else np.zeros(len(pairs), dtype=np.float64)
    )

    has_b = np.isfinite(ba) & np.isfinite(bb)
    cos_align = np.cos(ba - bb)  # +1 = exact same direction, -1 = head-on
    mask = (
        has_b
        & (sa > cfg.pace_min_speed)
        & (sb > cfg.pace_min_speed)
        & (cos_align > cfg.pace_cos_align)
        & (np.abs(appr) < cfg.pace_max_approach)
    )
    return pd.Series(mask, index=pairs.index)


def label_qualifying_frames(
    pairs: pd.DataFrame,
    cfg: DetectionConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """Flag pair-frame rows satisfying 3D proximity, motion, and transition filters."""
    out = pairs.copy()
    crit1 = out["body_dist"] < cfg.body_dist_thresh
    sa = out["speed_a"].fillna(0.0) if "speed_a" in out.columns else 0.0
    sb = out["speed_b"].fillna(0.0) if "speed_b" in out.columns else 0.0
    crit2 = (sa > cfg.speed_thresh) | (sb > cfg.speed_thresh)
    crit3 = out["joint_dist_min"] < cfg.joint_dist_thresh

    qual = crit1 & crit2 & crit3
    if cfg.filter_transition_pace:
        pace = transition_pace_mask(out, cfg)
        out["transition_pace"] = pace
        out["qualifies"] = qual & ~pace
    else:
        out["transition_pace"] = False
        out["qualifies"] = qual
    return out


def _empty_contacts_df() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "gameId",
            "period",
            "frameId_start",
            "frameId_end",
            "n_frames",
            "player_a",
            "player_b",
            "contact_type",
            "coarse_type",
            "dominant_zone",
            "duration_s",
            "pre_peak_closing_speed",
            "approach_speed",
            "mean_body_dist",
            "min_body_dist",
            "mean_joint_dist",
            "min_joint_dist",
            "min_arm_torso_dist",
            "min_torso_torso_dist",
            "min_lower_body_dist",
            "ball_dist_min",
            "is_on_ball",
            "contact_x",
            "contact_y",
            "speed_a_start",
            "speed_b_start",
            "delta_v_a",
            "delta_v_b",
            "peak_accel_a",
            "peak_accel_b",
            "initiator_id",
            "absorber_id",
        ]
    )


def _classify_episode(
    *,
    speed_a_pre: float,
    speed_b_pre: float,
    pre_peak_closing: float,
    duration_s: float,
    contact_x: float,
    contact_y: float,
    ball_dist: float,
    min_arm_torso: float,
    min_torso_torso: float,
    min_lower: float,
    delta_v_a: float,
    delta_v_b: float,
    cfg: DetectionConfig,
) -> tuple[str, str]:
    """Return ``(fine_contact_type, coarse_contact_type)``."""
    on_ball = np.isfinite(ball_dist) and (ball_dist <= cfg.on_ball_radius_ft)

    # 1. Screen: one player anchored / slow, other moving fast
    a_slow_b_fast = speed_a_pre < cfg.screen_speed_low and speed_b_pre > cfg.screen_speed_high
    b_slow_a_fast = speed_b_pre < cfg.screen_speed_low and speed_a_pre > cfg.screen_speed_high
    if a_slow_b_fast or b_slow_a_fast:
        near_ball = np.isfinite(ball_dist) and (ball_dist <= cfg.screen_ball_radius_ft)
        fine = "on_ball_screen" if near_ball else "off_ball_screen"
        return fine, "screen"

    # 2. Drive contact: on-ball high speed + closing/impulse (checked BEFORE post_boxout!)
    max_spd = np.nanmax([speed_a_pre, speed_b_pre])
    max_dv = np.nanmax([delta_v_a, delta_v_b])
    if on_ball and max_spd >= cfg.drive_speed_thresh and (
        (np.isfinite(pre_peak_closing) and pre_peak_closing >= cfg.drive_closing_thresh)
        or (np.isfinite(max_dv) and max_dv >= 2.0)
    ):
        return "drive", "drive"

    # 3. Post / box-out: inside paint/low-block at moderate speeds with sustained or lower-body lock
    in_paint = (
        np.isfinite(contact_x)
        and np.isfinite(contact_y)
        and abs(contact_x) >= cfg.post_basket_x
        and abs(contact_y) <= cfg.post_basket_y
    )
    if (
        in_paint
        and max_spd < cfg.post_max_speed
        and (duration_s >= cfg.post_min_duration_s or (np.isfinite(min_lower) and min_lower < 1.0))
    ):
        return "post_boxout", "post_boxout"

    # 4. Arm-to-torso hand-checking / off-ball chucking vs torso body bump
    if (
        np.isfinite(min_arm_torso)
        and np.isfinite(min_torso_torso)
        and min_arm_torso + cfg.handcheck_zone_margin_ft < min_torso_torso
    ):
        return "handcheck_bump", "perimeter_bump"

    if (
        (np.isfinite(min_torso_torso) and min_torso_torso <= 1.25)
        or (np.isfinite(min_lower) and min_lower <= 1.25)
    ):
        return "body_bump", "perimeter_bump"

    return "general", "general"


def detect_contacts(
    pairs: pd.DataFrame,
    players: pd.DataFrame,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """Detect and classify physical opponent contact episodes.

    Parameters
    ----------
    pairs:
        Output of :func:`~src.features.proximity.compute_pairwise_distances`
        enriched with ``approach_speed`` from :func:`~src.features.kinematics.compute_approach_speed`.
    players:
        Preprocessed per-player DataFrame (30 Hz kinematics + optional orientation).
    config:
        :class:`DetectionConfig` parameters.
    """
    if pairs.empty:
        return _empty_contacts_df()

    merged = _merge_player_features(pairs, players)
    labeled = label_qualifying_frames(merged, config)

    qual = labeled.loc[labeled["qualifies"]].copy()
    if qual.empty:
        return _empty_contacts_df()

    # Pre-index `labeled` by (gameId, personId_a, personId_b) for fast pre/post window lookups
    sort_cols = ["gameId", "personId_a", "personId_b", "frameId"]
    labeled_sorted = labeled.sort_values(sort_cols, kind="mergesort")
    pair_groups: dict[tuple[str, int, int], pd.DataFrame] = {
        (str(k[0]), int(k[1]), int(k[2])): grp.reset_index(drop=True)
        for k, grp in labeled_sorted.groupby(["gameId", "personId_a", "personId_b"], sort=False)
    }

    qual = qual.sort_values(sort_cols, kind="mergesort")
    step_limit = 2 * (1 + max(0, config.max_gap_frames))

    events: list[dict] = []
    for (game_id, pid_a, pid_b), grp in qual.groupby(["gameId", "personId_a", "personId_b"], sort=False):
        fids = grp["frameId"].to_numpy()
        if fids.size == 0:
            continue

        # Split across period changes OR frameId gaps larger than step_limit
        if "period" in grp.columns:
            pers = grp["period"].to_numpy()
            break_mask = (np.diff(fids) > step_limit) | (pers[1:] != pers[:-1])
        else:
            break_mask = np.diff(fids) > step_limit

        splits = np.where(break_mask)[0] + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, len(fids)]

        full_pair = pair_groups.get((str(game_id), int(pid_a), int(pid_b)))

        for s, e in zip(starts, ends):
            n_frames = int(e - s)
            if n_frames < config.min_contact_frames:
                continue

            run = grp.iloc[s:e]
            f_start = int(run["frameId"].iloc[0])
            f_end = int(run["frameId"].iloc[-1])
            duration_s = float(((f_end - f_start) // 2 + 1) * FRAME_DT_S)
            period_val = int(run["period"].iloc[0]) if "period" in run.columns and pd.notna(run["period"].iloc[0]) else np.nan

            # Window around contact start for pre-contact closing speed and delta-v
            pre_peak_closing = np.nan
            speed_a_pre = float(run["speed_a"].iloc[0]) if "speed_a" in run.columns and pd.notna(run["speed_a"].iloc[0]) else np.nan
            speed_b_pre = float(run["speed_b"].iloc[0]) if "speed_b" in run.columns and pd.notna(run["speed_b"].iloc[0]) else np.nan
            delta_v_a = np.nan
            delta_v_b = np.nan
            peak_acc_a = float(run["accel_mag_ft_s2_a"].max()) if "accel_mag_ft_s2_a" in run.columns and run["accel_mag_ft_s2_a"].notna().any() else np.nan
            peak_acc_b = float(run["accel_mag_ft_s2_b"].max()) if "accel_mag_ft_s2_b" in run.columns and run["accel_mag_ft_s2_b"].notna().any() else np.nan

            if full_pair is not None:
                fp_fids = full_pair["frameId"].to_numpy()
                # Pre-contact window: [f_start - 12, f_start + 2] (~0.4 s)
                pre_m = (fp_fids >= f_start - 12) & (fp_fids <= f_start + 2)
                if np.any(pre_m):
                    pre_df = full_pair.loc[pre_m]
                    if "approach_speed" in pre_df.columns and pre_df["approach_speed"].notna().any():
                        pre_peak_closing = float(pre_df["approach_speed"].max())
                    if "speed_a" in pre_df.columns and pre_df["speed_a"].notna().any():
                        speed_a_pre = float(pre_df["speed_a"].iloc[: min(6, len(pre_df))].mean())
                    if "speed_b" in pre_df.columns and pre_df["speed_b"].notna().any():
                        speed_b_pre = float(pre_df["speed_b"].iloc[: min(6, len(pre_df))].mean())

                # Impulse delta-v: vector velocity change from pre-contact [-8, -2] to post-contact [+2, +10]
                if all(c in full_pair.columns for c in ("vx_a", "vy_a", "vx_b", "vy_b")):
                    m_pre_v = (fp_fids >= f_start - 8) & (fp_fids <= f_start)
                    m_post_v = (fp_fids >= f_end) & (fp_fids <= f_end + 10)
                    if np.any(m_pre_v) and np.any(m_post_v):
                        vxa0 = full_pair.loc[m_pre_v, "vx_a"].mean()
                        vya0 = full_pair.loc[m_pre_v, "vy_a"].mean()
                        vxa1 = full_pair.loc[m_post_v, "vx_a"].mean()
                        vya1 = full_pair.loc[m_post_v, "vy_a"].mean()
                        if np.isfinite([vxa0, vya0, vxa1, vya1]).all():
                            delta_v_a = float(np.hypot(vxa1 - vxa0, vya1 - vya0))

                        vxb0 = full_pair.loc[m_pre_v, "vx_b"].mean()
                        vyb0 = full_pair.loc[m_pre_v, "vy_b"].mean()
                        vxb1 = full_pair.loc[m_post_v, "vx_b"].mean()
                        vyb1 = full_pair.loc[m_post_v, "vy_b"].mean()
                        if np.isfinite([vxb0, vyb0, vxb1, vyb1]).all():
                            delta_v_b = float(np.hypot(vxb1 - vxb0, vyb1 - vyb0))

                    m_win = (fp_fids >= f_start - 6) & (fp_fids <= f_end + 6)
                    if np.any(m_win):
                        if "accel_mag_ft_s2_a" in full_pair.columns and full_pair.loc[m_win, "accel_mag_ft_s2_a"].notna().any():
                            peak_acc_a = float(full_pair.loc[m_win, "accel_mag_ft_s2_a"].max())
                        if "accel_mag_ft_s2_b" in full_pair.columns and full_pair.loc[m_win, "accel_mag_ft_s2_b"].notna().any():
                            peak_acc_b = float(full_pair.loc[m_win, "accel_mag_ft_s2_b"].max())

            # Closest-contact midpoint coordinates
            idx_min = run["joint_dist_min"].idxmin()
            min_row = run.loc[idx_min]
            cx = float((min_row["x_a"] + min_row["x_b"]) / 2.0) if ("x_a" in run.columns and "x_b" in run.columns) else np.nan
            cy = float((min_row["y_a"] + min_row["y_b"]) / 2.0) if ("y_a" in run.columns and "y_b" in run.columns) else np.nan

            min_arm = float(run["arm_to_torso_dist"].min()) if "arm_to_torso_dist" in run.columns and run["arm_to_torso_dist"].notna().any() else np.nan
            min_torso = float(run["torso_to_torso_dist"].min()) if "torso_to_torso_dist" in run.columns and run["torso_to_torso_dist"].notna().any() else np.nan
            min_lower = float(run["lower_body_dist"].min()) if "lower_body_dist" in run.columns and run["lower_body_dist"].notna().any() else np.nan
            ball_min = float(run["ball_dist_min"].min()) if "ball_dist_min" in run.columns and run["ball_dist_min"].notna().any() else np.nan
            dom_zone = str(min_row["contact_zone"]) if "contact_zone" in min_row.index and pd.notna(min_row["contact_zone"]) else "unknown"

            mean_appr = float(run["approach_speed"].mean()) if "approach_speed" in run.columns and run["approach_speed"].notna().any() else np.nan

            fine_type, coarse_type = _classify_episode(
                speed_a_pre=speed_a_pre if np.isfinite(speed_a_pre) else 0.0,
                speed_b_pre=speed_b_pre if np.isfinite(speed_b_pre) else 0.0,
                pre_peak_closing=pre_peak_closing,
                duration_s=duration_s,
                contact_x=cx,
                contact_y=cy,
                ball_dist=ball_min,
                min_arm_torso=min_arm,
                min_torso_torso=min_torso,
                min_lower=min_lower,
                delta_v_a=delta_v_a,
                delta_v_b=delta_v_b,
                cfg=config,
            )

            # Heuristic initiator vs absorber:
            # In a screen, the screener is slow (initiator of screen action) & defender absorbs Δv;
            # otherwise the player moving faster pre-contact is initiator and larger Δv is absorber.
            initiator_id: int | float = np.nan
            absorber_id: int | float = np.nan
            if coarse_type == "screen":
                if speed_a_pre <= speed_b_pre:
                    initiator_id, absorber_id = int(pid_a), int(pid_b)
                else:
                    initiator_id, absorber_id = int(pid_b), int(pid_a)
            elif np.isfinite(delta_v_a) and np.isfinite(delta_v_b):
                if delta_v_a >= delta_v_b:
                    absorber_id, initiator_id = int(pid_a), int(pid_b)
                else:
                    absorber_id, initiator_id = int(pid_b), int(pid_a)

            events.append(
                {
                    "gameId": str(game_id),
                    "period": period_val,
                    "frameId_start": f_start,
                    "frameId_end": f_end,
                    "n_frames": n_frames,
                    "player_a": int(pid_a),
                    "player_b": int(pid_b),
                    "contact_type": fine_type,
                    "coarse_type": coarse_type,
                    "dominant_zone": dom_zone,
                    "duration_s": round(duration_s, 3),
                    "pre_peak_closing_speed": round(pre_peak_closing, 3) if np.isfinite(pre_peak_closing) else np.nan,
                    "approach_speed": round(mean_appr, 3) if np.isfinite(mean_appr) else np.nan,
                    "mean_body_dist": round(float(run["body_dist"].mean()), 3),
                    "min_body_dist": round(float(run["body_dist"].min()), 3),
                    "mean_joint_dist": round(float(run["joint_dist_min"].mean()), 3),
                    "min_joint_dist": round(float(run["joint_dist_min"].min()), 3),
                    "min_arm_torso_dist": round(min_arm, 3) if np.isfinite(min_arm) else np.nan,
                    "min_torso_torso_dist": round(min_torso, 3) if np.isfinite(min_torso) else np.nan,
                    "min_lower_body_dist": round(min_lower, 3) if np.isfinite(min_lower) else np.nan,
                    "ball_dist_min": round(ball_min, 3) if np.isfinite(ball_min) else np.nan,
                    "is_on_ball": bool(np.isfinite(ball_min) and ball_min <= config.on_ball_radius_ft),
                    "contact_x": round(cx, 2) if np.isfinite(cx) else np.nan,
                    "contact_y": round(cy, 2) if np.isfinite(cy) else np.nan,
                    "speed_a_start": round(speed_a_pre, 3) if np.isfinite(speed_a_pre) else np.nan,
                    "speed_b_start": round(speed_b_pre, 3) if np.isfinite(speed_b_pre) else np.nan,
                    "delta_v_a": round(delta_v_a, 3) if np.isfinite(delta_v_a) else np.nan,
                    "delta_v_b": round(delta_v_b, 3) if np.isfinite(delta_v_b) else np.nan,
                    "peak_accel_a": round(peak_acc_a, 2) if np.isfinite(peak_acc_a) else np.nan,
                    "peak_accel_b": round(peak_acc_b, 2) if np.isfinite(peak_acc_b) else np.nan,
                    "initiator_id": initiator_id,
                    "absorber_id": absorber_id,
                }
            )

    if not events:
        return _empty_contacts_df()

    return pd.DataFrame(events).sort_values(["gameId", "frameId_start"]).reset_index(drop=True)
