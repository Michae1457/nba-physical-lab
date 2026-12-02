"""
proximity.py — Vectorized 3D world-space pairwise player & anatomical-zone proximity.

Bug fix over legacy implementation
----------------------------------
All 29 skeletal joints live in the **same world court coordinate system** as
player ``(x, y, z)`` (converted from inches to feet during preprocessing).
Subtracting each player's own ``midHip`` collapsed both players onto the same
origin and destroyed spatial separation.  This module computes true 3D Euclidean
world-space distances in feet across three anatomical interaction zones:

* ``arm_to_torso_dist``   — A's shoulder/elbow/wrist ↔ B's torso (symmetric).
* ``torso_to_torso_dist`` — shoulder/neck/hip ↔ shoulder/neck/hip.
* ``lower_body_dist``     — hip/knee ↔ hip/knee.
* ``joint_dist_min``      — minimum across the three anatomical zones.
* ``contact_zone``        — closest anatomical zone label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import stack_joint_array

ARM_JOINTS: list[str] = [
    "joints.lShoulder",
    "joints.rShoulder",
    "joints.lElbow",
    "joints.rElbow",
    "joints.lWrist",
    "joints.rWrist",
]
TORSO_JOINTS: list[str] = [
    "joints.midHip",
    "joints.lHip",
    "joints.rHip",
    "joints.neck",
    "joints.lShoulder",
    "joints.rShoulder",
]
TORSO_CORE_JOINTS: list[str] = [
    "joints.midHip",
    "joints.lHip",
    "joints.rHip",
    "joints.neck",
]
LOWER_JOINTS: list[str] = [
    "joints.midHip",
    "joints.lHip",
    "joints.rHip",
    "joints.lKnee",
    "joints.rKnee",
]


def _min_zone_dist(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
) -> np.ndarray:
    """Compute pairwise minimum 3D Euclidean distance across joint sets.

    Parameters
    ----------
    coords_a : ndarray of shape (M, Ja, 3)
    coords_b : ndarray of shape (M, Jb, 3)

    Returns
    -------
    ndarray of shape (M,) with ``np.nan`` where no valid joint pair exists.
    """
    if coords_a.shape[0] == 0 or coords_a.shape[1] == 0 or coords_b.shape[1] == 0:
        return np.full(coords_a.shape[0], np.nan, dtype=np.float64)

    # (M, Ja, Jb, 3)
    diff = coords_a[:, :, None, :] - coords_b[:, None, :, :]
    dist = np.linalg.norm(diff, axis=-1)  # (M, Ja, Jb)
    dist = np.where(np.isfinite(dist), dist, np.inf)
    out = np.min(dist, axis=(1, 2))
    return np.where(np.isfinite(out), out, np.nan)


def compute_pairwise_distances(
    df: pd.DataFrame,
    *,
    opponent_only: bool = True,
    team_col: str = "teamId",
    joint_eval_body_cutoff: float | None = 8.0,
) -> pd.DataFrame:
    """Compute per-frame 2D court body distance and 3D world-space joint proximity.

    Parameters
    ----------
    df:
        Preprocessed DataFrame (joints already converted to feet).
    opponent_only:
        If True (default), keep only cross-team pairs.
    team_col:
        Column identifying team membership.
    joint_eval_body_cutoff:
        Optional body-distance pre-filter (ft) before evaluating the 3D joint
        distance tensor.  Pairs farther apart than ``joint_eval_body_cutoff``
        still appear in output with ``joint_dist_min = NaN`` (default ``8.0`` ft,
        well beyond any physically possible human reach contact).  Pass ``None``
        to evaluate 3D joints for every pair.
    """
    if opponent_only and team_col not in df.columns:
        raise ValueError(
            f"opponent_only=True requires {team_col!r} in DataFrame."
        )

    all_needed = list(dict.fromkeys(ARM_JOINTS + TORSO_JOINTS + LOWER_JOINTS))
    present_joints = [c for c in all_needed if c in df.columns]

    # Pre-stack all present joint columns once in O(N)
    joint_stacks: dict[str, np.ndarray] = {
        jc: stack_joint_array(df[jc]) for jc in present_joints
    }

    def _stack_group(joint_list: list[str]) -> np.ndarray | None:
        cols = [c for c in joint_list if c in joint_stacks]
        if not cols:
            return None
        # shape (N, J, 3)
        return np.stack([joint_stacks[c] for c in cols], axis=1)

    arm_arr = _stack_group(ARM_JOINTS)
    torso_core_arr = _stack_group(TORSO_CORE_JOINTS)
    torso_all_arr = _stack_group(TORSO_JOINTS)
    lower_arr = _stack_group(LOWER_JOINTS)

    work = df.reset_index(drop=True)
    has_ball = "ballX" in work.columns and "ballY" in work.columns
    has_period = "period" in work.columns

    gids = work["gameId"].astype(str).to_numpy()
    fids = work["frameId"].to_numpy()
    pids = work["personId"].to_numpy()
    xs = work["x"].to_numpy(dtype=np.float64)
    ys = work["y"].to_numpy(dtype=np.float64)
    teams = work[team_col].to_numpy() if team_col in work.columns else None
    periods = work["period"].to_numpy() if has_period else None
    bx = work["ballX"].to_numpy(dtype=np.float64) if has_ball else None
    by = work["ballY"].to_numpy(dtype=np.float64) if has_ball else None

    # Sort row indices by (gameId, frameId) to iterate frames via contiguous slices
    order = np.lexsort((pids, fids, gids))
    # Build frame group boundaries
    g_ord = gids[order]
    f_ord = fids[order]
    boundaries = np.where((g_ord[1:] != g_ord[:-1]) | (f_ord[1:] != f_ord[:-1]))[0] + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(order)]

    ai_all: list[np.ndarray] = []
    bi_all: list[np.ndarray] = []

    for s, e in zip(starts, ends):
        k = e - s
        if k < 2:
            continue
        r_idx = order[s:e]
        u, v = np.triu_indices(k, k=1)
        ia = r_idx[u]
        ib = r_idx[v]
        if opponent_only and teams is not None:
            ta = teams[ia]
            tb = teams[ib]
            valid_t = pd.notna(ta) & pd.notna(tb) & (ta != tb)
            ia = ia[valid_t]
            ib = ib[valid_t]
        if len(ia) == 0:
            continue
        ai_all.append(ia)
        bi_all.append(ib)

    if not ai_all:
        cols = [
            "gameId", "frameId", "personId_a", "personId_b",
            "body_dist", "arm_to_torso_dist", "torso_to_torso_dist",
            "lower_body_dist", "joint_dist_min", "contact_zone",
        ]
        if has_period:
            cols.insert(1, "period")
        if has_ball:
            cols.extend(["ball_dist_a", "ball_dist_b", "ball_dist_min"])
        return pd.DataFrame(columns=cols)

    idx_a = np.concatenate(ai_all)
    idx_b = np.concatenate(bi_all)

    body_dist = np.hypot(xs[idx_a] - xs[idx_b], ys[idx_a] - ys[idx_b])

    m = len(idx_a)
    arm_dist = np.full(m, np.nan, dtype=np.float64)
    torso_dist = np.full(m, np.nan, dtype=np.float64)
    lower_dist = np.full(m, np.nan, dtype=np.float64)

    if joint_eval_body_cutoff is None:
        eval_mask = np.ones(m, dtype=bool)
    else:
        eval_mask = np.isfinite(body_dist) & (body_dist <= joint_eval_body_cutoff)

    ea = idx_a[eval_mask]
    eb = idx_b[eval_mask]

    if len(ea) > 0:
        if arm_arr is not None and torso_core_arr is not None:
            d_ab = _min_zone_dist(arm_arr[ea], torso_core_arr[eb])
            d_ba = _min_zone_dist(arm_arr[eb], torso_core_arr[ea])
            arm_dist[eval_mask] = np.fmin(d_ab, d_ba)
        if torso_all_arr is not None:
            torso_dist[eval_mask] = _min_zone_dist(torso_all_arr[ea], torso_all_arr[eb])
        if lower_arr is not None:
            lower_dist[eval_mask] = _min_zone_dist(lower_arr[ea], lower_arr[eb])

    stacked = np.column_stack([arm_dist, torso_dist, lower_dist])
    any_valid = np.any(np.isfinite(stacked), axis=1)
    safe_stacked = np.where(np.isfinite(stacked), stacked, np.inf)
    joint_dist_min = np.where(any_valid, np.min(safe_stacked, axis=1), np.nan)
    zone_idx = np.argmin(safe_stacked, axis=1)
    zone_names = np.array(["arm_torso", "torso_torso", "lower_body"], dtype=object)
    contact_zone = np.where(any_valid, zone_names[zone_idx], None)

    out_dict: dict[str, object] = {"gameId": gids[idx_a]}
    if has_period:
        out_dict["period"] = periods[idx_a]
    out_dict.update(
        {
            "frameId": fids[idx_a],
            "personId_a": pids[idx_a],
            "personId_b": pids[idx_b],
            "body_dist": body_dist,
            "arm_to_torso_dist": arm_dist,
            "torso_to_torso_dist": torso_dist,
            "lower_body_dist": lower_dist,
            "joint_dist_min": joint_dist_min,
            "contact_zone": contact_zone,
        }
    )

    if has_ball:
        bd_a = np.hypot(xs[idx_a] - bx[idx_a], ys[idx_a] - by[idx_a])
        bd_b = np.hypot(xs[idx_b] - bx[idx_b], ys[idx_b] - by[idx_b])
        out_dict["ball_dist_a"] = bd_a
        out_dict["ball_dist_b"] = bd_b
        out_dict["ball_dist_min"] = np.fmin(bd_a, bd_b)

    return pd.DataFrame(out_dict)
