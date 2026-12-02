"""
preprocessing.py — Joint unit normalization (inches -> feet) and 30 Hz kinematics.

Empirical tracking properties (verified across all 10 games)
------------------------------------------------------------
* Player ``x, y, z`` and ``ballX, ballY, ballZ`` are in **world court feet**,
  origin at mid-court.
* All 29 ``joints.*`` columns are in **world court inches** (not sensor-relative);
  dividing by 12 aligns ``joints.midHip / 12`` with ``(x, y, z)`` within ~0.004 ft.
* Raw optical capture runs at 60 Hz and every-other frame (``frameId % 2 == 0``)
  is provided → effective sampling rate is **30.0 Hz** (``FRAME_DT_S = 1/30``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

INCHES_TO_FEET: float = 1.0 / 12.0
FRAME_FPS: float = 30.0
FRAME_DT_S: float = 1.0 / FRAME_FPS  # 0.033333... s per frameId step of 2

JOINT_COLS: list[str] = [
    "joints.lAnkle", "joints.lBigToe", "joints.lEar", "joints.lElbow",
    "joints.lEye", "joints.lHeel", "joints.lHip", "joints.lKnee",
    "joints.lPinky", "joints.lShoulder", "joints.lSmallToe", "joints.lThumb",
    "joints.lWrist", "joints.midHip", "joints.neck", "joints.nose",
    "joints.rAnkle", "joints.rBigToe", "joints.rEar", "joints.rElbow",
    "joints.rEye", "joints.rHeel", "joints.rHip", "joints.rKnee",
    "joints.rPinky", "joints.rShoulder", "joints.rSmallToe", "joints.rThumb",
    "joints.rWrist",
]


def stack_joint_array(series: pd.Series) -> np.ndarray:
    """Convert a Series of 3-element arrays/lists to an ``(N, 3)`` float64 array."""
    n = len(series)
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)
    vals = series.tolist()
    out = np.full((n, 3), np.nan, dtype=np.float64)
    for i, v in enumerate(vals):
        if v is None:
            continue
        if isinstance(v, (np.ndarray, list, tuple)) and len(v) >= 3:
            out[i, 0] = v[0]
            out[i, 1] = v[1]
            out[i, 2] = v[2]
    return out


def normalize_joints(df: pd.DataFrame) -> pd.DataFrame:
    """Convert all present ``joints.*`` columns from inches to feet on a copy."""
    df = df.copy()
    for col in JOINT_COLS:
        if col not in df.columns:
            continue
        arr = stack_joint_array(df[col]) * INCHES_TO_FEET
        # Store as object column of 1D float32/float64 arrays cleanly
        df[col] = list(arr)
    return df


def sort_frames(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate overlapping windows and sort deterministically for kinematics."""
    cols = ["gameId", "personId"]
    if "period" in df.columns:
        cols.append("period")
    cols.append("frameId")
    return (
        df.drop_duplicates(subset=cols, keep="first")
        .sort_values(cols, kind="mergesort")
        .reset_index(drop=True)
    )


def compute_kinematics(
    df: pd.DataFrame,
    *,
    smooth_window: int = 5,
    dt_s: float = FRAME_DT_S,
) -> pd.DataFrame:
    """Compute planar velocity, speed, bearing, and acceleration at 30 Hz.

    Continuous runs are segmented strictly where ``frameId`` increments by 2
    (and within the same ``period`` when present), preventing false spikes across
    5-second pre-event tracking gaps.

    When a continuous segment has at least ``smooth_window`` frames (default 5,
    i.e. 0.133 s), a quadratic Savitzky-Golay filter is applied to ``(x, y)`` to
    suppress sub-inch optical jitter in 2nd derivatives while preserving sharp
    contact impulses.  Shorter runs (2–4 frames) fall back to finite differences.
    """
    df = df.copy()
    n = len(df)
    vx_all = np.full(n, np.nan, dtype=np.float64)
    vy_all = np.full(n, np.nan, dtype=np.float64)
    ax_all = np.full(n, np.nan, dtype=np.float64)
    ay_all = np.full(n, np.nan, dtype=np.float64)
    speed_all = np.full(n, np.nan, dtype=np.float64)
    bearing_all = np.full(n, np.nan, dtype=np.float64)
    accel_tang_all = np.full(n, np.nan, dtype=np.float64)
    accel_mag_all = np.full(n, np.nan, dtype=np.float64)
    hjerk_all = np.full(n, np.nan, dtype=np.float64)

    group_keys = ["gameId", "personId"]
    if "period" in df.columns:
        group_keys.append("period")

    for _, grp in df.groupby(group_keys, sort=False):
        idx = grp.index.to_numpy()
        fids = grp["frameId"].to_numpy()
        xs = grp["x"].to_numpy(dtype=np.float64)
        ys = grp["y"].to_numpy(dtype=np.float64)
        m = len(idx)
        if m < 2:
            continue

        splits = np.where((np.diff(fids) != 2) | ~np.isfinite(xs[1:]) | ~np.isfinite(xs[:-1]) | ~np.isfinite(ys[1:]) | ~np.isfinite(ys[:-1]))[0] + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, m]

        for s, e in zip(starts, ends):
            seg_len = e - s
            if seg_len < 2:
                continue
            seg_idx = idx[s:e]
            sx = xs[s:e]
            sy = ys[s:e]
            if not (np.all(np.isfinite(sx)) and np.all(np.isfinite(sy))):
                continue

            if smooth_window >= 5 and seg_len >= smooth_window:
                vx = savgol_filter(sx, smooth_window, 2, deriv=1, delta=dt_s)
                vy = savgol_filter(sy, smooth_window, 2, deriv=1, delta=dt_s)
                ax = savgol_filter(sx, smooth_window, 2, deriv=2, delta=dt_s)
                ay = savgol_filter(sy, smooth_window, 2, deriv=2, delta=dt_s)
                sp = np.hypot(vx, vy)
                brg = np.arctan2(vy, vx)
                # Tangential acceleration along velocity vector
                a_tang = np.divide(
                    vx * ax + vy * ay,
                    sp,
                    out=np.zeros_like(sp),
                    where=sp > 1e-6,
                )
                a_mag = np.hypot(ax, ay)

                vx_all[seg_idx] = vx
                vy_all[seg_idx] = vy
                ax_all[seg_idx] = ax
                ay_all[seg_idx] = ay
                speed_all[seg_idx] = sp
                bearing_all[seg_idx] = brg
                accel_tang_all[seg_idx] = a_tang
                accel_mag_all[seg_idx] = a_mag

                db = np.diff(brg)
                db = (db + np.pi) % (2.0 * np.pi) - np.pi
                hjerk_all[seg_idx[1:]] = np.abs(db) / dt_s
            else:
                dx = np.diff(sx)
                dy = np.diff(sy)
                vx = dx / dt_s
                vy = dy / dt_s
                sp = np.hypot(vx, vy)
                brg = np.arctan2(dy, dx)

                vx_all[seg_idx[1:]] = vx
                vy_all[seg_idx[1:]] = vy
                speed_all[seg_idx[1:]] = sp
                bearing_all[seg_idx[1:]] = brg

                if seg_len >= 3:
                    dvx = np.diff(vx) / dt_s
                    dvy = np.diff(vy) / dt_s
                    ax_all[seg_idx[2:]] = dvx
                    ay_all[seg_idx[2:]] = dvy
                    accel_tang_all[seg_idx[2:]] = np.diff(sp) / dt_s
                    accel_mag_all[seg_idx[2:]] = np.hypot(dvx, dvy)
                    db = np.diff(brg)
                    db = (db + np.pi) % (2.0 * np.pi) - np.pi
                    hjerk_all[seg_idx[2:]] = np.abs(db) / dt_s

    df["vx"] = vx_all
    df["vy"] = vy_all
    df["ax"] = ax_all
    df["ay"] = ay_all
    df["speed"] = speed_all
    df["bearing"] = bearing_all
    df["acceleration"] = accel_tang_all
    df["accel_mag_ft_s2"] = accel_mag_all
    df["heading_jerk_rad_s"] = hjerk_all
    return df


def preprocess(
    df: pd.DataFrame,
    *,
    smooth_window: int = 5,
    dt_s: float = FRAME_DT_S,
) -> pd.DataFrame:
    """Run full preprocessing: unit normalization -> deterministic sort -> 30 Hz kinematics."""
    df = normalize_joints(df)
    df = sort_frames(df)
    df = compute_kinematics(df, smooth_window=smooth_window, dt_s=dt_s)
    return df
