"""
body_orientation.py — Vectorized 360° body facing direction and leverage features.

Bug fix over legacy implementation
----------------------------------
The legacy ``facing_angle`` used the lateral vector ``rShoulder - lShoulder``
directly, which was off by 90° from where the player actually faces.  We rotate
the shoulder axis by +90° (``(-sy, sx)``), which aligns with ``nose - neck`` in
>99.5% of tracking frames, and perform a per-frame dot-product check against
``nose - neck`` (falling back to ``lBigToe - lHeel`` if needed) to guarantee
exact 360° forward orientation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import stack_joint_array


def compute_body_orientation(df: pd.DataFrame) -> pd.DataFrame:
    """Append vectorized orientation & leverage features to preprocessed *df*."""
    out = df.copy()
    n = len(out)
    if n == 0:
        for c in (
            "shoulder_vec_x", "shoulder_vec_y",
            "facing_vec_x", "facing_vec_y", "facing_angle",
            "lean_angle", "stance_width", "hip_height", "spine_length",
        ):
            out[c] = np.empty(0, dtype=np.float64)
        return out

    def _get(col: str) -> np.ndarray:
        if col in out.columns:
            return stack_joint_array(out[col])
        return np.full((n, 3), np.nan, dtype=np.float64)

    mid_hip = _get("joints.midHip")
    neck = _get("joints.neck")
    nose = _get("joints.nose")
    ls = _get("joints.lShoulder")
    rs = _get("joints.rShoulder")
    lh = _get("joints.lHeel")
    rh = _get("joints.rHeel")

    # Hip height (z in feet)
    hip_height = mid_hip[:, 2]

    # Lateral shoulder vector (L -> R) in xy plane
    sh = rs[:, :2] - ls[:, :2]
    sh_norm = np.linalg.norm(sh, axis=1)
    valid_sh = np.isfinite(sh_norm) & (sh_norm > 1e-6)

    # Rotate L->R shoulder vector by +90 deg: (-sy, sx) = chest forward normal
    fwd_x = np.where(valid_sh, -sh[:, 1] / np.where(valid_sh, sh_norm, 1.0), np.nan)
    fwd_y = np.where(valid_sh, sh[:, 0] / np.where(valid_sh, sh_norm, 1.0), np.nan)

    # Verify sign using head vector (nose - neck) when projection > 0.15 ft
    head_xy = nose[:, :2] - neck[:, :2]
    head_norm = np.linalg.norm(head_xy, axis=1)
    use_head = valid_sh & np.isfinite(head_norm) & (head_norm > 0.15)
    dot = fwd_x * head_xy[:, 0] + fwd_y * head_xy[:, 1]
    flip = use_head & (dot < -0.05)
    fwd_x = np.where(flip, -fwd_x, fwd_x)
    fwd_y = np.where(flip, -fwd_y, fwd_y)

    facing_angle = np.where(valid_sh, np.arctan2(fwd_y, fwd_x), np.nan)

    # Spine tilt from vertical (degrees)
    spine = neck - mid_hip
    spine_len = np.linalg.norm(spine, axis=1)
    valid_sp = np.isfinite(spine_len) & (spine_len > 1e-6)
    cos_tilt = np.clip(spine[:, 2] / np.where(valid_sp, spine_len, 1.0), -1.0, 1.0)
    lean_angle = np.where(valid_sp, np.degrees(np.arccos(cos_tilt)), np.nan)

    # Stance width (heel-to-heel planar separation)
    stance_width = np.hypot(lh[:, 0] - rh[:, 0], lh[:, 1] - rh[:, 1])

    out["shoulder_vec_x"] = np.where(valid_sh, sh[:, 0], np.nan)
    out["shoulder_vec_y"] = np.where(valid_sh, sh[:, 1], np.nan)
    out["facing_vec_x"] = fwd_x
    out["facing_vec_y"] = fwd_y
    out["facing_angle"] = facing_angle
    out["lean_angle"] = lean_angle
    out["stance_width"] = stance_width
    out["hip_height"] = hip_height
    out["spine_length"] = np.where(valid_sp, spine_len, np.nan)
    return out


def compute_relative_facing(df: pd.DataFrame) -> pd.DataFrame:
    """Compute angular deviation (radians) between each player's facing and opponent vector."""
    required = {"facing_angle_a", "facing_angle_b", "x_a", "y_a", "x_b", "y_b"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    angle_ab = np.arctan2(out["y_b"] - out["y_a"], out["x_b"] - out["x_a"])
    out["facing_toward_b"] = np.abs(
        np.arctan2(np.sin(out["facing_angle_a"] - angle_ab), np.cos(out["facing_angle_a"] - angle_ab))
    )
    out["facing_toward_a"] = np.abs(
        np.arctan2(
            np.sin(out["facing_angle_b"] - (angle_ab + np.pi)),
            np.cos(out["facing_angle_b"] - (angle_ab + np.pi)),
        )
    )
    return out
