"""Unit tests for 30 Hz preprocessing, world-space 3D joint proximity, and facing vector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.body_orientation import compute_body_orientation, compute_relative_facing
from src.features.kinematics import compute_approach_speed
from src.features.proximity import compute_pairwise_distances
from src.preprocessing import FRAME_DT_S, INCHES_TO_FEET, preprocess


def _make_player_row(
    *,
    game_id: str = "0022500001",
    period: int = 1,
    frame_id: int,
    person_id: int,
    team_id: int,
    x: float,
    y: float,
    z: float = 3.2,
    facing_dx: float = 1.0,
    facing_dy: float = 0.0,
    arm_reach_x: float = 0.0,
    arm_reach_y: float = 0.0,
    ball_x: float = 0.0,
    ball_y: float = 0.0,
) -> dict:
    """Create a realistic skeletal row in raw inches for joints and feet for (x, y, z)."""
    # Unit forward & lateral (L->R) vectors
    f_norm = np.hypot(facing_dx, facing_dy) or 1.0
    fx, fy = facing_dx / f_norm, facing_dy / f_norm
    # Recall empirically verified convention: rotating L->R shoulder vector by +90 deg gives forward.
    # Thus L->R shoulder vector is forward rotated by -90 deg: (fy, -fx).
    sx, sy = fy, -fx

    def _in(px: float, py: float, pz: float) -> np.ndarray:
        return np.array([px / INCHES_TO_FEET, py / INCHES_TO_FEET, pz / INCHES_TO_FEET], dtype=float)

    return {
        "gameId": game_id,
        "period": period,
        "frameId": frame_id,
        "gcTime": 700.0 - (frame_id / 2) * FRAME_DT_S,
        "personId": person_id,
        "teamId": team_id,
        "x": x,
        "y": y,
        "z": z,
        "ballX": ball_x,
        "ballY": ball_y,
        "ballZ": 4.0,
        "joints.midHip": _in(x, y, 3.1),
        "joints.lHip": _in(x - 0.4 * sx, y - 0.4 * sy, 3.1),
        "joints.rHip": _in(x + 0.4 * sx, y + 0.4 * sy, 3.1),
        "joints.neck": _in(x, y, 4.9),
        "joints.nose": _in(x + 0.35 * fx, y + 0.35 * fy, 5.4),
        "joints.lShoulder": _in(x - 0.7 * sx, y - 0.7 * sy, 4.7),
        "joints.rShoulder": _in(x + 0.7 * sx, y + 0.7 * sy, 4.7),
        "joints.lElbow": _in(x - 0.7 * sx + 0.5 * arm_reach_x, y - 0.7 * sy + 0.5 * arm_reach_y, 4.0),
        "joints.rElbow": _in(x + 0.7 * sx + 0.5 * arm_reach_x, y + 0.7 * sy + 0.5 * arm_reach_y, 4.0),
        "joints.lWrist": _in(x - 0.7 * sx + arm_reach_x, y - 0.7 * sy + arm_reach_y, 3.6),
        "joints.rWrist": _in(x + 0.7 * sx + arm_reach_x, y + 0.7 * sy + arm_reach_y, 3.6),
        "joints.lKnee": _in(x - 0.4 * sx, y - 0.4 * sy, 1.6),
        "joints.rKnee": _in(x + 0.4 * sx, y + 0.4 * sy, 1.6),
        "joints.lHeel": _in(x - 0.5 * sx, y - 0.5 * sy, 0.2),
        "joints.rHeel": _in(x + 0.5 * sx, y + 0.5 * sy, 0.2),
    }


def test_30hz_kinematics_and_gap_handling() -> None:
    rows = []
    # Constant velocity 15 ft/s along +x for 8 frames, then gap of 20 frameIds, then 6 frames
    for i in range(8):
        rows.append(_make_player_row(frame_id=100 + 2 * i, person_id=1, team_id=10, x=15.0 * i * FRAME_DT_S, y=0.0))
    for i in range(6):
        rows.append(_make_player_row(frame_id=200 + 2 * i, person_id=1, team_id=10, x=20.0 + 9.0 * i * FRAME_DT_S, y=0.0))

    pre = preprocess(pd.DataFrame(rows))
    seg1 = pre[pre["frameId"] < 150]
    seg2 = pre[pre["frameId"] >= 200]
    assert np.allclose(seg1["speed"], 15.0, atol=1e-4)
    assert np.allclose(seg2["speed"], 9.0, atol=1e-4)
    assert np.allclose(seg1["accel_mag_ft_s2"], 0.0, atol=1e-4)

    # Duplicate rows from overlapping PBP windows must be deduplicated cleanly
    dup_df = pd.concat([pd.DataFrame(rows), pd.DataFrame(rows[:4])], ignore_index=True)
    pre_dup = preprocess(dup_df)
    assert len(pre_dup) == len(pre)
    assert np.allclose(pre_dup["speed"], pre["speed"], equal_nan=True)


def test_world_space_3d_joint_proximity_never_collapses_origin() -> None:
    # Two opponents standing 12 ft apart with identical relative poses MUST stay ~11+ ft apart in joint space
    rows = [
        _make_player_row(frame_id=100, person_id=1, team_id=10, x=0.0, y=0.0),
        _make_player_row(frame_id=100, person_id=2, team_id=20, x=12.0, y=0.0),
        # Frame 102: 2.2 ft apart and player 1 reaches arm 1.5 ft toward player 2 -> arm-to-torso ~ 0.7 ft
        _make_player_row(frame_id=102, person_id=1, team_id=10, x=0.0, y=0.0, arm_reach_x=1.5),
        _make_player_row(frame_id=102, person_id=2, team_id=20, x=2.2, y=0.0),
    ]
    pre = preprocess(pd.DataFrame(rows))
    pairs = compute_pairwise_distances(pre, opponent_only=True, joint_eval_body_cutoff=None)

    far_row = pairs[pairs["frameId"] == 100].iloc[0]
    near_row = pairs[pairs["frameId"] == 102].iloc[0]

    assert far_row["body_dist"] == pytest.approx(12.0, abs=1e-4)
    assert far_row["joint_dist_min"] > 10.0  # legacy midHip subtraction falsely returned ~0!
    assert near_row["arm_to_torso_dist"] < 1.0
    assert near_row["torso_to_torso_dist"] > 1.3
    assert near_row["contact_zone"] == "arm_torso"


def test_approach_speed_ignores_frame_gaps() -> None:
    rows = [
        _make_player_row(frame_id=100, person_id=1, team_id=10, x=0.0, y=0.0),
        _make_player_row(frame_id=100, person_id=2, team_id=20, x=5.0, y=0.0),
        _make_player_row(frame_id=102, person_id=1, team_id=10, x=0.2, y=0.0),
        _make_player_row(frame_id=102, person_id=2, team_id=20, x=4.9, y=0.0),
        # Gap jump to frame 200
        _make_player_row(frame_id=200, person_id=1, team_id=10, x=1.0, y=0.0),
        _make_player_row(frame_id=200, person_id=2, team_id=20, x=1.5, y=0.0),
    ]
    pre = preprocess(pd.DataFrame(rows))
    pairs = compute_approach_speed(compute_pairwise_distances(pre))
    # Frame 100: NaN; Frame 102: closing at (0.3)/FRAME_DT_S = 9.0 ft/s; Frame 200: NaN due to gap
    assert np.isnan(pairs.loc[pairs["frameId"] == 100, "approach_speed"].iloc[0])
    assert pairs.loc[pairs["frameId"] == 102, "approach_speed"].iloc[0] == pytest.approx(9.0, abs=1e-4)
    assert np.isnan(pairs.loc[pairs["frameId"] == 200, "approach_speed"].iloc[0])


def test_360_forward_facing_orientation() -> None:
    rows = [
        _make_player_row(frame_id=100, person_id=1, team_id=10, x=0.0, y=0.0, facing_dx=1.0, facing_dy=0.0),
        _make_player_row(frame_id=100, person_id=2, team_id=20, x=2.0, y=0.0, facing_dx=-1.0, facing_dy=0.0),
        _make_player_row(frame_id=100, person_id=3, team_id=10, x=0.0, y=2.0, facing_dx=0.0, facing_dy=1.0),
    ]
    pre = preprocess(pd.DataFrame(rows))
    ori = compute_body_orientation(pre)
    f1 = ori[ori["personId"] == 1]["facing_angle"].iloc[0]
    f2 = ori[ori["personId"] == 2]["facing_angle"].iloc[0]
    f3 = ori[ori["personId"] == 3]["facing_angle"].iloc[0]

    assert f1 == pytest.approx(0.0, abs=1e-4)
    assert abs(f2) == pytest.approx(np.pi, abs=1e-4)
    assert f3 == pytest.approx(np.pi / 2, abs=1e-4)

    # Players 1 and 2 are facing directly toward each other -> facing_toward ~ 0 rad
    rel = compute_relative_facing(
        pd.DataFrame([{
            "facing_angle_a": f1, "facing_angle_b": f2,
            "x_a": 0.0, "y_a": 0.0, "x_b": 2.0, "y_b": 0.0,
        }])
    )
    assert rel["facing_toward_b"].iloc[0] == pytest.approx(0.0, abs=1e-4)
    assert rel["facing_toward_a"].iloc[0] == pytest.approx(0.0, abs=1e-4)
