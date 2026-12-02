"""Unit tests for contact detection, transition-pace sign fix, and tactical typing."""

from __future__ import annotations

import pandas as pd

from src.contact_detection import DetectionConfig, detect_contacts
from src.features.kinematics import compute_approach_speed
from src.features.proximity import compute_pairwise_distances
from src.preprocessing import FRAME_DT_S, preprocess
from tests.test_preprocessing_and_geometry import _make_player_row


def test_transition_pace_keeps_head_on_collisions_and_drops_parallel_sprints() -> None:
    rows = []
    # Scenario A (frames 100..112): Two players sprinting parallel in +x at 12 ft/s, 2.2 ft apart (no closing)
    for i in range(7):
        fid = 100 + 2 * i
        x = 12.0 * i * FRAME_DT_S
        rows.append(_make_player_row(frame_id=fid, person_id=1, team_id=10, x=x, y=0.0, facing_dx=1, facing_dy=0))
        rows.append(_make_player_row(frame_id=fid, person_id=2, team_id=20, x=x, y=2.2, arm_reach_y=-1.4, facing_dx=1, facing_dy=0))

    # Scenario B (frames 300..318): Head-on collision! Player 3 stationary screener, Player 4 runs straight into him
    for i in range(10):
        fid = 300 + 2 * i
        # Player 4 approaches at 7.5 ft/s (0.25 ft/frame) and deflects laterally after contact
        x4 = 3.0 - 0.22 * min(i, 6)
        y4 = 0.0 if i <= 5 else 0.22 * (i - 5)
        rows.append(_make_player_row(frame_id=fid, person_id=3, team_id=10, x=0.0, y=0.0, ball_x=2.0, ball_y=2.0))
        rows.append(_make_player_row(frame_id=fid, person_id=4, team_id=20, x=x4, y=y4, arm_reach_x=-1.2, ball_x=2.0, ball_y=2.0))

    pre = preprocess(pd.DataFrame(rows))
    pairs = compute_approach_speed(compute_pairwise_distances(pre, joint_eval_body_cutoff=8.0))
    contacts = detect_contacts(pairs, pre, config=DetectionConfig())

    # Parallel sprint (1 vs 2) must be filtered out; head-on screen (3 vs 4) must be detected!
    pair_set = {tuple(sorted([int(r.player_a), int(r.player_b)])) for _, r in contacts.iterrows()}
    assert (1, 2) not in pair_set
    assert (3, 4) in pair_set

    screen_ev = contacts[(contacts["player_a"] == 3) & (contacts["player_b"] == 4)].iloc[0]
    assert screen_ev["coarse_type"] == "screen"
    assert screen_ev["contact_type"] == "on_ball_screen"
    assert screen_ev["pre_peak_closing_speed"] > 3.0


def test_head_on_opposite_bearings_not_filtered_by_pace() -> None:
    # Two players running directly toward each other (cos = -1) at close range
    rows = []
    for i in range(7):
        fid = 500 + 2 * i
        rows.append(_make_player_row(frame_id=fid, person_id=11, team_id=10, x=-1.0 + 0.1 * i, y=0.0, arm_reach_x=0.8))
        rows.append(_make_player_row(frame_id=fid, person_id=22, team_id=20, x=1.0 - 0.1 * i, y=0.0, arm_reach_x=-0.8))
    pre = preprocess(pd.DataFrame(rows))
    pairs = compute_approach_speed(compute_pairwise_distances(pre))
    contacts = detect_contacts(pairs, pre)
    assert len(contacts) == 1
    assert contacts.iloc[0]["pre_peak_closing_speed"] > 5.0
