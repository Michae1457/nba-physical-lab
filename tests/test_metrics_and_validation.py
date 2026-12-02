"""Unit tests for role-aware metrics, validation, and 2D vs 3D ablation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.contact_detection import detect_contacts
from src.features.kinematics import compute_approach_speed
from src.features.proximity import compute_pairwise_distances
from src.metrics.composite_score import compute_composite
from src.metrics.rebound_leverage import compute_rebound_leverage
from src.metrics.separation import compute_separation, player_separation_scores
from src.preprocessing import preprocess
from src.validation import evaluate_against_manual_labels, run_2d_vs_3d_ablation
from tests.test_preprocessing_and_geometry import _make_player_row


def test_separation_uses_true_offense_team_not_pair_order() -> None:
    rows = []
    # Team 10 = defense (player 1, sorted first!), Team 20 = offense (player 2, sorted second!)
    # Over 1.5s (45 steps = 90 frameId units), player 2 (offense) separates by +4 ft from player 1
    for i in range(60):
        fid = 100 + 2 * i
        # Contact around fid=100..110 (distance 2 ft); by fid=190 player 2 moves to x=6.0
        x2 = 2.0 if i < 10 else 2.0 + 4.0 * min(1.0, (i - 10) / 35.0)
        rows.append(_make_player_row(frame_id=fid, person_id=1, team_id=10, x=0.0, y=0.0))
        rows.append(_make_player_row(frame_id=fid, person_id=2, team_id=20, x=x2, y=0.0))

    pre = preprocess(pd.DataFrame(rows))
    contacts = pd.DataFrame([{
        "gameId": "0022500001", "period": 1, "frameId_start": 100, "frameId_end": 108,
        "player_a": 1, "player_b": 2, "contact_type": "drive", "offense_team_id": 20.0,
    }])
    sep = compute_separation(contacts, pre)
    assert len(sep) == 1
    assert sep.iloc[0]["offensive_player_id"] == 2
    assert sep.iloc[0]["defender_id"] == 1
    assert sep.iloc[0]["separation_gained_ft"] == pytest.approx(4.0, abs=0.1)

    scores = player_separation_scores(sep, require_confirmed_offense=True)
    assert scores.iloc[0]["personId"] == 2


def test_rebound_leverage_pre_event_window() -> None:
    # Rebound at gc=690.0; player near positive basket x=40.0 at gc=692.0 (in [690, 695])
    rows = [
        _make_player_row(frame_id=100, person_id=7, team_id=10, x=40.0, y=1.0),
        _make_player_row(frame_id=102, person_id=7, team_id=10, x=40.1, y=1.0),
    ]
    pre = preprocess(pd.DataFrame(rows))
    pre["gcTime"] = [692.0, 691.9]
    pre["hip_height"] = [2.9, 2.9]
    pre["lean_angle"] = [15.0, 15.0]
    pre["stance_width"] = [1.8, 1.8]

    pbp = pd.DataFrame([{
        "game_id": "0022500001", "period": 1, "event_num": 5, "event_msg_type": 4,
        "event_gc_seconds": 690.0, "person1_id": 7, "person1_type": 4,
    }])
    reb = compute_rebound_leverage(pre, pbp)
    assert len(reb) == 1
    assert reb.iloc[0]["personId"] == 7
    assert reb.iloc[0]["rebounder_flag"] == 1


def test_ablation_and_manual_label_eval() -> None:
    rows = []
    # Pair 1 & 2: close 2D body_dist (2.4 ft) but NO 3D joint touch (arm reaching away -> world joint > 2.0 ft)
    for i in range(8):
        fid = 100 + 2 * i
        rows.append(_make_player_row(frame_id=fid, person_id=1, team_id=10, x=0.0 + 0.15 * i, y=0.0, arm_reach_x=-1.0))
        rows.append(_make_player_row(frame_id=fid, person_id=2, team_id=20, x=2.4 + 0.15 * i, y=0.0, arm_reach_x=1.0))
    # Pair 3 & 4: genuine 3D contact (head-on)
    for i in range(8):
        fid = 200 + 2 * i
        rows.append(_make_player_row(frame_id=fid, person_id=3, team_id=10, x=0.0, y=0.0))
        rows.append(_make_player_row(frame_id=fid, person_id=4, team_id=20, x=2.2 - 0.1 * i, y=0.0, arm_reach_x=-1.2))

    pre = preprocess(pd.DataFrame(rows))
    pairs = compute_approach_speed(compute_pairwise_distances(pre))
    labels = pd.DataFrame([
        {"gameId": "0022500001", "frameId": 104, "personId_a": 1, "personId_b": 2, "label": "False Positive"},
        {"gameId": "0022500001", "frameId": 204, "personId_a": 3, "personId_b": 4, "label": "True Contact"},
    ])
    ablation = run_2d_vs_3d_ablation(pairs, pre, pbp=None, manual_labels=labels)
    assert len(ablation) == 3
    f1_2d = ablation.iloc[0]["manual_f1"]
    f1_3d = ablation.iloc[2]["manual_f1"]
    assert f1_3d >= f1_2d
    assert f1_3d == 1.0


def test_composite_score_does_not_impute_missing_with_zero() -> None:
    sc = pd.DataFrame({"screener": [1, 2, 3], "screens_set": [5, 5, 5], "avg_displacement_ft": [3.0, 4.0, 5.0]})
    rb = pd.DataFrame({"personId": [1, 2, 3], "rebound_events": [5, 5, 5], "avg_leverage_score": [0.4, 0.6, 0.8], "rebound_rate": [0.2, 0.3, 0.4]})
    comp = compute_composite(
        screen_scores=sc, rebound_scores=rb, min_component_events=3, min_components_for_rank=2
    )
    assert list(comp["personId"]) == [3, 2, 1]
    assert comp["n_components"].iloc[0] == 2
