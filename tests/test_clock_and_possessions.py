"""Unit tests for NBA countdown clock windows and score-diff PBP possessions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.contact_time import enrich_contacts_with_time
from src.data_loading import join_skel_pbp, load_pbp, pre_event_window_mask, resolve_actor_team
from src.physicality_value import build_possession_contact_features
from src.possession_outcomes import assign_possession_id, build_possessions


def test_countdown_window_selects_pre_event_frames() -> None:
    gc = np.array([706.0, 704.0, 700.0, 698.0, 694.0])
    mask = pre_event_window_mask(gc, event_gc_seconds=700.0, window_s=5.0)
    # 704.0 and 700.0 are in [700, 705]; 706 is >5s before; 698/694 are AFTER the event!
    assert mask.tolist() == [False, True, True, False, False]


def test_build_possessions_handles_rebound_team_mismatch_and_free_throws() -> None:
    # Home=100, Visitor=200
    # Poss 0 (Home=100): Missed shot -> Visitor defensive rebound (note pbp team_id=100, person1_type=5=Visitor!)
    # Poss 1 (Visitor=200): Shooting foul by Home -> FTs made (no FT row in PBP; score jumps 0->2 on next row)
    # Poss 2 (Home=100): Made 3PT -> score reflected on trailing row
    pbp = pd.DataFrame([
        {
            "game_id": "0022500999", "period": 1, "event_num": 1, "wall_clock_time": 100,
            "period_clock_minutes": 11, "period_clock_seconds": 50.0,
            "event_msg_type": 2, "action_type_description": "Jump Shot", "pbp_description": "Missed",
            "home_team_id": 100, "visitor_team_id": 200, "team_id": 100,
            "person1_id": 1001, "person1_type": 4, "home_score": 0, "visitor_score": 0,
        },
        {
            "game_id": "0022500999", "period": 1, "event_num": 2, "wall_clock_time": 102,
            "period_clock_minutes": 11, "period_clock_seconds": 48.0,
            "event_msg_type": 4, "action_type_description": "Unknown", "pbp_description": "Rebound",
            "home_team_id": 100, "visitor_team_id": 200,
            "team_id": 100,  # <-- NGSS trap! team_id says 100 (shooter), but person1_type=5 says Visitor 200!
            "person1_id": 2001, "person1_type": 5, "home_score": 0, "visitor_score": 0,
        },
        {
            "game_id": "0022500999", "period": 1, "event_num": 3, "wall_clock_time": 112,
            "period_clock_minutes": 11, "period_clock_seconds": 38.0,
            "event_msg_type": 6, "action_type_description": "Shooting", "pbp_description": "Foul: Shooting",
            "home_team_id": 100, "visitor_team_id": 200, "team_id": 200,
            "person1_id": 1002, "person1_type": 4, "home_score": 0, "visitor_score": 0,
        },
        {
            "game_id": "0022500999", "period": 1, "event_num": 6, "wall_clock_time": 140,
            "period_clock_minutes": 11, "period_clock_seconds": 25.0,
            "event_msg_type": 1, "action_type_description": "3PT Jump Shot", "pbp_description": "3PT: Made",
            "home_team_id": 100, "visitor_team_id": 200, "team_id": 100,
            "person1_id": 1001, "person1_type": 4, "home_score": 0, "visitor_score": 2,  # Visitor scored 2 FTs!
        },
        {
            "game_id": "0022500999", "period": 1, "event_num": 7, "wall_clock_time": 150,
            "period_clock_minutes": 11, "period_clock_seconds": 10.0,
            "event_msg_type": 5, "action_type_description": "Bad Pass", "pbp_description": "Turnover",
            "home_team_id": 100, "visitor_team_id": 200, "team_id": 200,
            "person1_id": 2001, "person1_type": 5, "home_score": 3, "visitor_score": 2,  # Home scored 3!
        },
    ])
    pbp["event_gc_seconds"] = pbp["period_clock_minutes"] * 60 + pbp["period_clock_seconds"]
    pbp["actor_team_id"] = resolve_actor_team(pbp)

    poss = build_possessions(pbp)
    assert len(poss) >= 3
    # Poss 0: Home (100), 0 pts, defensive_rebound
    assert poss.iloc[0]["offense_team_id"] == 100.0
    assert poss.iloc[0]["pts_scored"] == 0
    assert poss.iloc[0]["possession_end_type"] == "defensive_rebound"
    # Poss 1: Visitor (200), 2 FT pts, free_throws
    assert poss.iloc[1]["offense_team_id"] == 200.0
    assert poss.iloc[1]["pts_scored"] == 2
    assert poss.iloc[1]["possession_end_type"] == "free_throws"
    # Poss 2: Home (100), 3 pts, made_shot
    assert poss.iloc[2]["offense_team_id"] == 100.0
    assert poss.iloc[2]["pts_scored"] == 3
    assert poss.iloc[2]["possession_end_type"] == "made_shot"

    # Assign a contact at gcTime_mid=698.0 (inside Poss 1 [698, 708]) and check 0-contact possessions stay!
    contacts = pd.DataFrame([{
        "gameId": "0022500999", "period": 1, "frameId_start": 10, "frameId_end": 18,
        "player_a": 1002, "player_b": 2001, "contact_type": "on_ball_screen", "coarse_type": "screen",
        "pre_peak_closing_speed": 4.5, "gcTime_start": 699.0, "gcTime_end": 698.0, "gcTime_mid": 698.5,
    }])
    assigned = assign_possession_id(contacts, poss)
    assert not assigned.iloc[0]["possession_unassigned"]
    assert assigned.iloc[0]["possession_id_matched"] == poss.iloc[1]["possession_id"]

    feats = build_possession_contact_features(assigned, poss)
    # ALL possessions (including 0-contact Poss 0, 2, 3) are preserved!
    assert len(feats) == len(poss)
    assert feats["n_contacts"].sum() == 1
    assert feats.iloc[1]["has_screen"]
    assert not feats.iloc[0]["has_screen"]
