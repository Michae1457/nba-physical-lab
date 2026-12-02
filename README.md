# NBA Physical Lab — 3D Skeletal Contact Detection & Court Telemetry

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-1D4E89.svg)](https://www.python.org/downloads/)
[![Web: React + TypeScript](https://img.shields.io/badge/web-React%20%2B%20TypeScript-C4452B.svg)](https://react.dev/)
[![GitHub Pages](https://img.shields.io/badge/demo-GitHub%20Pages-141618.svg)](https://michae1457.github.io/nba-physical-lab/)

An end-to-end basketball analytics pipeline and static interactive web application for quantifying off-ball and on-ball **physicality** from **30 Hz NBA 3D optical skeletal tracking** (29 world-space anatomical joints per player) and play-by-play (PBP) event data.

---

## Overview

Traditional box scores record only the *outcomes* of physical play—personal fouls, rebounds, and free throws—while missing the sub-second screens, hand-checks, box-outs, and contested drives that shape every possession.

This repository provides:

1. **A vectorized Python tracking engine (`src/`)** that converts 3D skeletal pose data into frame-level anatomical proximity, Savitzky–Golay 30 Hz kinematics, 360° body orientation, rule-based contact episodes, tactical classifications, and player/team physicality metrics.
2. **A score-differential PBP possession engine (`src/possession_outcomes.py`)** that reconstructs offensive possessions and true points per possession (PPP)—including free throws omitted from filtered PBP feeds—to evaluate officiating consistency and possession-level value.
3. **A zero-backend static web application (`web/`)** deployed to GitHub Pages, featuring a 60 fps HTML5 Canvas film room with 11-bone skeletal overlays, an interactive detector calibration lab, player/team leaderboards, and officiating/value analyses.

---

## Interactive Web App

Live site (GitHub Pages): **https://michae1457.github.io/nba-physical-lab/**

| View | Description |
|---|---|
| **Overview** | Editorial project introduction, 3D pipeline safeguards, 10-game contact mix & dataset roster, and an interactive directory explaining every analytical tab. |
| **Film Room** | 60 fps HTML5 Canvas NBA court replay (Full Court & 2.4× Action Zoom) with 10-player trajectories, basketball height, 11-bone skeletal overlays on colliding pairs, and a synchronized clickable distance/speed telemetry strip. |
| **Detector Lab** | 2D-centroid vs. 3D-skeletal ablation scorecard, live threshold sliders (`body_dist`, `3D joint_dist`, `speed`, signed transition-pace filter), 30 Hz feature histograms, and a clickable 5×5 sensitivity heatmap. |
| **Players & Teams** | Sortable percentile leaderboard across screen effectiveness, separation gained, defensive hold, rebound leverage, and normalized kinematic load (`per 100 tracked frames`), plus an interactive two-axis scatter plot and side-by-side comparison drawer. |
| **Officiating & Value** | Whistle-rate stratification by tactical type, ball proximity, anatomical contact zone, and pre-contact closing speed, paired with a matched/FE/placebo possession-value forest plot and positional workload breakdown. |

---

## Architecture & Methodology

```mermaid
flowchart LR
    Raw["Local Tracking Parquets (30 Hz)\n29 World-Space 3D Joints + PBP"] --> Pre["Preprocessing (src/preprocessing.py)\nDeduplication · Inches→Feet · Savitzky–Golay"]
    Pre --> Feat["3D Geometry & Orientation (src/features/)\nArm/Torso/Lower-Body Dist · 360° Facing · Approach"]
    Feat --> Det["Contact Detector (src/contact_detection.py)\nDetectionConfig · Signed Pace Filter · Tactical Typing"]
    Det --> Ext["Extensions & Metrics (src/metrics/, src/)\nPossessions · Fouls · Load Proxy · Composite Z"]
    Ext --> Exp["Static Exporter (scripts/export_web_bundle.py)\nCompact Derived JSON Bundle (~2.1 MB)"]
    Exp --> Web["Editorial Web App (web/)\nVite + React + TS + Canvas 2D → GitHub Pages"]
```

### Core Modeling Choices

- **True 30 Hz Kinematics & Deduplication**: Empirically verified inter-frame spacing across all 10 games is `33.3 ms` (60 Hz capture, every-other frame). Overlapping 5-second PBP windows are deduplicated on `(gameId, period, personId, frameId)` before applying a 5-frame (`0.133 s`) quadratic Savitzky–Golay filter to suppress optical jitter in acceleration derivatives.
- **3D World-Space Anatomical Proximity**: All 29 skeletal joints share the court world coordinate frame (in inches; divided by 12 to feet). Opponent pairs within `8.0 ft` are evaluated across three anatomical zones—`arm_to_torso`, `torso_to_torso`, and `lower_body`—and classified using ball proximity, court zone, and pre-contact speed asymmetry.
- **Default Operating Point (`DetectionConfig`)**: `body_dist < 3.2 ft`, `3D joint_dist_min < 1.15 ft`, `max(speed_a, speed_b) > 2.0 ft/s`, `≥ 5` frames (with 1-frame flicker tolerance), and a signed transition-pace filter (`cos(Δbearing) > 0.90`, `|approach| < 1.2 ft/s`) that suppresses parallel sprints without dropping head-on collisions.
- **Countdown-Clock & Score-Diff Possessions**: Aligns PBP and skeletal windows under NBA's descending period clock (`event_gc <= gcTime <= event_gc + 5`), resolves actor teams via `person1_type`, and computes possession points from monotonic game-score differentials so free-throw possessions are accurately scored.

---

## Key Results & Validation (10-Game Sample)

Across 10 regular-season games from the 2025–26 NBA season (`176` players, `176/176` cross-verified against NBA static IDs and ESPN game-day boxscores):

- **Volume & Pace**: **11,389** physical contact episodes (`1,138.9` / game; median duration `0.37 s`) across **1,951** possessions (`195.1` / game; mean **`1.165 PPP`**).
- **Tactical Breakdown**: `drive` (`3,069`), `handcheck_bump` (`2,579`), `post_boxout` (`2,447`), `body_bump` (`1,825`), `on_ball_screen` (`1,072`), `off_ball_screen` (`386`), and `general` (`11`, `< 0.1%`).
- **Officiating Context**: **82.9%** PBP personal foul recall (`350 / 422` fouls matched within `±1.5 s` and overlapping player IDs). Overall whistle rate is **5.86%**—on-ball contact is whistled **3.9×** more often than off-ball (`9.44%` vs. `2.45%`), and the fastest pre-contact closing-speed quartile (Q4) draws whistles at **8.61%** vs. `4.8–5.1%` in Q1–Q3.
- **Possession Value**: Contested drive contacts associate with **`-0.166 PPP`** under exact stratified matching (`95% CI [-0.304, -0.033]`, FE OLS `-0.126`, placebo `-0.019`), whereas screen contacts alone remain statistically indistinguishable from zero on a 10-game sample.

### 2D vs. 3D Detector Ablation (Game `0022500085`)

| Detector Variant | Episodes | Qualifying Frames | Median Dur (s) | PBP Foul Recall | Manual Precision | Manual Recall | Manual F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2D Body-Only (No Pace Filter) | 1,292 | 28,729 | 0.600 | 81.7% | 77.8% | 100.0% | 0.875 |
| 2D Body + Signed Pace Filter | 1,540 | 24,582 | 0.467 | 83.3% | 77.8% | 100.0% | 0.875 |
| **3D World-Space Skeletal + Pace Filter** | **1,191** | **16,149** | **0.400** | **80.0%** | **87.5%** | **100.0%** | **0.933** |

Adding true world-space 3D joint proximity cuts qualifying frame clutter by **44%** (`28,729 → 16,149`) while lifting manual clip F1 from `0.875` to **`0.933`**.

---

## Repository Structure

```text
nba-physical-lab/
├── .github/workflows/
│   └── deploy-pages.yml          # CI: pytest + Vite build + GitHub Pages deploy
├── src/
│   ├── data_loading.py           # Parquet loader, deduplication, countdown joins
│   ├── preprocessing.py          # Inches→feet & 30 Hz Savitzky–Golay kinematics
│   ├── features/
│   │   ├── proximity.py          # Vectorized 3D world-space anatomical distances
│   │   ├── kinematics.py         # Frame-gap-aware pairwise approach speed
│   │   └── body_orientation.py   # 360° forward facing vector & leverage posture
│   ├── contact_detection.py      # DetectionConfig, pace filter, tactical classifier
│   ├── contact_time.py           # Frame-to-game-clock mapping
│   ├── possession_outcomes.py    # Score-diff PBP possession segmentation
│   ├── referee_consistency.py    # Event-centric whistle-rate stratification
│   ├── load_proxy.py             # Kinematic acceleration & impulse proxies
│   ├── physicality_value.py      # Stratified matching, HC1 FE OLS, placebo shuffle
│   ├── player_meta.py            # Verified player identity lookup & anonymization
│   ├── validation.py             # Foul recall, manual-label F1, 2D/3D ablation
│   └── metrics/                  # Screen, separation, displacement, rebound, composite
├── scripts/
│   ├── fetch_player_meta.py      # Cross-verify player IDs against ESPN boxscores
│   ├── run_pipeline.py           # Full 10-game batch pipeline & local cache builder
│   └── export_web_bundle.py      # Export compact static JSONs to web/public/data/
├── tools/
│   └── label_workbench.py        # Minimal local Streamlit helper for clip labeling
├── tests/                        # Synthetic unit test suite (no raw data required)
├── web/                          # Vite + React + TypeScript static web app
│   └── public/data/              # Precomputed derived JSON assets (~2.1 MB)
├── pyproject.toml
└── README.md
```

---

## Getting Started

### Prerequisites

- **Python 3.11+** (for core library, tests, and offline pipeline)
- **Node.js 20+** and **npm** (for local web app development)

### 1. Install Python Package & Run Tests

The unit test suite uses deterministic synthetic fixtures and requires no external tracking files:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### 2. Run the Interactive Web App Locally

Precomputed static telemetry assets are already bundled in `web/public/data/`, so you can preview the frontend immediately without raw tracking data:

```bash
cd web
npm ci
npm run dev
```

To build the production static site:

```bash
npm run build
npm run preview
```

### 3. Re-run the Full Offline Pipeline (Requires Local Raw Data)

Place or symlink raw league tracking parquets (`002*.parquet`) and `pbp.parquet` under `data/raw/` or point `NBA_DATA_DIR` to their directory:

```bash
pip install -e ".[tools]"
export NBA_DATA_DIR=/path/to/local/tracking_data

python scripts/fetch_player_meta.py
python scripts/run_pipeline.py --games 10
python scripts/export_web_bundle.py --games 10 --clips 36
# Add --anonymize to replace verified player names with Player #<id>
```

---

## Data & Methodological Notices

- **Proprietary Data Excluded**: Raw NBA optical tracking parquets, play-by-play extracts, and competition documents are strictly ignored via `.gitignore` and are not redistributed in this repository. Only compact derived aggregates and curated short replay snippets (`web/public/data/*.json`) are included for static visualization.
- **Kinematic Load Proxy**: Reported contact-window acceleration (`ft/s²`) and integrated impulse (`ft/s`) are optical kinematic proxies conditioned on the contact detector; they are **not** clinical G-force measurements or medical injury diagnostics.
- **Observational Inference**: Possession-level matching and fixed-effects regressions report statistical associations on a 10-game sample rather than unconditional causal estimates.

---

## License

For research, educational, and portfolio use. Raw NBA tracking data and league documentation remain the property of their respective owners.
