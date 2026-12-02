# NBA Physicality — 3D Skeletal Contact & Court Telemetry

Automated physicality detection and biomechanical telemetry built on **30 Hz NBA 3D optical skeletal tracking** (29 world-space joints per player) paired with play-by-play possession and foul data across 10 games.

## Highlights

- **True 3D World-Space Contact Detection (`src/features/proximity.py`, `src/contact_detection.py`)**:
  - Measures exact 3D Euclidean distances between anatomical zones (`arm_to_torso`, `torso_to_torso`, `lower_body`) in court feet rather than body-centered offsets.
  - Uses empirically verified **30 Hz** Savitzky–Golay planar kinematics (`FRAME_DT_S = 1/30 s`), 360° forward body orientation (`src/features/body_orientation.py`), and a signed transition-pace filter that eliminates parallel sprints while preserving head-on collisions.
  - **2D vs. 3D Ablation**: reduces qualifying clutter frames by **44%** (`28,729` → `16,149`) while maintaining **80%+ PBP foul recall** and lifting manual clip F1 to **0.933**.
- **Score-Diff PBP Possession Engine (`src/possession_outcomes.py`)**:
  - Chronological NBA countdown-clock segmentation using `person1_type` actor-team resolution and cumulative score differentials (capturing free throws omitted from event-filtered PBP), recovering realistic **1.165 PPP** across **1,951 possessions**.
- **Editorial Interactive Web App (`web/`)**:
  - Zero-backend static React + TypeScript + Canvas 2D application deployable directly to **GitHub Pages**:
    1. **Film Room**: 60fps Canvas NBA court replay with 11-bone skeletal overlays, 2.4× action zoom, and synchronized distance/speed telemetry.
    2. **Detector Lab**: Live threshold sandbox, 30 Hz feature distributions, 2D sensitivity heatmaps, and 2D/3D ablation table.
    3. **Players & Teams**: Cleaning-the-Glass-style percentile leaderboard, interactive two-axis scatter plot, and head-to-head player comparison.
    4. **Officiating & Value**: Whistle-rate stratification by tactical context & pre-contact closing speed, matched/FE possession value forest plots, and positional kinematic workload.

## Repository Structure

```text
nba-physicality/
├── src/                      # Core Python pipeline, metrics, & validation
├── scripts/
│   ├── fetch_player_meta.py  # Cross-verified NBA player identity & height check
│   ├── run_pipeline.py       # Full 10-game processing & local cache builder
│   └── export_web_bundle.py  # Compact static JSON exporter for GitHub Pages
├── tools/
│   └── label_workbench.py    # Minimal local Streamlit QA labeling helper
├── tests/                    # Fast synthetic pytest suite (CI-verified)
└── web/                      # Vite + React + TypeScript static web app
```

## Local Setup & Reproduction

```bash
# 1. Python core + unit tests
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v

# 2. (Optional, requires local tracking parquets under NBA_DATA_DIR or data/raw/)
pip install -e ".[tools]"
python scripts/fetch_player_meta.py
python scripts/run_pipeline.py --games 10
python scripts/export_web_bundle.py --games 10 --clips 36

# 3. Web app development & production build
cd web
npm ci
npm run dev
```

## Data Notice

Raw NBA optical tracking parquets, play-by-play extracts, and proprietary competition documents are excluded via `.gitignore` and never committed to this repository. Only compact derived summaries and curated replay snippets (`web/public/data/*.json`) are bundled for static visualization.
