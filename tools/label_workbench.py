"""
label_workbench.py — Minimal local-only labeling tool for clip QA.

Usage (requires optional `[tools]` dependencies and local raw data):
    streamlit run tools/label_workbench.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loading import list_game_ids, load_skeletal, resolve_data_dir  # noqa: E402
from src.player_meta import format_player_name, load_player_metadata  # noqa: E402

st.set_page_config(page_title="Local Contact Label Workbench", layout="wide")
st.title("Local Contact QA & Labeling Workbench")

data_dir = resolve_data_dir()
cache_dir = REPO_ROOT / "data" / "pipeline_cache"
labels_path = data_dir / "manual_labels.csv"

gids = list_game_ids()
if not gids:
    st.error(f"No tracking parquets found in {data_dir}")
    st.stop()

gid = st.selectbox("Game ID", gids)
c_path = cache_dir / f"{gid}_contacts.parquet"
if not c_path.exists():
    st.warning("Run `python scripts/run_pipeline.py` first to populate `data/pipeline_cache/`.")
    st.stop()

contacts = pd.read_parquet(c_path)
meta_df = load_player_metadata()
meta_map = meta_df.set_index("personId").to_dict("index") if not meta_df.empty else {}

existing = (
    pd.read_csv(labels_path, dtype={"gameId": str})
    if labels_path.exists()
    else pd.DataFrame(columns=["gameId", "frameId", "personId_a", "personId_b", "label"])
)
st.caption(f"Existing labels in {labels_path}: {len(existing)}")

ctype = st.selectbox("Filter contact type", ["ALL"] + sorted(contacts["contact_type"].unique().tolist()))
view = contacts if ctype == "ALL" else contacts[contacts["contact_type"] == ctype]
view = view.sort_values("pre_peak_closing_speed", ascending=False).reset_index(drop=True)

idx = st.number_input("Event row index", min_value=0, max_value=max(0, len(view) - 1), value=0)
row = view.iloc[int(idx)]
pa, pb = int(row["player_a"]), int(row["player_b"])
name_a = format_player_name(pa, meta_map)
name_b = format_player_name(pb, meta_map)

st.markdown(
    f"**{name_a}** ({pa}) vs **{name_b}** ({pb}) | "
    f"Frame `{int(row['frameId_start'])}–{int(row['frameId_end'])}` | "
    f"Type `{row['contact_type']}` | Zone `{row['dominant_zone']}` | "
    f"Closing `{row['pre_peak_closing_speed']:.2f} ft/s` | Min 3D Joint `{row['min_joint_dist']:.2f} ft`"
)

choice = st.radio("Label", ["True Contact", "False Positive", "Unsure"], horizontal=True)
if st.button("Save label to manual_labels.csv", type="primary"):
    new_row = pd.DataFrame([{
        "gameId": str(gid).zfill(10),
        "frameId": int(row["frameId_start"]),
        "personId_a": pa,
        "personId_b": pb,
        "label": choice,
    }])
    out = pd.concat([existing, new_row], ignore_index=True).drop_duplicates(
        subset=["gameId", "frameId", "personId_a", "personId_b"], keep="last"
    )
    out.to_csv(labels_path, index=False)
    st.success(f"Saved! Total labels: {len(out)}")
