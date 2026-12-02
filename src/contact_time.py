"""
contact_time.py — Map contact events to game-clock seconds (gcTime).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def enrich_contacts_with_time(
    contacts: pd.DataFrame,
    players: pd.DataFrame,
) -> pd.DataFrame:
    """Add ``gcTime_start``, ``gcTime_end``, and ``gcTime_mid`` to contact rows."""
    if "gcTime" not in players.columns:
        raise ValueError("players DataFrame must include column `gcTime`.")

    if contacts.empty:
        out = contacts.copy()
        for c in ("gcTime_start", "gcTime_end", "gcTime_mid"):
            out[c] = np.empty(0, dtype=np.float64)
        return out

    p = players[["gameId", "frameId", "gcTime"]].copy()
    p["gameId"] = p["gameId"].astype(str)
    lup = p.groupby(["gameId", "frameId"], sort=False)["gcTime"].median().reset_index()

    out = contacts.copy()
    out["gameId"] = out["gameId"].astype(str)

    out = out.merge(
        lup.rename(columns={"frameId": "frameId_start", "gcTime": "gcTime_start"}),
        on=["gameId", "frameId_start"],
        how="left",
    )
    out = out.merge(
        lup.rename(columns={"frameId": "frameId_end", "gcTime": "gcTime_end"}),
        on=["gameId", "frameId_end"],
        how="left",
    )

    s = out["gcTime_start"].astype(float)
    e = out["gcTime_end"].astype(float)
    out["gcTime_mid"] = np.where(
        s.notna() & e.notna(),
        (s + e) / 2.0,
        np.where(s.notna(), s, np.where(e.notna(), e, np.nan)),
    )
    return out
