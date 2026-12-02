"""
physicality_value.py — Possession-level physicality features & outcome associations.

Bug fix over legacy implementation
----------------------------------
The legacy ``build_possession_contact_features`` merged from the *contact-only*
table on the left, silently dropping every zero-contact possession from the
control pool!  Here we start from ``possessions_df`` on the left so all
possessions (0, 1, 2+ contacts) enter the analysis properly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import LinearRegression
except ImportError:  # pragma: no cover
    LinearRegression = None


def build_possession_contact_features(
    contacts_assigned: pd.DataFrame,
    possessions_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build one row per possession in ``possessions_df`` with contact summaries."""
    if possessions_df.empty:
        return pd.DataFrame()

    poss = possessions_df.copy()
    poss["gameId"] = poss["game_id"].astype(str)
    poss["period"] = poss["period"].astype(int)
    poss["possession_id_matched"] = poss["possession_id"]

    if contacts_assigned.empty or "possession_id_matched" not in contacts_assigned.columns:
        agg = pd.DataFrame(
            columns=[
                "gameId", "period", "possession_id_matched",
                "n_contacts", "has_contact", "has_screen", "has_on_ball_screen",
                "has_drive", "has_boxout", "max_closing_speed",
            ]
        )
    else:
        c = contacts_assigned.dropna(subset=["possession_id_matched"]).copy()
        c["gameId"] = c["gameId"].astype(str)
        c["period"] = c["period"].astype(int)
        c["possession_id_matched"] = c["possession_id_matched"].astype(int)

        if c.empty:
            agg = pd.DataFrame(
                columns=[
                    "gameId", "period", "possession_id_matched",
                    "n_contacts", "has_contact", "has_screen", "has_on_ball_screen",
                    "has_drive", "has_boxout", "max_closing_speed",
                ]
            )
        else:
            ctype = c["contact_type"].astype(str) if "contact_type" in c.columns else pd.Series("", index=c.index)
            coarse = c["coarse_type"].astype(str) if "coarse_type" in c.columns else ctype
            spd_col = "pre_peak_closing_speed" if "pre_peak_closing_speed" in c.columns else "approach_speed"

            c = c.assign(
                _is_screen=(coarse == "screen") | (ctype.str.contains("screen")),
                _is_on_ball_screen=(ctype == "on_ball_screen"),
                _is_drive=(ctype == "drive"),
                _is_boxout=(ctype == "post_boxout"),
                _spd=c[spd_col] if spd_col in c.columns else np.nan,
            )
            agg = (
                c.groupby(["gameId", "period", "possession_id_matched"], sort=False)
                .agg(
                    n_contacts=("player_a", "count"),
                    has_screen=("_is_screen", "any"),
                    has_on_ball_screen=("_is_on_ball_screen", "any"),
                    has_drive=("_is_drive", "any"),
                    has_boxout=("_is_boxout", "any"),
                    max_closing_speed=("_spd", "max"),
                )
                .reset_index()
            )
            agg["has_contact"] = agg["n_contacts"] > 0

    merged = poss.merge(
        agg,
        on=["gameId", "period", "possession_id_matched"],
        how="left",
    )
    merged["n_contacts"] = merged["n_contacts"].fillna(0).astype(int)
    for bcol in ("has_contact", "has_screen", "has_on_ball_screen", "has_drive", "has_boxout"):
        merged[bcol] = merged[bcol].fillna(False).astype(bool)

    return merged


def run_matched_analysis(
    features: pd.DataFrame,
    *,
    treatment_col: str = "has_screen",
    outcome_col: str = "pts_scored",
    match_cols: list[str] | None = None,
    random_state: int = 0,
    n_boot: int = 500,
) -> dict:
    """Exact stratified matching on ``match_cols`` with paired bootstrap 95% CI."""
    if match_cols is None:
        match_cols = ["period", "offense_team_id"]

    df = features.dropna(subset=[treatment_col, outcome_col] + [c for c in match_cols if c in features.columns]).copy()
    df[treatment_col] = df[treatment_col].astype(bool)
    treated = df[df[treatment_col]]
    control = df[~df[treatment_col]]

    if treated.empty or control.empty:
        return {
            "ate": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "n_treated": len(treated),
            "n_control_pool": len(control),
            "n_matched_pairs": 0,
            "covariates_used": match_cols,
        }

    diffs: list[float] = []
    rng = np.random.default_rng(random_state)
    used_ctrl: set = set()

    # Pre-group control indices by match key for O(1) lookup
    valid_mc = [mc for mc in match_cols if mc in control.columns]
    if valid_mc:
        ctrl_groups = {
            k: grp.index.tolist()
            for k, grp in control.groupby(valid_mc, sort=False)
        }
    else:
        ctrl_groups = {(): control.index.tolist()}

    for _, tr in treated.iterrows():
        key = tuple(tr[mc] for mc in valid_mc) if len(valid_mc) > 1 else (tr[valid_mc[0]] if len(valid_mc) == 1 else ())
        cands = [ix for ix in ctrl_groups.get(key, []) if ix not in used_ctrl]
        if not cands:
            continue
        pick_idx = cands[int(rng.integers(len(cands)))]
        used_ctrl.add(pick_idx)
        diffs.append(float(tr[outcome_col]) - float(control.loc[pick_idx, outcome_col]))

    if not diffs:
        return {
            "ate": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "n_treated": len(treated),
            "n_control_pool": len(control),
            "n_matched_pairs": 0,
            "covariates_used": match_cols,
        }

    arr = np.asarray(diffs, dtype=np.float64)
    ate = float(arr.mean())
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        boot[b] = rng.choice(arr, size=len(arr), replace=True).mean()
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])

    return {
        "ate": ate,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_treated": len(treated),
        "n_control_pool": len(control),
        "n_matched_pairs": len(diffs),
        "covariates_used": match_cols,
    }


def run_fe_regression(
    features: pd.DataFrame,
    *,
    treatment_col: str = "has_screen",
    outcome_col: str = "pts_scored",
    fe_col: str = "offense_team_id",
) -> dict:
    """OLS with fixed effects and HC1 robust standard error for ``treatment_col``."""
    need = [treatment_col, outcome_col]
    if fe_col in features.columns:
        need.append(fe_col)
    df = features.dropna(subset=need).copy()
    if len(df) < 5:
        return {"coef_treatment": np.nan, "se_hc1": np.nan, "n": len(df)}

    t_vec = df[treatment_col].astype(float).to_numpy()
    if fe_col in df.columns:
        dummies = pd.get_dummies(df[fe_col], drop_first=True, dtype=float)
        X = np.column_stack([np.ones(len(df)), t_vec, dummies.to_numpy()])
    else:
        X = np.column_stack([np.ones(len(df)), t_vec])
    y = df[outcome_col].astype(float).to_numpy()

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    # HC1 robust covariance
    scale = n / max(n - k, 1)
    meat = (X * (resid[:, None] ** 2)).T @ X
    cov_hc1 = scale * (xtx_inv @ meat @ xtx_inv)
    se_t = float(np.sqrt(max(cov_hc1[1, 1], 0.0)))

    return {
        "coef_treatment": float(beta[1]),
        "se_hc1": se_t,
        "ci_low": float(beta[1] - 1.96 * se_t),
        "ci_high": float(beta[1] + 1.96 * se_t),
        "intercept": float(beta[0]),
        "n": n,
    }


def run_placebo_label_shuffle(
    features: pd.DataFrame,
    *,
    treatment_col: str = "has_screen",
    outcome_col: str = "pts_scored",
    match_cols: list[str] | None = None,
    random_state: int = 42,
) -> dict:
    """Permute treatment within ``(gameId, period)`` strata as a sanity check."""
    if match_cols is None:
        match_cols = ["period", "offense_team_id"]

    rng = np.random.default_rng(random_state)
    df_fake = features.copy()

    def _perm(s: pd.Series) -> pd.Series:
        v = s.to_numpy().copy()
        rng.shuffle(v)
        return pd.Series(v, index=s.index)

    df_fake[treatment_col] = df_fake.groupby(["gameId", "period"], sort=False)[treatment_col].transform(_perm)
    return run_matched_analysis(
        df_fake,
        treatment_col=treatment_col,
        outcome_col=outcome_col,
        match_cols=match_cols,
        random_state=random_state,
    )
