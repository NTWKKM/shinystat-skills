"""
Baseline Patient Characteristics Table 1 Generator.

Constructs comprehensive, stratified baseline characteristics tables
with automatic parametric/non-parametric hypothesis testing and
Standardized Mean Differences (SMDs).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats

from medstat.causal.balance import calculate_smd

_UNDEFINED_TEST = (
    "test undefined: a group is empty, has one observation or has zero variance"
)
_UNDEFINED_SMD = "SMD undefined: an empty group or zero pooled variance"


def generate_table_one(
    df: pd.DataFrame,
    strata: str | None = None,
    continuous_vars: list[str] | None = None,
    categorical_vars: list[str] | None = None,
    nonnormal_vars: list[str] | None = None,
    include_smd: bool = True,
    include_p: bool = True,
    digits: int = 1,
    optional_test_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Generate a publication-grade Table 1 summary.

    Parameters:
        df: Input clinical DataFrame.
        strata: Optional categorical column to stratify by (e.g. 'treatment').
        continuous_vars: List of continuous variable names.
        categorical_vars: List of categorical variable names.
        nonnormal_vars: Subset of continuous variables to format as Median [IQR].
        include_smd: Whether to calculate SMDs (if strata has exactly 2 levels).
        include_p: Whether to calculate p-values across strata.
        digits: Number of decimal places to format.
        optional_test_cols: Optional diagnostic test columns for which a
            ``Tested, n (%)`` row is prepended above ``Positive among tested, n (%)``.
            Flags ``differential_verification_bias`` in ``attrs["warnings"]`` when
            between-arm testing rates differ significantly (P < 0.05).

    Returns:
        pd.DataFrame formatted as Table 1. ``attrs["unavailable"]`` lists every P value
        or SMD that could not be computed as {"variable", "statistic", "reason"}; the
        cell itself shows "—" or stays empty. ``attrs["missing_denominators"]`` records
        per-arm non-missing denominators for any variable with missing observations,
        and ``attrs["warnings"]`` lists bias alerts (e.g. differential verification).
    """
    data = df.copy()
    nonnormal = set(nonnormal_vars or [])
    optional_tests = list(optional_test_cols or [])
    for col in optional_tests:
        if col not in data.columns:
            raise ValueError(
                f"optional_test_cols column {col!r} not found in DataFrame."
            )

    # Auto-detect if lists are not provided
    if continuous_vars is None and categorical_vars is None:
        continuous_vars = []
        categorical_vars = []
        for col in data.columns:
            if col == strata or col in optional_tests:
                continue
            if pd.api.types.is_numeric_dtype(data[col]) and data[col].nunique() > 10:
                continuous_vars.append(col)
            else:
                categorical_vars.append(col)
    else:
        continuous_vars = continuous_vars or []
        categorical_vars = [
            c for c in (categorical_vars or []) if c not in optional_tests
        ]

    # Identify strata levels
    if strata is not None and strata in data.columns:
        strata_levels = [s for s in data[strata].dropna().unique()]
        strata_levels.sort(key=lambda x: str(x))
    else:
        strata_levels = []

    rows = []
    unavailable: list[dict[str, str]] = []
    warnings_list: list[dict[str, Any]] = []
    missing_denominators: dict[str, dict[str, int]] = {}

    def record_missing_denoms(var: str, series_mask_notna: pd.Series) -> None:
        n_miss = int((~series_mask_notna).sum())
        if n_miss <= 0:
            return
        entry: dict[str, int] = {"overall": int(series_mask_notna.sum())}
        for s in strata_levels:
            entry[str(s)] = int(series_mask_notna[data[strata] == s].sum())
        missing_denominators[var] = entry

    def note(variable: object, statistic: str, reason: str) -> None:
        unavailable.append(
            {"variable": str(variable), "statistic": statistic, "reason": reason}
        )

    # 1. Overall Sample Size row
    n_total = len(data)
    header_row = {"Characteristic": "Total Patients (N)", "Overall": f"{n_total}"}
    for s in strata_levels:
        n_s = len(data[data[strata] == s])
        pct_s = (n_s / n_total) * 100.0 if n_total > 0 else 0.0
        header_row[f"{s}"] = f"{n_s} ({pct_s:.1f}%)"
    if include_p and strata_levels:
        header_row["P-value"] = ""
    if include_smd and len(strata_levels) == 2:
        header_row["SMD"] = ""
    rows.append(header_row)

    # 2. Continuous Variables
    for var in continuous_vars:
        if var not in data.columns:
            continue

        s_all = data[var].dropna()
        is_nn = var in nonnormal

        if is_nn:
            med = s_all.median()
            q25 = s_all.quantile(0.25)
            q75 = s_all.quantile(0.75)
            overall_str = f"{med:.{digits}f} [{q25:.{digits}f}, {q75:.{digits}f}]"
            label = f"{var}, median [IQR]"
        else:
            mean = s_all.mean()
            sd = s_all.std(ddof=1)
            overall_str = f"{mean:.{digits}f} ± {sd:.{digits}f}"
            label = f"{var}, mean ± SD"
        n_missing = int(data[var].isna().sum())
        if n_missing:
            label += f" (Missing: {n_missing})"
            record_missing_denoms(var, data[var].notna())

        row = {"Characteristic": label, "Overall": overall_str}

        group_series = []
        for s in strata_levels:
            s_grp = data[data[strata] == s][var].dropna()
            group_series.append(s_grp)
            if is_nn:
                m = s_grp.median()
                q1 = s_grp.quantile(0.25)
                q3 = s_grp.quantile(0.75)
                row[f"{s}"] = f"{m:.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]"
            else:
                m = s_grp.mean()
                sd = s_grp.std(ddof=1)
                row[f"{s}"] = f"{m:.{digits}f} ± {sd:.{digits}f}"

        # Hypothesis test
        p_val_str = ""
        if include_p and len(group_series) >= 2:
            try:
                valid_groups = [g.values for g in group_series if len(g) > 0]
                if len(valid_groups) == 2:
                    if is_nn:
                        _, p = stats.mannwhitneyu(valid_groups[0], valid_groups[1])
                    else:
                        _, p = stats.ttest_ind(
                            valid_groups[0], valid_groups[1], equal_var=False
                        )
                elif len(valid_groups) > 2:
                    if is_nn:
                        _, p = stats.kruskal(*valid_groups)
                    else:
                        _, p = stats.f_oneway(*valid_groups)
                else:
                    p = np.nan
                if np.isnan(p):
                    note(var, "P-value", _UNDEFINED_TEST)
                p_val_str = (
                    "<0.001" if p < 0.001 else f"{p:.3f}" if not np.isnan(p) else ""
                )
            except Exception as e:
                p_val_str = "—"
                note(var, "P-value", f"{type(e).__name__}: {e}")
            row["P-value"] = p_val_str

        # SMD
        if include_smd and len(group_series) == 2:
            try:
                smd = calculate_smd(group_series[0], group_series[1])
                row["SMD"] = f"{abs(smd):.3f}" if not np.isnan(smd) else "—"
                if np.isnan(smd):
                    note(var, "SMD", _UNDEFINED_SMD)
            except Exception as e:
                row["SMD"] = "—"
                note(var, "SMD", f"{type(e).__name__}: {e}")

        rows.append(row)

    # 3. Categorical Variables
    # Percentages and SMDs use non-missing values as denominator; the missing count is
    # reported in the header (Zero Silent Deletion) instead of being folded into "not this level".
    for var in categorical_vars:
        if var not in data.columns:
            continue
        observed = data[data[var].notna()]
        n_missing = int(len(data) - len(observed))
        n_obs = len(observed)
        cats = list(observed[var].unique())
        cats.sort(key=lambda x: str(x))

        header_label = f"{var}, n (%)"
        if n_missing:
            header_label += f" (Missing: {n_missing})"
            record_missing_denoms(var, data[var].notna())
        header_cat = {"Characteristic": header_label, "Overall": ""}
        for s in strata_levels:
            header_cat[f"{s}"] = ""

        p_cat_str = ""
        if strata_levels:
            p_cat_str, p_cat_reason = _categorical_p_value(observed, var, strata)
            if include_p and p_cat_reason is not None:
                note(var, "P-value", p_cat_reason)

        if include_p and strata_levels:
            header_cat["P-value"] = p_cat_str
        if include_smd and len(strata_levels) == 2:
            header_cat["SMD"] = ""
        rows.append(header_cat)

        groups_obs = {s: observed[observed[strata] == s][var] for s in strata_levels}
        for cat in cats:
            n_cat = int(np.sum(observed[var] == cat))
            pct_cat = (n_cat / n_obs * 100.0) if n_obs > 0 else 0.0
            cat_row = {
                "Characteristic": f"   {cat}",
                "Overall": f"{n_cat} ({pct_cat:.1f}%)",
            }
            grp_props = []
            for s in strata_levels:
                g_vals = groups_obs[s]
                n_grp = len(g_vals)
                n_c = int(np.sum(g_vals == cat))
                pct_c = (n_c / n_grp * 100.0) if n_grp > 0 else 0.0
                cat_row[f"{s}"] = f"{n_c} ({pct_c:.1f}%)"
                grp_props.append((g_vals == cat).astype(int))

            if include_p and strata_levels:
                cat_row["P-value"] = ""

            if include_smd and len(grp_props) == 2:
                try:
                    smd = calculate_smd(grp_props[0], grp_props[1])
                    cat_row["SMD"] = f"{abs(smd):.3f}" if not np.isnan(smd) else ""
                    if np.isnan(smd):
                        note(f"{var}: {cat}", "SMD", _UNDEFINED_SMD)
                except Exception as e:
                    cat_row["SMD"] = ""
                    note(f"{var}: {cat}", "SMD", f"{type(e).__name__}: {e}")

            rows.append(cat_row)

    # 4. Optional diagnostic test columns (Testing-rate row prepended above Positive among tested)
    for var in optional_tests:
        tested_mask = data[var].notna()
        n_tested_all = int(tested_mask.sum())
        pct_tested_all = (n_tested_all / n_total * 100.0) if n_total > 0 else 0.0
        n_missing = n_total - n_tested_all
        if n_missing > 0:
            record_missing_denoms(var, tested_mask)

        tested_row = {
            "Characteristic": f"{var} — Tested, n (%)",
            "Overall": f"{n_tested_all} ({pct_tested_all:.{digits}f}%)",
        }
        tested_groups_bin = []
        for s in strata_levels:
            s_mask = data[strata] == s
            n_arm = int(s_mask.sum())
            n_t = int(tested_mask[s_mask].sum())
            pct_t = (n_t / n_arm * 100.0) if n_arm > 0 else 0.0
            tested_row[f"{s}"] = f"{n_t} ({pct_t:.{digits}f}%)"
            tested_groups_bin.append(tested_mask[s_mask].astype(int))

        p_tested_str = ""
        p_tested_val = np.nan
        if include_p and strata_levels:
            tmp_df = pd.DataFrame(
                {"_tested": tested_mask.astype(int), strata: data[strata]}
            ).dropna(subset=[strata])
            p_tested_str, p_tested_reason = _categorical_p_value(
                tmp_df, "_tested", strata
            )
            if p_tested_reason is not None:
                note(f"{var} (Tested)", "P-value", p_tested_reason)
            else:
                try:
                    ct_t = pd.crosstab(tmp_df["_tested"], tmp_df[strata])
                    _, p_tested_val, _, exp_t = stats.chi2_contingency(ct_t)
                    if ct_t.shape == (2, 2) and (exp_t < 5).any():
                        _, p_tested_val = stats.fisher_exact(ct_t.to_numpy())
                except Exception:
                    p_tested_val = np.nan
            tested_row["P-value"] = p_tested_str

        if include_smd and len(tested_groups_bin) == 2:
            try:
                smd_t = calculate_smd(tested_groups_bin[0], tested_groups_bin[1])
                tested_row["SMD"] = f"{abs(smd_t):.3f}" if not np.isnan(smd_t) else "—"
                if np.isnan(smd_t):
                    note(f"{var} (Tested)", "SMD", _UNDEFINED_SMD)
            except Exception as e:
                tested_row["SMD"] = "—"
                note(f"{var} (Tested)", "SMD", f"{type(e).__name__}: {e}")

        rows.append(tested_row)

        if not np.isnan(p_tested_val) and p_tested_val < 0.05:
            arm_rates = {
                str(s): (
                    round(
                        float(tested_mask[data[strata] == s].mean() * 100.0),
                        1,
                    )
                    if int((data[strata] == s).sum()) > 0
                    else float("nan")
                )
                for s in strata_levels
            }
            warnings_list.append(
                {
                    "kind": "differential_verification_bias",
                    "variable": var,
                    "p_value": float(p_tested_val),
                    "testing_rates_pct": arm_rates,
                    "message": (
                        f"Differential testing rate for '{var}' across strata "
                        f"(P = {p_tested_str}; {arm_rates}). Potential verification / "
                        "diagnostic workup bias; report tested denominators explicitly."
                    ),
                }
            )

        observed = data[tested_mask]
        unique_nonnull = set(observed[var].unique().tolist())
        is_binary_01 = len(unique_nonnull) > 0 and all(
            isinstance(v, (int, np.integer, float, np.floating))
            and not isinstance(v, (bool, np.bool_))
            and float(v) in (0.0, 1.0)
            for v in unique_nonnull
        )

        if is_binary_01:
            pos_all = int((observed[var].astype(float) == 1.0).sum())
            pct_pos_all = (
                (pos_all / n_tested_all * 100.0) if n_tested_all > 0 else 0.0
            )
            pos_row = {
                "Characteristic": f"   {var} — Positive among tested, n (%)",
                "Overall": f"{pos_all}/{n_tested_all} ({pct_pos_all:.{digits}f}%)"
                if n_tested_all > 0
                else "0/0 (0.0%)",
            }
            pos_groups_bin = []
            for s in strata_levels:
                g_obs = observed[observed[strata] == s][var].astype(float)
                n_g = len(g_obs)
                n_p = int((g_obs == 1.0).sum())
                pct_p = (n_p / n_g * 100.0) if n_g > 0 else 0.0
                pos_row[f"{s}"] = (
                    f"{n_p}/{n_g} ({pct_p:.{digits}f}%)" if n_g > 0 else "0/0 (0.0%)"
                )
                pos_groups_bin.append((g_obs == 1.0).astype(int))

            if include_p and strata_levels:
                obs_bin = observed.copy()
                obs_bin["_pos_bin"] = (obs_bin[var].astype(float) == 1.0).astype(int)
                p_pos_str, p_pos_reason = _categorical_p_value(
                    obs_bin, "_pos_bin", strata
                )
                if p_pos_reason is not None:
                    note(f"{var} (Positive among tested)", "P-value", p_pos_reason)
                pos_row["P-value"] = p_pos_str

            if include_smd and len(pos_groups_bin) == 2:
                try:
                    smd_p = calculate_smd(pos_groups_bin[0], pos_groups_bin[1])
                    pos_row["SMD"] = f"{abs(smd_p):.3f}" if not np.isnan(smd_p) else "—"
                    if np.isnan(smd_p):
                        note(f"{var} (Positive among tested)", "SMD", _UNDEFINED_SMD)
                except Exception as e:
                    pos_row["SMD"] = "—"
                    note(
                        f"{var} (Positive among tested)",
                        "SMD",
                        f"{type(e).__name__}: {e}",
                    )
            rows.append(pos_row)
        else:
            cats = sorted(list(observed[var].unique()), key=lambda x: str(x))
            p_pos_str = ""
            if strata_levels:
                p_pos_str, p_pos_reason = _categorical_p_value(observed, var, strata)
                if include_p and p_pos_reason is not None:
                    note(f"{var} (Among tested)", "P-value", p_pos_reason)
            sub_hdr = {
                "Characteristic": f"   {var} — Among tested (n={n_tested_all}), n (%)",
                "Overall": "",
            }
            for s in strata_levels:
                n_gs = int((observed[strata] == s).sum())
                sub_hdr[f"{s}"] = f"n={n_gs}"
            if include_p and strata_levels:
                sub_hdr["P-value"] = p_pos_str
            if include_smd and len(strata_levels) == 2:
                sub_hdr["SMD"] = ""
            rows.append(sub_hdr)
            for cat in cats:
                n_cat = int(np.sum(observed[var] == cat))
                pct_cat = (n_cat / n_tested_all * 100.0) if n_tested_all > 0 else 0.0
                cat_row = {
                    "Characteristic": f"      {cat}",
                    "Overall": f"{n_cat}/{n_tested_all} ({pct_cat:.{digits}f}%)"
                    if n_tested_all > 0
                    else "0/0 (0.0%)",
                }
                grp_props = []
                for s in strata_levels:
                    g_vals = observed[observed[strata] == s][var]
                    n_grp = len(g_vals)
                    n_c = int(np.sum(g_vals == cat))
                    pct_c = (n_c / n_grp * 100.0) if n_grp > 0 else 0.0
                    cat_row[f"{s}"] = (
                        f"{n_c}/{n_grp} ({pct_c:.{digits}f}%)"
                        if n_grp > 0
                        else "0/0 (0.0%)"
                    )
                    grp_props.append((g_vals == cat).astype(int))
                if include_p and strata_levels:
                    cat_row["P-value"] = ""
                if include_smd and len(grp_props) == 2:
                    try:
                        smd = calculate_smd(grp_props[0], grp_props[1])
                        cat_row["SMD"] = f"{abs(smd):.3f}" if not np.isnan(smd) else ""
                        if np.isnan(smd):
                            note(f"{var}: {cat}", "SMD", _UNDEFINED_SMD)
                    except Exception as e:
                        cat_row["SMD"] = ""
                        note(f"{var}: {cat}", "SMD", f"{type(e).__name__}: {e}")
                rows.append(cat_row)

    table = pd.DataFrame(rows)
    table.attrs["unavailable"] = unavailable
    table.attrs["warnings"] = warnings_list
    table.attrs["missing_denominators"] = missing_denominators
    if missing_denominators:
        parts = []
        for v_name, d_map in missing_denominators.items():
            arm_str = ", ".join(f"{k}={val}" for k, val in d_map.items())
            parts.append(f"{v_name} ({arm_str})")
        table.attrs["missing_footnote"] = (
            "Non-missing denominators: " + "; ".join(parts) + "."
        )
    else:
        table.attrs["missing_footnote"] = ""
    return table


def _categorical_p_value(
    observed: pd.DataFrame, var: str, strata: str
) -> tuple[str, str | None]:
    """
    Pearson chi-square; Fisher's exact test for a 2x2 table with any expected count < 5.

    Returns (cell text, reason). The reason is None when the P value was computed.
    """
    try:
        ct = pd.crosstab(observed[var], observed[strata])
        if ct.size == 0 or min(ct.shape) < 2:
            return "", (
                "test undefined: fewer than two observed levels of the variable or the strata"
            )
        _, p, _, expected = stats.chi2_contingency(ct)
        if ct.shape == (2, 2) and (expected < 5).any():
            _, p = stats.fisher_exact(ct.to_numpy())
        if np.isnan(p):
            return "", _UNDEFINED_TEST
        return ("<0.001" if p < 0.001 else f"{p:.3f}"), None
    except Exception as e:
        return "—", f"{type(e).__name__}: {e}"
