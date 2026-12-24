"""Unit & Cloud-parity tests for observational/diagnostic bias guards (ADR 91)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medstat.data.clean import (
    DataValidationError,
    audit_outcome_purity,
    audit_repeated_observations,
)
from medstat.reporting.table1 import generate_table_one


def extract_recipes_namespace() -> dict:
    recipes_dir = (
        Path(__file__).resolve().parents[2]
        / "skills"
        / "shinystat-cloud"
        / "references"
        / "recipes"
    )
    content = "\n\n".join(
        p.read_text(encoding="utf-8") for p in sorted(recipes_dir.glob("*.md"))
    )
    ns: dict = {}
    exec("\n".join(re.findall(r"```python\n(.*?)\n```", content, re.DOTALL)), ns)
    return ns


def _make_tcep_like_cohort() -> pd.DataFrame:
    """Synthetic cohort mirroring TCEP 2569 traps (389 rows, 366 unique IDs, 120/176/93)."""
    rng = np.random.default_rng(2569)
    n_pos, n_conf_neg, n_unk = 120, 176, 93
    n_total = n_pos + n_conf_neg + n_unk  # 389

    patient_ids = [f"PATIENT_MOCK_EM_{i:03d}" for i in range(1, 367)]
    repeat_ids = patient_ids[:23]
    all_ids = patient_ids + repeat_ids  # 389 rows, 366 unique

    eval_status = (
        ["ยืนยัน SIP"] * n_pos
        + ["ยืนยันไม่เป็น SIP"] * n_conf_neg
        + ["ไม่ได้ปรึกษา"] * 60
        + ["ไม่ทราบ"] * 33
    )
    outcome = [1] * n_pos + [0] * (n_conf_neg + n_unk)

    # Differential UDS testing: 95.0% in cases (114/120), 64.7% in non-cases (174/269)
    amph_uds: list[float] = [np.nan] * n_total
    for i in range(114):
        amph_uds[i] = 1.0 if i < 90 else 0.0
    for i in range(n_pos, n_pos + 174):
        amph_uds[i] = 1.0 if (i - n_pos) < 35 else 0.0

    age = np.round(rng.normal(31.0, 9.0, n_total), 1)
    age[:5] = np.nan

    return pd.DataFrame(
        {
            "mock_id": all_ids,
            "psych_eval": eval_status,
            "sip": outcome,
            "amph_uds": amph_uds,
            "age": age,
        }
    )


def test_outcome_purity_bounds_and_cloud_parity():
    df = _make_tcep_like_cohort()
    res = audit_outcome_purity(df, "psych_eval", "sip")
    assert res.is_composite_negative is True
    assert res.n_total == 389
    assert res.n_positive == 120
    assert res.n_confirmed_negative == 176
    assert res.n_unknown_in_negative == 93
    assert res.lower_bound == pytest.approx(120 / 389, rel=1e-6)
    assert res.evaluated_only == pytest.approx(120 / 296, rel=1e-6)
    assert res.upper_bound == pytest.approx(213 / 389, rel=1e-6)
    assert res.lower_bound_ci[0] < res.lower_bound < res.lower_bound_ci[1]
    assert len(res.remediation) == 3

    # Cloud Recipe 1 parity
    ns = extract_recipes_namespace()
    c_res = ns["audit_outcome_purity"](df, "psych_eval", "sip")
    assert c_res["n_unknown_in_negative"] == res.n_unknown_in_negative
    assert c_res["lower_bound"] == pytest.approx(res.lower_bound, rel=1e-9)
    assert c_res["evaluated_only"] == pytest.approx(res.evaluated_only, rel=1e-9)
    assert c_res["upper_bound"] == pytest.approx(res.upper_bound, rel=1e-9)
    assert c_res["lower_bound_ci"][0] == pytest.approx(res.lower_bound_ci[0], rel=1e-9)
    assert c_res["upper_bound_ci"][1] == pytest.approx(res.upper_bound_ci[1], rel=1e-9)


def test_outcome_purity_fails_closed_on_text_outcome():
    df = pd.DataFrame({"eval": ["ok", "unknown"], "y": ["Yes", "No"]})
    with pytest.raises(DataValidationError, match="strictly numeric 0/1"):
        audit_outcome_purity(df, "eval", "y")


def test_repeated_observations_and_cloud_parity():
    df = _make_tcep_like_cohort()
    res = audit_repeated_observations(df, "mock_id")
    assert res.n_rows == 389
    assert res.n_unique == 366
    assert res.n_repeated_rows == 23
    assert res.n_patients_with_repeats == 23
    assert res.max_visits_per_id == 2
    assert res.requires_first_visit_sensitivity is True
    assert res.recommended_plan_delta == {"deduplicate_id": "first"}
    assert res.warning is not None

    ns = extract_recipes_namespace()
    c_res = ns["audit_repeated_observations"](df, "mock_id")
    assert c_res["n_repeated_rows"] == 23
    assert c_res["requires_first_visit_sensitivity"] is True
    assert c_res["recommended_plan_delta"] == {"deduplicate_id": "first"}


def test_table1_optional_test_cols_and_missing_denominators_parity():
    df = _make_tcep_like_cohort()
    t1 = generate_table_one(
        df,
        strata="sip",
        continuous_vars=["age"],
        categorical_vars=[],
        optional_test_cols=["amph_uds"],
    )
    chars = t1["Characteristic"].tolist()
    tested_idx = next(i for i, c in enumerate(chars) if "Tested, n (%)" in c)
    pos_idx = next(i for i, c in enumerate(chars) if "Positive among tested" in c)
    assert tested_idx < pos_idx
    assert any(
        w["kind"] == "differential_verification_bias" and w["variable"] == "amph_uds"
        for w in t1.attrs["warnings"]
    )
    assert "age" in t1.attrs["missing_denominators"]
    assert "amph_uds" in t1.attrs["missing_denominators"]
    assert t1.attrs["missing_footnote"].startswith("Non-missing denominators:")

    # Cloud Recipe 1 parity
    ns = extract_recipes_namespace()
    c_t1 = ns["generate_table_one"](
        df,
        strata="sip",
        continuous_vars=["age"],
        categorical_vars=[],
        optional_test_cols=["amph_uds"],
    )
    c_chars = c_t1["Characteristic"].tolist()
    assert any("Tested, n (%)" in c for c in c_chars)
    assert any(
        w["kind"] == "differential_verification_bias" for w in c_t1.attrs["warnings"]
    )
    assert c_t1.attrs["missing_denominators"]["amph_uds"] == t1.attrs["missing_denominators"]["amph_uds"]

    with pytest.raises(ValueError, match="not found"):
        generate_table_one(df, strata="sip", optional_test_cols=["no_such_col"])

    # Stratum with zero tested patients must display 0/0 (—), not 0/0 (0.0%)
    df_zero = pd.DataFrame(
        {"sip": [0, 0, 1, 1], "uds": [np.nan, np.nan, 0.0, 1.0]}
    )
    t1_zero = generate_table_one(df_zero, strata="sip", optional_test_cols=["uds"])
    pos_row = t1_zero[t1_zero["Characteristic"].str.contains("Positive among tested")].iloc[0]
    assert pos_row["0"] == "0/0 (—)"
    assert pos_row["1"] == "1/2 (50.0%)"

    c_t1_zero = ns["generate_table_one"](
        df_zero, strata="sip", continuous_vars=[], categorical_vars=[], optional_test_cols=["uds"]
    )
    c_pos_row = c_t1_zero[c_t1_zero["Characteristic"].str.contains("Positive among tested")].iloc[0]
    assert any(v == "0/0 (—)" for v in c_pos_row.values)
