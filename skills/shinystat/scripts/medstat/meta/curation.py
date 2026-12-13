"""
Provenance-Verified Literature Curation Bridge for Meta-Analysis & PRISMA 2020.

Validates ``dataset-curator`` / ``paper-processing`` study extraction records
(enforcing Zero-PHI, verbatim/bounding-box provenance, and fail-closed numeric
checks) before feeding ``medstat.meta`` and ``medstat.figures.flow.prisma_2020``.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from medstat._phi import assert_zero_phi_text, scan_identifier_columns
from medstat.meta.models import (
    EffectScaleError,
    compute_binary_effect_sizes,
    compute_continuous_effect_sizes,
    resolve_effect_measure,
)

_RATIO_MEASURES = frozenset({"OR", "RR", "HR", "IRR", "SHR", "DOR"})
_DIFF_MEASURES = frozenset({"MD", "SMD", "RD"})


class ProvenanceValidationError(ValueError):
    """Raised when curated literature records fail provenance or PRISMA reconciliation."""


def _collect_strings(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _collect_strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_strings(item, out)


def _load_records(
    records: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    raw: Any = records
    if isinstance(records, (str, Path)):
        raw = json.loads(Path(records).read_text(encoding="utf-8"))
    if isinstance(raw, Mapping):
        for key in ("records", "studies", "answer"):
            if key in raw and isinstance(raw[key], list):
                raw = raw[key]
                break
        else:
            raise ProvenanceValidationError(
                "Curated records mapping must contain a 'records', 'studies', or 'answer' list."
            )
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ProvenanceValidationError("Curated records must be a sequence of study mappings.")
    if len(raw) == 0:
        raise ProvenanceValidationError("Curated records list is empty.")
    out: list[Mapping[str, Any]] = []
    for i, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ProvenanceValidationError(f"Record at index {i} is not a mapping.")
        out.append(item)
    return out


def _validate_box(box: Any, study_label: str, field_name: str) -> None:
    if not isinstance(box, Mapping):
        raise ProvenanceValidationError(
            f"Study {study_label!r} field {field_name!r} provenance requires a normalized [0, 1] 'box' mapping."
        )
    for coord in ("x", "y", "width", "height"):
        val = box.get(coord)
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ProvenanceValidationError(
                f"Study {study_label!r} field {field_name!r} box.{coord} must be finite."
            )
        fval = float(val)
        if not (0.0 <= fval <= 1.0):
            raise ProvenanceValidationError(
                f"Study {study_label!r} field {field_name!r} box.{coord}={fval} outside [0, 1]."
            )
    if float(box["width"]) <= 0.0 or float(box["height"]) <= 0.0:
        raise ProvenanceValidationError(
            f"Study {study_label!r} field {field_name!r} box width and height must be > 0."
        )


def _validate_record_provenance(
    rec: Mapping[str, Any],
    study_label: str,
    required_fields: Sequence[str],
    require_field_boxes: bool,
    verify_source_files: bool = False,
) -> tuple[str, bool, bool]:
    prov = rec.get("provenance")
    if not isinstance(prov, Mapping):
        raise ProvenanceValidationError(
            f"Study {study_label!r} is missing a 'provenance' mapping (Zero-Mock invariant)."
        )
    raw_pid = prov.get("paper_id")
    if not isinstance(raw_pid, str) or not raw_pid.strip():
        raise ProvenanceValidationError(f"Study {study_label!r} provenance requires non-empty 'paper_id'.")
    paper_id = raw_pid.strip()
    raw_fp = prov.get("file_path")
    if not isinstance(raw_fp, str) or not raw_fp.strip():
        raise ProvenanceValidationError(
            f"Study {study_label!r} provenance requires non-empty local 'file_path' (NO EXTRACTION WITHOUT LOCAL FILES)."
        )
    file_path = raw_fp.strip()
    src_path = Path(file_path)
    source_readable = src_path.is_file() and os.access(src_path, os.R_OK)
    if verify_source_files and not source_readable:
        raise ProvenanceValidationError(
            f"Study {study_label!r} provenance file_path {file_path!r} does not exist or is not readable."
        )
    explicitly_verified = prov.get("verified") is True

    if require_field_boxes:
        fields_prov = prov.get("fields")
        if not isinstance(fields_prov, Mapping):
            raise ProvenanceValidationError(
                f"Study {study_label!r} provenance requires 'fields' mapping when require_field_boxes=True."
            )
        for fname in required_fields:
            fentry = fields_prov.get(fname)
            if not isinstance(fentry, Mapping):
                raise ProvenanceValidationError(
                    f"Study {study_label!r} provenance.fields is missing required field {fname!r}."
                )
            target_text = str(fentry.get("target_text", "")).strip()
            if not target_text:
                raise ProvenanceValidationError(
                    f"Study {study_label!r} provenance.fields[{fname!r}] requires non-empty verbatim 'target_text'."
                )
            has_cell_coords = bool(fentry.get("_cell_coords"))
            if not has_cell_coords:
                _validate_box(fentry.get("box"), study_label, fname)

    return paper_id, source_readable, explicitly_verified


def _require_finite_float(rec: Mapping[str, Any], key: str, study_label: str) -> float:
    val = rec.get(key)
    if val is None or isinstance(val, bool):
        raise ProvenanceValidationError(f"Study {study_label!r} is missing required numeric field {key!r}.")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ProvenanceValidationError(
            f"Study {study_label!r} field {key!r}={val!r} is not numeric."
        ) from exc
    if not math.isfinite(fval):
        raise ProvenanceValidationError(f"Study {study_label!r} field {key!r} is non-finite ({val!r}).")
    return fval


def _require_int(rec: Mapping[str, Any], key: str, study_label: str) -> int:
    fval = _require_finite_float(rec, key, study_label)
    if not fval.is_integer():
        raise ProvenanceValidationError(f"Study {study_label!r} field {key!r}={fval} must be an integer.")
    return int(fval)


def ingest_curated_meta_studies(
    records: str | Path | Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    endpoint_type: Literal["binary_2x2", "continuous", "precomputed"] = "precomputed",
    effect_measure: str = "OR",
    study_col: str = "study",
    col_map: Mapping[str, str] | None = None,
    alpha: float = 0.05,
    require_provenance: bool = True,
    require_field_boxes: bool = False,
    verify_source_files: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate curated literature study records and return ``(meta_df, curation_summary)``."""
    if endpoint_type not in ("binary_2x2", "continuous", "precomputed"):
        raise ValueError(
            f"Unsupported endpoint_type {endpoint_type!r}; expected 'binary_2x2', 'continuous', or 'precomputed'."
        )
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")

    family, is_log_input = resolve_effect_measure(effect_measure)
    if family is None:
        raise EffectScaleError(f"Unrecognised effect_measure: {effect_measure!r}")

    loaded = _load_records(records)
    cmap = dict(col_map or {})

    # Zero-PHI & identifier column checks
    all_keys: set[str] = set()
    all_strings: list[str] = []
    for rec in loaded:
        all_keys.update(str(k) for k in rec.keys())
        _collect_strings(rec, all_strings)
    id_cols = scan_identifier_columns(sorted(all_keys))
    if id_cols:
        raise ValueError(
            f"Patient-level identifier column(s) detected in literature curation records: {id_cols}"
        )
    assert_zero_phi_text(all_strings)

    def _col(logical: str) -> str:
        return cmap.get(logical, logical)

    study_key = _col(study_col)
    paper_ids: list[str] = []
    all_sources_readable = bool(require_provenance)
    all_explicitly_verified = bool(require_provenance)

    if endpoint_type == "binary_2x2":
        if family not in ("OR", "RR", "RD"):
            raise EffectScaleError(f"binary_2x2 requires OR, RR, or RD; got {effect_measure!r}")
        req = [_col("events_t"), _col("n_t"), _col("events_c"), _col("n_c")]
        rows = []
        for idx, rec in enumerate(loaded):
            s_label = str(rec.get(study_key, "")).strip() or f"study_{idx + 1}"
            if require_provenance:
                pid, src_ok, ver_ok = _validate_record_provenance(
                    rec, s_label, req, require_field_boxes, verify_source_files
                )
                all_sources_readable = all_sources_readable and src_ok
                all_explicitly_verified = all_explicitly_verified and ver_ok
            else:
                pid = str((rec.get("provenance") or {}).get("paper_id", s_label))
            et = _require_int(rec, req[0], s_label)
            nt = _require_int(rec, req[1], s_label)
            ec = _require_int(rec, req[2], s_label)
            nc = _require_int(rec, req[3], s_label)
            if nt < 1 or nc < 1 or not (0 <= et <= nt) or not (0 <= ec <= nc):
                raise ProvenanceValidationError(
                    f"Study {s_label!r} has invalid 2x2 counts: ({et}/{nt}, {ec}/{nc})."
                )
            rows.append({study_col: s_label, "events_t": et, "n_t": nt, "events_c": ec, "n_c": nc})
            paper_ids.append(pid)
        raw_df = pd.DataFrame(rows)
        meta_df = compute_binary_effect_sizes(
            raw_df, "events_t", "n_t", "events_c", "n_c", study_col, effect_measure=family  # type: ignore[arg-type]
        )
        meta_df["paper_id"] = paper_ids

    elif endpoint_type == "continuous":
        if family not in ("MD", "SMD"):
            raise EffectScaleError(f"continuous requires MD or SMD; got {effect_measure!r}")
        req = [_col("mean_t"), _col("sd_t"), _col("n_t"), _col("mean_c"), _col("sd_c"), _col("n_c")]
        rows = []
        for idx, rec in enumerate(loaded):
            s_label = str(rec.get(study_key, "")).strip() or f"study_{idx + 1}"
            if require_provenance:
                pid, src_ok, ver_ok = _validate_record_provenance(
                    rec, s_label, req, require_field_boxes, verify_source_files
                )
                all_sources_readable = all_sources_readable and src_ok
                all_explicitly_verified = all_explicitly_verified and ver_ok
            else:
                pid = str((rec.get("provenance") or {}).get("paper_id", s_label))
            mt = _require_finite_float(rec, req[0], s_label)
            sdt = _require_finite_float(rec, req[1], s_label)
            nt = _require_int(rec, req[2], s_label)
            mc = _require_finite_float(rec, req[3], s_label)
            sdc = _require_finite_float(rec, req[4], s_label)
            nc = _require_int(rec, req[5], s_label)
            if nt < 2 or nc < 2 or sdt <= 0.0 or sdc <= 0.0:
                raise ProvenanceValidationError(
                    f"Study {s_label!r} has invalid continuous inputs (require n>=2 and SD>0)."
                )
            rows.append(
                {study_col: s_label, "mean_t": mt, "sd_t": sdt, "n_t": nt, "mean_c": mc, "sd_c": sdc, "n_c": nc}
            )
            paper_ids.append(pid)
        raw_df = pd.DataFrame(rows)
        meta_df = compute_continuous_effect_sizes(
            raw_df, "mean_t", "sd_t", "n_t", "mean_c", "sd_c", "n_c", study_col, effect_measure=family  # type: ignore[arg-type]
        )
        meta_df["paper_id"] = paper_ids

    else:
        # precomputed: (effect, se) or (effect, ci_lower, ci_upper)
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        eff_key = _col("effect")
        se_key = _col("se")
        lo_key = _col("ci_lower")
        hi_key = _col("ci_upper")
        rows = []
        for idx, rec in enumerate(loaded):
            s_label = str(rec.get(study_key, "")).strip() or f"study_{idx + 1}"
            has_se = rec.get(se_key) is not None
            req = [eff_key, se_key] if has_se else [eff_key, lo_key, hi_key]
            if require_provenance:
                pid, src_ok, ver_ok = _validate_record_provenance(
                    rec, s_label, req, require_field_boxes, verify_source_files
                )
                all_sources_readable = all_sources_readable and src_ok
                all_explicitly_verified = all_explicitly_verified and ver_ok
            else:
                pid = str((rec.get("provenance") or {}).get("paper_id", s_label))
            eff = _require_finite_float(rec, eff_key, s_label)
            is_ratio = family in _RATIO_MEASURES and not is_log_input

            if has_se:
                se = _require_finite_float(rec, se_key, s_label)
                if se <= 0.0:
                    raise ProvenanceValidationError(f"Study {s_label!r} se must be > 0, got {se}.")
                if is_ratio:
                    if eff <= 0.0:
                        raise ProvenanceValidationError(
                            f"Study {s_label!r} ratio effect ({family}) must be > 0, got {eff}."
                        )
                    yi = math.log(eff)
                else:
                    yi = eff
            else:
                lo = _require_finite_float(rec, lo_key, s_label)
                hi = _require_finite_float(rec, hi_key, s_label)
                if is_ratio:
                    if lo <= 0.0 or eff <= 0.0 or hi <= 0.0:
                        raise ProvenanceValidationError(
                            f"Study {s_label!r} ratio effect and CI must be > 0, got ({eff}, {lo}, {hi})."
                        )
                    if not (lo <= eff <= hi) or hi <= lo:
                        raise ProvenanceValidationError(
                            f"Study {s_label!r} requires ci_lower <= effect <= ci_upper with ci_upper > ci_lower."
                        )
                    yi = math.log(eff)
                    log_lo, log_hi = math.log(lo), math.log(hi)
                    se = (log_hi - log_lo) / (2.0 * z_crit)
                    mid = 0.5 * (log_lo + log_hi)
                    if abs(yi - mid) > max(0.05, 0.15 * (log_hi - log_lo)):
                        raise ProvenanceValidationError(
                            f"Study {s_label!r} log-CI ({lo}, {hi}) is inconsistent with effect={eff}."
                        )
                else:
                    if not (lo <= eff <= hi) or hi <= lo:
                        raise ProvenanceValidationError(
                            f"Study {s_label!r} requires ci_lower <= effect <= ci_upper with ci_upper > ci_lower."
                        )
                    yi = eff
                    se = (hi - lo) / (2.0 * z_crit)

            rows.append(
                {
                    "study": s_label,
                    "log_effect": float(yi),
                    "se": float(se),
                    "var": float(se**2),
                    "effect": float(np.exp(yi)) if family in _RATIO_MEASURES else float(yi),
                    "effect_measure": family,
                    "paper_id": pid,
                }
            )
            paper_ids.append(pid)
        meta_df = pd.DataFrame(rows)

    summary = {
        "n_records": int(len(meta_df)),
        "distinct_papers": int(len(set(paper_ids))),
        "effect_measure": family,
        "provenance_structurally_valid": bool(require_provenance),
        "source_files_verified": bool(require_provenance and all_sources_readable),
        "provenance_verified": bool(require_provenance and all_sources_readable and all_explicitly_verified),
        "field_boxes_verified": bool(require_provenance and require_field_boxes),
    }
    return meta_df, summary


def _require_nonneg_int(mapping: Mapping[str, Any], key: str) -> int:
    val = mapping.get(key)
    if val is None or isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ProvenanceValidationError(f"PRISMA count {key!r} must be a non-negative integer, got {val!r}.")
    return val


def _require_int_dict(mapping: Mapping[str, Any], key: str) -> dict[str, int]:
    val = mapping.get(key)
    if not isinstance(val, Mapping):
        raise ProvenanceValidationError(f"PRISMA field {key!r} must be a dict[str, int].")
    out: dict[str, int] = {}
    for k, v in val.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ProvenanceValidationError(
                f"PRISMA field {key!r}[{k!r}] must be a non-negative integer, got {v!r}."
            )
        out[str(k)] = v
    return out


def reconcile_prisma_counts(counts: Mapping[str, Any]) -> dict[str, Any]:
    """Validate PRISMA 2020 conservation equations and return kwargs for ``prisma_2020``."""
    databases = _require_int_dict(counts, "databases")
    registers = _require_int_dict(counts, "registers") if "registers" in counts else {}
    removed_duplicates = _require_nonneg_int(counts, "removed_duplicates")
    removed_automation = _require_nonneg_int(counts, "removed_automation") if "removed_automation" in counts else 0
    removed_other = _require_nonneg_int(counts, "removed_other") if "removed_other" in counts else 0
    screened_excluded = _require_nonneg_int(counts, "screened_excluded")
    not_retrieved = _require_nonneg_int(counts, "not_retrieved")
    fulltext_excluded = _require_int_dict(counts, "fulltext_excluded")
    included_studies = _require_nonneg_int(counts, "included_studies")
    included_reports = _require_nonneg_int(counts, "included_reports")

    identified = sum(databases.values()) + sum(registers.values())
    removed = removed_duplicates + removed_automation + removed_other
    screened = identified - removed
    if screened < 0:
        raise ProvenanceValidationError(
            f"PRISMA identification conservation failed: identified ({identified}) < removed ({removed})."
        )
    if "screened" in counts and counts["screened"] != screened:
        raise ProvenanceValidationError(
            f"PRISMA screened mismatch: expected identified ({identified}) - removed ({removed}) = {screened}, "
            f"got {counts['screened']}."
        )

    sought = screened - screened_excluded
    if sought < 0:
        raise ProvenanceValidationError(
            f"PRISMA screening conservation failed: screened ({screened}) < screened_excluded ({screened_excluded})."
        )
    if "sought" in counts and counts["sought"] != sought:
        raise ProvenanceValidationError(
            f"PRISMA sought mismatch: expected screened ({screened}) - screened_excluded ({screened_excluded}) "
            f"= {sought}, got {counts['sought']}."
        )

    assessed = sought - not_retrieved
    if assessed < 0:
        raise ProvenanceValidationError(
            f"PRISMA retrieval conservation failed: sought ({sought}) < not_retrieved ({not_retrieved})."
        )
    if "assessed" in counts and counts["assessed"] != assessed:
        raise ProvenanceValidationError(
            f"PRISMA assessed mismatch: expected sought ({sought}) - not_retrieved ({not_retrieved}) "
            f"= {assessed}, got {counts['assessed']}."
        )

    ft_excl_total = sum(fulltext_excluded.values())
    db_retained = assessed - ft_excl_total
    if db_retained < 0:
        raise ProvenanceValidationError(
            f"PRISMA eligibility conservation failed: assessed ({assessed}) < "
            f"sum(fulltext_excluded) ({ft_excl_total})."
        )

    other_validated: dict[str, Any] | None = None
    other_retained = 0
    if counts.get("other") is not None:
        other = counts["other"]
        if not isinstance(other, Mapping):
            raise ProvenanceValidationError("PRISMA 'other' stream must be a mapping.")
        o_sources = _require_int_dict(other, "sources")
        o_not_ret = _require_nonneg_int(other, "not_retrieved")
        o_ft_excl = _require_int_dict(other, "fulltext_excluded")
        o_sought = sum(o_sources.values())
        o_assessed = o_sought - o_not_ret
        if o_assessed < 0:
            raise ProvenanceValidationError(
                f"PRISMA other-methods stream failed: sought ({o_sought}) < not_retrieved ({o_not_ret})."
            )
        other_retained = o_assessed - sum(o_ft_excl.values())
        if other_retained < 0:
            raise ProvenanceValidationError(
                f"PRISMA other-methods stream failed: assessed ({o_assessed}) < fulltext_excluded ({sum(o_ft_excl.values())})."
            )
        other_validated = {
            "sources": o_sources,
            "not_retrieved": o_not_ret,
            "fulltext_excluded": o_ft_excl,
        }

    total_retained = db_retained + other_retained
    if total_retained != included_reports:
        if other_validated is None:
            raise ProvenanceValidationError(
                f"PRISMA eligibility conservation failed: assessed ({assessed}) - "
                f"sum(fulltext_excluded) ({ft_excl_total}) = {db_retained}, "
                f"but included_reports = {included_reports}."
            )
        raise ProvenanceValidationError(
            f"PRISMA eligibility conservation failed: database retained ({db_retained}) + "
            f"other-methods retained ({other_retained}) = {total_retained}, "
            f"but included_reports = {included_reports}."
        )
    if not (0 < included_studies <= included_reports):
        raise ProvenanceValidationError(
            f"PRISMA inclusion invariant failed: require 0 < included_studies ({included_studies}) "
            f"<= included_reports ({included_reports})."
        )

    return {
        "databases": databases,
        "registers": registers,
        "removed_duplicates": removed_duplicates,
        "removed_automation": removed_automation,
        "removed_other": removed_other,
        "screened_excluded": screened_excluded,
        "not_retrieved": not_retrieved,
        "fulltext_excluded": fulltext_excluded,
        "included_studies": included_studies,
        "included_reports": included_reports,
        "other": other_validated,
    }
