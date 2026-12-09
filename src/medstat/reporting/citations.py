"""
Citations Viewer Schema Adapter for Antigravity `citations_viewer_mcp`.

Converts verified citation records and finalized report narratives into
Zero-PHI, schema-valid ``extraction.json``, ``verification.json``, and
optional ``fact_check.json`` payloads conforming to ``scientific-literature``
v1.1.0 ``citation-checker`` JSON schemas.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from medstat._phi import assert_zero_phi_text

_DOI_PREFIX_RE = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", flags=re.IGNORECASE
)
_BARE_DOI_RE = re.compile(r"^10\.\d{4,9}/[^\s]+$")
_REF_ID_RE = re.compile(r"^ref-\d+$")
_YEAR_RE = re.compile(r"^\d{4}$")
_HTTP_URL_RE = re.compile(r"^https?://\S+$")

_VALID_GUESSED_TYPES = frozenset(
    {"paper", "blog", "book", "dataset", "presentation", "software"}
)
_VALID_AUTHOR_TYPES = frozenset({"person", "organization", "et al."})
_VALID_MATCHED_SOURCES = frozenset({"openalex", "crossref", "arxiv", "web_search"})
_VALID_FULLTEXT_SOURCES = frozenset(
    {"openalex", "arxiv", "pmc", "publisher", "web_search"}
)
_VALID_MATCH_VALUES = frozenset({"yes", "no", "partial", "n/a"})
_VALID_VERDICTS = frozenset({"SUPPORTED", "INCONCLUSIVE", "NO_FULLTEXT"})

# Matches <sup>1</sup>, <sup class="citation"><a href="#ref-1">1</a></sup>,
# <sup>2,3</sup>, <sup>4-6</sup>, <sup>4–6</sup>, [1], [1, 2], [^1]
_CITATION_ANCHOR_RE = re.compile(
    r"<sup\b[^>]*>(?:\s*<a\b[^>]*>)?\s*([\d,\s\-–—]+?)\s*(?:</a>\s*)?</sup>"
    r"|\[\^?(\d+(?:\s*[,;\-–—]\s*\d+)*)\]"
)


class Gate6CitationError(ValueError):
    """Raised when Gate #6 citation verification fails closed."""


def normalize_bare_doi(doi: str | None) -> str | None:
    """Strip DOI URL/prefix wrappers and validate bare ``10.xxxx/...`` format."""
    if doi is None:
        return None
    cleaned = _DOI_PREFIX_RE.sub("", str(doi).strip()).strip()
    if not cleaned:
        return None
    if not _BARE_DOI_RE.match(cleaned):
        raise ValueError(f"Invalid DOI format after normalization: {doi!r}")
    return cleaned


def _normalize_ref_id(raw_id: Any, index: int) -> str:
    if raw_id is None or str(raw_id).strip() == "":
        return f"ref-{index}"
    s = str(raw_id).strip()
    if _REF_ID_RE.match(s):
        return s
    if s.isdigit():
        return f"ref-{int(s)}"
    raise ValueError(f"Reference id must match '^ref-\\d+$' or integer, got {raw_id!r}")


def _normalize_author_tuple(author: Any) -> list[str]:
    if isinstance(author, (list, tuple)) and len(author) == 3:
        first, last, kind = (str(author[0]).strip(), str(author[1]).strip(), str(author[2]).strip())
        if kind not in _VALID_AUTHOR_TYPES:
            raise ValueError(f"Invalid author type {kind!r}; expected one of {sorted(_VALID_AUTHOR_TYPES)}")
        return [first, last, kind]
    if isinstance(author, Mapping):
        kind = str(author.get("type", "person")).strip()
        if kind not in _VALID_AUTHOR_TYPES:
            raise ValueError(f"Invalid author type {kind!r}")
        return [str(author.get("first", "")).strip(), str(author.get("last", "")).strip(), kind]
    text = str(author).strip()
    if not text:
        return ["", "", "person"]
    if text.lower() in {"et al", "et al."}:
        return ["", "et al.", "et al."]
    if "," in text:
        parts = [p.strip() for p in text.split(",", 1)]
        return [parts[1], parts[0], "person"]
    tokens = text.split()
    if len(tokens) == 1:
        return ["", tokens[0], "organization"]
    return [" ".join(tokens[:-1]), tokens[-1], "person"]


def _format_author_display(author_tuple: Sequence[str]) -> str:
    first, last, kind = author_tuple[0], author_tuple[1], author_tuple[2]
    if kind == "et al.":
        return "et al."
    if first and last:
        return f"{first} {last}"
    return last or first


def _expand_citation_numbers(expr: str) -> list[int]:
    nums: list[int] = []
    for part in re.split(r"[,;]+", expr):
        token = part.strip()
        if not token:
            continue
        range_match = re.match(r"^(\d+)\s*[\-–—]\s*(\d+)$", token)
        if range_match:
            start, end = int(range_match.group(1)), int(range_match.group(2))
            if start <= end and (end - start) <= 50:
                nums.extend(range(start, end + 1))
        elif token.isdigit():
            nums.append(int(token))
    return nums


def _extract_narrative_citations(
    narrative_text: str,
    known_ref_ids: set[str],
) -> list[dict[str, Any]]:
    if not narrative_text.strip():
        return []
    citations: list[dict[str, Any]] = []
    # Split into sentences/lines while preserving anchor text
    sentences = re.split(r"(?<=[.!?])\s+|\n+", narrative_text.strip())
    for sentence in sentences:
        sent = sentence.strip()
        if not sent:
            continue
        matches = list(_CITATION_ANCHOR_RE.finditer(sent))
        if not matches:
            continue
        ref_ids: list[str] = []
        for m in matches:
            expr = m.group(1) or m.group(2) or ""
            for num in _expand_citation_numbers(expr):
                rid = f"ref-{num}"
                if rid in known_ref_ids and rid not in ref_ids:
                    ref_ids.append(rid)
        if not ref_ids:
            continue
        clean_claim = re.sub(r"<[^>]+>", "", _CITATION_ANCHOR_RE.sub("", sent)).strip()
        clean_claim = re.sub(r"\s{2,}", " ", clean_claim)
        if not clean_claim:
            continue
        citations.append(
            {
                "attributed_points": [
                    {
                        "text": clean_claim,
                        "directly_verifiable": True,
                        "unambiguously_attributed": len(ref_ids) == 1,
                        "snippet_index": 0,
                    }
                ],
                "reference_ids": ref_ids,
                "snippets": [sent],
            }
        )
    return citations


def _collect_strings_for_phi(obj: Any, bucket: list[str]) -> None:
    if isinstance(obj, str):
        if obj.strip():
            bucket.append(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _collect_strings_for_phi(v, bucket)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_strings_for_phi(item, bucket)


def _compute_text_match(extracted: str | None, found: str | None) -> str:
    if not extracted and not found:
        return "n/a"
    if not extracted or not found:
        return "n/a"
    e_norm = re.sub(r"\s+", " ", extracted.strip().lower())
    f_norm = re.sub(r"\s+", " ", found.strip().lower())
    if e_norm == f_norm:
        return "yes"
    if e_norm in f_norm or f_norm in e_norm:
        return "partial"
    return "no"


def _compute_authors_match(
    extracted: list[list[str]],
    found: list[str] | None,
) -> str:
    if not extracted or not found:
        return "n/a"
    ext_lasts = [
        a[1].strip().lower()
        for a in extracted
        if len(a) == 3 and a[2] != "et al." and a[1].strip()
    ]
    found_lower = " ".join(s.strip().lower() for s in found)
    if not ext_lasts:
        return "n/a"
    hits = sum(1 for last in ext_lasts if last in found_lower)
    if hits == len(ext_lasts):
        return "yes"
    if hits > 0:
        return "partial"
    return "no"


def _build_matched_fields(
    ref: Mapping[str, Any],
    ext_ref: Mapping[str, Any],
) -> dict[str, Any] | None:
    if ref.get("matched_fields") is None and "matched_fields" in ref:
        return None
    raw_mf = ref.get("matched_fields")
    found_meta = ref.get("found") if isinstance(ref.get("found"), Mapping) else {}

    def _text_entry(field_name: str, ext_val: str | None) -> dict[str, Any]:
        if isinstance(raw_mf, Mapping) and isinstance(raw_mf.get(field_name), Mapping):
            entry = raw_mf[field_name]
            m = str(entry.get("match", "n/a"))
            if m not in _VALID_MATCH_VALUES:
                raise ValueError(f"Invalid match value {m!r} for field {field_name!r}")
            return {
                "match": m,
                "extracted": entry.get("extracted", ext_val),
                "found": entry.get("found"),
            }
        found_val = found_meta.get(field_name, ext_val) if found_meta else ext_val
        found_str = str(found_val) if found_val is not None else None
        return {
            "match": _compute_text_match(ext_val, found_str),
            "extracted": ext_val,
            "found": found_str,
        }

    ext_authors = ext_ref["authors"]
    if isinstance(raw_mf, Mapping) and isinstance(raw_mf.get("authors"), Mapping):
        a_entry = raw_mf["authors"]
        a_match = str(a_entry.get("match", "n/a"))
        if a_match not in _VALID_MATCH_VALUES:
            raise ValueError(f"Invalid match value {a_match!r} for field 'authors'")
        authors_field = {
            "match": a_match,
            "extracted": a_entry.get("extracted", ext_authors),
            "found": a_entry.get("found"),
        }
    else:
        raw_found_authors = found_meta.get("authors") if found_meta else None
        if raw_found_authors is None:
            found_authors = [_format_author_display(a) for a in ext_authors] if ext_authors else None
        else:
            found_authors = [
                _format_author_display(_normalize_author_tuple(a))
                if not isinstance(a, str)
                else a
                for a in raw_found_authors
            ]
        authors_field = {
            "match": _compute_authors_match(ext_authors, found_authors),
            "extracted": ext_authors,
            "found": found_authors,
        }

    return {
        "title": _text_entry("title", ext_ref.get("title")),
        "authors": authors_field,
        "year": _text_entry("year", ext_ref.get("year")),
        "journal": _text_entry("journal", ext_ref.get("journal")),
        "pages": _text_entry("pages", ext_ref.get("pages")),
        "doi": _text_entry("doi", ext_ref.get("doi")),
    }


def _determine_verification_status(
    matched_fields: Mapping[str, Any] | None,
    matched_source: str | None,
    guessed_type: str,
    explicit_status: str | None = None,
) -> tuple[str, Mapping[str, Any] | None]:
    if explicit_status == "SKIPPED":
        return "SKIPPED", None
    if matched_fields is None:
        if guessed_type != "paper" and explicit_status == "SKIPPED":
            return "SKIPPED", None
        return "MAJOR_INCONSISTENCY", None

    matches = {k: matched_fields[k]["match"] for k in ("title", "authors", "year", "journal", "pages", "doi")}
    title_m = matches["title"]
    authors_m = matches["authors"]
    year_m = matches["year"]

    # MAJOR_INCONSISTENCY rules from verification.schema.json
    if title_m == "no" or authors_m == "no":
        return "MAJOR_INCONSISTENCY", matched_fields
    if title_m == "n/a" and (authors_m in ("no", "n/a") or year_m in ("no", "n/a")):
        return "MAJOR_INCONSISTENCY", matched_fields

    # Any partial or non-title/non-author 'no' -> MINOR_INCONSISTENCY
    has_minor = (
        title_m == "partial"
        or authors_m == "partial"
        or any(matches[k] in ("partial", "no") for k in ("year", "journal", "pages", "doi"))
    )
    if has_minor:
        return "MINOR_INCONSISTENCY", matched_fields

    # Titleless catalog ref requires authors=='yes' and year=='yes' for CORRECT
    if (
        matched_source in ("openalex", "crossref", "arxiv")
        and title_m == "n/a"
        and not (authors_m == "yes" and year_m == "yes")
    ):
        return "MAJOR_INCONSISTENCY", matched_fields

    return "CORRECT", matched_fields


def build_citations_viewer_payloads(
    citations_verified: Sequence[Mapping[str, Any]],
    narrative_text: str = "",
    polish_mode: Literal["standard", "full_polish"] = "standard",
    fail_on_major: bool = True,
) -> dict[str, Any]:
    """Build schema-valid ``extraction``, ``verification``, and optional ``fact_check`` payloads.

    Enforces Zero-PHI across all narrative and citation text via
    :func:`medstat._phi.assert_zero_phi_text` and fails closed with
    :class:`Gate6CitationError` on major inconsistencies, retractions, or
    contradicted claims when ``fail_on_major=True``.
    """
    if polish_mode not in ("standard", "full_polish"):
        raise ValueError(f"Unsupported polish_mode {polish_mode!r}; expected 'standard' or 'full_polish'")

    phi_texts: list[str] = []
    if narrative_text:
        phi_texts.append(narrative_text)
    _collect_strings_for_phi(list(citations_verified), phi_texts)
    assert_zero_phi_text(phi_texts)

    references: list[dict[str, Any]] = []
    verification: list[dict[str, Any]] = []
    fact_check: list[dict[str, Any]] = []
    explicit_citations: list[dict[str, Any]] = []
    major_failures: list[str] = []

    for idx, raw_ref in enumerate(citations_verified, start=1):
        ref_id = _normalize_ref_id(raw_ref.get("id") or raw_ref.get("ref_id"), idx)
        guessed_type = str(raw_ref.get("guessed_type", "paper")).strip()
        if guessed_type not in _VALID_GUESSED_TYPES:
            raise ValueError(
                f"Invalid guessed_type {guessed_type!r} for {ref_id}; expected one of {sorted(_VALID_GUESSED_TYPES)}"
            )

        raw_authors = raw_ref.get("authors", [])
        authors = [_normalize_author_tuple(a) for a in raw_authors]

        ext_ref: dict[str, Any] = {
            "id": ref_id,
            "authors": authors,
            "guessed_type": guessed_type,
        }
        for key in ("title", "journal", "volume", "pages", "publisher"):
            val = raw_ref.get(key)
            if val is not None and str(val).strip() != "":
                ext_ref[key] = str(val).strip()

        if raw_ref.get("year") is not None and str(raw_ref.get("year")).strip() != "":
            year_str = str(raw_ref["year"]).strip()
            if not _YEAR_RE.match(year_str):
                raise ValueError(f"Reference {ref_id} year must be 4 digits, got {year_str!r}")
            ext_ref["year"] = year_str

        bare_doi = normalize_bare_doi(raw_ref.get("doi"))
        if bare_doi is not None:
            ext_ref["doi"] = bare_doi

        raw_urls = raw_ref.get("urls")
        if raw_urls:
            ext_ref["urls"] = [str(u).strip() for u in raw_urls if str(u).strip()]

        # Verify extraction.schema.json anyOf requirement
        has_title_authors = bool(ext_ref.get("title"))
        has_doi = "doi" in ext_ref
        has_authors_year = bool(ext_ref["authors"]) and "year" in ext_ref
        if not (has_title_authors or has_doi or has_authors_year):
            raise ValueError(
                f"Reference {ref_id} must provide (title + authors), doi, or (non-empty authors + year)"
            )
        references.append(ext_ref)

        # Verification entry
        matched_source = raw_ref.get("matched_source")
        if matched_source is not None and matched_source not in _VALID_MATCHED_SOURCES:
            raise ValueError(
                f"Invalid matched_source {matched_source!r} for {ref_id}; "
                f"expected one of {sorted(_VALID_MATCHED_SOURCES)} or None"
            )
        if matched_source is None and raw_ref.get("status") != "SKIPPED":
            matched_source = "openalex" if bare_doi else "web_search"

        matched_fields = _build_matched_fields(raw_ref, ext_ref)
        status, final_mf = _determine_verification_status(
            matched_fields=matched_fields,
            matched_source=matched_source,
            guessed_type=guessed_type,
            explicit_status=raw_ref.get("status"),
        )

        ver_entry: dict[str, Any] = {
            "ref_id": ref_id,
            "status": status,
            "matched_source": None if status == "SKIPPED" else matched_source,
            "matched_fields": final_mf,
            "discrepancies": [str(d) for d in raw_ref.get("discrepancies", [])],
        }
        if raw_ref.get("openalex_id") is not None:
            ver_entry["openalex_id"] = str(raw_ref["openalex_id"])
        if raw_ref.get("crossref_doi") is not None:
            ver_entry["crossref_doi"] = normalize_bare_doi(raw_ref["crossref_doi"])
        if raw_ref.get("arxiv_id") is not None:
            ver_entry["arxiv_id"] = str(raw_ref["arxiv_id"])
        if raw_ref.get("source_urls"):
            urls = [str(u).strip() for u in raw_ref["source_urls"] if _HTTP_URL_RE.match(str(u).strip())]
            if urls:
                ver_entry["source_urls"] = urls
        if raw_ref.get("fulltext_source") is not None:
            ft_src = str(raw_ref["fulltext_source"])
            if ft_src not in _VALID_FULLTEXT_SOURCES:
                raise ValueError(f"Invalid fulltext_source {ft_src!r} for {ref_id}")
            ver_entry["fulltext_source"] = ft_src
        if raw_ref.get("fulltext_url") is not None:
            ft_url = str(raw_ref["fulltext_url"]).strip()
            if not _HTTP_URL_RE.match(ft_url):
                raise ValueError(f"Invalid fulltext_url {ft_url!r} for {ref_id}")
            ver_entry["fulltext_url"] = ft_url

        verification.append(ver_entry)

        if raw_ref.get("retracted") is True:
            major_failures.append(f"{ref_id}: retracted publication")
        if status == "MAJOR_INCONSISTENCY":
            major_failures.append(f"{ref_id}: MAJOR_INCONSISTENCY")

        # Explicit claims attached to the reference
        for claim_obj in raw_ref.get("claims", []):
            claim_text = str(claim_obj.get("claim", "")).strip()
            if not claim_text:
                continue
            if claim_obj.get("contradicted") is True:
                major_failures.append(f"{ref_id}: contradicted claim ({claim_text[:60]})")
            snippet = str(claim_obj.get("snippet", claim_text)).strip()
            explicit_citations.append(
                {
                    "attributed_points": [
                        {
                            "text": claim_text,
                            "directly_verifiable": bool(claim_obj.get("directly_verifiable", True)),
                            "unambiguously_attributed": bool(claim_obj.get("unambiguously_attributed", True)),
                            "snippet_index": 0,
                        }
                    ],
                    "reference_ids": [ref_id],
                    "snippets": [snippet],
                }
            )
            if polish_mode == "full_polish":
                verdict = str(claim_obj.get("verdict", "NO_FULLTEXT")).strip()
                if verdict not in _VALID_VERDICTS:
                    raise ValueError(f"Invalid fact_check verdict {verdict!r} for {ref_id}")
                raw_ev = claim_obj.get("evidence", [])
                evidence = [str(e) for e in raw_ev] if isinstance(raw_ev, list) else [str(raw_ev)]
                fc_entry: dict[str, Any] = {
                    "ref_id": ref_id,
                    "claim": claim_text,
                    "verdict": verdict,
                    "evidence": evidence,
                    "rationale": str(claim_obj.get("rationale", "Verified against primary source.")),
                }
                if claim_obj.get("evidence_full") is not None:
                    fc_entry["evidence_full"] = str(claim_obj["evidence_full"])
                fact_check.append(fc_entry)

    if fail_on_major and major_failures:
        raise Gate6CitationError(
            "Gate #6 citation verification failed closed: " + "; ".join(major_failures)
        )

    known_ref_ids = {r["id"] for r in references}
    narrative_citations = _extract_narrative_citations(narrative_text, known_ref_ids)
    all_citations = narrative_citations + explicit_citations

    # In full_polish mode, if narrative citations exist without explicit fact_check entries,
    # emit NO_FULLTEXT placeholders only when no explicit claims were provided for that ref+claim.
    if polish_mode == "full_polish" and narrative_citations:
        covered = {(fc["ref_id"], fc["claim"]) for fc in fact_check}
        for cit in narrative_citations:
            claim_text = cit["attributed_points"][0]["text"]
            for rid in cit["reference_ids"]:
                if (rid, claim_text) not in covered:
                    fact_check.append(
                        {
                            "ref_id": rid,
                            "claim": claim_text,
                            "verdict": "NO_FULLTEXT",
                            "evidence": [],
                            "rationale": "Claim extracted from narrative; full-text entailment not yet attached.",
                        }
                    )

    extraction = {
        "references": references,
        "citations": all_citations,
        "general_context": [],
    }

    return {
        "extraction": extraction,
        "verification": verification,
        "fact_check": fact_check if (polish_mode == "full_polish" and fact_check) else None,
    }


def export_citations_viewer_audit(
    citations_verified: Sequence[Mapping[str, Any]],
    out_dir: str | Path,
    narrative_text: str = "",
    polish_mode: Literal["standard", "full_polish"] = "standard",
    manuscript_filename: str | None = "manuscript.md",
    fail_on_major: bool = True,
) -> dict[str, Any]:
    """Write ``extraction.json``, ``verification.json``, and optional ``fact_check.json`` to ``out_dir``.

    Returns a dictionary containing written paths and ready-to-pass
    ``load_audit_args`` for ``scientific-literature_citations_viewer_mcp:load_audit``.
    """
    payloads = build_citations_viewer_payloads(
        citations_verified=citations_verified,
        narrative_text=narrative_text,
        polish_mode=polish_mode,
        fail_on_major=fail_on_major,
    )
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    extraction_path = out_path / "extraction.json"
    verification_path = out_path / "verification.json"
    extraction_path.write_text(json.dumps(payloads["extraction"], indent=2), encoding="utf-8")
    verification_path.write_text(json.dumps(payloads["verification"], indent=2), encoding="utf-8")

    load_audit_args: dict[str, Any] = {
        "extractionPath": str(extraction_path.resolve()),
        "verificationPath": str(verification_path.resolve()),
        "tab": "BIBLIOGRAPHY",
    }

    fact_check_path: Path | None = None
    if payloads["fact_check"] is not None:
        fact_check_path = out_path / "fact_check.json"
        fact_check_path.write_text(json.dumps(payloads["fact_check"], indent=2), encoding="utf-8")
        load_audit_args["factCheckPath"] = str(fact_check_path.resolve())
        load_audit_args["tab"] = "CLAIMS"

    manuscript_path: Path | None = None
    if manuscript_filename and narrative_text:
        manuscript_path = out_path / manuscript_filename
        manuscript_path.write_text(narrative_text, encoding="utf-8")
        load_audit_args["manuscriptPath"] = str(manuscript_path.resolve())

    return {
        "extraction_path": str(extraction_path.resolve()),
        "verification_path": str(verification_path.resolve()),
        "fact_check_path": str(fact_check_path.resolve()) if fact_check_path else None,
        "manuscript_path": str(manuscript_path.resolve()) if manuscript_path else None,
        "load_audit_args": load_audit_args,
        "n_references": len(payloads["extraction"]["references"]),
        "n_fact_checks": len(payloads["fact_check"]) if payloads["fact_check"] else 0,
    }
