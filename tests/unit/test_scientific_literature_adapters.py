"""Unit, schema-conformance, Zero-PHI, and Cloud parity tests for Scientific Literature adapters."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from medstat.figures.flow import prisma_2020
from medstat.meta import (
    ProvenanceValidationError,
    ingest_curated_meta_studies,
    reconcile_prisma_counts,
    run_meta_analysis,
)
from medstat.reporting import (
    Gate6CitationError,
    build_citations_viewer_payloads,
    export_citations_viewer_audit,
)
from medstat.reporting.citations import normalize_bare_doi

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_citations() -> list[dict]:
    return [
        {
            "id": "ref-1",
            "title": "The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3)",
            "authors": [
                ["Mervyn", "Singer", "person"],
                ["Clifford S.", "Deutschman", "person"],
                ["", "et al.", "et al."],
            ],
            "year": "2016",
            "journal": "JAMA",
            "volume": "315",
            "pages": "801-810",
            "doi": "https://doi.org/10.1001/jama.2016.0287",
            "guessed_type": "paper",
            "matched_source": "openalex",
            "claims": [
                {
                    "claim": "Sepsis-3 defines sepsis as life-threatening organ dysfunction caused by a dysregulated host response.",
                    "verdict": "SUPPORTED",
                    "evidence": ["Sepsis should be defined as life-threatening organ dysfunction caused by a dysregulated host response to infection."],
                    "evidence_full": "Consensus definition in JAMA 2016;315:801-810.",
                    "rationale": "Direct verbatim match to Sepsis-3 consensus definition.",
                }
            ],
        },
        {
            "id": "ref-2",
            "title": "Surviving Sepsis Campaign: International Guidelines for Management of Sepsis and Septic Shock 2021",
            "authors": ["Laura Evans", "Andrew Rhodes", "et al."],
            "year": 2021,
            "journal": "Intensive Care Med",
            "pages": "1181-1247",
            "doi": "doi:10.1007/s00134-021-06506-y",
            "guessed_type": "paper",
            "matched_source": "crossref",
        },
    ]


def test_normalize_bare_doi():
    assert normalize_bare_doi("https://doi.org/10.1001/jama.2016.0287") == "10.1001/jama.2016.0287"
    assert normalize_bare_doi("http://dx.doi.org/10.1056/NEJMoa123456") == "10.1056/NEJMoa123456"
    assert normalize_bare_doi("doi: 10.1007/s00134-021-06506-y") == "10.1007/s00134-021-06506-y"
    assert normalize_bare_doi(None) is None
    with pytest.raises(ValueError, match="Invalid DOI"):
        normalize_bare_doi("not-a-doi")


def test_citations_viewer_standard_vs_full_polish(tmp_path: Path):
    cits = _sample_citations()
    narrative = "Sepsis-3 updated clinical criteria.<sup>1</sup> Guidelines recommend rapid resuscitation.<sup>2</sup>"

    std_res = export_citations_viewer_audit(cits, tmp_path / "std", narrative_text=narrative, polish_mode="standard")
    assert std_res["fact_check_path"] is None
    assert std_res["load_audit_args"]["tab"] == "BIBLIOGRAPHY"
    assert "factCheckPath" not in std_res["load_audit_args"]
    ext = json.loads(Path(std_res["extraction_path"]).read_text(encoding="utf-8"))
    ver = json.loads(Path(std_res["verification_path"]).read_text(encoding="utf-8"))
    assert len(ext["references"]) == 2
    assert ext["references"][0]["doi"] == "10.1001/jama.2016.0287"
    assert all(len(a) == 3 for a in ext["references"][1]["authors"])
    assert all(v["status"] == "CORRECT" for v in ver)

    fp_res = export_citations_viewer_audit(cits, tmp_path / "fp", narrative_text=narrative, polish_mode="full_polish")
    assert fp_res["fact_check_path"] is not None
    assert fp_res["load_audit_args"]["tab"] == "CLAIMS"
    assert "factCheckPath" in fp_res["load_audit_args"]
    fc = json.loads(Path(fp_res["fact_check_path"]).read_text(encoding="utf-8"))
    assert fc[0]["verdict"] == "SUPPORTED"
    assert fc[0]["ref_id"] == "ref-1"


def test_citations_viewer_statuses_and_fail_closed():
    minor_ref = {
        "id": "ref-1",
        "title": "Sepsis-3",
        "authors": [["Mervyn", "Singer", "person"]],
        "year": "2016",
        "journal": "JAMA",
        "found": {"title": "Sepsis-3", "authors": ["Mervyn Singer"], "year": "2017", "journal": "JAMA"},
    }
    res_minor = build_citations_viewer_payloads([minor_ref], polish_mode="standard")
    assert res_minor["verification"][0]["status"] == "MINOR_INCONSISTENCY"

    skipped_ref = {
        "id": "ref-1",
        "title": "WHO Sepsis Dataset",
        "authors": [["", "WHO", "organization"]],
        "year": "2020",
        "guessed_type": "dataset",
        "status": "SKIPPED",
    }
    res_skip = build_citations_viewer_payloads([skipped_ref], polish_mode="standard")
    assert res_skip["verification"][0]["status"] == "SKIPPED"
    assert res_skip["verification"][0]["matched_fields"] is None

    major_ref = {
        "id": "ref-1",
        "title": "Fabricated Study Title",
        "authors": [["Jane", "Doe", "person"]],
        "year": "2024",
        "found": {"title": "Completely Different Paper", "authors": ["John Smith"], "year": "2024"},
    }
    with pytest.raises(Gate6CitationError, match="MAJOR_INCONSISTENCY"):
        build_citations_viewer_payloads([major_ref], fail_on_major=True)
    res_major = build_citations_viewer_payloads([major_ref], fail_on_major=False)
    assert res_major["verification"][0]["status"] == "MAJOR_INCONSISTENCY"

    retracted_ref = dict(_sample_citations()[0], retracted=True)
    with pytest.raises(Gate6CitationError, match="retracted"):
        build_citations_viewer_payloads([retracted_ref], fail_on_major=True)


@pytest.mark.parametrize(
    "phi_snippet",
    [
        "Patient HN: 1234567 presented with sepsis.<sup>1</sup>",
        "Citizen ID 1100700123456 was enrolled.<sup>1</sup>",
        "Contact 081-234-5678 for follow-up.<sup>1</sup>",
        "Mr. Somchai recovered after antibiotics.<sup>1</sup>",
    ],
)
def test_citations_zero_phi_fail_closed(phi_snippet: str):
    with pytest.raises(ValueError):
        build_citations_viewer_payloads(_sample_citations(), narrative_text=phi_snippet)


def test_ingest_curated_meta_studies_binary_continuous_precomputed():
    bin_records = [
        {
            "study": "Trial A",
            "events_t": 15,
            "n_t": 100,
            "events_c": 30,
            "n_c": 100,
            "provenance": {
                "paper_id": "PMC1001",
                "file_path": "downloads/PMC1001/paper.pdf",
                "fields": {
                    k: {"target_text": str(v), "box": {"x": 0.1, "y": 0.2, "width": 0.1, "height": 0.02}}
                    for k, v in [("events_t", 15), ("n_t", 100), ("events_c", 30), ("n_c", 100)]
                },
            },
        },
        {
            "study": "Trial B (Subgroup 1)",
            "events_t": 20,
            "n_t": 120,
            "events_c": 35,
            "n_c": 120,
            "provenance": {
                "paper_id": "PMC1002",
                "file_path": "downloads/PMC1002/paper.pdf",
                "fields": {
                    k: {"target_text": str(v), "_cell_coords": "Table2!B4"}
                    for k, v in [("events_t", 20), ("n_t", 120), ("events_c", 35), ("n_c", 120)]
                },
            },
        },
        {
            "study": "Trial B (Subgroup 2)",
            "events_t": 10,
            "n_t": 80,
            "events_c": 18,
            "n_c": 80,
            "provenance": {
                "paper_id": "PMC1002",
                "file_path": "downloads/PMC1002/paper.pdf",
                "fields": {
                    k: {"target_text": str(v), "_cell_coords": "Table2!C4"}
                    for k, v in [("events_t", 10), ("n_t", 80), ("events_c", 18), ("n_c", 80)]
                },
            },
        },
    ]
    meta_df, summary = ingest_curated_meta_studies(
        bin_records, endpoint_type="binary_2x2", effect_measure="OR", require_field_boxes=True
    )
    assert summary["n_records"] == 3
    assert summary["distinct_papers"] == 2
    assert summary["field_boxes_verified"] is True
    res = run_meta_analysis(meta_df, effect_measure="OR")
    assert res["k"] == 3

    cont_records = [
        {
            "study": "Cont 1",
            "mean_t": 5.0,
            "sd_t": 1.2,
            "n_t": 50,
            "mean_c": 6.0,
            "sd_c": 1.3,
            "n_c": 50,
            "provenance": {"paper_id": "PMC2001", "source_type": "pdf_table"},
        },
        {
            "study": "Cont 2",
            "mean_t": 4.8,
            "sd_t": 1.1,
            "n_t": 60,
            "mean_c": 5.5,
            "sd_c": 1.2,
            "n_c": 60,
            "provenance": {"paper_id": "PMC2002", "source_type": "pdf_table"},
        },
    ]
    cont_df, cont_sum = ingest_curated_meta_studies(cont_records, endpoint_type="continuous", effect_measure="MD")
    assert cont_sum["effect_measure"] == "MD"
    assert len(cont_df) == 2

    pre_records = [
        {
            "study": "Cohort 1",
            "effect": 0.72,
            "ci_lower": 0.55,
            "ci_upper": 0.94,
            "provenance": {"paper_id": "PMC3001", "source_type": "pdf_text"},
        },
        {
            "study": "Cohort 2",
            "effect": 0.80,
            "ci_lower": 0.65,
            "ci_upper": 0.98,
            "provenance": {"paper_id": "PMC3002", "source_type": "pdf_text"},
        },
    ]
    pre_df, pre_sum = ingest_curated_meta_studies(pre_records, endpoint_type="precomputed", effect_measure="HR")
    assert pre_sum["effect_measure"] == "HR"
    assert np.allclose(pre_df["effect"].to_numpy(), [0.72, 0.80])


def test_ingest_curated_meta_studies_fail_closed():
    # Missing provenance
    with pytest.raises(ProvenanceValidationError, match="provenance"):
        ingest_curated_meta_studies(
            [{"study": "S1", "effect": 0.8, "se": 0.1}],
            endpoint_type="precomputed",
            effect_measure="OR",
            require_provenance=True,
        )
    # Invalid bounding box (> 1.0)
    with pytest.raises(ProvenanceValidationError, match="outside"):
        ingest_curated_meta_studies(
            [
                {
                    "study": "S1",
                    "effect": 0.8,
                    "se": 0.1,
                    "provenance": {
                        "paper_id": "P1",
                        "file_path": "p1.pdf",
                        "fields": {
                            "effect": {"target_text": "0.8", "box": {"x": 1.2, "y": 0.1, "width": 0.1, "height": 0.1}},
                            "se": {"target_text": "0.1", "box": {"x": 0.2, "y": 0.1, "width": 0.1, "height": 0.1}},
                        },
                    },
                }
            ],
            endpoint_type="precomputed",
            effect_measure="OR",
            require_field_boxes=True,
        )
    # Patient identifier column rejected
    with pytest.raises(ValueError, match="identifier"):
        ingest_curated_meta_studies(
            [{"study": "S1", "patient_id": "P001", "effect": 0.8, "se": 0.1, "provenance": {"paper_id": "P1", "source_type": "pdf"}}],
            endpoint_type="precomputed",
            effect_measure="OR",
        )


def test_reconcile_prisma_counts_and_render(tmp_path: Path):
    valid_counts = {
        "databases": {"PubMed": 420, "OpenAlex": 180},
        "registers": {"ClinicalTrials.gov": 40},
        "removed_duplicates": 140,
        "removed_automation": 0,
        "removed_other": 0,
        "screened_excluded": 420,
        "not_retrieved": 10,
        "fulltext_excluded": {"Wrong outcome": 35, "No control arm": 23},
        "included_studies": 10,
        "included_reports": 12,
    }
    validated = reconcile_prisma_counts(valid_counts)
    fig_res = prisma_2020(**validated, out_path=str(tmp_path / "prisma.png"), journal="NEJM")
    assert Path(fig_res.png_path).exists()

    bad_counts = dict(valid_counts, included_reports=15)
    with pytest.raises(ProvenanceValidationError, match="eligibility conservation"):
        reconcile_prisma_counts(bad_counts)


def test_cloud_parity_citations_and_curation(tmp_path: Path):
    # 1. Verify evidence-pipeline.md standalone export_citations_viewer_audit matches engine
    ep_text = (REPO_ROOT / "skills/_shared/references/evidence-pipeline.md").read_text(encoding="utf-8")
    py_blocks = re.findall(r"```python\n(.*?)```", ep_text, flags=re.DOTALL)
    assert py_blocks, "Expected standalone citations helper in evidence-pipeline.md"
    ns_cit: dict = {}
    exec(py_blocks[-1], ns_cit)
    cits = _sample_citations()
    eng = export_citations_viewer_audit(cits, tmp_path / "eng_cit", polish_mode="full_polish")
    cld = ns_cit["export_citations_viewer_audit"](cits, tmp_path / "cld_cit", polish_mode="full_polish")
    assert eng["n_references"] == cld["n_references"] == 2
    assert eng["n_fact_checks"] == cld["n_fact_checks"] == 1
    assert eng["load_audit_args"]["tab"] == cld["load_audit_args"]["tab"] == "CLAIMS"

    # 2. Verify Recipe 24 standalone ingest_curated_meta_studies & reconcile_prisma_counts match engine
    r07_text = (REPO_ROOT / "skills/shinystat-cloud/references/recipes/07-validation-samplesize-meta.md").read_text(encoding="utf-8")
    r24_section = r07_text.split("## 24.")[1]
    r24_blocks = re.findall(r"```python\n(.*?)```", r24_section, flags=re.DOTALL)
    ns_meta: dict = {}
    for blk in r24_blocks:
        exec(blk, ns_meta)

    pre_records = [
        {"study": "C1", "effect": 0.72, "ci_lower": 0.55, "ci_upper": 0.94, "provenance": {"paper_id": "P1", "source_type": "pdf"}},
        {"study": "C2", "effect": 0.80, "ci_lower": 0.65, "ci_upper": 0.98, "provenance": {"paper_id": "P2", "source_type": "pdf"}},
    ]
    eng_df, eng_sum = ingest_curated_meta_studies(pre_records, endpoint_type="precomputed", effect_measure="HR")
    cld_df, cld_sum = ns_meta["ingest_curated_meta_studies"](pre_records, endpoint_type="precomputed", effect_measure="HR")
    assert eng_sum == cld_sum
    assert np.allclose(eng_df["log_effect"].to_numpy(), cld_df["log_effect"].to_numpy())
    assert np.allclose(eng_df["se"].to_numpy(), cld_df["se"].to_numpy())

    counts = {
        "databases": {"PubMed": 100},
        "removed_duplicates": 20,
        "screened_excluded": 50,
        "not_retrieved": 5,
        "fulltext_excluded": {"Wrong design": 15},
        "included_studies": 8,
        "included_reports": 10,
    }
    assert reconcile_prisma_counts(counts) == ns_meta["reconcile_prisma_counts"](counts)


def test_universal_scientific_literature_and_dataset_curator_skill_contracts():
    """ADR 90: Verify all-in scientific-literature + /dataset-curator routing across shared refs & SKILL.md."""
    ep = (REPO_ROOT / "skills/_shared/references/evidence-pipeline.md").read_text(encoding="utf-8")
    lc = (REPO_ROOT / "skills/_shared/references/literature-curation.md").read_text(encoding="utf-8")
    sp = (REPO_ROOT / "skills/_shared/references/subagent-protocol.md").read_text(encoding="utf-8")
    dh = (REPO_ROOT / "skills/_shared/references/decision-heuristics.md").read_text(encoding="utf-8")
    local_skill = (REPO_ROOT / "skills/shinystat/SKILL.md").read_text(encoding="utf-8")
    cloud_skill = (REPO_ROOT / "skills/shinystat-cloud/SKILL.md").read_text(encoding="utf-8")

    # 1. Full scientific-literature search, ontology, verification, extraction & viewer suite in evidence-pipeline.md
    for token in (
        "literature-search-openalex",
        "pubmed-database",
        "clinical-trials-database",
        "literature-search-europepmc",
        "openfda-database",
        "literature-search-biorxiv",
        "literature-search-arxiv",
        "map-ncbi-taxonomy",
        "map-uberon",
        "citation-checker",
        "check_existence.py",
        "check_claims_against_fulltext_pdf.py",
        "citation-check-viewer",
        "/dataset-curator",
        "paper-finder",
        "paper-processing",
        "verify_provenance.py",
        "scientific-literature_dataset_viewer",
        "bare filenames",
        "Zero Unsolicited References",
    ):
        assert token in ep, f"evidence-pipeline.md missing required ADR 90 token: {token}"

    # 2. Full /dataset-curator invariants, verification, scaling & MCP path contract in literature-curation.md
    for token in (
        "literature-search-openalex",
        "pubmed-database",
        "clinical-trials-database",
        "literature-search-europepmc",
        "openfda-database",
        "literature-search-biorxiv",
        "literature-search-arxiv",
        "map-ncbi-taxonomy",
        "map-uberon",
        "NO EXTRACTION WITHOUT LOCAL FILES",
        "No Abstract-Only Extraction",
        "paper_manifest.json",
        "data/downloads/<paper_id>/logs.json",
        "verify_provenance.py",
        "<= 10` Documents AND `<= 100` Total Pages",
        "> 3 Papers",
        "curation_instructions.txt",
        "NEVER pass absolute paths",
        "open_run",
        "update_run",
        "get_progress",
        "set_view",
        "get_state",
        "clear_run",
    ):
        assert token in lc, f"literature-curation.md missing required ADR 90 token: {token}"

    # 3. Subagent protocol, decision heuristics, and both SKILL.md files route to full suite + dataset-curator
    for token in ("literature-search-biorxiv", "literature-search-arxiv", "citation-checker", "/dataset-curator", "verify_provenance.py"):
        assert token in sp, f"subagent-protocol.md missing required ADR 90 token: {token}"
    assert "/dataset-curator" in dh and "bioRxiv/medRxiv" in dh
    for label, skill_text in (("shinystat", local_skill), ("shinystat-cloud", cloud_skill)):
        assert "scientific-literature" in skill_text, f"{label} SKILL.md missing scientific-literature routing"
        assert "dataset-curator" in skill_text, f"{label} SKILL.md missing dataset-curator routing"
        assert "references/literature-curation.md" in skill_text, f"{label} SKILL.md missing literature-curation.md link"
        assert "references/evidence-pipeline.md" in skill_text, f"{label} SKILL.md missing evidence-pipeline.md link"
