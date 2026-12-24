"""Unit & Cloud-parity tests for pre-submission manuscript polish audit (ADR 91)."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from medstat.reporting.integrity import audit_manuscript_polish, verify_report_integrity
from medstat.reporting.ir import ReportDocument


def _build_valid_tcep_doc() -> ReportDocument:
    doc = ReportDocument(
        title="Synthetic Substance-Induced Psychosis Study",
        authors=["Resident Mock"],
        institution="Mock EM Department",
        results_dict={"n_total": 389, "pct_case": 30.8, "year": 2026},
    )
    doc.add_heading("บทคัดย่อ", level=1)
    doc.add_paragraph(
        "บทนำ: ภาวะทางจิตจากสารเสพติดพบได้บ่อยในปี 2569. "
        "วัตถุประสงค์: เพื่อศึกษาความชุกในผู้รับบริการ 389 ราย. "
        "วิธีดำเนินการวิจัย: การศึกษาแบบตัดขวางย้อนหลัง. "
        "ผลการวิจัย: พบผู้ป่วยเข้าเกณฑ์ร้อยละ 30.8%. "
        "สรุป: ควรคัดกรองอย่างเป็นระบบ."
    )
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "Background: Substance-induced psychosis is common in 2026. "
        "Objective: To determine prevalence among 389 visits. "
        "Methods: Retrospective cross-sectional study. "
        "Results: Prevalence was 30.8%. "
        "Conclusion: Systematic screening is warranted."
    )
    doc.add_heading("Methods", level=1)
    doc.add_paragraph(
        "Statistical analyses were conducted using Python (medstat) on 389 visits. "
        "Cohort retention progressed from 389 screened visits to 389 analyzed."
    )
    doc.add_heading("Results", level=1)
    doc.add_paragraph("Among 389 visits, 30.8% met criteria. Two patients died in-hospital.")
    doc.add_heading("References", level=1)
    doc.add_paragraph("1. Author A. Title. J Emerg Med 2023;80:1169-74.")
    return doc


def test_polish_passes_valid_tcep_doc_with_be_ce_year_reconciliation():
    doc = _build_valid_tcep_doc()
    rep = audit_manuscript_polish(doc, profile="TCEP_THAI_2569")
    assert rep.passed is True, rep.violations
    assert rep.english_abstract_words is not None
    assert rep.english_abstract_words <= 300
    assert rep.n_references == 1


def test_polish_fails_closed_on_placeholders():
    doc = _build_valid_tcep_doc()
    doc.add_paragraph("Analysis used SPSS version XX in 25XX ([ระบุชื่อโปรแกรม]).")
    rep = audit_manuscript_polish(doc, profile="TCEP_THAI_2569")
    assert rep.passed is False
    assert len(rep.placeholder_hits) >= 3

    integ = verify_report_integrity(doc, profile="TCEP_THAI_2569")
    assert integ.passed is False
    assert len(integ.polish_violations) >= 3


def test_polish_enforces_abstract_word_limit_and_bilingual_parity():
    doc = _build_valid_tcep_doc()
    long_bg = " ".join(["word"] * 305)
    doc.blocks[3].text = (
        f"Background: {long_bg}. Objective: Eval 389. Methods: Cohort 2026. "
        "Results: Found 30.8%. Conclusion: Done."
    )
    rep = audit_manuscript_polish(doc, profile="TCEP_THAI_2569")
    assert rep.passed is False
    assert any("exceeding TCEP_THAI_2569 limit of 300" in v for v in rep.violations)

    doc2 = _build_valid_tcep_doc()
    doc2.blocks[3].text = doc2.blocks[3].text.replace("30.8%", "40.5%")
    rep2 = audit_manuscript_polish(doc2, profile="TCEP_THAI_2569")
    assert rep2.passed is False
    assert any("Bilingual abstract numeric drift" in v for v in rep2.violations)


def test_polish_warns_on_omitted_crf_deaths_and_checks_caps():
    doc = _build_valid_tcep_doc()
    doc.blocks[7].text = "Among 389 visits, 30.8% met criteria."
    raw_df = pd.DataFrame(
        {"discharge_status": ["Alive"] * 387 + ["เสียชีวิต"] * 2, "icd10": ["F29"] * 389}
    )
    rep = audit_manuscript_polish(
        doc,
        profile="TCEP_THAI_2569",
        raw_df=raw_df,
        crf_outcome_cols=["discharge_status", "icd10"],
    )
    assert any("เสียชีวิต" in w for w in rep.warnings)
    assert any("F29" in w for w in rep.warnings)

    # Exceed reference cap (> 30)
    doc.add_paragraph("\n".join(f"{i}. Ref {i}. J 2024;1:1-2." for i in range(2, 33)))
    rep_cap = audit_manuscript_polish(doc, profile="TCEP_THAI_2569")
    assert rep_cap.passed is False
    assert any("exceeds TCEP_THAI_2569 cap of 30" in v for v in rep_cap.violations)


def test_cloud_verify_standalone_integrity_placeholder_parity():
    rb = (
        Path(__file__).resolve().parents[2]
        / "skills"
        / "_shared"
        / "references"
        / "report-builder.md"
    ).read_text(encoding="utf-8")
    sec = rb.split("## 3. Standalone Reporting Integrity Verification", 1)[1].split(
        "## 4. Standalone Run Manifest", 1
    )[0]
    code = re.search(r"```python\n(.*?)\n```", sec, re.DOTALL).group(1)
    ns: dict = {}
    exec(code, ns)
    out = ns["verify_standalone_integrity"](
        "Methods used SPSS version XX in 25XX.",
        {},
        profile="TCEP_THAI_2569",
    )
    assert out["passed"] is False
    assert len(out["polish_violations"]) >= 2
