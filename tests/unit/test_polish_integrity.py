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
    assert any("mortality/death event(s)" in w and "discharge_status" in w for w in rep.warnings)
    assert any("100% uniform non-missing outcome" in w and "icd10" in w for w in rep.warnings)

    # PHI-bearing free-text outcome values must never leak into audit warnings
    phi_df = pd.DataFrame(
        {"discharge_status": ["Alive", "died; HN: 1234567"], "notes_col": ["HN: 9876543"] * 2}
    )
    rep_phi = audit_manuscript_polish(
        doc,
        profile="TCEP_THAI_2569",
        raw_df=phi_df,
        crf_outcome_cols=["discharge_status", "notes_col"],
    )
    assert all("1234567" not in w and "9876543" not in w for w in rep_phi.warnings)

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
    assert len(out["polish_violations"]) >= 3
    assert any("English abstract section" in v for v in out["polish_violations"])

    # Standalone verifier keeps multiline structured labels and prose starting with "Methods" inside abstract
    clean_text = (
        "Abstract\n"
        "Background: Short bg.\nObjective: Short obj.\nMethods: Short m.\n"
        "Methods were reviewed independently.\n"
        "Results: Short r.\nConclusion: Short c.\n"
        "Methods\n" + " ".join(["methodword"] * 350)
    )
    out_bounded = ns["verify_standalone_integrity"](
        clean_text, {}, profile="TCEP_THAI_2569"
    )
    assert out_bounded["polish_violations"] == []


    # Standalone verifier keeps standalone Methods:\n inside abstract while stopping at post-Conclusion Methods:\n
    standalone_label_text = (
        "Abstract\n"
        "Background:\nShort bg.\nObjective:\nShort obj.\nMethods:\nShort m.\n"
        "Results:\nShort r.\nConclusion:\nShort c.\n"
        "Methods:\n" + " ".join(["bodyword"] * 350)
    )
    out_sl = ns["verify_standalone_integrity"](
        standalone_label_text, {}, profile="TCEP_THAI_2569"
    )
    assert out_sl["polish_violations"] == []

    # Standalone verifier also stops at colon-terminated body heading after single-line abstract
    colon_heading_text = (
        "Abstract\n"
        "Background: Short bg. Objective: Short obj. Methods: Short m. Results: Short r. Conclusion: Short c.\n"
        "Methods:\n" + " ".join(["bodyword"] * 350)
    )
    out_colon = ns["verify_standalone_integrity"](
        colon_heading_text, {}, profile="TCEP_THAI_2569"
    )
    assert out_colon["polish_violations"] == []


def test_polish_signed_numbers_non_year_543_r_software_placeholders_and_missing_en_abstract():
    # 1. Signed numeric drift (-2.5 vs 2.5) must be caught
    doc_sign = _build_valid_tcep_doc()
    doc_sign.blocks[1].text = doc_sign.blocks[1].text.replace("30.8%", "mean change 2.5")
    doc_sign.blocks[3].text = doc_sign.blocks[3].text.replace("30.8%", "mean change -2.5")
    rep_sign = audit_manuscript_polish(doc_sign, profile="TCEP_THAI_2569")
    assert rep_sign.passed is False
    assert any("Bilingual abstract numeric drift" in v for v in rep_sign.violations)

    # 2. Non-year 4-digit counts differing by 543 (2000 patients vs 2543 ราย) must NOT match
    doc_cnt = _build_valid_tcep_doc()
    doc_cnt.blocks[1].text = doc_cnt.blocks[1].text.replace("389 ราย", "2543 ราย")
    doc_cnt.blocks[3].text = doc_cnt.blocks[3].text.replace("389 visits", "2000 patients")
    rep_cnt = audit_manuscript_polish(doc_cnt, profile="TCEP_THAI_2569")
    assert rep_cnt.passed is False
    assert any("Bilingual abstract numeric drift" in v for v in rep_cnt.violations)

    # 3. Explicit "using R." without version is accepted
    doc_r = _build_valid_tcep_doc()
    doc_r.blocks[5].text = "Statistical analyses were performed using R."
    rep_r = audit_manuscript_polish(doc_r, profile="TCEP_THAI_2569")
    assert rep_r.passed is True, rep_r.violations

    # 4. Placeholders in callout and cover_metadata are caught
    doc_ph = _build_valid_tcep_doc()
    doc_ph.cover_metadata = {"title_th": "[ระบุชื่อเรื่อง]"}
    doc_ph.add_callout("TODO: finalize interpretation")
    rep_ph = audit_manuscript_polish(doc_ph, profile="TCEP_THAI_2569")
    assert rep_ph.passed is False
    assert any("cover_metadata:title_th" in h for h in rep_ph.placeholder_hits)
    assert any("TODO" in h for h in rep_ph.placeholder_hits)

    # 5. Missing English abstract fails bilingual profile
    doc_no_en = _build_valid_tcep_doc()
    doc_no_en.blocks = [b for idx, b in enumerate(doc_no_en.blocks) if idx not in (2, 3)]
    rep_no_en = audit_manuscript_polish(doc_no_en, profile="TCEP_THAI_2569")
    assert rep_no_en.passed is False
    assert any("English abstract section" in v for v in rep_no_en.violations)

    # 6. "between 2020 and 2022" and "January 15, 2020" reconcile with Thai BE dates
    doc_rng = _build_valid_tcep_doc()
    doc_rng.blocks[1].text = doc_rng.blocks[1].text.replace(
        "ปี 2569", "15 มกราคม พ.ศ. 2563 ถึง 2565"
    )
    doc_rng.blocks[3].text = doc_rng.blocks[3].text.replace(
        "in 2026", "from January 15, 2020 (between 2020 and 2022)"
    )
    rep_rng = audit_manuscript_polish(doc_rng, profile="TCEP_THAI_2569")
    assert rep_rng.passed is True, rep_rng.violations
