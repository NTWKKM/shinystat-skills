"""Unit tests for Thai A4 OpenXML DOCX rendering and zero-cloud pagination QA (ADR 91)."""

from __future__ import annotations

import pandas as pd

from medstat.reporting.integrity import audit_manuscript_polish, verify_report_integrity
from medstat.reporting.ir import ReportDocument
from medstat.reporting.profiles import TCEP_THAI_2569
from medstat.reporting.renderers import (
    audit_docx_pagination,
    audit_docx_xml_structure,
    auto_tighten_docx_pagination,
    render_docx,
)
from medstat.reporting.renderers.pagination_qa import _audit_page_texts


def _build_full_tcep_report() -> ReportDocument:
    doc = ReportDocument(
        title="การศึกษาความชุกของภาวะทางจิตจากสารเสพติด",
        authors=["นพ. ทดสอบ สมมติ"],
        institution="Mock Emergency Department",
        date="2026-12-24",
        cover_metadata={
            "title_en": "Prevalence of Substance-Induced Psychosis in ED",
            "advisor": "อาจารย์ที่ปรึกษา: พญ. สมมติ ตัวอย่าง",
        },
        results_dict={"n": 389, "pct": 30.8},
    )
    doc.add_heading("บทคัดย่อ", level=1)
    doc.add_paragraph(
        "บทนำ: ข้อมูลพื้นฐาน. วัตถุประสงค์: ศึกษาใน 389 ราย. "
        "วิธีดำเนินการวิจัย: ตัดขวาง. ผลการวิจัย: พบ 30.8%. สรุป: ควรคัดกรอง."
    )
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "Background: Context. Objective: Evaluate 389 visits. "
        "Methods: Cross-sectional. Results: Prevalence 30.8%.<sup>1</sup> Conclusion: Screen."
    )
    doc.add_heading("Methods", level=1)
    doc.add_paragraph("Analysis used Python (medstat) on 389 visits retained from 389 screened.")
    t1_df = pd.DataFrame(
        {
            "Characteristic": [f"Variable {i}" for i in range(1, 24)],
            "Overall (N=389)": ["10 (2.6%)"] * 23,
            "SIP (n=120)": ["5 (4.2%)"] * 23,
            "Non-SIP (n=269)": ["5 (1.9%)"] * 23,
            "P-value": ["0.200"] * 23,
        }
    )
    t1_df.attrs["missing_footnote"] = "Non-missing denominators: Variable 1 (overall=380)."
    doc.add_table(t1_df, caption="Table 1. Baseline characteristics", footnote="Abbreviations: SIP.")
    doc.add_heading("References", level=1)
    for i in range(1, 19):
        doc.add_paragraph(f"{i}. Mock Author. Study {i}. J Emerg Med 2023;80:100-{100 + i}.")
    doc.add_paragraph("Checklist: [ ] Verified ethics [ ] Verified advisor signature")
    return doc


def test_docx_thai_a4_xml_structure_and_cover_phi_separation(tmp_path):
    doc = _build_full_tcep_report()
    out_docx = tmp_path / "tcep_mock.docx"
    render_docx(doc, out_docx, profile="TCEP_THAI_2569")

    xml_violations = audit_docx_xml_structure(out_docx, profile="TCEP_THAI_2569")
    assert xml_violations == [], xml_violations

    # Polish audit passes DOCX min-font-size >= 16 pt check
    polish_rep = audit_manuscript_polish(
        doc, profile="TCEP_THAI_2569", docx_path=out_docx
    )
    assert polish_rep.passed is True, polish_rep.violations

    # Cover Thai honorifics (นพ. / พญ.) stay outside patient-narrative PHI scan
    integ = verify_report_integrity(
        doc,
        profile="TCEP_THAI_2569",
        docx_path=out_docx,
    )
    assert integ.phi_violations == []
    assert integ.polish_violations == []
    assert integ.has_methods is True

    # Traced subset with Thai cover honorifics passes verify_report_integrity end-to-end
    clean_doc = ReportDocument(
        title="Mock Study",
        authors=["นพ. ทดสอบ สมมติ"],
        cover_metadata={"advisor": "อาจารย์ที่ปรึกษา: พญ. สมมติ ตัวอย่าง"},
        results_dict={"n_initial": 389, "n_analyzed": 389, "pct": 30.8},
    )
    clean_doc.add_heading("บทคัดย่อ", level=1)
    clean_doc.add_paragraph(
        "บทนำ: ข้อมูล. วัตถุประสงค์: ศึกษา 389 ราย. วิธีดำเนินการวิจัย: ตัดขวาง. "
        "ผลการวิจัย: พบ 30.8%. สรุป: ควรคัดกรอง."
    )
    clean_doc.add_heading("Abstract", level=1)
    clean_doc.add_paragraph(
        "Background: Context. Objective: 389 visits. Methods: Cross-sectional. "
        "Results: 30.8%. Conclusion: Screen."
    )
    clean_doc.add_heading("Methods", level=1)
    clean_doc.add_paragraph(
        "Using Python (medstat), cohort retention from 389 initial visits yielded 389 analyzed."
    )
    clean_docx = tmp_path / "clean_tcep.docx"
    render_docx(clean_doc, clean_docx, profile="TCEP_THAI_2569")
    clean_integ = verify_report_integrity(
        clean_doc, profile="TCEP_THAI_2569", docx_path=clean_docx
    )
    assert clean_integ.passed is True, clean_integ.summary()

    # Missing footnote from df.attrs was automatically appended to Table 1
    table_block = next(b for b in doc.blocks if hasattr(b, "footnote"))
    assert "Non-missing denominators: Variable 1 (overall=380)." in (table_block.footnote or "")

    # Pagination QA runs Layer 1 even when LibreOffice is disabled
    pag = audit_docx_pagination(out_docx, profile="TCEP_THAI_2569", pdf_renderer="none")
    assert pag.xml_passed is True
    assert pag.renderer == "disabled"
    assert pag.passed is True

    # Auto-tighten preserves valid XML structure
    auto_tighten_docx_pagination(out_docx, profile="TCEP_THAI_2569")
    assert audit_docx_xml_structure(out_docx, profile="TCEP_THAI_2569") == []


def test_pagination_page_text_auditor_detects_orphans_and_page_limit():
    pages = (
        ["Cover line 1\nCover line 2"]
        + ["Spilled advisor line"]  # Page 2 cover overflow
        + ["บทคัดย่อ\n" + "\n".join(f"L{i}" for i in range(20))]
        + ["Body page\n" * 20] * 20
        + ["สรุปผลการศึกษา\nDone."]
        + ["Table 1 orphan footnote line"]  # Orphan before References
        + ["References\n1. Ref A."]
    )
    issues, body_pages = _audit_page_texts(pages, TCEP_THAI_2569)
    kinds = {i.kind for i in issues}
    assert "cover_overflow" in kinds
    assert "orphan_page" in kinds
    assert "body_page_limit_exceeded" in kinds
    assert body_pages is not None and body_pages > 20
