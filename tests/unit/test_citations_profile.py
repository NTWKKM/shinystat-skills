"""Unit & Cloud-parity tests for profile-aware Gate #6 citation checks (ADR 91)."""

from __future__ import annotations

import re
from pathlib import Path

from medstat.reporting.citations import audit_citations_for_profile


def _load_cloud_citation_audit():
    ep = (
        Path(__file__).resolve().parents[2]
        / "skills"
        / "_shared"
        / "references"
        / "evidence-pipeline.md"
    ).read_text(encoding="utf-8")
    code = re.search(r"```python\n(.*?)\n```", ep, re.DOTALL).group(1)
    ns: dict = {}
    exec(code, ns)
    return ns["audit_citations_for_profile"]


def test_vancouver_issue_number_and_royal_gazette_and_cloud_parity():
    cits = [
        {
            "id": "ref-1",
            "title": "A narrative review of stimulant psychosis",
            "publication_type": "review",
            "raw_reference": "Smith J. A narrative review. J Clin 2023;80(11):1169-74.",
        },
        {
            "id": "ref-2",
            "title": "Emergency psychosis prevalence [abstract]",
            "journal": "Ann Emerg Med Suppl",
            "raw_reference": "Doe A. Prevalence [abstract]. Ann Emerg Med 2022;79:S12.",
        },
        {
            "id": "ref-3",
            "title": "Ministry Announcement on Cannabis",
            "journal": "ราชกิจจานุเบกษา",
            "raw_reference": "ประกาศกระทรวง. ราชกิจจานุเบกษา เล่ม 139.",
        },
    ]
    narrative = (
        "Previous reports found a prevalence of 32.2% [1]. "
        "Sample size assumed 40% prevalence from prior work [2]."
    )
    res = audit_citations_for_profile(
        cits,
        narrative_text=narrative,
        profile="TCEP_THAI_2569",
        reference_lines=["1. Clean Ref. J Med 2023;80:1169-74."],
    )
    assert res.passed is False
    assert any("2023;80(11):" in v for v in res.violations)
    assert any("Royal Gazette" in v and "ตอน" in v and "หน้า" in v for v in res.violations)
    assert any("Secondary review" in w for w in res.warnings)
    assert any("Conference abstract prior" in w for w in res.warnings)

    # Cloud parity
    cloud_fn = _load_cloud_citation_audit()
    c_res = cloud_fn(cits, narrative_text=narrative, profile="TCEP_THAI_2569")
    assert c_res["passed"] is False
    assert len(c_res["violations"]) == len(res.violations)
    assert len(c_res["warnings"]) == len(res.warnings)


def test_clean_tcep_references_and_complete_gazette_pass():
    cits = [
        {
            "id": "ref-1",
            "title": "Cohort study of ED psychosis",
            "raw_reference": "Lee K. Cohort study. J Emerg Med 2023;80:1169-74.",
        },
        {
            "id": "ref-2",
            "title": "Emergency psychosis prevalence [abstract]",
            "raw_reference": "Doe A. Prevalence [abstract]. Ann Emerg Med 2022;79:S12.",
        },
        {
            "id": "ref-3",
            "title": "Ministry Announcement",
            "journal": "ราชกิจจานุเบกษา",
            "raw_reference": "ราชกิจจานุเบกษา เล่ม 139 ตอนพิเศษ 105 ง หน้า 1-5.",
        },
    ]
    narrative = (
        "Prior cohort reported 32.2% [1]. "
        "Sample size referenced an abstract (n=250) reporting 40% [2]."
    )
    res = audit_citations_for_profile(
        cits,
        narrative_text=narrative,
        profile="TCEP_THAI_2569",
    )
    assert res.passed is True, res.violations
    assert res.warnings == []

    # ICMJE_LETTER allows issue numbers
    res_icmje = audit_citations_for_profile(
        [{"id": "ref-1", "title": "Study", "raw_reference": "X. J 2023;80(11):1169-74."}],
        profile="ICMJE_LETTER",
    )
    assert res_icmje.passed is True


def test_systematic_review_post_punct_citation_and_per_sentence_abstract_disclosure():
    cits = [
        {
            "id": "ref-1",
            "title": "A systematic review of treatment outcomes",
            "raw_reference": "Kim S. A systematic review of treatment outcomes. J Clin 2023;10:1-9.",
        },
        {
            "id": "ref-2",
            "title": "Conference cohort findings [abstract]",
            "raw_reference": "Lee T. Findings [abstract]. Ann Med 2023;5:S2.",
        },
    ]
    # Citation after period + split abstract/n disclosures across two sentences
    narrative = (
        "Prevalence was 25%. [1] "
        "An abstract reported prevalence [2]. A separate analysis included n=200 [2]."
    )
    res = audit_citations_for_profile(cits, narrative_text=narrative, profile="TCEP_THAI_2569")
    assert any("ref-1: Secondary review" in w for w in res.warnings)
    assert any("ref-2: Conference abstract prior" in w for w in res.warnings)

    # Cloud parity matches engine warnings
    cloud_fn = _load_cloud_citation_audit()
    c_res = cloud_fn(cits, narrative_text=narrative, profile="TCEP_THAI_2569")
    assert any("ref-1: Secondary review" in w for w in c_res["warnings"])
    assert any("ref-2: Conference abstract prior" in w for w in c_res["warnings"])

    # Wrapped single-newline sentence keeps quantitative claim attached to [1]
    wrapped = "A systematic review reported 20%\nof patients [1]."
    res_wrap = audit_citations_for_profile(cits, narrative_text=wrapped, profile="TCEP_THAI_2569")
    c_wrap = cloud_fn(cits, narrative_text=wrapped, profile="TCEP_THAI_2569")
    assert any("ref-1: Secondary review" in w for w in res_wrap.warnings)
    assert any("ref-1: Secondary review" in w for w in c_wrap["warnings"])

    # CRLF sentence boundary does not leak earlier abstract disclosure into next sentence
    crlf_txt = "Prior abstract enrolled n=50.\r\nRisk rose [2]."
    res_crlf = audit_citations_for_profile(cits, narrative_text=crlf_txt, profile="TCEP_THAI_2569")
    c_crlf = cloud_fn(cits, narrative_text=crlf_txt, profile="TCEP_THAI_2569")
    assert any("ref-2: Conference abstract prior" in w for w in res_crlf.warnings)
    assert any("ref-2: Conference abstract prior" in w for w in c_crlf["warnings"])

    # List items remain separate claims
    list_txt = "- An abstract enrolled n=50 [2]\n- Risk rose [2]"
    res_list = audit_citations_for_profile(cits, narrative_text=list_txt, profile="TCEP_THAI_2569")
    c_list = cloud_fn(cits, narrative_text=list_txt, profile="TCEP_THAI_2569")
    assert any("ref-2: Conference abstract prior" in w for w in res_list.warnings)
    assert any("ref-2: Conference abstract prior" in w for w in c_list["warnings"])
