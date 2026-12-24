"""Unit tests for ManuscriptProfile registry (ADR 91)."""

from __future__ import annotations

import dataclasses

import pytest

from medstat.reporting.profiles import (
    ICMJE_LETTER,
    PROFILES,
    TCEP_THAI_2569,
    THAI_BOARD_A4,
    ManuscriptProfile,
    get_profile,
)


def test_default_profile_is_icmje_letter():
    assert get_profile(None) is ICMJE_LETTER
    assert get_profile("") is ICMJE_LETTER
    assert get_profile("  icmje_letter ") is ICMJE_LETTER
    assert ICMJE_LETTER.page_size == "Letter"
    assert ICMJE_LETTER.font_family == "Arial"
    assert ICMJE_LETTER.page_dimensions_twips == (12240, 15840)


def test_thai_board_and_tcep_inheritance():
    tb = get_profile("THAI_BOARD_A4")
    tcep = get_profile("tcep_thai_2569")
    assert isinstance(tb, ManuscriptProfile)
    assert tb is THAI_BOARD_A4
    assert tcep is TCEP_THAI_2569
    assert tb.page_size == "A4"
    assert tb.page_dimensions_twips == (11906, 16838)
    assert tb.usable_width_in == pytest.approx(6.27, abs=1e-4)
    assert tb.font_family == "TH Sarabun New"
    assert tb.body_pt == 16.0
    assert tb.table_pt == 16.0
    assert tb.footnote_pt == 16.0
    assert tb.superscript_pt == 16.0
    assert tb.heading_pt == 22.0
    assert tb.cover_pt == 22.0
    assert tb.vancouver_omit_issue_number is True
    assert tb.forbid_smaller_table_footnotes is True
    assert tcep.english_abstract_max_words == 300
    assert tcep.max_body_pages_th == 20
    assert tcep.max_tables_and_figures == 6
    assert tcep.max_references == 30
    assert len(tcep.submission_pdf_files) == 4
    assert tb.submission_pdf_files == ()


def test_profile_immutable_and_unknown_fails_closed():
    assert set(PROFILES.keys()) == {"ICMJE_LETTER", "THAI_BOARD_A4", "TCEP_THAI_2569"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        THAI_BOARD_A4.body_pt = 14.0  # type: ignore[misc]
    with pytest.raises(ValueError, match="Unknown ManuscriptProfile"):
        get_profile("NONEXISTENT_BOARD")
    assert get_profile(TCEP_THAI_2569) is TCEP_THAI_2569
