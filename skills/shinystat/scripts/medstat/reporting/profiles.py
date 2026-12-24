"""
src/medstat/reporting/profiles.py: Declarative Manuscript & Board Profile Registry.

Defines immutable page-geometry, typography, abstract/length limit, citation,
and submission-checklist presets for international journals (ICMJE_LETTER),
generic Thai residency boards (THAI_BOARD_A4), and TCEP 2569 (TCEP_THAI_2569).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class ManuscriptProfile:
    """Immutable manuscript formatting, board limit, and polish profile."""

    name: str
    page_size: Literal["Letter", "A4"] = "Letter"
    margin_in: float = 1.0
    font_family: str = "Arial"
    body_pt: float = 10.5
    table_pt: float = 9.0
    subheading_pt: float = 11.5
    heading_pt: float = 14.0
    cover_pt: float = 20.0
    footnote_pt: float = 8.5
    superscript_pt: float = 8.5
    line_spacing_twips: int | None = None
    # Abstract & manuscript limits
    english_abstract_max_words: int | None = 300
    require_bilingual_abstract: bool = False
    structured_abstract_headings_en: tuple[str, ...] = (
        "Background",
        "Objective",
        "Methods",
        "Results",
        "Conclusion",
    )
    structured_abstract_headings_th: tuple[str, ...] = (
        "บทนำ",
        "วัตถุประสงค์",
        "วิธีดำเนินการวิจัย",
        "ผลการวิจัย",
        "สรุป",
    )
    max_body_pages_th: int | None = None
    max_body_words_en: int | None = None
    max_tables_and_figures: int | None = None
    max_references: int | None = None
    # Citation & formatting rules
    vancouver_omit_issue_number: bool = False
    require_mesh_keywords: bool = False
    require_software_name_in_methods: bool = True
    forbid_smaller_table_footnotes: bool = False
    submission_pdf_files: tuple[str, ...] = ()

    @property
    def usable_width_in(self) -> float:
        """Usable content width inside left/right margins."""
        page_w = 8.27 if self.page_size == "A4" else 8.5
        return round(page_w - 2.0 * self.margin_in, 4)

    @property
    def page_dimensions_twips(self) -> tuple[int, int]:
        """Exact OpenXML (width, height) in twips (1 inch = 1440 dxa)."""
        if self.page_size == "A4":
            return (11906, 16838)
        return (12240, 15840)


ICMJE_LETTER = ManuscriptProfile(
    name="ICMJE_LETTER",
    page_size="Letter",
    margin_in=1.0,
    font_family="Arial",
    body_pt=10.5,
    table_pt=9.0,
    subheading_pt=12.0,
    heading_pt=14.0,
    cover_pt=20.0,
    footnote_pt=8.5,
    superscript_pt=8.5,
)

THAI_BOARD_A4 = ManuscriptProfile(
    name="THAI_BOARD_A4",
    page_size="A4",
    margin_in=1.0,
    font_family="TH Sarabun New",
    body_pt=16.0,
    table_pt=16.0,
    subheading_pt=16.0,
    heading_pt=22.0,
    cover_pt=22.0,
    footnote_pt=16.0,
    superscript_pt=16.0,
    line_spacing_twips=312,
    english_abstract_max_words=300,
    require_bilingual_abstract=True,
    max_body_pages_th=20,
    max_body_words_en=4000,
    max_tables_and_figures=6,
    max_references=30,
    vancouver_omit_issue_number=True,
    require_mesh_keywords=True,
    require_software_name_in_methods=True,
    forbid_smaller_table_footnotes=True,
)

TCEP_THAI_2569 = replace(
    THAI_BOARD_A4,
    name="TCEP_THAI_2569",
    submission_pdf_files=(
        "<inst_code>_<inst_abbr>_<resident>_abstract.pdf",
        "<inst_code>_<inst_abbr>_<resident>_fullpaper.pdf",
        "<inst_code>_<inst_abbr>_<resident>_ethic.pdf",
        "<inst_code>_<inst_abbr>_<resident>_advisor.pdf",
    ),
)

PROFILES: dict[str, ManuscriptProfile] = {
    "ICMJE_LETTER": ICMJE_LETTER,
    "THAI_BOARD_A4": THAI_BOARD_A4,
    "TCEP_THAI_2569": TCEP_THAI_2569,
}


def get_profile(name: str | ManuscriptProfile | None = None) -> ManuscriptProfile:
    """Resolve a profile preset by name or return an existing ManuscriptProfile.

    Defaults to ``ICMJE_LETTER`` when ``name`` is ``None`` or blank. Raises
    ``ValueError`` on unknown profile names (fail closed).
    """
    if isinstance(name, ManuscriptProfile):
        return name
    if not name or (isinstance(name, str) and not name.strip()):
        return ICMJE_LETTER
    key = name.strip().upper()
    if key not in PROFILES:
        raise ValueError(
            f"Unknown ManuscriptProfile {name!r}. Valid profiles: {sorted(PROFILES)}"
        )
    return PROFILES[key]


__all__ = [
    "ManuscriptProfile",
    "ICMJE_LETTER",
    "THAI_BOARD_A4",
    "TCEP_THAI_2569",
    "PROFILES",
    "get_profile",
]
