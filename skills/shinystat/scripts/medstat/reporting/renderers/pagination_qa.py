"""
src/medstat/reporting/renderers/pagination_qa.py: Zero-cloud DOCX XML & pagination QA.

Layer 1 (always on): Deterministic OpenXML structural checks (page size, 4-slot fonts,
minimum sz/szCs, table headers/cantSplit, non-breaking checkboxes).
Layer 2 (when LibreOffice/Word + pdftotext/pypdf exist): Renders DOCX to a temporary
PDF and checks for cover overflow, orphan pages, and Thai board body-page limits.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from medstat.reporting.profiles import ManuscriptProfile, get_profile

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MAJOR_BREAK_RE = re.compile(
    r"^(?:บทคัดย่อ|abstract|บทนำ|introduction|วัตถุประสงค์|methods?|วิธี(?:ดำเนินการ)?วิจัย|"
    r"results?|ผลการวิจัย|discussion|วิจารณ์|conclusion|สรุป|references?|เอกสารอ้างอิง|"
    r"table\s+\d+|ตารางที่\s*\d+|figure\s+\d+|รูปที่\s*\d+|appendix|ภาคผนวก)",
    re.IGNORECASE,
)


@dataclass
class PaginationIssue:
    """Single structural or pagination defect discovered in a rendered DOCX."""

    page_num: int
    line_count: int
    kind: Literal[
        "cover_overflow",
        "orphan_page",
        "body_page_limit_exceeded",
        "xml_structure",
        "conversion_failed",
    ]
    preview: str


@dataclass
class PaginationAuditResult:
    """Combined Layer-1 XML and Layer-2 PDF pagination audit result."""

    docx_path: str
    profile_name: str
    renderer: str
    xml_passed: bool
    xml_violations: list[str] = field(default_factory=list)
    issues: list[PaginationIssue] = field(default_factory=list)
    total_pages: int | None = None
    body_pages_th: int | None = None

    @property
    def passed(self) -> bool:
        return self.xml_passed and len(self.issues) == 0


def audit_docx_xml_structure(
    docx_path: str | Path,
    profile: str | ManuscriptProfile | None = None,
) -> list[str]:
    """Run deterministic OpenXML checks without any external PDF converter."""
    prof = get_profile(profile)
    dp = Path(docx_path)
    if not dp.is_file():
        raise FileNotFoundError(f"DOCX file not found: {dp}")

    violations: list[str] = []
    with zipfile.ZipFile(dp, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return [f"DOCX archive '{dp.name}' missing word/document.xml."]
        root = ET.fromstring(zf.read("word/document.xml"))

    # 1. Page dimensions
    exp_w, exp_h = prof.page_dimensions_twips
    pg_sz_elems = list(root.iter(f"{_W_NS}pgSz"))
    if not pg_sz_elems:
        violations.append("Missing <w:pgSz> element in word/document.xml.")
    else:
        for pg_sz in pg_sz_elems:
            w_val = pg_sz.attrib.get(f"{_W_NS}w")
            h_val = pg_sz.attrib.get(f"{_W_NS}h")
            if not (w_val and h_val and w_val.isdigit() and h_val.isdigit()):
                violations.append(f"Invalid <w:pgSz> attributes: w={w_val}, h={h_val}.")
            elif abs(int(w_val) - exp_w) > 20 or abs(int(h_val) - exp_h) > 20:
                violations.append(
                    f"Page size mismatch: got {w_val}x{h_val} dxa, expected "
                    f"{exp_w}x{exp_h} dxa ({prof.page_size})."
                )

    # 2. Complex-script font & minimum size on every non-empty run
    min_half_pt = (
        int(round(prof.body_pt * 2)) if prof.forbid_smaller_table_footnotes else 0
    )
    for run in root.iter(f"{_W_NS}r"):
        text = "".join(t.text or "" for t in run.iter(f"{_W_NS}t"))
        if not text.strip():
            continue
        rpr = run.find(f"{_W_NS}rPr")
        if rpr is None:
            violations.append(
                f"Run missing <w:rPr> explicit font metadata: '{text.strip()[:30]}'"
            )
            continue
        rfonts = rpr.find(f"{_W_NS}rFonts")
        if rfonts is None:
            violations.append(
                f"Run missing <w:rFonts>: '{text.strip()[:30]}'"
            )
        else:
            for slot in ("ascii", "hAnsi", "eastAsia", "cs"):
                slot_font = rfonts.attrib.get(f"{_W_NS}{slot}")
                if slot_font != prof.font_family:
                    violations.append(
                        f"Run font w:{slot}={slot_font!r} != {prof.font_family!r}: "
                        f"'{text.strip()[:30]}'"
                    )
                    break
        if min_half_pt > 0:
            for sz_tag in ("sz", "szCs"):
                sz_el = rpr.find(f"{_W_NS}{sz_tag}")
                raw = sz_el.attrib.get(f"{_W_NS}val") if sz_el is not None else None
                if raw is None or not raw.isdigit() or int(raw) < min_half_pt:
                    got = f"{int(raw) / 2.0:g} pt" if (raw and raw.isdigit()) else str(raw)
                    violations.append(
                        f"Run <w:{sz_tag}>={got} below {prof.body_pt:g} pt: "
                        f"'{text.strip()[:30]}'"
                    )
                    break

    # 3. Table header repeat + cantSplit (check both presence and OOXML enabled state)
    def _ooxml_bool_enabled(parent: ET.Element | None, tag: str) -> bool:
        if parent is None:
            return False
        el = parent.find(f"{_W_NS}{tag}")
        if el is None:
            return False
        val = el.attrib.get(f"{_W_NS}val")
        if val is None:
            return True
        return val.strip().lower() not in {"0", "false", "off"}

    for t_idx, tbl in enumerate(root.iter(f"{_W_NS}tbl"), start=1):
        rows = tbl.findall(f"{_W_NS}tr")
        if not rows:
            continue
        for r_idx, tr in enumerate(rows):
            trpr = tr.find(f"{_W_NS}trPr")
            if not _ooxml_bool_enabled(trpr, "cantSplit"):
                violations.append(
                    f"Table {t_idx} row {r_idx} missing enabled <w:cantSplit/>."
                )
            if r_idx == 0 and not _ooxml_bool_enabled(trpr, "tblHeader"):
                violations.append(f"Table {t_idx} row 0 missing enabled <w:tblHeader/>.")

    # 4. Split-prone ASCII checkbox check
    for t_el in root.iter(f"{_W_NS}t"):
        if t_el.text and "[ ]" in t_el.text:
            violations.append(
                f"Split-prone ASCII checkbox '[ ]' found: '{t_el.text[:40]}'"
            )

    return violations


def _convert_docx_to_pdf(
    docx_path: Path,
    tmp_dir: Path,
    pdf_renderer: Literal["auto", "word", "libreoffice", "none"],
) -> tuple[Path | None, str]:
    """Convert DOCX to temporary PDF using LibreOffice or opt-in macOS Word."""
    if pdf_renderer == "none":
        return None, "disabled"

    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if pdf_renderer in ("auto", "libreoffice") and soffice:
        pdf_out = tmp_dir / f"{docx_path.stem}.pdf"
        res = subprocess.run(
            [
                soffice,
                "--headless",
                "--convert-to",
                "pdf",
                str(docx_path),
                "--outdir",
                str(tmp_dir),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode == 0 and pdf_out.is_file():
            return pdf_out, "libreoffice"
        return None, "libreoffice_failed"

    if pdf_renderer == "word" and sys.platform == "darwin":
        pdf_out = tmp_dir / f"{docx_path.stem}.pdf"
        script = (
            'on run argv\n'
            '  set inFile to POSIX file (item 1 of argv)\n'
            '  set outFile to POSIX file (item 2 of argv)\n'
            '  tell application "Microsoft Word"\n'
            '    open inFile\n'
            '    set activeDoc to active document\n'
            '    save as activeDoc file name outFile file format format PDF\n'
            '    close activeDoc saving no\n'
            '  end tell\n'
            'end run'
        )
        res = subprocess.run(
            ["osascript", "-e", script, str(docx_path.resolve()), str(pdf_out.resolve())],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode == 0 and pdf_out.is_file():
            return pdf_out, "word"
        return None, "word_failed"

    return None, "unavailable"


def _extract_pdf_page_texts(pdf_path: Path) -> list[str] | None:
    """Extract per-page text via Poppler pdftotext (zero new dependency) or optional pypdf."""
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        res = subprocess.run(
            [pdftotext, "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode == 0:
            pages = res.stdout.split("\x0c")
            if pages and not pages[-1].strip():
                pages = pages[:-1]
            return pages

    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(str(pdf_path))
        return [page.extract_text() or "" for page in reader.pages]
    except ImportError:
        return None


def _audit_page_texts(
    page_texts: list[str],
    profile: ManuscriptProfile,
) -> tuple[list[PaginationIssue], int | None]:
    """Inspect extracted page texts for cover overflow, orphan pages, and Thai body page cap."""
    issues: list[PaginationIssue] = []
    n_pages = len(page_texts)

    for idx, text in enumerate(page_texts):
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        line_count = len(lines)
        preview = lines[0][:80] if lines else ""
        if 1 <= line_count <= 8 and idx + 1 < n_pages:
            next_lines = [
                ln.strip() for ln in page_texts[idx + 1].splitlines() if ln.strip()
            ]
            next_head = next_lines[0] if next_lines else ""
            # Exclude a valid first-page cover directly preceding the abstract
            if idx == 0 and re.match(r"^(?:บทคัดย่อ|abstract)\b", next_head, re.IGNORECASE):
                continue
            if _MAJOR_BREAK_RE.search(next_head):
                kind: Literal["cover_overflow", "orphan_page"] = (
                    "cover_overflow" if idx == 1 else "orphan_page"
                )
                issues.append(
                    PaginationIssue(
                        page_num=idx + 1,
                        line_count=line_count,
                        kind=kind,
                        preview=preview,
                    )
                )

    body_pages_th: int | None = None
    if profile.max_body_pages_th is not None:
        start_idx: int | None = None
        end_idx: int | None = None
        _conclusion_heading_re = re.compile(
            r"^(?:\d+(?:\.\d+)*\.?\s*)?(?:สรุปผล(?:การศึกษา|การวิจัย)|สรุป|conclusions?)\b",
            re.IGNORECASE | re.MULTILINE,
        )
        _backmatter_heading_re = re.compile(
            r"^(?:\d+(?:\.\d+)*\.?\s*)?(?:"
            r"(?:references?|bibliography|เอกสารอ้างอิง)\s*:?"
            r"|(?:appendix|ภาคผนวก)(?:\s+[A-Za-z0-9ก-ฮ]+)?\s*:?"
            r")\s*$",
            re.IGNORECASE | re.MULTILINE,
        )
        for idx, text in enumerate(page_texts):
            if start_idx is None and "บทคัดย่อ" in text:
                start_idx = idx
            if start_idx is not None:
                bm = _backmatter_heading_re.search(text)
                cm = _conclusion_heading_re.search(text)
                if bm is not None:
                    if cm is not None and cm.start() < bm.start():
                        end_idx = idx
                    break
                if cm is not None:
                    end_idx = idx
        if start_idx is not None and end_idx is not None and end_idx >= start_idx:
            body_pages_th = (end_idx - start_idx) + 1
            if body_pages_th > profile.max_body_pages_th:
                issues.append(
                    PaginationIssue(
                        page_num=end_idx + 1,
                        line_count=body_pages_th,
                        kind="body_page_limit_exceeded",
                        preview=(
                            f"Thai body spans {body_pages_th} pages "
                            f"(limit {profile.max_body_pages_th})."
                        ),
                    )
                )

    return issues, body_pages_th


def audit_docx_pagination(
    docx_path: str | Path,
    profile: str | ManuscriptProfile | None = None,
    pdf_renderer: Literal["auto", "word", "libreoffice", "none"] = "auto",
) -> PaginationAuditResult:
    """Audit DOCX OpenXML structure (always) and PDF pagination (when converter available)."""
    prof = get_profile(profile)
    dp = Path(docx_path)
    xml_violations = audit_docx_xml_structure(dp, profile=prof)

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path, renderer = _convert_docx_to_pdf(dp, Path(tmp), pdf_renderer)
        if pdf_path is None:
            conv_issues: list[PaginationIssue] = []
            if renderer.endswith("_failed"):
                conv_issues.append(
                    PaginationIssue(
                        page_num=0,
                        line_count=0,
                        kind="conversion_failed",
                        preview=f"PDF conversion failed ({renderer}); pagination could not be verified.",
                    )
                )
            return PaginationAuditResult(
                docx_path=str(dp.resolve()),
                profile_name=prof.name,
                renderer=renderer,
                xml_passed=len(xml_violations) == 0,
                xml_violations=xml_violations,
                issues=conv_issues,
                total_pages=None,
                body_pages_th=None,
            )

        page_texts = _extract_pdf_page_texts(pdf_path)
        if page_texts is None:
            return PaginationAuditResult(
                docx_path=str(dp.resolve()),
                profile_name=prof.name,
                renderer=f"{renderer}_no_pdf_text_extractor",
                xml_passed=len(xml_violations) == 0,
                xml_violations=xml_violations,
                issues=[],
                total_pages=None,
                body_pages_th=None,
            )

        issues, body_pages_th = _audit_page_texts(page_texts, prof)
        return PaginationAuditResult(
            docx_path=str(dp.resolve()),
            profile_name=prof.name,
            renderer=renderer,
            xml_passed=len(xml_violations) == 0,
            xml_violations=xml_violations,
            issues=issues,
            total_pages=len(page_texts),
            body_pages_th=body_pages_th,
        )


def auto_tighten_docx_pagination(
    docx_path: str | Path,
    profile: str | ManuscriptProfile | None = None,
) -> str:
    """Tighten reference-item spacing and widen Column 0 on wide tables to remove orphan spills."""
    prof = get_profile(profile)
    dp = Path(docx_path).resolve()
    doc = Document(str(dp))

    for p in doc.paragraphs:
        if re.match(r"^\d+\.\s+", p.text.strip()):
            pPr = p._p.get_or_add_pPr()
            spacing = pPr.find(qn("w:spacing"))
            if spacing is None:
                spacing = OxmlElement("w:spacing")
                pPr.append(spacing)
            spacing.set(qn("w:after"), "16")
            spacing.set(qn("w:line"), "276")
            spacing.set(qn("w:lineRule"), "auto")

    total_dxa = int(round(prof.usable_width_in * 1440))
    for tbl in doc.tables:
        if len(tbl.columns) >= 3:
            first_dxa = int(round(total_dxa * 0.44))
            other_dxa = int(round((total_dxa - first_dxa) / (len(tbl.columns) - 1)))
            for row in tbl.rows:
                for idx in range(len(tbl.columns)):
                    dxa = first_dxa if idx == 0 else other_dxa
                    tcPr = row.cells[idx]._tc.get_or_add_tcPr()
                    tcW = tcPr.find(qn("w:tcW"))
                    if tcW is None:
                        tcW = OxmlElement("w:tcW")
                        tcPr.append(tcW)
                    tcW.set(qn("w:w"), str(dxa))
                    tcW.set(qn("w:type"), "dxa")

    doc.save(str(dp))
    return str(dp)


__all__ = [
    "PaginationIssue",
    "PaginationAuditResult",
    "audit_docx_xml_structure",
    "audit_docx_pagination",
    "auto_tighten_docx_pagination",
]
