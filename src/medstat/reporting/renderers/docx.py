"""
src/medstat/reporting/renderers/docx.py: Native Word (.docx) document renderer.
Applies ICMJE 3-rule publication table borders via OpenXML and inserts figures at exact 6.5 in width.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor, Twips

from medstat.reporting.ir import (
    CalloutBlock,
    FigureBlock,
    HeadingBlock,
    ParagraphBlock,
    ReportDocument,
    TableBlock,
)
from medstat.reporting.profiles import ManuscriptProfile, get_profile

_CHECKBOX_RE = re.compile(r"\[ \]")


def _normalize_checkboxes(text: str) -> str:
    """Replace split-prone ASCII checkboxes '[ ]' with non-breaking spaces."""
    if not text:
        return text
    text = re.sub(r"\[ \] ", "[\u00a0]\u00a0", text)
    return _CHECKBOX_RE.sub("[\u00a0]", text)


def _set_run_font(
    run,
    font_family: str,
    size_pt: float,
    *,
    bold: bool | None = None,
    italic: bool | None = None,
    color_rgb: RGBColor | None = None,
    superscript: bool = False,
) -> None:
    """Apply font family & size across all four OpenXML script slots (incl. Thai cs/szCs)."""
    run.font.name = font_family
    run.font.size = Pt(size_pt)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color_rgb is not None:
        run.font.color.rgb = color_rgb
    if superscript:
        run.font.superscript = True

    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for slot in ("ascii", "hAnsi", "eastAsia", "cs"):
        rFonts.set(qn(f"w:{slot}"), font_family)

    half_pt = str(int(round(size_pt * 2)))
    for sz_tag in ("w:sz", "w:szCs"):
        el = rPr.find(qn(sz_tag))
        if el is None:
            el = OxmlElement(sz_tag)
            rPr.append(el)
        el.set(qn("w:val"), half_pt)

    if superscript:
        va = rPr.find(qn("w:vertAlign"))
        if va is None:
            va = OxmlElement("w:vertAlign")
            rPr.append(va)
        va.set(qn("w:val"), "superscript")


def _apply_line_spacing_twips(paragraph, line_twips: int | None) -> None:
    """Set exact/auto OpenXML line spacing in twips when specified by profile."""
    if line_twips is None:
        return
    pPr = paragraph._p.get_or_add_pPr()
    spacing = pPr.find(qn("w:spacing"))
    if spacing is None:
        spacing = OxmlElement("w:spacing")
        pPr.append(spacing)
    spacing.set(qn("w:line"), str(int(line_twips)))
    spacing.set(qn("w:lineRule"), "auto")


def _set_cell_margins(cell, top: int = 10, bottom: int = 10, left: int = 60, right: int = 60) -> None:
    """Set compact OpenXML table cell margins (dxa)."""
    tcPr = cell._tc.get_or_add_tcPr()
    existing = tcPr.find(qn("w:tcMar"))
    if existing is not None:
        tcPr.remove(existing)
    tcMar = parse_xml(
        f"<w:tcMar {nsdecls('w')}>\n"
        f'  <w:top w:w="{top}" w:type="dxa"/>\n'
        f'  <w:left w:w="{left}" w:type="dxa"/>\n'
        f'  <w:bottom w:w="{bottom}" w:type="dxa"/>\n'
        f'  <w:right w:w="{right}" w:type="dxa"/>\n'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def _apply_column_widths(table, total_width_in: float, n_cols: int) -> None:
    """Allocate ~44% of usable width to Column 0 for wide clinical tables (n_cols >= 3)."""
    if n_cols <= 0:
        return
    table.autofit = False
    if n_cols >= 3:
        first_w = total_width_in * 0.44
        other_w = (total_width_in - first_w) / (n_cols - 1)
        widths = [first_w] + [other_w] * (n_cols - 1)
    else:
        widths = [total_width_in / n_cols] * n_cols

    total_dxa = int(round(total_width_in * 1440))
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is not None:
        tblPr.remove(tblW)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))

    tblGrid = table._tbl.find(qn("w:tblGrid"))
    if tblGrid is not None:
        table._tbl.remove(tblGrid)
    cols_xml = "".join(
        f'<w:gridCol w:w="{int(round(w * 1440))}"/>' for w in widths
    )
    tblPr.addnext(parse_xml(f"<w:tblGrid {nsdecls('w')}>{cols_xml}</w:tblGrid>"))

    for row in table.rows:
        for idx, w in enumerate(widths):
            dxa = int(round(w * 1440))
            tcPr = row.cells[idx]._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is not None:
                tcPr.remove(tcW)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{dxa}" w:type="dxa"/>'))


def _apply_three_rule_table_borders(table) -> None:
    """
    Applies publication 3-rule borders (ICMJE/NEJM standards) using OpenXML:
    Top border: 1.5pt solid black
    Bottom border: 1.5pt solid black
    Inside horizontal borders: Disabled (w:insideH set to none).
    Header divider: Applied via cell bottom borders on row 0 (1.0pt solid black).
    Vertical / left / right borders: NONE.
    Rows receive w:cantSplit and row 0 receives w:tblHeader.
    """
    tblPr = table._tbl.tblPr
    existing_borders = tblPr.find(qn("w:tblBorders"))
    if existing_borders is not None:
        tblPr.remove(existing_borders)

    borders_xml = parse_xml(
        f"<w:tblBorders {nsdecls('w')}>\n"
        f'  <w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>\n'
        f'  <w:left w:val="none"/>\n'
        f'  <w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>\n'
        f'  <w:right w:val="none"/>\n'
        f'  <w:insideH w:val="none"/>\n'
        f'  <w:insideV w:val="none"/>\n'
        f"</w:tblBorders>"
    )
    tblPr.append(borders_xml)

    for r_idx, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        if trPr.find(qn("w:cantSplit")) is None:
            trPr.append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
        if r_idx == 0:
            if trPr.find(qn("w:tblHeader")) is None:
                trPr.append(parse_xml(f"<w:tblHeader {nsdecls('w')}/>"))
            for cell in row.cells:
                tcPr = cell._tc.get_or_add_tcPr()
                tcBorders = parse_xml(
                    f"<w:tcBorders {nsdecls('w')}>\n"
                    f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>\n'
                    f"</w:tcBorders>"
                )
                tcPr.append(tcBorders)
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.bold = True


def _add_formatted_runs_to_paragraph(
    paragraph,
    text: str,
    profile: ManuscriptProfile | None = None,
) -> None:
    """
    Appends text to an existing Word paragraph, converting <sup>...</sup> tags
    and bracketed caret citations such as ^[1] or ^[1, 2] into native superscript
    runs. Applies all four OpenXML font slots and complex-script sizes.
    """
    prof = profile if profile is not None else get_profile(None)
    normalized = _normalize_checkboxes(text)
    pattern = re.compile(
        r"<sup[^>]*>(.*?)</sup>|\^\[(\d+(?:,\s*\d+)*)\]",
        re.IGNORECASE,
    )
    pos = 0
    for match in pattern.finditer(normalized):
        start, end = match.span()
        if start > pos:
            chunk = normalized[pos:start]
            run = paragraph.add_run(chunk)
            _set_run_font(
                run,
                prof.font_family,
                prof.body_pt,
                color_rgb=RGBColor(15, 23, 42),
            )

        sup_content = match.group(1) if match.group(1) is not None else match.group(2)
        clean_sup = re.sub(r"<[^>]+>", "", sup_content)
        s_run = paragraph.add_run(clean_sup)
        _set_run_font(
            s_run,
            prof.font_family,
            prof.superscript_pt,
            color_rgb=RGBColor(3, 105, 161),
            superscript=True,
        )
        pos = end

    if pos < len(normalized):
        chunk = normalized[pos:]
        run = paragraph.add_run(chunk)
        _set_run_font(
            run,
            prof.font_family,
            prof.body_pt,
            color_rgb=RGBColor(15, 23, 42),
        )


def render_docx(
    doc: ReportDocument,
    out_path: str | Path,
    profile: str | ManuscriptProfile = "ICMJE_LETTER",
) -> str:
    """
    Renders ReportDocument into a native .docx Word document.

    Creates parent directories for ``out_path``, overwrites an existing file,
    and returns its resolved absolute path as a string. Supports declarative
    ``ManuscriptProfile`` presets (``ICMJE_LETTER``, ``THAI_BOARD_A4``,
    ``TCEP_THAI_2569``) with full OpenXML Thai complex-script font slots.
    """
    prof = get_profile(profile)
    out_p = Path(out_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    document = Document()
    page_w_dxa, page_h_dxa = prof.page_dimensions_twips
    usable_w_in = prof.usable_width_in
    is_uniform_board = prof.forbid_smaller_table_footnotes

    # 1. Page Margins & Size
    for section in document.sections:
        section.top_margin = Inches(prof.margin_in)
        section.bottom_margin = Inches(prof.margin_in)
        section.left_margin = Inches(prof.margin_in)
        section.right_margin = Inches(prof.margin_in)
        section.page_width = Twips(page_w_dxa)
        section.page_height = Twips(page_h_dxa)

    # 2. Document Title / Cover Block
    title_p = document.add_paragraph()
    title_run = title_p.add_run(_normalize_checkboxes(doc.title))
    _set_run_font(
        title_run,
        prof.font_family,
        prof.cover_pt,
        bold=True,
        color_rgb=RGBColor(15, 23, 42),
    )
    title_p.paragraph_format.space_after = Pt(4)
    if is_uniform_board:
        title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _apply_line_spacing_twips(title_p, 480)

    # Cover metadata (exempt from narrative patient-PHI scan)
    if doc.cover_metadata:
        for meta_key, meta_val in doc.cover_metadata.items():
            if not meta_val:
                continue
            cm_p = document.add_paragraph()
            cm_text = _normalize_checkboxes(str(meta_val))
            cm_run = cm_p.add_run(cm_text)
            cm_pt = prof.body_pt if is_uniform_board else 10.0
            _set_run_font(
                cm_run,
                prof.font_family,
                cm_pt,
                bold=(meta_key in {"title_th", "title_en"}),
                color_rgb=RGBColor(15, 23, 42),
            )
            if is_uniform_board:
                cm_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _apply_line_spacing_twips(cm_p, prof.line_spacing_twips)
            cm_p.paragraph_format.space_after = Pt(2)

    # Authors / Date / Institution Metadata
    meta_parts = []
    if doc.authors:
        meta_parts.append(f"Authors: {', '.join(doc.authors)}")
    if doc.date:
        meta_parts.append(f"Date: {doc.date}")
    if doc.institution:
        meta_parts.append(f"Affiliation: {doc.institution}")

    if meta_parts:
        meta_p = document.add_paragraph()
        meta_run = meta_p.add_run(" | ".join(meta_parts))
        meta_pt = prof.body_pt if is_uniform_board else 9.5
        _set_run_font(
            meta_run,
            prof.font_family,
            meta_pt,
            color_rgb=RGBColor(100, 116, 139),
        )
        if is_uniform_board:
            meta_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _apply_line_spacing_twips(meta_p, prof.line_spacing_twips)
        meta_p.paragraph_format.space_after = Pt(12 if is_uniform_board else 16)

    # 3. Process Blocks
    fig_width_in = min(6.5, usable_w_in)
    for block in doc.blocks:
        if isinstance(block, HeadingBlock):
            level = max(1, min(4, block.level))
            h_p = document.add_heading("", level=level)
            h_run = h_p.add_run(_normalize_checkboxes(block.text))
            h_pt = prof.heading_pt if level == 1 else prof.subheading_pt
            _set_run_font(
                h_run,
                prof.font_family,
                h_pt,
                bold=True,
                color_rgb=RGBColor(30, 41, 59),
            )
            h_p.paragraph_format.space_before = Pt(12 if is_uniform_board else 14)
            h_p.paragraph_format.space_after = Pt(4)
            h_p.paragraph_format.keep_with_next = True
            _apply_line_spacing_twips(h_p, prof.line_spacing_twips)
        elif isinstance(block, ParagraphBlock):
            p = document.add_paragraph()
            _add_formatted_runs_to_paragraph(p, block.text, profile=prof)
            if prof.line_spacing_twips is not None:
                _apply_line_spacing_twips(p, prof.line_spacing_twips)
            else:
                p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.space_after = Pt(6 if is_uniform_board else 8)
            if re.match(r"^\d+\.\s+", block.text.strip()):
                p.paragraph_format.left_indent = Inches(0.3)
                p.paragraph_format.first_line_indent = Inches(-0.3)
        elif isinstance(block, CalloutBlock):
            c_p = document.add_paragraph()
            c_run = c_p.add_run(_normalize_checkboxes(f"Note: {block.text}"))
            callout_pt = prof.body_pt if is_uniform_board else 10.0
            _set_run_font(
                c_run,
                prof.font_family,
                callout_pt,
                italic=True,
                color_rgb=RGBColor(15, 23, 42),
            )
            c_p.paragraph_format.left_indent = Inches(0.25)
            c_p.paragraph_format.space_after = Pt(8 if is_uniform_board else 10)
            _apply_line_spacing_twips(c_p, prof.line_spacing_twips)
        elif isinstance(block, TableBlock):
            cap_p = document.add_paragraph()
            cap_run = cap_p.add_run(_normalize_checkboxes(block.caption))
            _set_run_font(
                cap_run,
                prof.font_family,
                prof.body_pt,
                bold=True,
                color_rgb=RGBColor(15, 23, 42),
            )
            cap_p.paragraph_format.space_before = Pt(10 if is_uniform_board else 12)
            cap_p.paragraph_format.space_after = Pt(4)
            cap_p.paragraph_format.keep_with_next = True
            _apply_line_spacing_twips(cap_p, prof.line_spacing_twips)

            df = block.df
            n_rows, n_cols = len(df) + 1, len(df.columns)
            table = document.add_table(rows=n_rows, cols=n_cols)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER

            # Header row
            for c_idx, col_name in enumerate(df.columns):
                cell = table.cell(0, c_idx)
                cell.text = ""
                p = cell.paragraphs[0]
                run = p.add_run(_normalize_checkboxes(str(col_name)))
                _set_run_font(run, prof.font_family, prof.table_pt, bold=True)
                p.paragraph_format.space_before = Pt(1 if is_uniform_board else 2)
                p.paragraph_format.space_after = Pt(1 if is_uniform_board else 2)
                if is_uniform_board:
                    _set_cell_margins(cell, top=10, bottom=10, left=60, right=60)

            # Data rows
            for r_idx, (_, row) in enumerate(df.iterrows()):
                for c_idx, col_name in enumerate(df.columns):
                    cell = table.cell(r_idx + 1, c_idx)
                    val = str(row[col_name]) if pd.notna(row[col_name]) else ""
                    cell.text = ""
                    p = cell.paragraphs[0]
                    run = p.add_run(_normalize_checkboxes(val))
                    _set_run_font(run, prof.font_family, prof.table_pt)
                    p.paragraph_format.space_before = Pt(1 if is_uniform_board else 2)
                    p.paragraph_format.space_after = Pt(1 if is_uniform_board else 2)
                    if is_uniform_board:
                        _set_cell_margins(cell, top=10, bottom=10, left=60, right=60)

            _apply_three_rule_table_borders(table)
            _apply_column_widths(table, usable_w_in, n_cols)

            if block.footnote:
                fn_p = document.add_paragraph()
                fn_run = fn_p.add_run(_normalize_checkboxes(block.footnote))
                _set_run_font(
                    fn_run,
                    prof.font_family,
                    prof.footnote_pt,
                    italic=True,
                    color_rgb=RGBColor(100, 116, 139),
                )
                fn_p.paragraph_format.space_before = Pt(2)
                fn_p.paragraph_format.space_after = Pt(8 if is_uniform_board else 12)
                _apply_line_spacing_twips(fn_p, prof.line_spacing_twips)
        elif isinstance(block, FigureBlock):
            fig_path = Path(block.figure.png_path)
            if not fig_path.exists():
                raise FileNotFoundError(f"Figure file not found: {fig_path}")
            fig_p = document.add_paragraph()
            fig_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            fig_p.paragraph_format.space_before = Pt(10 if is_uniform_board else 12)
            fig_p.paragraph_format.space_after = Pt(4)
            fig_p.paragraph_format.keep_with_next = True
            fig_p.add_run().add_picture(str(fig_path), width=Inches(fig_width_in))

            cap_p = document.add_paragraph()
            cap_run = cap_p.add_run(_normalize_checkboxes(block.figure.caption))
            cap_pt = prof.body_pt if is_uniform_board else 9.5
            _set_run_font(cap_run, prof.font_family, cap_pt)
            cap_p.paragraph_format.space_after = Pt(10 if is_uniform_board else 14)
            _apply_line_spacing_twips(cap_p, prof.line_spacing_twips)

    document.save(str(out_p))
    return str(out_p)
