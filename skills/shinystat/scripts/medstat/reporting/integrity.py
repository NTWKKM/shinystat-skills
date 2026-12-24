"""
src/medstat/reporting/integrity.py: Pillar 5 Reporting Integrity Verification.

Invariants enforced:
1. Numerical Traceability: Every narrative number traces back to results_dict (+/- 0.02).
2. Zero-PHI Compliance: Scans text and tables for HN, Thai Citizen ID, Phone, Name markers, DOB.
3. Causal Inference / E-Value Caveats: Observational studies with PSM/Cox must acknowledge unmeasured confounding.
4. Retention & Methodology: Ensures presence of methods and retention flow details.
"""

from __future__ import annotations

import csv
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from medstat._phi import PHI_PATTERNS, scan_identifier_columns
from medstat.reporting.ir import (
    CalloutBlock,
    FigureBlock,
    HeadingBlock,
    ParagraphBlock,
    ReportDocument,
    TableBlock,
)
from medstat.reporting.profiles import ManuscriptProfile, get_profile
from medstat.reporting.provenance import hash_dataframe

PLACEHOLDER_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bversion\s+X{2,}\b", re.IGNORECASE), "Version placeholder"),
    (re.compile(r"\b25X{2}\b"), "Thai Buddhist year placeholder"),
    (re.compile(r"\bX{4,}\b"), "Repeated XXXX placeholder"),
    (re.compile(r"\b(?:TODO|TBD|FIXME)\b"), "Editorial TODO/TBD/FIXME marker"),
    (re.compile(r"\[ระบุ[^\]]*\]"), "Thai fill-in placeholder [ระบุ...]"),
    (re.compile(r"\[insert[^\]]*\]", re.IGNORECASE), "English fill-in placeholder"),
]

_SOFTWARE_NAME_RE = re.compile(
    r"\b(?:SPSS|Stata|SAS|Python|medstat|jamovi|JASP|GraphPad|Prism|MedCalc|R\s+(?:version|v\d|\d+\.\d+)|RStudio|Google\s+Sheets|Microsoft\s+Excel|Excel)\b",
    re.IGNORECASE,
)
_R_SOFTWARE_RE = re.compile(
    r"(?:\b(?:using|with|in|via|by)\s+R(?=\s*(?:[.,;):]|$|\band\b|\bfor\b|\bsoftware\b|\bstatistical\b|\bprogramming\b|\bversion\b|\bv\d|\d))|"
    r"\bR\s+(?:version|v\d|\d+\.\d+|software|statistical|environment|language|programming)\b)"
)
_GENERIC_THAI_SOFTWARE_RE = re.compile(r"โปรแกรมสำเร็จรูปทางสถิติ")
_MORTALITY_TOKEN_RE = re.compile(
    r"เสียชีวิต|ตาย|\bdead\b|\bdied\b|\bdeath\b|\bexpired\b|\bmortality\b",
    re.IGNORECASE,
)
_RESULTS_MORTALITY_RE = re.compile(
    r"เสียชีวิต|ตาย|\bdied\b|\bdeath\b|\bdeaths\b|\bexpired\b|\bmortality\b|\bin-hospital\s+death",
    re.IGNORECASE,
)
_STAT_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])([-−+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(%?)")
_YEAR_PREFIX_RE = re.compile(
    r"(?:พ\.?\s*ศ\.?|ค\.?\s*ศ\.?|ปี(?:\s*พ\.?\s*ศ\.?|\s*งบประมาณ)?|B\.?E\.?|C\.?E\.?|A\.?D\.?|"
    r"\b(?:year|in|from|between|since|until|through|during|to)|"
    r"(?:\b(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)|"
    r"มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม|"
    r"ม\.ค\.|ก\.พ\.|มี\.ค\.|เม\.ย\.|พ\.ค\.|มิ\.ย\.|ก\.ค\.|ส\.ค\.|ก\.ย\.|ต\.ค\.|พ\.ย\.|ธ\.ค\.)\.?(?:\s+\d{1,2},?)?)\.?\s*$",
    re.IGNORECASE,
)
_YEAR_RANGE_NEIGHBOR_RE = re.compile(
    r"^\s*(?:[-–—]|to|ถึง)\s*(?:19\d{2}|20\d{2}|21\d{2}|24\d{2}|25\d{2}|26\d{2})\b",
    re.IGNORECASE,
)
_YEAR_RANGE_PREV_RE = re.compile(
    r"(?:\b(?:19\d{2}|20\d{2}|21\d{2}|24\d{2}|25\d{2}|26\d{2})\s*(?:[-–—]|to|ถึง)"
    r"|\bbetween\s+(?:19\d{2}|20\d{2}|21\d{2}|24\d{2}|25\d{2}|26\d{2})\s+and)\s*$",
    re.IGNORECASE,
)
_NON_YEAR_SUFFIX_RE = re.compile(
    r"^\s*(?:patients?|subjects?|participants?|cases?|visits?|admissions?|records?|events?|deaths?|samples?|"
    r"mg|ml|mcg|mmhg|ราย|คน|ครั้ง|ผู้ป่วย|ตัวอย่าง|ฉบับ)\b",
    re.IGNORECASE,
)
_REF_LINE_RE = re.compile(r"^\d+\.\s+")
_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass
class PolishAuditReport:
    """Pre-submission manuscript polish & board-profile compliance report."""

    profile_name: str
    passed: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    placeholder_hits: list[str] = field(default_factory=list)
    english_abstract_words: int | None = None
    n_tables_and_figures: int = 0
    n_references: int = 0


def _collect_section_text(
    doc: ReportDocument,
    heading_pattern: re.Pattern[str],
    stop_pattern: re.Pattern[str] | None = None,
) -> str:
    """Collect paragraph text under the first heading matching ``heading_pattern``."""
    capturing = False
    capture_level = 1
    chunks: list[str] = []
    for block in doc.blocks:
        if isinstance(block, HeadingBlock):
            if capturing:
                if block.level <= capture_level or (
                    stop_pattern and stop_pattern.search(block.text)
                ):
                    break
                chunks.append(block.text)
            elif heading_pattern.search(block.text):
                capturing = True
                capture_level = block.level
        elif capturing and isinstance(block, ParagraphBlock):
            chunks.append(block.text)
    return "\n".join(chunks).strip()


def _extract_stat_tokens_with_years(
    text: str,
) -> tuple[set[tuple[str, str]], set[str]]:
    """Extract normalized (signed_number_str, unit_flag) pairs and identified year strings."""
    tokens: set[tuple[str, str]] = set()
    year_tokens: set[str] = set()
    # Strip citation superscripts and bracketed citation anchors before counting stats
    cleaned = re.sub(r"<sup\b[^>]*>.*?</sup>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\[\^?\d+(?:\s*[,;\-–—]\s*\d+)*\]", " ", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    for m in _STAT_NUM_RE.finditer(cleaned):
        raw_num = m.group(1).replace(",", "").replace("−", "-")
        pct_flag = m.group(2)
        sign = ""
        if raw_num.startswith("-"):
            sign = "-"
            unsigned = raw_num[1:]
        elif raw_num.startswith("+"):
            unsigned = raw_num[1:]
        else:
            unsigned = raw_num
        if not pct_flag and not sign:
            # Skip standalone single-digit section/list counters at line start
            start = m.start()
            if start == 0 or cleaned[start - 1] == "\n":
                if unsigned.isdigit() and len(unsigned) == 1:
                    continue
        try:
            norm_unsigned = (
                str(int(unsigned))
                if "." not in unsigned
                else unsigned.rstrip("0").rstrip(".")
            )
        except ValueError:
            norm_unsigned = unsigned
        if norm_unsigned in ("0", ""):
            norm = "0"
        else:
            norm = f"{sign}{norm_unsigned}"
        tokens.add((norm, pct_flag))

        # Identify explicit calendar years (CE 1900-2150 or BE 2443-2693) from local context
        if not pct_flag and not sign and norm.isdigit() and len(norm) == 4:
            yr = int(norm)
            if (1900 <= yr <= 2150) or (2443 <= yr <= 2693):
                prefix = cleaned[max(0, m.start() - 32) : m.start()]
                suffix = cleaned[m.end() : min(len(cleaned), m.end() + 28)]
                if not _NON_YEAR_SUFFIX_RE.match(suffix):
                    is_paren_year = prefix.rstrip().endswith("(") and suffix.lstrip().startswith(")")
                    if (
                        _YEAR_PREFIX_RE.search(prefix)
                        or _YEAR_RANGE_NEIGHBOR_RE.match(suffix)
                        or _YEAR_RANGE_PREV_RE.search(prefix)
                        or is_paren_year
                    ):
                        year_tokens.add(norm)
    return tokens, year_tokens


def _extract_stat_tokens(text: str) -> set[tuple[str, str]]:
    """Extract normalized (number_str, unit_flag) pairs for bilingual abstract parity."""
    tokens, _ = _extract_stat_tokens_with_years(text)
    return tokens


def _reconcile_bilingual_numbers(
    en_tokens: set[tuple[str, str]],
    th_tokens: set[tuple[str, str]],
    en_years: set[str] | None = None,
    th_years: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Compare EN vs TH numeric tokens, treating identified BE (CE + 543) years as equivalent."""

    def _matches(
        tok: tuple[str, str],
        pool: set[tuple[str, str]],
        offset: int,
        src_years: set[str] | None,
        dst_years: set[str] | None,
    ) -> bool:
        val, unit = tok
        if (val, unit) in pool:
            return True
        if (
            unit == ""
            and val.isdigit()
            and len(val) == 4
            and src_years is not None
            and dst_years is not None
            and val in src_years
        ):
            mapped = str(int(val) + offset)
            if mapped in dst_years and (mapped, "") in pool:
                return True
        return False

    missing_in_th = sorted(
        f"{v}{u}"
        for (v, u) in en_tokens
        if not _matches((v, u), th_tokens, 543, en_years, th_years)
    )
    missing_in_en = sorted(
        f"{v}{u}"
        for (v, u) in th_tokens
        if not _matches((v, u), en_tokens, -543, th_years, en_years)
    )
    return missing_in_th, missing_in_en


def _parse_styles_font_sizes(
    styles_xml: bytes | None,
) -> tuple[
    dict[str, tuple[str | None, dict[str, int]]],
    dict[str, int],
    str | None,
    dict[str, set[str]],
]:
    """Parse ``word/styles.xml`` into styles, docDefaults, default paragraph style, and conditional table overrides."""
    styles: dict[str, tuple[str | None, dict[str, int]]] = {}
    doc_defaults: dict[str, int] = {}
    default_para_style: str | None = None
    cond_tbl_styles: dict[str, set[str]] = {}
    if not styles_xml:
        return styles, doc_defaults, default_para_style, cond_tbl_styles
    sroot = ET.fromstring(styles_xml)
    dd_rpr = sroot.find(f".//{_W_NS}docDefaults/{_W_NS}rPrDefault/{_W_NS}rPr")
    if dd_rpr is not None:
        for tag in ("sz", "szCs"):
            el = dd_rpr.find(f"{_W_NS}{tag}")
            raw = el.attrib.get(f"{_W_NS}val") if el is not None else None
            if raw and raw.isdigit():
                doc_defaults[tag] = int(raw)
    for st in sroot.findall(f"{_W_NS}style"):
        sid = st.attrib.get(f"{_W_NS}styleId")
        if not sid:
            continue
        if (
            default_para_style is None
            and st.attrib.get(f"{_W_NS}type") == "paragraph"
            and str(st.attrib.get(f"{_W_NS}default", "")).strip().lower() in {"1", "true"}
        ):
            default_para_style = sid
        based_el = st.find(f"{_W_NS}basedOn")
        based_on = based_el.attrib.get(f"{_W_NS}val") if based_el is not None else None
        rpr = st.find(f"{_W_NS}rPr")
        sizes: dict[str, int] = {}
        if rpr is not None:
            for tag in ("sz", "szCs"):
                el = rpr.find(f"{_W_NS}{tag}")
                raw = el.attrib.get(f"{_W_NS}val") if el is not None else None
                if raw and raw.isdigit():
                    sizes[tag] = int(raw)
        styles[sid] = (based_on, sizes)
        for tsp in st.findall(f"{_W_NS}tblStylePr"):
            trpr = tsp.find(f"{_W_NS}rPr")
            if trpr is not None:
                for tag in ("sz", "szCs"):
                    if trpr.find(f"{_W_NS}{tag}") is not None:
                        cond_tbl_styles.setdefault(sid, set()).add(tag)
    return styles, doc_defaults, default_para_style, cond_tbl_styles


def _has_conditional_tbl_sz(
    style_id: str | None,
    tag: str,
    styles: dict[str, tuple[str | None, dict[str, int]]],
    cond_tbl_styles: dict[str, set[str]],
) -> bool:
    seen: set[str] = set()
    cur = style_id
    while cur and cur not in seen:
        seen.add(cur)
        if tag in cond_tbl_styles.get(cur, ()):
            return True
        if cur not in styles:
            break
        cur = styles[cur][0]
    return False


def _resolve_style_sz(
    style_id: str | None,
    tag: str,
    styles: dict[str, tuple[str | None, dict[str, int]]],
) -> int | None:
    seen: set[str] = set()
    cur = style_id
    while cur and cur not in seen and cur in styles:
        seen.add(cur)
        based_on, sizes = styles[cur]
        if tag in sizes:
            return sizes[tag]
        cur = based_on
    return None


def _audit_docx_min_font_size(docx_path: Path, min_pt: float) -> list[str]:
    """Check ``word/document.xml`` (with ``styles.xml`` inheritance) for runs below ``min_pt``."""
    violations: list[str] = []
    min_half_pt = int(round(min_pt * 2))
    with zipfile.ZipFile(docx_path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return [f"DOCX archive '{docx_path.name}' missing word/document.xml."]
        root = ET.fromstring(zf.read("word/document.xml"))
        styles_xml = zf.read("word/styles.xml") if "word/styles.xml" in zf.namelist() else None
    styles, doc_defaults, default_para_style, cond_tbl_styles = _parse_styles_font_sizes(styles_xml)

    parent_map = {child: parent for parent in root.iter() for child in parent}
    for run in root.iter(f"{_W_NS}r"):
        text_snippet = "".join(t.text or "" for t in run.iter(f"{_W_NS}t")).strip()
        if not text_snippet:
            continue
        rpr = run.find(f"{_W_NS}rPr")
        rstyle_el = rpr.find(f"{_W_NS}rStyle") if rpr is not None else None
        rstyle_id = rstyle_el.attrib.get(f"{_W_NS}val") if rstyle_el is not None else None

        # Locate nearest containing paragraph style and table style (stopping at text-box boundary)
        found_para = False
        pstyle_id: str | None = None
        tblstyle_id: str | None = None
        cur = parent_map.get(run)
        while cur is not None:
            if cur.tag == f"{_W_NS}txbxContent":
                break
            if not found_para and cur.tag == f"{_W_NS}p":
                found_para = True
                ppr = cur.find(f"{_W_NS}pPr")
                ps_el = ppr.find(f"{_W_NS}pStyle") if ppr is not None else None
                pstyle_id = ps_el.attrib.get(f"{_W_NS}val") if ps_el is not None else None
            elif tblstyle_id is None and cur.tag == f"{_W_NS}tbl":
                tblpr = cur.find(f"{_W_NS}tblPr")
                ts_el = tblpr.find(f"{_W_NS}tblStyle") if tblpr is not None else None
                tblstyle_id = ts_el.attrib.get(f"{_W_NS}val") if ts_el is not None else None
                break
            cur = parent_map.get(cur)

        for tag in ("sz", "szCs"):
            resolved: int | None = None
            unverifiable_cond_tbl = False
            if rpr is not None:
                elem = rpr.find(f"{_W_NS}{tag}")
                raw_val = elem.attrib.get(f"{_W_NS}val") if elem is not None else None
                if raw_val and raw_val.isdigit():
                    resolved = int(raw_val)
            if resolved is None:
                resolved = _resolve_style_sz(rstyle_id, tag, styles)
            if resolved is None:
                resolved = _resolve_style_sz(pstyle_id, tag, styles)
            if resolved is None and tblstyle_id is not None:
                if _has_conditional_tbl_sz(tblstyle_id, tag, styles, cond_tbl_styles):
                    unverifiable_cond_tbl = True
                else:
                    resolved = _resolve_style_sz(tblstyle_id, tag, styles)
            if resolved is None and not unverifiable_cond_tbl and pstyle_id is None:
                resolved = _resolve_style_sz(default_para_style, tag, styles)
            if resolved is None and not unverifiable_cond_tbl:
                resolved = doc_defaults.get(tag)

            if resolved is None:
                violations.append(
                    f"Unverifiable font size in DOCX (missing/unresolvable {tag} for "
                    f"min {min_pt:g} pt): '{text_snippet[:40]}'"
                )
                break
            if resolved < min_half_pt:
                pt_val = resolved / 2.0
                violations.append(
                    f"Font size violation in DOCX ({tag}={pt_val:g} pt < {min_pt:g} pt): "
                    f"'{text_snippet[:40]}'"
                )
                break
    return violations


def audit_manuscript_polish(
    doc: ReportDocument,
    profile: str | ManuscriptProfile | None = None,
    raw_df: pd.DataFrame | None = None,
    crf_outcome_cols: Sequence[str] = (),
    docx_path: str | Path | None = None,
) -> PolishAuditReport:
    """Audit a ``ReportDocument`` (and optional rendered DOCX / raw CRF DataFrame) for pre-submission polish."""
    prof = get_profile(profile)
    violations: list[str] = []
    warnings: list[str] = []
    placeholder_hits: list[str] = []

    # 1. Placeholder scan across all displayed text, metadata, callouts, and table cells
    scan_targets: list[tuple[str, str]] = [("title", doc.title)]
    for a_idx, author in enumerate(doc.authors):
        if author:
            scan_targets.append((f"authors[{a_idx}]", str(author)))
    if doc.date:
        scan_targets.append(("date", str(doc.date)))
    if doc.institution:
        scan_targets.append(("institution", str(doc.institution)))
    if doc.cover_metadata:
        for ck, cv in doc.cover_metadata.items():
            if cv:
                scan_targets.append((f"cover_metadata:{ck}", str(cv)))
    for b_idx, block in enumerate(doc.blocks):
        if isinstance(block, (HeadingBlock, ParagraphBlock, CalloutBlock)):
            scan_targets.append((f"block[{b_idx}]", block.text))
        elif isinstance(block, TableBlock):
            scan_targets.append((f"table:{block.caption}:caption", block.caption))
            if block.footnote:
                scan_targets.append((f"table:{block.caption}:footnote", block.footnote))
            for col in block.df.columns:
                scan_targets.append((f"table:{block.caption}:col", str(col)))
                for val in block.df[col]:
                    if pd.notna(val):
                        scan_targets.append((f"table:{block.caption}:cell", str(val)))
        elif isinstance(block, FigureBlock):
            scan_targets.append((f"figure:{block.figure.caption}", block.figure.caption))
            alt_text = getattr(block.figure, "alt_text", None)
            if alt_text:
                scan_targets.append((f"figure:{block.figure.caption}:alt_text", str(alt_text)))

    for loc, txt in scan_targets:
        if not txt:
            continue
        for pat, label in PLACEHOLDER_PATTERNS:
            for m in pat.finditer(txt):
                hit = f"{label} ('{m.group(0)}') in {loc}"
                placeholder_hits.append(hit)
                violations.append(hit)

    # 2. English abstract word-count & structured headings
    en_abs_text = _collect_section_text(
        doc,
        re.compile(r"^(?:english\s+)?abstract\b", re.IGNORECASE),
        re.compile(r"บทคัดย่อ|^(?:keywords|introduction|บทนำ)\b", re.IGNORECASE),
    )
    en_word_count: int | None = None
    if en_abs_text:
        heading_strip = en_abs_text
        for h in prof.structured_abstract_headings_en:
            if not re.search(rf"\b{re.escape(h)}\s*:", en_abs_text, re.IGNORECASE):
                violations.append(
                    f"English abstract missing structured heading '{h}:' ({prof.name})."
                )
            heading_strip = re.sub(
                rf"\b{re.escape(h)}\s*:", " ", heading_strip, flags=re.IGNORECASE
            )
        en_word_count = len([w for w in heading_strip.split() if w.strip()])
        if (
            prof.english_abstract_max_words is not None
            and en_word_count > prof.english_abstract_max_words
        ):
            violations.append(
                f"English abstract has {en_word_count} words, exceeding {prof.name} "
                f"limit of {prof.english_abstract_max_words} words."
            )
    elif prof.require_bilingual_abstract:
        violations.append(
            f"English abstract section ('Abstract') missing under {prof.name}."
        )

    # 3. Bilingual abstract headings & numeric parity (BE <-> CE aware)
    if prof.require_bilingual_abstract:
        th_abs_text = _collect_section_text(
            doc,
            re.compile(r"บทคัดย่อ"),
            re.compile(r"^(?:abstract|คำสำคัญ|บทนำ|introduction)\b", re.IGNORECASE),
        )
        if not th_abs_text:
            violations.append(
                f"Thai abstract section ('บทคัดย่อ') missing under {prof.name}."
            )
        else:
            for h_th in prof.structured_abstract_headings_th:
                if h_th not in th_abs_text:
                    violations.append(
                        f"Thai abstract missing structured heading '{h_th}' ({prof.name})."
                    )
            if en_abs_text:
                en_nums, en_years = _extract_stat_tokens_with_years(en_abs_text)
                th_nums, th_years = _extract_stat_tokens_with_years(th_abs_text)
                miss_th, miss_en = _reconcile_bilingual_numbers(
                    en_nums, th_nums, en_years=en_years, th_years=th_years
                )
                if miss_th:
                    violations.append(
                        f"Bilingual abstract numeric drift: missing in Thai abstract: {miss_th}"
                    )
                if miss_en:
                    violations.append(
                        f"Bilingual abstract numeric drift: missing in English abstract: {miss_en}"
                    )

    # 4. Named statistical software check in Methods
    if prof.require_software_name_in_methods:
        methods_text = _collect_section_text(
            doc,
            re.compile(r"^(?:statistical\s+)?methods?\b|วิธี(?:ดำเนินการ)?วิจัย|ระเบียบวิธีวิจัย", re.IGNORECASE),
            re.compile(r"^(?:results?|discussion)\b|ผลการวิจัย|วิจารณ์", re.IGNORECASE),
        )
        if methods_text and not (
            _SOFTWARE_NAME_RE.search(methods_text) or _R_SOFTWARE_RE.search(methods_text)
        ):
            if _GENERIC_THAI_SOFTWARE_RE.search(methods_text) or methods_text:
                violations.append(
                    "Methods section lacks an explicit statistical software name "
                    "(e.g., Python/medstat, R, Stata, SPSS, SAS)."
                )

    # 5. CRF / dataset critical endpoint completeness warning (PHI-safe: no raw cell echo)
    results_text = _collect_section_text(
        doc,
        re.compile(r"^results?\b|ผลการวิจัย", re.IGNORECASE),
        re.compile(r"^(?:discussion|conclusion)\b|วิจารณ์|สรุป", re.IGNORECASE),
    )
    if not results_text:
        results_text = doc.extract_all_text()

    if raw_df is not None and crf_outcome_cols:
        for col in crf_outcome_cols:
            if col not in raw_df.columns:
                continue
            series = raw_df[col].dropna()
            if len(series) == 0:
                continue
            vc = series.value_counts()
            mort_total = sum(
                int(cnt)
                for val, cnt in vc.items()
                if _MORTALITY_TOKEN_RE.search(str(val)) and int(cnt) > 0
            )
            if mort_total > 0 and not _RESULTS_MORTALITY_RE.search(results_text):
                warnings.append(
                    f"CRF endpoint '{col}' contains {mort_total} mortality/death event(s) "
                    "not mentioned in Results."
                )
            if len(vc) == 1:
                only_val = str(vc.index[0])
                if len(only_val) >= 3 and only_val.lower() not in results_text.lower():
                    warnings.append(
                        f"CRF endpoint '{col}' has a 100% uniform non-missing outcome "
                        f"(n={int(vc.iloc[0])}) not mentioned in Results."
                    )

    # 6. Table/Figure and Reference caps
    n_tables = sum(1 for b in doc.blocks if isinstance(b, TableBlock))
    n_figures = sum(1 for b in doc.blocks if isinstance(b, FigureBlock))
    n_tf = n_tables + n_figures
    if prof.max_tables_and_figures is not None and n_tf > prof.max_tables_and_figures:
        violations.append(
            f"Combined tables + figures ({n_tf}) exceeds {prof.name} cap of {prof.max_tables_and_figures}."
        )

    ref_text = _collect_section_text(
        doc,
        re.compile(r"^(?:references?|bibliography)\b|เอกสารอ้างอิง", re.IGNORECASE),
    )
    n_refs = len(
        [ln for ln in ref_text.splitlines() if _REF_LINE_RE.match(ln.strip())]
    )
    if prof.max_references is not None and n_refs > prof.max_references:
        violations.append(
            f"Reference count ({n_refs}) exceeds {prof.name} cap of {prof.max_references}."
        )

    # 7. Optional DOCX XML uniform font-size check
    if docx_path is not None and prof.forbid_smaller_table_footnotes:
        dp = Path(docx_path)
        if not dp.is_file():
            raise FileNotFoundError(f"DOCX file not found for polish audit: {dp}")
        violations.extend(_audit_docx_min_font_size(dp, min_pt=prof.body_pt))

    return PolishAuditReport(
        profile_name=prof.name,
        passed=len(violations) == 0,
        violations=violations,
        warnings=warnings,
        placeholder_hits=placeholder_hits,
        english_abstract_words=en_word_count,
        n_tables_and_figures=n_tf,
        n_references=n_refs,
    )


@dataclass
class IntegrityReport:
    """Detailed outcome of document integrity audit."""

    passed: bool
    untraced_numbers: list[float] = field(default_factory=list)
    phi_violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    has_methods: bool = False
    has_retention_flow: bool = False
    has_causal_caveat: bool = True  # True if not needed or properly addressed
    citations_count: int = 0
    agent_remediation: list[str] = field(default_factory=list)
    has_manifest: bool = False
    lineage_violations: list[str] = field(default_factory=list)
    polish_violations: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Integrity Audit: {'PASSED' if self.passed else 'FAILED'}"]
        if self.phi_violations:
            lines.append(
                f"  [CRITICAL] PHI Violations Detected: {len(self.phi_violations)}"
            )
            for v in self.phi_violations[:5]:
                lines.append(f"    - {v}")
        if self.lineage_violations:
            lines.append(
                f"  [CRITICAL] Lineage / Provenance Violations: {len(self.lineage_violations)}"
            )
            for v in self.lineage_violations[:5]:
                lines.append(f"    - {v}")
        if self.polish_violations:
            lines.append(
                f"  [CRITICAL] Manuscript Polish Violations: {len(self.polish_violations)}"
            )
            for v in self.polish_violations[:5]:
                lines.append(f"    - {v}")
        if self.untraced_numbers:
            lines.append(
                f"  [WARNING] Untraced Narrative Numbers: {len(self.untraced_numbers)}"
            )
            for n in self.untraced_numbers[:10]:
                lines.append(f"    - {n}")
        if self.warnings:
            lines.append("  [NOTES / WARNINGS]:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return "\n".join(lines)


def _flatten_numbers(val: Any) -> list[float]:
    """Recursively extracts all float and int numbers from nested dicts, lists, and DataFrames."""
    numbers: list[float] = []
    if isinstance(val, (int, float)):
        if pd.notna(val):
            numbers.append(float(val))
    elif isinstance(val, dict):
        for v in val.values():
            numbers.extend(_flatten_numbers(v))
    elif isinstance(val, (list, tuple, set)):
        for item in val:
            numbers.extend(_flatten_numbers(item))
    elif hasattr(val, "tolist") and callable(val.tolist):
        numbers.extend(_flatten_numbers(val.tolist()))
    elif isinstance(val, pd.DataFrame):
        for col in val.columns:
            for v in val[col]:
                if pd.notna(v) and isinstance(v, (int, float)):
                    numbers.append(float(v))
    elif isinstance(val, pd.Series):
        for v in val:
            if pd.notna(v) and isinstance(v, (int, float)):
                numbers.append(float(v))
    return numbers


_P_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:p(?![-_.])|p[-_]?(?:val|value|adj|overall|non[-_]?linear|omnibus|q|lrt|wald|trend|interaction))s?(?!(?:-|_|\.)(?:ci|lower|upper)s?(?![A-Za-z0-9]))(?![A-Za-z0-9])",
    re.IGNORECASE,
)


_P_THRESHOLD_WORD = (
    r"(?:thresh(?:old)?|cut[-_.\s]?off|alpha|sig(?:nificance)?[-_.\s]?level)s?"
)
# A whole key that names a threshold record ("thresholds", "alpha", "significance level").
_P_THRESHOLD_RECORD_RE = re.compile(rf"\s*{_P_THRESHOLD_WORD}\s*", re.IGNORECASE)
# A threshold word joined to the P token ("p_value_threshold", "threshold_p", "alpha_p");
# "alpha_diversity_p_value" names an observed P-value and is not one.
_P_THRESHOLD_BEFORE_RE = re.compile(
    rf"(?<![A-Za-z0-9]){_P_THRESHOLD_WORD}[-_.\s]+$", re.IGNORECASE
)
_P_THRESHOLD_AFTER_RE = re.compile(
    rf"^[-_.\s]+{_P_THRESHOLD_WORD}(?![A-Za-z0-9])", re.IGNORECASE
)


def _is_threshold_key(key_str: str) -> bool:
    """A key names a threshold, cutoff, alpha or significance level, not an observed P-value."""
    if _P_THRESHOLD_RECORD_RE.fullmatch(key_str):
        return True
    return any(
        _P_THRESHOLD_BEFORE_RE.search(key_str[: m.start()])
        or _P_THRESHOLD_AFTER_RE.match(key_str[m.end() :])
        for m in _P_KEY_RE.finditer(key_str)
    )


def _is_p_key(key_str: str) -> bool:
    """A P-value key names a P-value, not a threshold, cutoff or alpha level."""
    return bool(_P_KEY_RE.search(key_str)) and not _is_threshold_key(key_str)


def _detect_p_qualifier(key_str: str) -> str | None:
    """Infers specialized p-value qualifier from key or context string."""
    k_lower = key_str.lower()
    if "interaction" in k_lower:
        return "interaction"
    if "trend" in k_lower:
        return "trend"
    if "non" in k_lower and "linear" in k_lower:
        return "nonlinear"
    if "omnibus" in k_lower:
        return "omnibus"
    if "lrt" in k_lower or "likelihood" in k_lower:
        return "lrt"
    if "wald" in k_lower:
        return "wald"
    return None


def _extract_qualified_p_values(
    val: Any, parent_qualifier: str | None = None
) -> list[tuple[str | None, float]]:
    """Recursively extracts (qualifier, p_value) pairs from dictionary keys or DataFrame columns.

    For dictionary-valued records, recurses into their p-value fields instead of passing
    the entire record to _flatten_numbers, ensuring non-p-value fields (e.g. estimates,
    test statistics) are not treated as p-values.
    """
    pvals: list[tuple[str | None, float]] = []
    if isinstance(val, dict):
        for k, v in val.items():
            k_str = str(k)
            if _is_threshold_key(k_str):
                continue  # a threshold record holds no P-values, at any depth
            k_qual = _detect_p_qualifier(k_str) or parent_qualifier
            if _is_p_key(k_str):
                if isinstance(v, dict):
                    pvals.extend(
                        _extract_qualified_p_values(v, parent_qualifier=k_qual)
                    )
                elif isinstance(v, pd.DataFrame):
                    pvals.extend(
                        _extract_qualified_p_values(v, parent_qualifier=k_qual)
                    )
                else:
                    for n in _flatten_numbers(v):
                        if 0.0 <= n <= 1.0:
                            pvals.append((k_qual, float(n)))
            else:
                pvals.extend(_extract_qualified_p_values(v, parent_qualifier=k_qual))
    elif isinstance(val, (list, tuple, set)):
        for item in val:
            pvals.extend(
                _extract_qualified_p_values(item, parent_qualifier=parent_qualifier)
            )
    elif isinstance(val, pd.DataFrame):
        for col in val.columns:
            col_str = str(col)
            col_qual = _detect_p_qualifier(col_str) or parent_qualifier
            if _is_p_key(col_str):
                for n in _flatten_numbers(val[col]):
                    if 0.0 <= n <= 1.0:
                        pvals.append((col_qual, float(n)))
    return pvals


def _flatten_p_values(val: Any) -> list[float]:
    """Recursively extracts numeric p-values from dictionary keys or DataFrame columns."""
    return [pv for _, pv in _extract_qualified_p_values(val)]


_MONTHS_PATTERN = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE_PREFIX_PATTERN = re.compile(
    r"(?:"
    r"\b(?:in|year|years|during|period|from|dated|since|until|between)(?:\s+(?:the\s+)?(?:calendar|fiscal|academic|study)?(?:\s*year)?)?(?:\s+"
    + _MONTHS_PATTERN
    + r")?"
    r"|\b" + _MONTHS_PATTERN + r""
    r"|\b(?:19\d{2}|20\d{2})\s*(?:-|–|/|\b(?:to|through|until|and)\b)"
    r")\s*$",
    re.IGNORECASE,
)

# Common non-data numbers to ignore during traceability check
IGNORED_NUMBERS = {
    0.0,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,  # Single-digit indices/levels
    1.5,
    2.5,
    95.0,
    99.0,
    0.05,
    0.01,
    0.001,  # Standard alpha/confidence level constants
    100.0,  # Standard 100% scale
    2020.0,
    2021.0,
    2022.0,
    2023.0,
    2024.0,
    2025.0,
    2026.0,
    2027.0,  # Years
}


class TextToken(NamedTuple):
    val: float
    raw_str: str
    has_pct: bool
    is_structural: bool
    is_p_floor: bool = False
    p_inequality: str | None = None
    p_qualifier: str | None = None
    has_pct_scale: bool = False


_PCT_SCALE_AFTER_RE = re.compile(
    r"^\s*(?:percentage[\s-]+points?\b|pct\.?\s*points?\b|pp(?:\b(?![.\w])|\.(?=\s*(?:$|[A-Z(\[]))))",
    re.IGNORECASE,
)
_UUID_SPAN_RE = re.compile(
    r"(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"
)
_HASH_SPAN_RE = re.compile(r"(?<![0-9a-fA-F])sha256:[0-9a-fA-F]{6,64}(?![0-9a-fA-F])")
_URI_SCHEME_RE = re.compile(r"^(?:file|https?|ftp)://", re.IGNORECASE)
_PATH_ROOT_RE = re.compile(
    r"^(?:\.\.?/|~/|[A-Za-z]:\\|/(?:Users|home|tmp|var|opt|private|mnt|srv|etc|app|workspace|scratch|brain)(?:/|$))"
    r"|(?:^|[/\\])(?:scratch|live_eval|figures|brain|outputs?|reports?)/"
)
_PATH_EXT_RE = re.compile(
    r"\.(?:html?|docx?|pptx?|pdf|png|svg|jpe?g|tiff?|eps|csv|tsv|json|ya?ml|md|qmd|rmd|py|sh|txt|xlsx?|parquet|log|zip)$",
    re.IGNORECASE,
)
_RUN_DIR_SEG_RE = re.compile(
    r"(?:^|[/\\])run_\d{8}(?:_\d{6})?(?:_[^/\s\\]+)?(?:/|\\|$)"
)


def _is_path_uri_or_uuid_token(
    raw_str: str, window_before: str, window_after: str
) -> bool:
    """Return True when ``raw_str`` sits inside a UUID, URI, or filesystem path."""
    seg_before_m = re.search(r"[^\s()\[\]<>\"'`]*$", window_before)
    seg_after_m = re.match(r"^[^\s()\[\]<>\"'`]*", window_after)
    seg_before = seg_before_m.group(0) if seg_before_m else ""
    seg_after = (seg_after_m.group(0) if seg_after_m else "").rstrip(".,;:")
    tok_span = f"{seg_before}{raw_str}{seg_after}"
    raw_start = len(seg_before)
    raw_end = raw_start + len(raw_str)
    for m in _UUID_SPAN_RE.finditer(tok_span):
        if m.start() <= raw_start and raw_end <= m.end():
            return True
    for m in _HASH_SPAN_RE.finditer(tok_span):
        if m.start() <= raw_start and raw_end <= m.end():
            return True
    tok_clean = tok_span.lstrip("([<\"'`")
    if _URI_SCHEME_RE.match(tok_clean):
        return True
    if "/" in tok_clean or "\\" in tok_clean:
        if (
            _PATH_ROOT_RE.search(tok_clean)
            or _PATH_EXT_RE.search(tok_clean)
            or _RUN_DIR_SEG_RE.search(tok_clean)
        ):
            return True
    return False


_AUTHOR_BEFORE_YEAR = re.compile(
    r"\b[A-Z][a-zA-Z'’\-]+(?:\s+(?:&|and)\s+[A-Z][a-zA-Z'’\-]+)?,?\s*\(?$"
)
# A closing bracket or a next author is a citation boundary on its own. Sentence or list
# punctuation (and a line end) counts only after explicit author context: an opening
# parenthesis, a comma after the surname, or a second author ("Total 1987." stays untraced).
_CITATION_CLOSE_AFTER_YEAR = re.compile(r"^[a-z]?(?:\s*[)\]]|\s+(?:and|&)\s+[A-Z])")
_CITATION_SOFT_AFTER_YEAR = re.compile(r"^[a-z]?\s*(?:[;,.:]|$)")
_AUTHOR_CONTEXT_BEFORE_YEAR = re.compile(
    r"(?:\(|,|(?:&|\band)\s+[A-Z][a-zA-Z'’\-]+)\s*\(?$"
)
_AUTHOR_METHOD_ATTRIB_BEFORE_YEAR = re.compile(
    r"(?:(?:\(|,|(?:&|\band)\s+[A-Z][a-zA-Z'’\-]+)|\b(?:the|a|an|using|via|by|with|per|from|of|after|following|under)\s+[A-Z][a-zA-Z'’\-]+,?\s*\(?)$",
    re.IGNORECASE,
)


def _is_section_number(
    val: float,
    raw_str: str,
    window_before: str,
    window_after: str,
    has_pct: bool = False,
) -> bool:
    if has_pct:
        return False
    if not re.match(r"^\s*(?:#{1,6}\s*)?$", window_before):
        return False
    if re.fullmatch(r"\d{1,2}", raw_str) and 1.0 <= val <= 50.0:
        return bool(re.match(r"^[.)]\s+[A-Z]", window_after))
    if re.fullmatch(r"\d{1,2}\.\d{1,2}", raw_str):
        return bool(re.match(r"^\.?\s+[A-Z]", window_after))
    return False


def _is_structural_context(
    val: float,
    raw_str: str,
    window_before: str,
    window_after: str,
    doc_has_references: bool = False,
    has_pct: bool = False,
) -> bool:
    """Checks whether an unmatched numeric token is an uninformative structural constant.

    The windows provide surrounding same-line context for ``raw_str``.
    Recognized context includes citation markers, exponents, and calendar or
    publication years from 1900 through 2035. ``doc_has_references`` enables
    additional exemptions for author-style bibliography entries numbered 1–100;
    it indicates a reference heading anywhere in the document, not that the
    token itself is in a reference section.
    """
    window = f"{window_before}{raw_str}{window_after}"

    # 1. Confidence interval levels (e.g., 90%, 95%, 99% CI / CIs)
    if val in (90.0, 95.0, 99.0):
        if (
            has_pct
            and re.match(
                r"^\s*(?:[-\w]+\s+){0,2}(?:CIs?|CrIs?|confidence|credible)\b",
                window_after,
                re.IGNORECASE,
            )
        ) or (
            re.match(
                r"^\s*percent\s+(?:[-\w]+\s+){0,2}(?:CIs?|CrIs?|confidence|credible)\b",
                window_after,
                re.IGNORECASE,
            )
            or (
                has_pct
                and (
                    re.search(
                        r"\b(?:CIs?|confidence|credible)\s+(?:level|levels|interval|intervals)\s*(?:of\s+)?$",
                        window_before,
                        re.IGNORECASE,
                    )
                    or (
                        re.search(
                            r"\b(?:CIs?|confidence|credible)\s+(?:level|levels|interval|intervals)\s*\(\s*$",
                            window_before,
                            re.IGNORECASE,
                        )
                        and re.match(r"^\s*\)", window_after)
                    )
                )
            )
        ):
            return True

    # 2. Alpha thresholds and p-value cutoffs (e.g., alpha = 0.05, significance threshold 0.05)
    if val in (0.05, 0.01, 0.001, 0.005, 0.0001):
        has_threshold_kw = bool(
            re.search(
                r"\b(?:alpha|significance\s+(?:level|threshold|cutoff)|threshold|cutoff)\b",
                window,
                re.IGNORECASE,
            )
        )
        is_direct_p_eq = bool(
            re.search(r"\bp\s*(?:-\s*value\s*)?=\s*$", window_before, re.IGNORECASE)
            and not re.search(
                r"\b(?:alpha|significance\s+(?:level|threshold|cutoff)|threshold|cutoff)\b",
                window_before,
                re.IGNORECASE,
            )
        )
        is_p_ineq = bool(
            re.search(
                r"\bp(?=[-_\s(\<>=≤≥])\s*(?:[-_\s]*(?:value|val|\(?for\s+[a-zA-Z_-]+\)?|\(?[a-zA-Z_-]+\)?))?\s*([<>]=?|[≤≥])\s*$",
                window_before,
                re.IGNORECASE,
            )
        )
        is_threshold_def = bool(
            re.search(
                r"\b(?:alpha|significance\s+(?:level|threshold|cutoff)|threshold|cutoff|prespecified(?:\s+(?:level|threshold|cutoff))?|defined\s+as)"
                r"(?:\s*(?:[:=]|\b(?:was|were|is)?\s*(?:set\s+at|defined\s+as|of|at)?\b))?\s*"
                r"(?:two\s?-?(?:sided|tailed)\s*)?\bp(?=[-_\s(\<>=≤≥])\s*(?:[-_\s]*(?:value|val|\(?for\s+[a-zA-Z_-]+\)?|\(?[a-zA-Z_-]+\)?))?\s*([<>]=?|[≤≥])\s*$",
                window_before,
                re.IGNORECASE,
            )
        )
        # "two-sided P < x" is a threshold only when a threshold keyword defines that same
        # inequality ("threshold was two-sided P < 0.05"); a keyword elsewhere in the
        # sentence or in an earlier one never exempts a reported result.
        # The keyword may also follow as the predicate ("two-sided P < .05 was the threshold").
        is_threshold_def = is_threshold_def or bool(
            re.match(
                r"\s*(?:was|is|were)\s+(?:(?:the|our)\s+)?(?:prespecified\s+)?"
                r"(?:alpha|significance\s+(?:level|threshold|cutoff)|threshold|cutoff)\b",
                window_after,
                re.IGNORECASE,
            )
        )
        if (
            has_threshold_kw
            and not is_direct_p_eq
            and (not is_p_ineq or is_threshold_def)
        ):
            return True

    # 3. Calendar & Publication years (1900-2035) when preceded by date or journal/citation context
    if 1900.0 <= val <= 2035.0 and "." not in raw_str:
        if _DATE_PREFIX_PATTERN.search(window_before):
            return True
        if re.search(
            r"(?:\b(?:et\s+al\.?|JAMA|NEJM|Lancet|BMJ|Crit\s+Care|doi|vol\.?)\b|\bpp?\.)",
            window_before,
            re.IGNORECASE,
        ):
            return True

    # 3a. DOI identifiers (e.g., doi:10.1016/S1470-2045(15)00188-6 or https://doi.org/10.1056/NEJMoa123456)
    if (
        re.search(
            r"(?:\bdoi\s*:?\s*|https?://(?:dx\.)?doi\.org/)$",
            window_before,
            re.IGNORECASE,
        )
        and re.match(r"^10\.\d+/\S*", f"{raw_str}{window_after}")
    ) or re.search(
        r"(?:\bdoi\s*:?\s*|https?://(?:dx\.)?doi\.org/)10\.\d+/[^\s,;]*$",
        window_before,
        re.IGNORECASE,
    ):
        return True

    # 3b. Author-year citations without "et al." (Austin (2011), VanderWeele & Ding 2017,
    # (Rubin, 1987)): a capitalised surname right before the year and a citation
    # boundary after it. "Total 1987 patients" and "Total 1987." stay untraced.
    if (
        1900.0 <= val <= 2035.0
        and "." not in raw_str
        and _AUTHOR_BEFORE_YEAR.search(window_before)
        and (
            _CITATION_CLOSE_AFTER_YEAR.match(window_after)
            or (
                bool(
                    re.match(
                        r"^[a-z]?\s+(?:method|test|placement|criteria|criterion|score|formula|correction|rule|rules|equation|model|estimator|approach|algorithm|index|regression|curve)\b",
                        window_after,
                        re.IGNORECASE,
                    )
                )
                and bool(_AUTHOR_METHOD_ATTRIB_BEFORE_YEAR.search(window_before))
            )
            or (
                _CITATION_SOFT_AFTER_YEAR.match(window_after)
                and _AUTHOR_CONTEXT_BEFORE_YEAR.search(window_before)
            )
        )
    ):
        return True

    # 3d. Analysis scale constants: "per 10 years", "per 0.5 mg/dL", "caliper 0.2 SD".
    if re.search(
        r"\b(?:per|caliper(?:\s+(?:of|width))?)\s*$", window_before, re.IGNORECASE
    ):
        return True

    # 3c. Section numbers at the start of a line or Markdown heading (## 4. Results, 7. Discussion,
    # 6.1 Sensitivity Analysis). A count that opens a sentence ("12 patients died") stays untraced.
    if _is_section_number(val, raw_str, window_before, window_after, has_pct=has_pct):
        return True

    # 4. Structural headings and table/figure/step counters (e.g., Table 1, Figure 2, Tier 1, Step 3, v.1)
    is_version = re.search(r"\b(?:Version|v\.)\s*$", window_before, re.IGNORECASE)
    is_counter = re.search(
        r"\b(?:Table|Figure|Fig\.?|Tier|Phase|Stage|Grade|Step|Level|Item|Section)\s*$",
        window_before,
        re.IGNORECASE,
    )
    if is_version:
        return True
    if is_counter and "." not in raw_str:
        return True

    # 5. Fixed percentage scale reference (e.g. "on a 0 to 100% scale", "normalized to 100%")
    if val in (0.0, 100.0) and re.search(
        r"\b(?:scale|normalized|range|total)\b", window, re.IGNORECASE
    ):
        return True

    # 5b. Normal critical values in method statements: a multiplier of an SD/SE ("mean ± 1.96 SD",
    # "1.96 × SE") or a named critical value ("critical value of 1.645"). An observed SD after "±",
    # a result in SD units ("1.96 SDs") and a reported z statistic stay traced.
    if val in (1.645, 1.96, 2.576) and (
        (
            re.search(r"(?:±|\+/-)\s*$", window_before)
            and re.match(
                r"^\s*(?:SDs?|SEs?|SEM|standard\s+(?:deviations?|errors?))\b",
                window_after,
                re.IGNORECASE,
            )
        )
        or re.match(
            r"^\s*[×x*]\s*(?:SDs?|SEs?|SEM|standard\s+(?:deviations?|errors?))\b",
            window_after,
            re.IGNORECASE,
        )
        or re.search(
            r"\bcritical\s+value\s*(?:of\s*)?(?:z\s*)?[=:]?\s*$",
            window_before,
            re.IGNORECASE,
        )
    ):
        return True

    # 6. Mathematical or unit exponents (e.g. R^2, m^2, x^2, cm^2)
    if "." not in raw_str and re.search(r"[a-zA-Z\)]\^$", window_before):
        return True

    # 7. Superscript citations and bibliographic reference markers (e.g., <sup>1</sup>, <sup>12,13</sup>, ^[1], [^1], [1], Ref 1, 1. Author)
    if "." not in raw_str:
        # 7a. Inside HTML superscript tags: <sup>...</sup>
        if "<sup" in window_before and "</sup>" in window_after:
            last_sup_open = window_before.rfind("<sup")
            last_sup_close = window_before.rfind("</sup>")
            if last_sup_open > last_sup_close:
                return True

        # 6b. Footnote / caret citation reference: [^1] or ^[1]
        if re.search(r"\[\^\s*$", window_before) and window_after.startswith("]"):
            return True
        if re.search(r"\^\[(?:[\d\s,]+|[\d\s,]*[-–]\s*)*$", window_before) and re.match(
            r"^(?:[\s,\-–]+\d+)*\s*\](?![a-zA-Z])", window_after
        ):
            return True

        # 6c. Bracketed citation reference: [1], [1, 2], [1-3]
        # Bounded by plausible citation range (1 <= val <= 100) and clean bracket closure
        if (
            1.0 <= val <= 100.0
            and re.search(r"\[(?:[\d\s,]+|[\d\s,]*[-–]\s*)*$", window_before)
            and re.match(
                r"^(?:[\s,\-–]+\d+)*\s*\](?![a-zA-Z])",
                window_after,
            )
        ):
            return True

        # 6d. Reference or citation label: Ref. 1, Reference 1, Citation 2
        if re.search(
            r"\b(?:Ref\.?|Refs\.?|Reference|References|Citation|Citations)\s*#?$",
            window_before,
            re.IGNORECASE,
        ):
            return True

        # 6e. Bibliographic reference list item at start of paragraph/line: "1. Smith J...", "1 Smith J...", "1 O'Neil J...", "[1] McDonald A..."
        # Requires document to have a References/Bibliography section, plausible range (1 <= val <= 100),
        # and author/bibliographic format
        if (
            doc_has_references
            and 1.0 <= val <= 100.0
            and re.match(r"^\s*(?:\[\s*)?$", window_before)
            and re.match(
                r"^\s*(?:\]\s*)?[\.\)]?\s+[A-Z](?:['’]?[a-zA-Z]+)+(?:\s+[A-Z]{1,3}\b|\s*,\s*[A-Z]{1,3}\b|\s+et\s+al)",
                window_after,
            )
        ):
            return True

    # 8. UUIDs, URIs, and filesystem artifact paths (e.g., Antigravity brain UUID paths)
    if _is_path_uri_or_uuid_token(raw_str, window_before, window_after):
        return True

    # 9. Naive 1 - KM complement notation and publication DPI specs (300/600 DPI)
    if (
        val == 1.0
        and "." not in raw_str
        and not has_pct
        and re.match(r"^\s*[-–−]\s*(?:KM\b|[Kk]aplan\b)", window_after)
    ):
        return True

    if (
        val in (300.0, 600.0)
        and "." not in raw_str
        and not has_pct
        and re.match(
            r"^\s*(?:[-/]\s*(?:300|600)\s*)?-?\s*dpi\b",
            window_after,
            re.IGNORECASE,
        )
    ):
        return True

    return False


def _extract_text_tokens(text: str) -> list[TextToken]:
    """Extracts candidate TextToken objects from narrative text.

    Normalizes thousands separators and preserves token order and duplicates.
    Percentages retain their displayed scale (85% yields ``val=85.0`` with
    ``has_pct=True``). Only values strictly between -1e7 and 1e7 are returned,
    with raw numeric strings and flags identifying structural context.
    """
    clean_text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    doc_has_references = bool(
        re.search(
            r"(?:^|\n)\s*(?:#{1,4}\s*)?(?:References|Bibliography)\b",
            text,
            re.IGNORECASE,
        )
    )
    matches = list(
        re.finditer(
            r"(?<!\w)(?<![a-zA-Z]-)(?P<num>(?:[-+]?\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?)(?P<pct>\s*%)?",
            clean_text,
        )
    )
    tokens: list[TextToken] = []
    for m in matches:
        raw_num = m.group("num")
        pct_group = m.group("pct")
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if not (-1e7 < val < 1e7):
            continue

        has_pct = bool(pct_group and pct_group.strip() == "%")
        start = m.start()
        end = m.end()
        window_before = clean_text[max(0, start - 80) : start].split("\n")[-1]
        window_after = clean_text[end : min(len(clean_text), end + 80)].split("\n")[0]

        is_structural = _is_structural_context(
            val,
            raw_num,
            window_before,
            window_after,
            doc_has_references=doc_has_references,
            has_pct=has_pct,
        )
        p_ineq_match = re.search(
            r"(?:((?:[a-zA-Z_-]+(?:\s+(?:ratio\s+)?(?:test|score|statistic))?|[a-zA-Z_-]+))\s*,?\s+)?\bp(?=[-_\s(\<>=≤≥])\s*(?:[-_\s]*(?:value|val|\(?for\s+([a-zA-Z_-]+)\)?|\(?([a-zA-Z_-]+)\)?))?\s*([<>]=?|[≤≥])\s*$",
            window_before,
            re.IGNORECASE,
        )
        p_val = val / 100.0 if has_pct else val
        p_inequality: str | None = None
        p_qualifier: str | None = None
        if 0.0 <= p_val <= 1.0 and not is_structural and p_ineq_match:
            qual_raw = (
                p_ineq_match.group(2) or p_ineq_match.group(3) or p_ineq_match.group(1)
            )
            raw_op = p_ineq_match.group(4)
            p_inequality = (
                "<=" if raw_op == "≤" else (">=" if raw_op == "≥" else raw_op)
            )
            p_qualifier = _detect_p_qualifier(qual_raw) if qual_raw else None

        is_p_floor = bool(p_inequality in ("<", "<="))
        has_pct_scale = has_pct or bool(_PCT_SCALE_AFTER_RE.match(window_after))
        tokens.append(
            TextToken(
                val=val,
                raw_str=raw_num,
                has_pct=has_pct,
                is_structural=is_structural,
                is_p_floor=is_p_floor,
                p_inequality=p_inequality,
                p_qualifier=p_qualifier,
                has_pct_scale=has_pct_scale,
            )
        )
    return tokens


def _extract_text_numbers(text: str) -> list[float]:
    """Extracts candidate float numbers from narrative text."""
    return [token.val for token in _extract_text_tokens(text)]


_DELIMITED_EXPORTS = {".csv": ",", ".tsv": "\t", ".tab": "\t"}


def _read_exported_table(fp: Path) -> tuple[list[str], str]:
    """Header columns and scannable text of an exported data file.

    CSV and TSV are decoded as strict ``utf-8-sig`` (a leading BOM cannot hide a
    ``patient_id`` header) and the header is the first record with a non-blank
    cell; XLSX and Parquet are read through pandas. Undecodable or NUL-bearing
    text (e.g. UTF-16), a malformed CSV record (``csv.Error``), a corrupt archive, or any other format raises
    ``ValueError`` so the caller records the file as unaudited.
    """
    suffix = fp.suffix.lower()
    if suffix in _DELIMITED_EXPORTS:
        # UnicodeDecodeError is a ValueError: invalid bytes are never replaced and passed.
        content = fp.read_bytes().decode("utf-8-sig")
        if "\x00" in content:
            raise ValueError("NUL bytes in text export (not UTF-8; UTF-16?)")
        reader = csv.reader(io.StringIO(content), delimiter=_DELIMITED_EXPORTS[suffix])
        try:
            header = next((row for row in reader if any(c.strip() for c in row)), [])
        except csv.Error as exc:  # not a ValueError: e.g. a field over the size limit
            raise ValueError(f"malformed delimited export ({exc})") from exc
        return [c.strip() for c in header], content
    try:
        if suffix == ".xlsx":
            frames = pd.read_excel(fp, sheet_name=None, dtype=str)
        elif suffix == ".parquet":
            frames = {"": pd.read_parquet(fp)}
        else:
            raise ValueError(
                f"unsupported format '{suffix or fp.name}' (use .csv, .tsv, .xlsx or .parquet)"
            )
    except ImportError as exc:
        raise ValueError(f"no reader for '{suffix}' ({exc})") from exc
    except zipfile.BadZipFile as exc:
        raise ValueError(f"corrupt or truncated '{suffix}' archive ({exc})") from exc
    cols: list[str] = []
    parts: list[str] = []
    for frame in frames.values():
        cols.extend(str(c) for c in frame.columns)
        parts.append(frame.astype(str).to_csv(index=False))
    return cols, "\n".join(parts)


def verify_report_integrity(
    doc: ReportDocument,
    allowed_untraced: set[float] | list[float] | tuple[float, ...] | None = None,
    study_design: str | None = None,
    delivered_text: str | None = None,
    exported_files: Sequence[str | Path] | None = None,
    data: pd.DataFrame | None = None,
    profile: str | ManuscriptProfile | None = None,
    raw_df: pd.DataFrame | None = None,
    crf_outcome_cols: Sequence[str] = (),
    docx_path: str | Path | None = None,
) -> IntegrityReport:
    """
    Audits a ReportDocument and returns an IntegrityReport:
    1. Traces numbers in narrative text against results_dict.
    2. Scans all text and table entries for PHI.
    3. Checks confounding caveats when results_dict keys suggest causal analyses.
    4. Checks for methods and retention keywords.

    Structural constants and values explicitly listed in ``allowed_untraced``
    are exempt from numerical tracing. ``passed`` requires no PHI matches,
    any required confounding caveat, and zero untraced numbers
    (``len(untraced) == 0``). Missing methods or retention keywords only add warnings.

    Numerical matching uses a half-unit tolerance based on claimed precision:
    ``abs(val - kn) <= 0.5 * 10**(-d) + 1e-9`` where ``d`` is the number of
    decimal digits displayed in the narrative text (d=0 for integers).
    For example, P=0.01 passes when true P=0.012 (correct rounding to 2 decimals),
    whereas 0.02 and 0.013 are rejected. Percentage-scale matching against kn*100
    is only permitted when the token explicitly carries a '%' sign.
    The ``allowed_untraced`` whitelist enforces the identical half-unit tolerance.

    ``citations_count`` counts matched citation groups, not unique references;
    bracketed bibliography labels can also count. Citation sources and their
    agreement with the narrative are not verified.

    ``delivered_text`` is text given to the reader outside the rendered document
    (an In-Chat Summary reply); it is audited together with the document, so every
    number in it must trace to ``results_dict`` as well. ``exported_files`` are data
    files written beside the report: a missing file raises, and an identifier column
    (``patient_id``, ``hn``, ``mrn``, ...) or a PHI pattern in one is a PHI violation.
    """
    all_text = doc.extract_all_text()
    if delivered_text:
        all_text = f"{all_text}\n\n{delivered_text}"

    # 1. Zero-PHI Scan
    phi_violations: list[str] = []
    for pattern, label in PHI_PATTERNS:
        matches = pattern.findall(all_text)
        for m in matches:
            phi_violations.append(f"{label}: '{m}'")

    # Data files exported beside the report (ADR 81)
    for path in exported_files or []:
        fp = Path(path)
        if not fp.is_file():
            raise FileNotFoundError(
                f"Exported file not found for integrity audit: {fp}"
            )
        try:
            cols, content = _read_exported_table(fp)
        except ValueError as exc:
            # Fail closed: a file the audit cannot read is never passed unchecked.
            phi_violations.append(
                f"Exported file '{fp.name}' could not be audited: {exc}"
            )
            continue
        for col in scan_identifier_columns(cols):
            phi_violations.append(
                f"Identifier column '{col}' in exported file '{fp.name}'"
            )
        for pattern, label in PHI_PATTERNS:
            for m in pattern.findall(content):
                phi_violations.append(f"{label} in exported file '{fp.name}': '{m}'")

    # Also scan table cells and headers
    for block in doc.blocks:
        if isinstance(block, TableBlock):
            for col in block.df.columns:
                col_str = str(col)
                for pattern, label in PHI_PATTERNS:
                    matches = pattern.findall(col_str)
                    for m in matches:
                        phi_violations.append(
                            f"{label} in Table '{block.caption}' header: '{m}'"
                        )
                for val in block.df[col]:
                    val_str = str(val)
                    for pattern, label in PHI_PATTERNS:
                        matches = pattern.findall(val_str)
                        for m in matches:
                            phi_violations.append(
                                f"{label} in Table '{block.caption}': '{m}'"
                            )

    # 2. Numerical Traceability
    known_numbers = _flatten_numbers(doc.results_dict)
    qualified_p_values = _extract_qualified_p_values(doc.results_dict)
    # Require an actual identified p-value in results_dict to support p-value inequalities
    allowed_list = (
        [float(x) for x in allowed_untraced] if allowed_untraced is not None else []
    )
    text_tokens = _extract_text_tokens(all_text)

    untraced: list[float] = []
    for token in text_tokens:
        tn = token.val
        token_str = token.raw_str
        has_pct = token.has_pct
        is_structural = token.is_structural
        is_p_floor = token.is_p_floor
        p_inequality = getattr(token, "p_inequality", None)
        token_qual = getattr(token, "p_qualifier", None)

        if p_inequality is not None or is_p_floor:
            p_bound = tn / 100.0 if has_pct else tn
            op = p_inequality if p_inequality is not None else "<"

            # Filter candidate p-values to preserve association between claim and its relevant p-value
            if token_qual is not None:
                candidate_pvals = [
                    pv for qual, pv in qualified_p_values if qual == token_qual
                ]
            else:
                candidate_pvals = [
                    pv for qual, pv in qualified_p_values if qual is None
                ]

            if not candidate_pvals:
                matched = False
            elif op == "<":
                matched = any(0.0 <= pv < p_bound for pv in candidate_pvals)
            elif op == "<=":
                matched = any(0.0 <= pv <= p_bound for pv in candidate_pvals)
            elif op == ">":
                matched = any(p_bound < pv <= 1.0 for pv in candidate_pvals)
            elif op == ">=":
                matched = any(p_bound <= pv <= 1.0 for pv in candidate_pvals)
            else:
                matched = False

            if not matched and not is_structural:
                untraced.append(tn)
            continue

        # Determine decimal precision d from raw token string:
        # For scientific notation (e.g. 1.2e-3), derive d from mantissa decimals minus exponent.
        # For standard decimals (e.g. 1.45), d is the count of fractional digits.
        # For integers (e.g. 412), d = 0.
        if re.search(r"[eE]", token_str):
            parts = re.split(r"[eE]", token_str)
            mantissa = parts[0]
            try:
                exp_str = re.split(r"[%]", parts[1])[0]
                exp = int(exp_str)
            except (IndexError, ValueError):
                exp = 0
            mantissa_dec = len(mantissa.split(".")[1]) if "." in mantissa else 0
            d = max(0, mantissa_dec - exp)
        elif "." in token_str:
            dec_part = token_str.split(".")[1]
            d = len(re.split(r"[%]", dec_part)[0])
        else:
            d = 0

        # Half-unit tolerance based on claimed precision: abs(val - kn) <= 0.5 * 10^(-d) + 1e-9.
        # Intended behavior: P=0.01 passes when true P=0.012 (correct 2-decimal rounding),
        # whereas 0.02 and 0.013 are rejected.
        tol = 0.5 * (10.0 ** (-d)) + 1e-9

        matched = False
        for kn in known_numbers:
            # 1. Direct match:
            if abs(tn - kn) <= tol:
                matched = True
                break

            # 2. Percentage scale match: permitted when token carries '%' or percentage-point units (pp / percentage points)
            if has_pct or token.has_pct_scale:
                if abs(tn - kn * 100.0) <= tol:
                    matched = True
                    break

        # 3. Allowed untraced whitelist: uses the exact same half-unit precision tolerance
        if not matched and allowed_list:
            if any(abs(tn - aw) <= tol for aw in allowed_list):
                matched = True

        if not matched:
            if not is_structural:
                untraced.append(tn)

    # 3. Observational Causal Inference & E-value Check
    resolved_design = (
        study_design
        or getattr(doc, "study_design", None)
        or (
            doc.results_dict.get("study_design")
            if isinstance(doc.results_dict, dict)
            else None
        )
    )

    def _normalize_key(k: Any) -> str:
        s = re.sub(r"[\s\-]+", "_", str(k))
        s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
        s = re.sub(r"([a-zA-Z])([0-9])", r"\1_\2", s)
        s = re.sub(r"([0-9])([a-zA-Z])", r"\1_\2", s)
        return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower().strip("_")

    results_keys_normalized = [_normalize_key(k) for k in doc.results_dict]
    results_keys_str = " ".join(results_keys_normalized)
    text_lower = all_text.lower()
    has_causal_key = any(
        k in results_keys_str
        for k in [
            "psm",
            "propensity",
            "love_plot",
            "iptw",
            "average_treatment_effect",
        ]
    ) or any(
        bool(re.search(r"(?:^|_)(?:ate|att|cate)(?:_|$)", k))
        and not re.search(
            r"(?:^|_)(?:n_dropped|dropped_n|dropped_count|count_dropped)(?:_|$)", k
        )
        for k in results_keys_normalized
    )
    has_regression_key = any(
        k in results_keys_str
        for k in [
            "cox",
            "logistic",
            "regression",
            "hazard_ratio",
            "or_table",
            "odds_ratio",
        ]
    )
    text_clean_claims = re.sub(
        r"\b(?:does not|do not|did not|cannot|could not|not|no|without)\s+(?:necessarily\s+)?(?:imply|mean|prove|establish|infer|show|indicate|be|have)?\s*(?:causal\w*|causes?|causation)\b",
        " ",
        text_lower,
    )
    text_clean_claims = re.sub(r"\bnon[- ]?causal\b", " ", text_clean_claims)
    text_clean_claims = re.sub(
        r"\b(?:no|without(?:\s+making)?|makes?\s+no)\s+(?:any\s+)?(?:effect\s+of\s+treatment|treatment[- ]effects?|treatment\s+effects?)\s+claims?(?:\s+(?:are|is|were|was)\s+made)?\b",
        " ",
        text_clean_claims,
    )
    text_clean_claims = re.sub(
        r"\bno\s+claims?\s+(?:of|regarding)\s+(?:effect\s+of\s+treatment|treatment[- ]effects?|treatment\s+effects?)(?:\s+(?:are|is|were|was)\s+made)?\b",
        " ",
        text_clean_claims,
    )
    text_clean_claims = re.sub(
        r"\bno\s+(?:effect\s+of\s+treatment|treatment[- ]effects?|treatment\s+effects?)\s+(?:is|are|was|were)\s+(?:made|claimed)\b",
        " ",
        text_clean_claims,
    )
    # Diagnostic / prediction targets (e.g. etiologic work-up, etiologic stroke subtype) are evaluation targets, not causal claims.
    # Restrict substitution to diagnostic work-up and subtype classification targets; retain etiologic research / risk-factor investigations.
    text_clean_claims = re.sub(
        r"\betiolog(?:ic(?:al)?|y)\s+(?:work[- ]?up|workup|evaluation|testing|tests?|(?:[a-zA-Z_-]+\s+)?subtypes?|classification|categories|category|diagnosis)\b",
        "diagnostic workup",
        text_clean_claims,
    )
    # Model-performance statements (e.g. effect of sample size on model discrimination or prediction interval width)
    # are descriptive of model evaluation, not clinical treatment-effect claims.
    # The negative lookahead prevents consuming clinical claims (such as aspirin on mortality) earlier in the sentence.
    text_clean_claims = re.sub(
        r"\b(?:effect|impact)\s+of\s+"
        r"(?:(?!\b(?:on|mortality|death|morbidity|survival|stroke|infarction|mi\b|bleeding|recurrence|blood\s+pressure|bp\b|glucose|hba1c)\b)[^.;\n])+?\s+on\s+"
        r"(?:model\s+)?(?:discrimination|calibration|performance|accuracy|c[- ]statistic|c[- ]index|auroc|roc|brier|fit|prediction\s+intervals?(?:\s+width)?|interval\s+width)\b",
        " ",
        text_clean_claims,
    )
    # Coordinated model-performance clauses (e.g. "and on model discrimination was negligible")
    text_clean_claims = re.sub(
        r"\b(?:and\s+)?(?:also\s+)?on\s+(?:model\s+)?(?:discrimination|calibration|performance|accuracy|c[- ]statistic|c[- ]index|auroc|roc|brier|fit)\s+(?:was|is|were)\s+[^.;\n]+",
        " ",
        text_clean_claims,
    )
    # Statements about improving model performance (e.g. "aspirin use improves model discrimination")
    text_clean_claims = re.sub(
        r"\b[a-zA-Z_-]+(?:\s+[a-zA-Z_-]+){0,2}\s+(?:(?:does|did|do|is|was|were)\s+not\s+|(?:not|failed\s+to)\s+)?(?:improves?|improved|improving|enhances?|enhanced|enhancing)\s+(?:model\s+)?(?:discrimination|calibration|performance|accuracy|c[- ]statistic|c[- ]index|auroc|roc|brier|fit)\b",
        " ",
        text_clean_claims,
    )

    _clinical_outcomes = (
        r"(?:all-cause\s+)?"
        r"(?:mortality|death|morbidity|survival|outcome|stroke|infarction|mi\b|"
        r"bleeding|recurrence|blood\s+pressure|bp\b|glucose|hba1c)"
    )
    _verbs = (
        r"(?:reduces?|reduced|reducing|increases?|increased|increasing|"
        r"decreases?|decreased|decreasing|lowers?|lowered|lowering|"
        r"prevents?|prevented|preventing|improves?|improved|improving|"
        r"cuts?|cut|cutting|slashes?|slashed|slashing|"
        r"halves?|halved|halving|doubles?|doubled|doubling)"
    )
    _aux = r"(?:(?:does|did|do|is|was|were)\s+not\s+|(?:not|failed\s+to)\s+)?"
    _patient_terms = (
        r"patients?|participants?|subjects?|individuals?|persons?|"
        r"cohort|group|subgroup|population|those|men|women|children|adults?"
    )
    _model_terms = (
        r"model|score|index|statistic|c[- ]statistic|c[- ]index|auroc|roc|brier|fit|"
        r"variable|predictor|covariate|feature|sample|parameter|estimate|ratio|"
        r"coefficient|prevalence|incidence|rate|frequency|proportion"
    )
    _non_interventions = (
        rf"{_patient_terms}|{_model_terms}|with|experiencing|showing|having|exhibiting"
    )
    _model_performance_terms = (
        r"model|discrimination|calibration|performance|accuracy|c[- ]statistic|"
        r"c[- ]index|auroc|roc|brier|fit|prediction\s+intervals?|interval\s+width|"
        r"loss|residuals?|overfitting|concordance|sample\s+size|predicted\s+probability"
    )
    _prepositions = r"from|by|to|with|in|at|for|on|during|between|into|through|over|under|after|before"

    has_causal_claims = (
        bool(
            re.search(
                r"\b(?:causal|causes?|causation|treatment[- ]effects?|treatment\s+effects?|effect of|impact of|etiolog\w*)\b",
                text_clean_claims,
            )
        )
        or bool(
            re.search(
                rf"\b(?!(?:{_non_interventions})\b)([a-zA-Z_-]+(?:\s+[a-zA-Z_-]+)?)\s+{_aux}{_verbs}\s+"
                rf"(?:(?:the|a|an)\s+)?(?:(?:risk|rate|incidence|odds|hazard|probability)\s+of\s+)?"
                rf"(?!(?:{_model_performance_terms}|{_prepositions})\b)[a-zA-Z0-9_-]+",
                text_clean_claims,
            )
        )
        or bool(
            re.search(
                rf"\b(?!(?:{_non_interventions})\b)([a-zA-Z_-]+(?:\s+[a-zA-Z_-]+)?)\s+"
                rf"(?:(?:has|had|have|shows?|showed|demonstrates?|demonstrated)\s+)?"
                rf"no\s+(?:statistically\s+significant\s+)?(?:treatment\s+)?effect\s+on\s+"
                rf"(?:(?:the|a|an)\s+)?(?:(?:risk|rate|incidence|odds|hazard|probability)\s+of\s+)?"
                rf"(?!(?:{_model_performance_terms}|{_prepositions})\b)[a-zA-Z0-9_-]+",
                text_clean_claims,
            )
        )
        or bool(
            re.search(
                r"\bno\s+treatment[- ]effect\s+(?:on\s+[^.;\n]+?\s+)?(?:was|is|were)\s+observed\b",
                text_clean_claims,
            )
        )
    )
    clean_design = (
        re.sub(r"[\s\/\-\u2010-\u2015\u2212]+", "_", str(resolved_design).lower())
        if resolved_design
        else ""
    )
    # Explicit observational keywords in clean_design
    # Negated observational labels (e.g. "non_observational", "nonobservational") do not trigger confounding caveats.
    # Distinguish matched randomized trials from observational matching.
    # Token-bounded true randomization test excludes quasi/pseudo/unrandomized/not-randomized/Mendelian-randomization designs and avoids matching "rct" in words like "infarction".
    is_negated_observational = bool(
        re.search(r"(?:^|_)non_?observational(?:_|$)", clean_design)
    )
    is_true_randomized = bool(
        clean_design
        and (
            bool(re.search(r"(?:^|_)rct(?:_|$)", clean_design))
            or bool(
                re.search(
                    r"(?:^|_)(?:randomi[zs]ed|randomi[zs]ation)(?:_|$)",
                    clean_design,
                )
            )
        )
        and not bool(
            re.search(
                r"(?:^|_)(?:quasi|pseudo|un|non|not)_?(?:randomi|rct)",
                clean_design,
            )
        )
        and not bool(re.search(r"mendelian_?randomi", clean_design))
    )
    is_matched_observational = bool(
        ("matched" in clean_design or "matching" in clean_design)
        and not is_true_randomized
    )
    is_pre_experimental = bool(
        clean_design
        and not is_true_randomized
        and bool(
            re.search(
                r"(?:^|_)pre_?experiment(?:al)?(?:$|(?!_(?:period|phase|stage|epoch|interval|baseline|measure|data|time|washout|run_in)(?:_|$))(?:_[a-z0-9]+)*?_(?:study|design|trial|evaluation|investigation|research)(?:_|$))",
                clean_design,
            )
        )
    )
    has_explicit_observational = bool(
        clean_design
        and (
            ("observational" in clean_design and not is_negated_observational)
            or is_matched_observational
            or is_pre_experimental
            or any(
                obs in clean_design
                for obs in [
                    "cohort",
                    "case_control",
                    "cross_sectional",
                    "case_referent",
                    "non_randomized",
                    "nonrandomized",
                    "non_randomised",
                    "nonrandomised",
                    "not_randomi",
                    "notrandomi",
                    "quasi_randomi",
                    "quasirandomi",
                    "pseudo_randomi",
                    "pseudorandomi",
                    "un_randomi",
                    "unrandomi",
                    "quasi_rct",
                    "quasirct",
                    "quasi_experimental",
                    "quasiexperimental",
                    "quasi_experiment",
                    "quasiexperiment",
                    "non_experimental",
                    "nonexperimental",
                    "natural_experiment",
                    "single_arm",
                    "target_trial",
                    "trial_emulation",
                    "emulated_trial",
                    "mendelian_randomi",
                    "mendelianrandomi",
                ]
            )
        )
    )

    # Type 2 study archetype matching:
    # Exclude disease entities (e.g. "type 2 diabetes", "type 2 MI") and diagnostic accuracy / evaluation targets
    # from the Type 2 etiologic effect path, preserving genuine Type 2 etiologic studies.
    is_type_2_archetype = bool(
        clean_design
        and "type_2" in clean_design
        and not bool(
            re.search(
                r"(?:^|_)type_2_(?:diabetes|dm|diabetic|myocardial|mi|bipolar)(?:_|$)",
                clean_design,
            )
        )
    )
    is_type_2_etiologic = bool(
        is_type_2_archetype
        and any(et in clean_design for et in ["etiologic", "etiological", "etiology"])
        and not any(
            diag in clean_design
            for diag in [
                "diagnostic_accuracy",
                "diagnostic_performance",
                "diagnostic_evaluation",
                "diagnostic_study",
                "diagnostic_test",
            ]
        )
    )

    # Diagnostic target / workup exemption:
    # Explicit observational keywords take precedence over the exemption (e.g. "non-randomized diagnostic test").
    # Type 2 etiology workups consistently require confounding caveats.
    is_etiologic_diagnostic_target = bool(
        clean_design
        and (
            any(term in clean_design for term in ["work_up", "workup"])
            or any(
                diag in clean_design
                for diag in [
                    "diagnostic_accuracy",
                    "diagnostic_performance",
                    "diagnostic_evaluation",
                    "diagnostic_study",
                    "diagnostic_test",
                ]
            )
        )
        and not has_explicit_observational
        and not is_type_2_etiologic
    )

    # Etiologic prediction targets (e.g. "prediction model for etiologic stroke subtype")
    # predict an etiologic category/subtype rather than evaluating etiologic effects.
    # Restrict to designs predicting an etiologic category or subtype; do not exempt
    # etiologic studies merely because they mention predictive risk factors.
    is_etiologic_prediction_target = bool(
        clean_design
        and any(et in clean_design for et in ["etiologic", "etiological", "etiology"])
        and any(
            pred in clean_design
            for pred in [
                "prediction",
                "predictive",
                "prognostic",
                "risk_model",
                "risk_prediction",
                "tripod",
            ]
        )
        and any(
            target in clean_design
            for target in [
                "subtype",
                "subtypes",
                "classification",
                "category",
                "categories",
                "diagnosis",
            ]
        )
        and not has_explicit_observational
    )

    has_observational_keyword = bool(
        clean_design
        and (
            is_type_2_etiologic
            or (
                any(
                    et in clean_design
                    for et in ["etiologic", "etiological", "etiology"]
                )
                and not is_etiologic_diagnostic_target
                and not is_etiologic_prediction_target
            )
            or has_explicit_observational
        )
    )
    is_trial = bool(
        clean_design
        and (
            is_true_randomized
            or any(t in clean_design for t in ["trial", "experiment"])
        )
        and not has_observational_keyword
    )
    is_observational = bool(
        clean_design
        and has_observational_keyword
        and not is_trial
        and not is_etiologic_diagnostic_target
    )
    is_confirmed_prediction = bool(
        clean_design
        and any(
            pred_type in clean_design
            for pred_type in [
                "prediction",
                "predictive",
                "prognostic",
                "diagnostic",
                "validation",
                "tripod",
                "risk_model",
                "risk_prediction",
                "risk_score",
                "work_up",
                "workup",
            ]
        )
        and not (
            "risk_score" in clean_design
            and any(m in clean_design for m in ["match", "matched", "matching"])
        )
    ) or (
        not clean_design
        and bool(
            re.search(
                r"\b(?:clinical\s+risk\s+prediction\s+model|prediction\s+model|tripod(?:\s+guidelines|\s+statement)?)\b",
                text_lower,
            )
        )
    )
    is_non_causal_prediction = (
        is_confirmed_prediction and not has_causal_claims and not is_observational
    )
    is_non_causal_meta_or_agreement = (
        bool(
            clean_design
            and (
                any(
                    term in clean_design
                    for term in [
                        "meta_analysis",
                        "metaanalysis",
                        "agreement",
                        "reliability",
                        "bland_altman",
                    ]
                )
                or re.search(r"(?:^|_)icc(?:_|$)", clean_design)
            )
        )
        and not is_observational
        and not has_causal_key
        and not has_causal_claims
    )

    is_causal = (
        is_observational
        or has_causal_key
        or (
            has_regression_key
            and not is_non_causal_prediction
            and not is_non_causal_meta_or_agreement
        )
        or has_causal_claims
    )

    has_causal_caveat = True
    warnings: list[str] = []
    if is_causal:
        has_caveat = any(
            phrase in text_lower
            for phrase in [
                "unmeasured confounding",
                "e-value",
                "residual confounding",
                "confound",
                "causal inference assumption",
            ]
        )
        if not has_caveat:
            has_causal_caveat = False
            warnings.append(
                "Observational/PSM analysis detected without explicit discussion of unmeasured confounding or E-values."
            )

    # 4. Methods & Retention Check
    text_lower = all_text.lower()
    has_methods = any(
        w in text_lower
        for w in ["method", "statistical analysis", "protocol", "package", "version"]
    )
    has_retention_flow = any(
        w in text_lower
        for w in [
            "cohort",
            "retention",
            "flow",
            "strobe",
            "consort",
            "inclusion",
            "exclusion",
            "eligible",
        ]
    )

    if not has_methods:
        warnings.append(
            "Document lacks a dedicated Methods or Statistical Analysis section."
        )
    if not has_retention_flow:
        warnings.append(
            "Document lacks cohort retention / inclusion-exclusion flow details."
        )

    # 5. Citation Count
    citation_matches = re.findall(
        r"<sup[^>]*>.*?</sup>|\[\^\d+\]|\^\[\d+(?:[,\-–]\s*\d+)*\]|\[(?:100|\d{1,2})(?:\s*[,\-–]\s*(?:100|\d{1,2}))*\]|\b(?:Ref\.?|Citation)\s*#?\d+",
        all_text,
        re.IGNORECASE,
    )
    citations_count = len(citation_matches)

    # 6. Provenance (RunManifest & AnalysisLineage)
    manifest = getattr(doc, "manifest", None)
    lineage = getattr(doc, "lineage", None)
    has_manifest = manifest is not None
    lineage_violations: list[str] = []
    if manifest is None:
        warnings.append(
            "Document has no RunManifest attached (reproducibility provenance unrecorded)."
        )
    elif data is not None:
        actual_hash = hash_dataframe(data)
        if actual_hash != manifest.data_sha256:
            lineage_violations.append(
                f"RunManifest data_sha256 hash mismatch: manifest={manifest.data_sha256[:12]}, data={actual_hash[:12]}."
            )

    if lineage is not None:
        lineage_violations.extend(lineage.violations())
        for node in lineage.nodes:
            if node.role == "primary" and node.status != "answered":
                lineage_violations.append(
                    f"Primary node '{node.node_id}' is provisional (not answered)."
                )
            scan_fields = [node.question, node.headline or ""]
            for dk, dv in node.plan_delta.items():
                scan_fields.append(f"{dk}={dv}")
            for field_text in scan_fields:
                if not field_text:
                    continue
                for pattern, label in PHI_PATTERNS:
                    for m in pattern.findall(field_text):
                        phi_violations.append(
                            f"{label} in lineage node '{node.node_id}': '{m}'"
                        )

    polish_violations: list[str] = []
    if profile is not None:
        polish_report = audit_manuscript_polish(
            doc,
            profile=profile,
            raw_df=raw_df,
            crf_outcome_cols=crf_outcome_cols,
            docx_path=docx_path,
        )
        polish_violations = polish_report.violations
        warnings.extend(polish_report.warnings)

    passed = (
        (len(phi_violations) == 0)
        and has_causal_caveat
        and (len(untraced) == 0)
        and (len(lineage_violations) == 0)
        and (len(polish_violations) == 0)
    )

    remediation_hints: list[str] = []
    if polish_violations:
        remediation_hints.append(
            "Manuscript polish violation detected. Remediation: Resolve placeholders, abstract word limits/bilingual numeric drift, software naming, count caps, and DOCX font sizes."
        )
    if phi_violations:
        remediation_hints.append(
            "PHI detected. Remediation: Strip or mask patient identifiers (HN, Thai ID, phone, patient names) before publishing."
        )
    if lineage_violations:
        remediation_hints.append(
            "Provenance or lineage violation detected. Remediation: Rebuild RunManifest from the current data, resolve any provisional primary node, and keep sensitivity deltas non-empty off a non-exploratory parent."
        )
    if untraced:
        remediation_hints.append(
            "Untraced numbers detected. Remediation: Ensure narrative numbers match values in results_dict within half-unit precision tolerance "
            "(|val - known| <= 0.5 * 10^(-d) + 1e-9, where d is the count of displayed fractional decimal digits, d=0 for integers). "
            "Percentage-scale matching (kn * 100) applies only when the narrative token includes an explicit '%' sign. "
            "P-value inequality expressions (e.g. P < 0.05, P ≤ 0.05, P > 0.05, P ≥ 0.05) must satisfy recorded p-values."
        )
    if not has_causal_caveat:
        remediation_hints.append(
            "Observational analysis lacks causal/unmeasured confounding caveat. Remediation: Add VanderWeele E-value or unmeasured confounding caveat."
        )
    if not has_methods:
        remediation_hints.append(
            "Lacks Methods section. Remediation: Include a dedicated Methods section in the ReportDocument."
        )
    if not has_retention_flow:
        remediation_hints.append(
            "Lacks cohort retention flow. Remediation: Include participant retention flow (initial -> excluded -> analyzed) in the report."
        )

    return IntegrityReport(
        passed=passed,
        untraced_numbers=untraced,
        phi_violations=phi_violations,
        warnings=warnings,
        has_methods=has_methods,
        has_retention_flow=has_retention_flow,
        has_causal_caveat=has_causal_caveat,
        citations_count=citations_count,
        agent_remediation=remediation_hints,
        has_manifest=has_manifest,
        lineage_violations=lineage_violations,
        polish_violations=polish_violations,
    )
