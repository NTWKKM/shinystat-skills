"""
src/medstat/reporting/renderers/__init__.py: Exposes multi-format document renderers.
"""

from medstat.reporting.renderers.docx import render_docx
from medstat.reporting.renderers.html import render_html
from medstat.reporting.renderers.markdown import render_markdown
from medstat.reporting.renderers.pagination_qa import (
    PaginationAuditResult,
    PaginationIssue,
    audit_docx_pagination,
    audit_docx_xml_structure,
    auto_tighten_docx_pagination,
)
from medstat.reporting.renderers.pdf import render_pdf
from medstat.reporting.renderers.pptx import render_pptx

__all__ = [
    "render_markdown",
    "render_html",
    "render_docx",
    "render_pptx",
    "render_pdf",
    "PaginationIssue",
    "PaginationAuditResult",
    "audit_docx_xml_structure",
    "audit_docx_pagination",
    "auto_tighten_docx_pagination",
]
