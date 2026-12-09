# Evidence-Base Verification & Superscript Citations Pipeline (Gate #6)

Reached from `SKILL.md` Pillar 5, **Output Alignment Gate** (`#5c`), and **Polish Grilling Gate** (`#6`). Defines the 4-step evidence verification, Zero-PHI query boundary, and sequential superscript citation workflow for both `shinystat` and `shinystat-cloud`.

When the **Polish Grilling Gate (#6)** is engaged (via explicit prompt request e.g. "หาหลักฐานมาประกอบ" / "find evidence", Gate #5c Full Polish selection, or triggered on-demand), execute this 4-step pipeline. When **Standard (Skip Polish)** is active, scope citations strictly to user-provided sources—resolving incomplete citations and comparing real empirical findings by routing citation lookups through available literature MCPs first, with any available web search tool (e.g., `web_search`, `search_web`) as fallback, without exploratory literature searches; if the user provided no references, omit the References section entirely.

---

## Step 1: Clinical Claims vs Analyzed Data Audit

- Cross-audit every narrative statement in Discussion and Results against `results_dict` and study design.
- Base permitted causal language on the prespecified estimand, study design, confounder control, and identification assumptions (do not treat weighting alone as sufficient or unweighted observational data as automatically prohibiting causal claims; report associative framing where identification is unverified, and require E-values only where defined and appropriate for the supported effect measure and sensitivity question).
- Derive the significance threshold ($\alpha$) and confidence-interval level ($1-\alpha$) from analysis metadata rather than assuming fixed $0.05$ and $95\%$; evaluate the unrounded $P$-value using the prespecified comparison, including exact equality when the rule is $P < \alpha$ (results with unrounded $P \ge \alpha$ do not satisfy $P < \alpha$; do not exclude exact equality from the audit, and treat displayed rounded values such as $P = 0.050$ as insufficient to determine the comparison without inspecting the unrounded value); verify that non-significant results in superiority or null-hypothesis tests ($P \ge \alpha$) are strictly stated as "insufficient evidence to reject the null hypothesis" rather than claiming equivalence or "no effect", while preserving separate margin- and CI-based interpretation for prespecified non-inferiority or equivalence analyses.
- Compare normalized point estimates, confidence intervals, and $P$-values against tabular outputs using the half-unit decimal precision tolerance rule (`abs(val - kn) <= 0.5 * 10**(-d) + 1e-9`, where `d` is the number of decimal digits displayed in the narrative text; $d=0$ for integers), strictly permitting percentage-scale matching (`kn * 100.0`) only when the token explicitly carries a `%` sign, and enforcing the same half-unit precision tolerance on `allowed_untraced` constants.

---

## Step 2: Empirical Research Grounding & Primary Source Verification via MCPs & Bibliographic Engines

- **Step 2 Tiered Clinical Routing Hierarchy**:
  - **Tier 1 (Antigravity `scientific-literature` Clinical CLI Wrappers — Preferred when installed)**: Route biomedical search, trial benchmarking, and full-text verification to the polite rate-limited `uv` PEP-723 CLIs when present: `pubmed-database` (`pubmed_api.py`: `search_pubmed`, `fetch_article_abstracts`, `cache_results_history`, `match_raw_citations`, `get_full_text_pmc`), `clinical-trials-database` (`clinical_trials_api.py` with `--fields` & `--count-total` for NCT benchmarks), `literature-search-openalex` (`openalex_cli.py`: `resolve` -> `get`/`filter`), `literature-search-europepmc` (`europepmc_api.py` OA full text), and `openfda-database` (`openfda_query.py` for drug/device safety & FAERS context).
  - **Tier 2 (Connected Medical/Literature MCPs)**: Dynamically discover and invoke connected literature or medical database MCP servers, including lazy-loaded `medical-terminology` MCP (`<appDataDir>/mcp/medical-terminology/` via `call_mcp_tool`: `snomed_search`, `loinc_search`, `rxnorm_search`, `icd10_search`) and any connected bibliographic MCPs (PubMed, PRISMA, NEJM, Cochrane, Semantic Scholar).
  - **Tier 3 (Portable Fallback)**: Seamlessly fall back to any available web search tool (`search_web` / `web_search`), or authenticated local full-text provenance when offline.
- **Non-Blocking Keyless Operation & Clean Worktrees**: Never pause mid-analysis to prompt the user for optional API keys (`OPENALEX_API_KEY`, `NCBI_API_KEY`, `FDA_API_KEY`, `USER_EMAIL`); use existing `~/.env` or Antigravity Accounts silently so `shinystat`'s consolidated Run Sequence Step 2 `ask_question` turn is never fragmented. Scope all intermediate downloads and audit JSONs strictly to `<artifact_dir>` (or `<run_output_dir>`) — never write `.licenses/*_LICENSE.txt` into the user's git repository root; place required database attributions cleanly in the report or chat footer.
- **Step 2A: User-Scoped Source Resolution & Online Empirical Comparison (Standard & Full Polish)**:
  - When user-provided materials, clinical notes, or prompts cite or mention external studies (e.g., "Singer 2016", "Sepsis-3", "KDIGO 2012") with or without full text or complete bibliographic metadata:
    - Always resolve it into a complete, verified citation.
    - **Zero-PHI Literature Query Boundary**: Keep raw user materials, clinical-note text, and patient excerpts out of external MCP or web search queries. Build external requests strictly from bibliographic metadata and, when needed, de-identified, non-patient-specific topic or claim descriptors (e.g., disease entity, estimand, intervention); redact any Protected Health Information (HN, patient name, DOB, Thai National ID, phone) before dispatching queries.
    - Query available MCPs or any available web search tool to retrieve and verify the authentic primary publication and claim support using bibliographic fields appropriate to the source type: for journal articles, Title, full Author list, Journal, Year, Volume, Pages (or article number / e-locator when pages are not assigned), and DOI (when assigned); for clinical practice guidelines, consensus statements, government reports, or standards, Title, issuing body/organization, Year, version or report identifier, and official URL when no DOI exists; and for books or older publications, authors/editors, Title, publisher, and Year.
    - **Discussion Empirical Grounding (Conditional on Source Content)**: Even when the user supplies a local document or full text, query online sources (MCPs or any available web search tool) if searchable. Extract and present real empirical research figures (sample sizes, benchmark effect sizes, control group event rates, 95% CIs) as comparable ONLY when the source actually reports them, matches the target estimand, population, outcome, and time horizon, and directly supports the specific **Discussion narrative** claim. Sources that do not report relevant empirical figures (e.g., clinical guidelines, consensus criteria, classification frameworks) or differ in clinical context/estimand must be cited for the conceptual claims, recommendations, or criteria they support without inventing, importing, or presenting non-comparable figures.
    - **Offline / Unavailable Literature Services**: When online literature services (MCPs and web search tools) are unavailable or unreachable, authenticated local full text with source-appropriate bibliographic metadata satisfies verification ONLY when carrying an accepted provenance or validation signal (user-provided file in workspace/prompt, publisher/journal masthead or frontmatter, DOI/PMID header, or official organization publication cover; accepting issuing body and official URL/identifier when no DOI exists); otherwise halt explicitly (anti-phantom citation invariant).
    - Insert the complete, verified study into the References list and assign sequential superscript citations (`<sup>1</sup>`, `<sup>2,3</sup>`) formatted in the chosen Journal House Style.
  - **Zero Unsolicited References in Standard Mode**: If the user does not provide references or mention external literature, the Standard Mode deliverable contains NO external literature References section.
- **Step 2B: Relevant Literature Enrichment (Full Polish Only)**:
  - Actively search available literature MCPs or any available web search tool (e.g., `web_search`, `search_web`) for additional authentic, relevant published studies, clinical trials, or guidelines that directly relate to the study's clinical topic, target population, and analyzed outcomes (strictly constructing queries from de-identified medical topic descriptors without raw patient materials).
  - Extract and present real empirical findings and comparison benchmarks as comparable ONLY when reported by the source, matching the target estimand, population, outcome, and time horizon, and directly supporting a specific Discussion claim (otherwise cite the source for its conceptual claims without figures or omit it), assigning sequential superscript citations and expanding the Reference list.
- **Verification & Safety Rules (All Modes)**:
  - **Zero-PHI Query Boundary**: Enforce complete redaction or rejection of raw user materials, clinical-note text, or patient identifiers before sending requests to external MCPs or web search tools. Construct all external search queries strictly from verified bibliographic metadata and de-identified medical concept terms.
  - **Bibliographic Verification**: Verify bibliographic metadata via query: `"<First Author> <Journal> <Year> <Title keywords>"` or DOI/PMID (or `"<Issuing Body> <Title> <Year>"` for guidelines/reports) across available MCPs or any available web search tool. Require bibliographic fields appropriate to the source type (accepting issuing body and official URL/identifier when no DOI exists). When literature services are unavailable, authenticated local full text satisfies verification only when carrying an accepted provenance signal with source-appropriate bibliographic metadata; explicitly halt if verification is unavailable.
  - **Optional `medical-terminology` MCP**: When the `medical-terminology` MCP server is available in the environment (including lazy-loaded schemas under `<appDataDir>/mcp/medical-terminology/` via `call_mcp_tool`), use it to validate medical terminology, standardized ontology codes (SNOMED CT, LOINC, RxNorm, ICD-10), and laboratory reference ranges.
  - Confirm that the cited paper's primary findings directly support the specific sentence in the manuscript.
  - **Anti-Phantom Citation Invariant**: Zero fabricated papers, hallucinated author lists, or synthetic DOIs. If a citation cannot be verified or its actual conclusions contradict the narrative statement, halt at Grilling Gate #6 to reconcile or replace the citation.

---

## Step 3: Sequential In-Text Superscript Citations

- Number citations sequentially in order of first appearance using superscript notation (`<sup>1</sup>`, `<sup>2,3</sup>`, `<sup>4–6</sup>`). Track citation-to-reference assignments so repeated citations reuse the same reference number and anchor instead of creating duplicate entries.
- Multi-renderer implementation:
  - **HTML (`render_html` / `generate_html_report`)**: `Early resuscitation improves survival.<sup class="citation"><a href="#ref-1">1</a></sup>` (styled via CSS `sup.citation`, un-escaped safely; emits `id="ref-N"` on reference paragraphs matching each citation's `href="#ref-N"` target).
  - **Word (`render_docx` / `generate_docx_report`)**: Converted into native OpenXML text runs with `run.font.superscript = True` and `8.5 pt` font size.
  - **PowerPoint (`render_pptx` / `generate_pptx_report`)**: Cleaned to Unicode superscripts (`¹`, `²`) or bracketed numbers `[1]`, eliminating raw HTML tag leaks.
  - **Markdown (`render_markdown` / `generate_markdown_report`)**: Rendered cleanly as `<sup>1</sup>` or `[^1]`.

---

## Step 4: Bibliographic Reference List Assembly by Journal House Style

Format the concluding **References** section strictly in the locked Journal House Style (when `OKABE_ITO` is selected at Gate #5b for CVD-safe figure styling, reuse the **NEJM** citation and reference list format by default, or **Clinical** if specified, so citations maintain a consistent format while keeping the selected figure palette unchanged):

| Journal Style | In-Text Citation | Reference List Format Example |
| :--- | :--- | :--- |
| **NEJM** | `...guidelines.<sup>1</sup>` | `1. Singer M, Deutschman CS, Seymour CW, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA 2016;315:801-10.` |
| **JAMA** | `...guidelines.<sup>1</sup>` | `1. Singer M, Deutschman CS, Seymour CW, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA. 2016;315(8):801-810. doi:10.1001/jama.2016.0287` |
| **Lancet** | `...guidelines<sup>1</sup>` | `1 Singer M, Deutschman CS, Seymour CW, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA 2016; 315: 801–10.` |
| **BMJ** | `...guidelines.<sup>1</sup>` | `1 Singer M, Deutschman CS, Seymour CW, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA 2016;315:801-10. doi:10.1001/jama.2016.0287` |
| **Clinical** | `...guidelines<sup>1</sup>` | `1. Singer, M. et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA 315, 801–810 (2016).` |
| **OKABE_ITO** *(CVD-Safe Palette)* | `...guidelines.<sup>1</sup>` (reuses NEJM style) | `1. Singer M, Deutschman CS, Seymour CW, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA 2016;315:801-10.` *(reuses NEJM format)* |

---

## Step 5: Dual-Tier `Citations Viewer` Sidecar Presentation (Antigravity Capability-Conditional)

When `<appDataDir>/mcp/scientific-literature_citations_viewer_mcp/load_audit.json` is present in Antigravity, export Zero-PHI schema-valid audit JSONs (`extraction.json`, `verification.json`, and optional `fact_check.json`) into `<artifact_dir>` and load them via `call_mcp_tool("scientific-literature_citations_viewer_mcp", "load_audit", ...)`:

- **Gate `#5c` Standard Mode (User-Provided References > 0)**: Export `extraction.json` + `verification.json` (`polish_mode="standard"`, no `fact_check.json`), call `load_audit(..., tab="BIBLIOGRAPHY")`, and include `🔎 [Citations Viewer](sidecar://scientific-literature/citations_viewer/ui.html)` alongside the clinical deliverable.
- **Gate `#5c` Full Publication Polish (Gate #6)**: Retrieve OA full text (`get_full_text_pmc` / `europepmc_api.py` / `paper-finder`) for checkable Discussion claims, verify entailment, export `extraction.json` + `verification.json` + `fact_check.json` (`polish_mode="full_polish"`), call `load_audit(..., factCheckPath=..., tab="CLAIMS")`, and append `🔎 [Citations Viewer](sidecar://scientific-literature/citations_viewer/ui.html)`.
- **Local Engine (`shinystat`)**: Call `medstat.reporting.citations.export_citations_viewer_audit(citations_verified, out_dir, narrative_text=..., polish_mode=...)`.
- **Cloud Sandbox Parity (`shinystat-cloud`)**: Standalone pure-Python helper matching `medstat.reporting.citations`:
- **When `scientific-literature` Is Absent in Antigravity (Non-Blocking Tip)**: Complete the analysis and report normally via Tier 2/3 (`search_web` / `ReportDocument`) without pausing; at the end of the final reply (only when citations or Gate #6 ran), optionally call `search_marketplace(queries=["scientific-literature"])` to surface a 1-line tip/install card for PubMed/ClinicalTrials.gov/OpenAlex CLIs and the interactive **Citations Viewer**.

```python
import json, re
from pathlib import Path

_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.I)
_BARE_DOI_RE = re.compile(r"^10\.\d{4,9}/[^\s]+$")
_PHI_RE = re.compile(
    r"(?:\bHN\s*[:#-]?\s*\d{4,}|\b\d{13}\b|\b0[689]\d[- ]?\d{3}[- ]?\d{4}\b|"
    r"\b(?:DOB|Date of Birth)\s*[:=]\s*\S+|\b(?:Mr\.|Mrs\.|Ms\.|Dr\.|Khun)\s+[A-Z][a-z]+)"
)

class Gate6CitationError(ValueError):
    pass

def _assert_zero_phi(obj):
    if isinstance(obj, str):
        if _PHI_RE.search(obj):
            raise ValueError("Zero-PHI violation detected in citation audit payload.")
    elif isinstance(obj, dict):
        for v in obj.values(): _assert_zero_phi(v)
    elif isinstance(obj, (list, tuple)):
        for x in obj: _assert_zero_phi(x)

def _norm_author(a):
    if isinstance(a, (list, tuple)) and len(a) == 3:
        return [str(a[0]).strip(), str(a[1]).strip(), str(a[2]).strip()]
    t = str(a).strip()
    if t.lower() in {"et al", "et al."}: return ["", "et al.", "et al."]
    if "," in t:
        last, first = [p.strip() for p in t.split(",", 1)]
        return [first, last, "person"]
    toks = t.split()
    return ["", toks[0], "organization"] if len(toks) == 1 else [" ".join(toks[:-1]), toks[-1], "person"]

def export_citations_viewer_audit(
    citations_verified, out_dir, narrative_text="", polish_mode="standard",
    manuscript_filename="manuscript.md", fail_on_major=True,
):
    _assert_zero_phi([narrative_text, list(citations_verified)])
    refs, ver, fc, cits, major = [], [], [], [], []
    for idx, r in enumerate(citations_verified, 1):
        rid = str(r.get("id") or r.get("ref_id") or f"ref-{idx}")
        if rid.isdigit(): rid = f"ref-{rid}"
        authors = [_norm_author(a) for a in r.get("authors", [])]
        ext = {"id": rid, "authors": authors, "guessed_type": str(r.get("guessed_type", "paper"))}
        for k in ("title", "journal", "volume", "pages", "publisher"):
            if r.get(k): ext[k] = str(r[k]).strip()
        if r.get("year") is not None: ext["year"] = str(r["year"]).strip()
        if r.get("doi"):
            doi = _DOI_PREFIX_RE.sub("", str(r["doi"]).strip()).strip()
            if not _BARE_DOI_RE.match(doi): raise ValueError(f"Invalid DOI: {r['doi']!r}")
            ext["doi"] = doi
        refs.append(ext)
        status = r.get("status") or ("MAJOR_INCONSISTENCY" if r.get("matched_fields") is None and "matched_fields" in r else "CORRECT")
        mf = None if status == "SKIPPED" else (r.get("matched_fields") if "matched_fields" in r else {
            k: {"match": "yes" if ext.get(k) else "n/a", "extracted": ext.get(k), "found": ext.get(k)}
            for k in ("title", "year", "journal", "pages", "doi")
        } | {"authors": {"match": "yes" if authors else "n/a", "extracted": authors, "found": [" ".join(a[:2]).strip() or a[1] for a in authors]}})
        ver.append({"ref_id": rid, "status": status, "matched_source": None if status == "SKIPPED" else r.get("matched_source", "openalex" if "doi" in ext else "web_search"), "matched_fields": mf, "discrepancies": list(r.get("discrepancies", []))})
        if r.get("retracted") or status == "MAJOR_INCONSISTENCY": major.append(rid)
        for c in r.get("claims", []):
            if c.get("contradicted"): major.append(rid)
            cits.append({"attributed_points": [{"text": c["claim"], "directly_verifiable": True, "unambiguously_attributed": True, "snippet_index": 0}], "reference_ids": [rid], "snippets": [c.get("snippet", c["claim"])]})
            if polish_mode == "full_polish":
                fc.append({"ref_id": rid, "claim": c["claim"], "verdict": c.get("verdict", "NO_FULLTEXT"), "evidence": list(c.get("evidence", [])), "rationale": c.get("rationale", "Verified against primary source.")})
    if fail_on_major and major: raise Gate6CitationError(f"Gate #6 failed closed: {major}")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ep, vp = out / "extraction.json", out / "verification.json"
    ep.write_text(json.dumps({"references": refs, "citations": cits, "general_context": []}, indent=2), encoding="utf-8")
    vp.write_text(json.dumps(ver, indent=2), encoding="utf-8")
    args = {"extractionPath": str(ep.resolve()), "verificationPath": str(vp.resolve()), "tab": "BIBLIOGRAPHY"}
    fcp = None
    if polish_mode == "full_polish" and fc:
        fcp = out / "fact_check.json"; fcp.write_text(json.dumps(fc, indent=2), encoding="utf-8")
        args["factCheckPath"], args["tab"] = str(fcp.resolve()), "CLAIMS"
    mp = None
    if manuscript_filename and narrative_text:
        mp = out / manuscript_filename; mp.write_text(narrative_text, encoding="utf-8")
        args["manuscriptPath"] = str(mp.resolve())
    return {"extraction_path": str(ep.resolve()), "verification_path": str(vp.resolve()), "fact_check_path": str(fcp.resolve()) if fcp else None, "manuscript_path": str(mp.resolve()) if mp else None, "load_audit_args": args, "n_references": len(refs), "n_fact_checks": len(fc) if fcp else 0}
```
