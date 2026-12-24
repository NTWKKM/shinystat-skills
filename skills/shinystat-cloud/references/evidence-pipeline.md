# Evidence-Base Search, Verification, Extraction & Superscript Citations Pipeline (Gate #6 & Universal Literature Routing)

Reached from `SKILL.md` (Pillars 2, 3, 5; **Output Alignment Gate `#5c`**; **Polish Grilling Gate `#6`**), `decision-heuristics.md §2.J–§2.K`, and `subagent-protocol.md`. Defines the universal end-to-end protocol for **every** `shinystat` and `shinystat-cloud` task involving literature **searching**, **citation/claim verification**, **reference data extraction**, or **external referencing** (Discussion benchmarks, Methods/Guideline citations, Sample-Size priors, Biomarker cutpoints, Meta-Analysis/PRISMA, and Manuscript Audits).

- **Universal Literature Routing (All Pillars)**: Whenever any workflow searches literature, audits/verifies references, extracts numbers/benchmarks from papers, or cites external studies, route **all-in** through the complete Antigravity `scientific-literature` plugin suite (CLIs, `citation-checker`, `paper-finder`, `paper-processing`, `/dataset-curator`, and both MCP sidecar viewers) when installed, falling back seamlessly to connected MCPs or `search_web`/authenticated local provenance when absent.
- **Gate `#5c` / `#6` Scoping Preserved**: When **Polish Grilling Gate (#6)** is active (explicit prompt request e.g. "หาหลักฐานมาประกอบ" / "find evidence", Gate `#5c` Full Polish selection, or on-demand literature/reference work), execute the full pipeline (Steps 1–5 including Step 2B exploratory search and claim entailment). When **Standard (Skip Polish)** is active, scope citations strictly to user-provided sources via Step 2A without unsolicited exploratory literature searches; if the user provided no references and requested no literature search/curation, omit the References section entirely.

---

## Step 1: Clinical Claims vs Analyzed Data Audit

- Cross-audit every narrative statement in Discussion and Results against `results_dict` and study design.
- Base permitted causal language on the prespecified estimand, study design, confounder control, and identification assumptions (do not treat weighting alone as sufficient or unweighted observational data as automatically prohibiting causal claims; report associative framing where identification is unverified, and require E-values only where defined and appropriate for the supported effect measure and sensitivity question).
- Derive the significance threshold ($\alpha$) and confidence-interval level ($1-\alpha$) from analysis metadata rather than assuming fixed $0.05$ and $95\%$; evaluate the unrounded $P$-value using the prespecified comparison, including exact equality when the rule is $P < \alpha$ (results with unrounded $P \ge \alpha$ do not satisfy $P < \alpha$; do not exclude exact equality from the audit, and treat displayed rounded values such as $P = 0.050$ as insufficient to determine the comparison without inspecting the unrounded value); verify that non-significant results in superiority or null-hypothesis tests ($P \ge \alpha$) are strictly stated as "insufficient evidence to reject the null hypothesis" rather than claiming equivalence or "no effect", while preserving separate margin- and CI-based interpretation for prespecified non-inferiority or equivalence analyses.
- Compare normalized point estimates, confidence intervals, and $P$-values against tabular outputs using the half-unit decimal precision tolerance rule (`abs(val - kn) <= 0.5 * 10**(-d) + 1e-9`, where `d` is the number of decimal digits displayed in the narrative text; $d=0$ for integers), strictly permitting percentage-scale matching (`kn * 100.0`) only when the token explicitly carries a `%` sign, and enforcing the same half-unit precision tolerance on `allowed_untraced` constants.

---

## Step 2: Empirical Research Grounding, Automated Verification & Full-Text Extraction via `scientific-literature` Suite

- **Step 2 Tiered Clinical & Scientific Routing Hierarchy**:
  - **Tier 1 (Antigravity `scientific-literature` Full Plugin Suite — Preferred & Mandatory First Route when installed)**: Route **all four** literature operations — **Search**, **Verify**, **Extract**, and **Reference** — through the plugin's polite rate-limited `uv` PEP-723 CLIs and MCP sidecars (run one `citation-checker` `uv run` command at a time; never replace PEP-723 scripts with ad-hoc `curl`/`wget` or raw `python3`):
    1. **Search & Discovery (Literature, Trials, Safety, Preprints & Ontologies)**:
       - `literature-search-openalex` (`openalex_cli.py`: `resolve` → `get`/`filter`) — **prefer first when `OPENALEX_API_KEY` is set** for broad cross-disciplinary search, DOIs, citation counts, and OpenAlex IDs that feed `paper-finder`.
       - `pubmed-database` (`pubmed_api.py`: `search_pubmed`, `fetch_article_abstracts`, `cache_results_history`, `match_raw_citations`, `get_full_text_pmc`) for MEDLINE/PubMed clinical studies and PMC full text.
       - `clinical-trials-database` (`clinical_trials_api.py` with `--fields` & `--count-total`) for ClinicalTrials.gov NCT registry benchmarks, eligibility criteria, and trial status.
       - `literature-search-europepmc` (`europepmc_api.py`) for open-access full-text XML/PDFs and citation networks.
       - `openfda-database` (`openfda_query.py`) for FDA adverse events (FAERS), drug labels, recalls, 510(k) device clearances, and regulatory safety context.
       - `literature-search-biorxiv` (`search_by_dates.py --server medrxiv|biorxiv`, `search_by_doi.py`) for recent clinical/biomedical preprints (use narrow 1–4 week windows with a category filter to prevent timeouts).
       - `literature-search-arxiv` (`search_arxiv.py`, `download_paper.py`, `download_paper_source.py`) for biostatistics, ML/AI prediction modeling, and methodological preprints.
       - **Entity & Ontology Normalization**: `map-ncbi-taxonomy` (`fetch_ontology.py`, `filter_ontology.py`) for species/pathogens and `map-uberon` (`fetch_ontology.py`, `filter_ontology.py`) for anatomical/cell-type terms.
    2. **Automated Reference & Claim Verification (`citation-checker` + `citation-check-viewer`)**:
       - For manuscript or reference-list auditing (Standard bibliography checks or Full Polish claim fact-checking), save the Zero-PHI manuscript text as `<artifact_dir>/manuscript.md` (or use the source PDF — never synthesize a PDF from pasted text) and run `citation-checker`:
         - `uv run <CITATION_CHECKER_DIR>/scripts/check_existence.py --input_file <INPUT_PATH> --output_dir <artifact_dir>` (CrossRef/OpenAlex metadata verification + schema validation).
         - Run targeted web search **only** for references listed on `check_existence.py`'s `Needs web search` line, then re-validate via `uv run <CITATION_CHECKER_DIR>/scripts/validate_output.py <artifact_dir>/verification.json references/verification.schema.json`.
         - When checkable attributed claims exist in `extraction.json` (Full Polish / Gate #6), bulk-fetch OA full-text PDFs via `paper-finder` (`get_papers.py`) and run `check_claims_against_fulltext_pdf.py` to produce `fact_check.json` (skip PDF download & entailment when zero checkable claims exist).
       - Present results via `citation-check-viewer` (`scientific-literature_citations_viewer_mcp: load_audit` + `get_state`; Step 5).
    3. **Structured Reference Data & Empirical Benchmark Extraction (`/dataset-curator` + `paper-finder` + `paper-processing` + `dataset_viewer`)**:
       - Whenever extracting empirical benchmark numbers (control event rates, effect sizes, 95% CIs, sample sizes, cutpoints, trial arm tables, or meta-analysis inputs) from cited papers, PDFs, or supplements — **across any Pillar, not only Meta-Analysis** — delegate to [literature-curation.md](literature-curation.md): download full text & supplements via `paper-finder` (`get_papers.py`), decompose via `paper-processing` (`process_paper.py`), curate with mandatory dual verbatim + normalized `provenance` and `verify_provenance.py` via `/dataset-curator`, and display in `scientific-literature_dataset_viewer` MCP.
       - Enforce **NO EXTRACTION WITHOUT LOCAL FILES** and **No Abstract-Only Extraction** whenever full text is retrievable; never fabricate or pull ungrounded empirical figures from model memory.
  - **Tier 2 (Connected Medical/Literature MCPs)**: Dynamically discover and invoke connected literature or medical database MCP servers, including lazy-loaded `medical-terminology` MCP (`<appDataDir>/mcp/medical-terminology/` via `call_mcp_tool`: `snomed_search`, `loinc_search`, `rxnorm_search`, `icd10_search`, `umls_search`, `umls_cross_map`) and any connected bibliographic MCPs (PubMed, PRISMA, NEJM, Cochrane, Semantic Scholar).
  - **Tier 3 (Portable Fallback)**: When `scientific-literature` is absent or offline, seamlessly fall back to any available web search tool (`search_web` / `web_search`), or authenticated local full-text provenance when offline.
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
  - **Primary-Source Unwrapping Rule**: Trace quantitative statistics (percentages, OR/HR/RR, AUC) quoted inside narrative or literature review articles back to the original empirical cohort study before citing. Secondary reviews may support conceptual framing only unless marked as a formal systematic meta-analysis.
  - **Verbatim Published-Title Lock**: For non-English journals with official published English titles (e.g., ThaiJO/TCI), copy the exact published English title from CrossRef/ThaiJO — never back-translate the local-language title.
  - **Abstract-Only Prior Disclosure**: Whenever a conference `[abstract]` or supplement prior is cited (e.g., sample-size calculation or Discussion benchmark) and full text is unavailable, explicitly disclose `"abstract"` / `"บทคัดย่อ"` and the prior's sample size (`n=...`) in the citing sentence.
  - **Royal Gazette (`ราชกิจจานุเบกษา`) Completeness**: Require Volume (`เล่ม`), Part/Section (`ตอน`), and Page (`หน้า`) for every legal or government gazette citation.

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
| **THAI_BOARD_A4 / TCEP_THAI_2569** *(Manuscript Profile)* | `...guidelines.<sup>1</sup>` (Vancouver, 16 pt superscript) | `1. Singer M, Deutschman CS, Seymour CW, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA 2016;315:801-10.` *(omit issue numbers; abbreviated page ranges; ≤ 30 refs)* |

---

## Step 5: Dual-Tier `Citations Viewer` & `Curated Dataset Viewer` Sidecar Presentation (Antigravity Capability-Conditional)

When `<appDataDir>/mcp/scientific-literature_citations_viewer_mcp/load_audit.json` is present in Antigravity, export Zero-PHI schema-valid audit JSONs (`extraction.json`, `verification.json`, and optional `fact_check.json`) into `<artifact_dir>` (or produce them directly via `citation-checker`) and load them via `call_mcp_tool("scientific-literature_citations_viewer_mcp", "load_audit", ...)`:

- **MCP Path Convention (`load_audit`)**: Pass **bare filenames** (`"extraction.json"`, `"verification.json"`, `"fact_check.json"`, `"manuscript.md"`) for files stored directly in `<artifact_dir>`, or **workspace-relative POSIX paths** containing `/` (e.g. `"reports/run_1/extraction.json"`) for files stored in the workspace. Pass `referencesPaths` only for non-PDF (`.md`/`.txt`) reference files (`<ref_id>.pdf` in `<artifact_dir>` is resolved automatically). Call `get_state` before answering user questions about the viewer's current tab or reviewed marks.
- **Gate `#5c` Standard Mode (User-Provided References > 0)**: Export `extraction.json` + `verification.json` (`polish_mode="standard"`, no `fact_check.json`), call `load_audit(..., tab="BIBLIOGRAPHY")`, and include `🔎 [Citations Viewer](sidecar://scientific-literature/citations_viewer/ui.html)` alongside the clinical deliverable.
- **Gate `#5c` Full Publication Polish (Gate #6)**: Retrieve OA full text (`paper-finder` `get_papers.py` / `get_full_text_pmc` / `europepmc_api.py`) for checkable Discussion claims, verify entailment (`check_claims_against_fulltext_pdf.py` or `medstat.reporting.citations`), export `extraction.json` + `verification.json` + `fact_check.json` (`polish_mode="full_polish"`), call `load_audit(..., factCheckPath=..., tab="CLAIMS")`, and append `🔎 [Citations Viewer](sidecar://scientific-literature/citations_viewer/ui.html)`.
- **Structured Empirical Benchmarks Extracted from Papers**: Whenever Step 2 also curates multi-study or benchmark numeric tables via `/dataset-curator`, open/update `scientific-literature_dataset_viewer` MCP (per [literature-curation.md §5](literature-curation.md)) and include `[Curated Dataset Viewer](sidecar://scientific-literature/curated_dataset_viewer/ui.html)` alongside the Citations Viewer link.
- **Local Engine (`shinystat`)**: Call `medstat.reporting.citations.export_citations_viewer_audit(citations_verified, out_dir, narrative_text=..., polish_mode=...)` (normalize `load_audit_args` to bare filenames when `out_dir == <artifact_dir>`, or workspace-relative paths when under workspace).
- **Cloud Sandbox Parity (`shinystat-cloud`)**: Standalone pure-Python helper matching `medstat.reporting.citations`:
- **When `scientific-literature` Is Absent in Antigravity (Non-Blocking Tip)**: Complete the analysis and report normally via Tier 2/3 (`search_web` / `ReportDocument`) without pausing; at the end of the final reply (only when citations, literature extraction, or Gate #6 ran), optionally call `search_marketplace(queries=["scientific-literature"])` to surface a 1-line tip/install card for PubMed/ClinicalTrials.gov/OpenAlex/bioRxiv/arXiv CLIs, `/dataset-curator`, and the interactive **Citations Viewer** / **Curated Dataset Viewer**.

```python
import json, re
from pathlib import Path

_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.I)
_BARE_DOI_RE = re.compile(r"^10\.\d{4,9}/[^\s]+$")
_PHI_PATTERNS = [
    re.compile(r"\b(?:HN|hn|H\.N\.)\s*[:#/-]?\s*\d{2,}(?:[-/]\d{2,})+\b|\b(?:HN|hn|H\.N\.)\s*[:#/-]?\s*\d{4,}\b"),
    re.compile(r"(?<![\d.])\d{13}(?!\d|\.\d*[1-9])|(?<!\d)(?!\d{13})\d{1}[-\s]?\d{4}[-\s]?\d{5}[-\s]?\d{2}[-\s]?\d{1}(?!\d)"),
    re.compile(r"\b(?:0[689]\d{1}[-\s]?\d{3}[-\s]?\d{4}|0[2-57]\d{1}[-\s]?\d{3}[-\s]?\d{3})\b"),
    re.compile(r"\b(?:Mr\.?|Mrs\.?|Ms\.?|Dr\.?|Khun)\s+[A-Za-zก-๙]{2,}(?!\w)"),
    re.compile(r"(?:(?<![ก-๙])(?:นาย(?!กรัฐมนตรี|จ้าง(?![ก-๙]))|นาง(?!พยาบาล)|นพ(?:\.|(?=\s))|พญ(?:\.|(?=\s))|ดร(?:\.|(?=\s)))|(?<=ผู้ป่วย)(?:นาย(?!กรัฐมนตรี)|นาง(?!พยาบาล))|(?<=คนไข้)(?:นาย(?!กรัฐมนตรี)|นาง(?!พยาบาล))|(?<=ชื่อ)(?:นาย(?!กรัฐมนตรี)|นาง(?!พยาบาล))|(?:ผู้ป่วย|คนไข้|ชื่อ(?:ผู้ป่วย|คนไข้)?)(?:[^\S\r\n]+|[^\S\r\n]*[:#-][^\S\r\n]*)(?:นาย(?!กรัฐมนตรี)|นาง(?!พยาบาล))|นางสาว|ด\.ช\.|ด\.ญ\.)\s*[A-Za-zก-๙]{2,}"),
    re.compile(r"\b(?:DOB|Date of Birth|วันเกิด)\s*[:#=-]?\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}\b", re.I),
]
_CITATION_ANCHOR_RE = re.compile(
    r"<sup\b[^>]*>(?:\s*<a\b[^>]*>)?\s*([\d,\s\-–—]+?)\s*(?:</a>\s*)?</sup>|\[\^?(\d+(?:\s*[,;\-–—]\s*\d+)*)\]"
)
_SENTENCE_SPLIT_RE = re.compile(
    r"([.!?]" + r"(?:[ \t]*(?:<sup\b[^>]*>(?:\s*<a\b[^>]*>)?\s*[\d,\s\-–—]+?\s*(?:</a>\s*)?</sup>|\[\^?\d+(?:\s*[,;\-–—]\s*\d+)*\]))*)[ \t]+|\n+"
)
_CONTRADICTED_VERDICTS = {"CONTRADICTED", "NOT_SUPPORTED", "REFUTED"}

class Gate6CitationError(ValueError):
    pass

def _assert_zero_phi(obj):
    if isinstance(obj, str):
        if any(p.search(obj) for p in _PHI_PATTERNS):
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

def _text_match(ext_v, found_v):
    if not ext_v or not found_v: return "n/a"
    a, b = re.sub(r"\s+", " ", str(ext_v).strip().lower()), re.sub(r"\s+", " ", str(found_v).strip().lower())
    if a == b: return "yes"
    return "partial" if (a in b or b in a) else "no"

def _authors_match(ext_a, found_a):
    if not ext_a or not found_a: return "n/a"
    lasts = [a[1].strip().lower() for a in ext_a if len(a) == 3 and a[2] != "et al." and a[1].strip()]
    fl = " ".join(str(x).lower() for x in found_a)
    hits = sum(1 for l in lasts if l in fl)
    return "n/a" if not lasts else ("yes" if hits == len(lasts) else ("partial" if hits > 0 else "no"))

def _build_mf(r, ext):
    if "matched_fields" in r: return r["matched_fields"]
    found = r.get("found") if isinstance(r.get("found"), dict) else None
    if not found: return None
    fa = found.get("authors")
    fa_disp = None if fa is None else [(" ".join(a[:2]).strip() or a[1]) if isinstance(a, (list, tuple)) else str(a) for a in fa]
    mf = {k: {"match": _text_match(ext.get(k), found.get(k)), "extracted": ext.get(k), "found": str(found[k]) if found.get(k) is not None else None} for k in ("title", "year", "journal", "pages", "doi")}
    mf["authors"] = {"match": _authors_match(ext["authors"], fa_disp), "extracted": ext["authors"], "found": fa_disp}
    return mf

def _calc_status(mf, src, explicit):
    if explicit == "SKIPPED": return "SKIPPED", None
    if explicit == "MAJOR_INCONSISTENCY": return "MAJOR_INCONSISTENCY", mf
    if mf is None: return "MAJOR_INCONSISTENCY", None
    m = {k: mf[k]["match"] for k in ("title", "authors", "year", "journal", "pages", "doi")}
    if m["title"] == "no" or m["authors"] == "no" or (m["title"] == "n/a" and (m["authors"] in ("no", "n/a") or m["year"] in ("no", "n/a"))):
        return "MAJOR_INCONSISTENCY", mf
    if m["title"] == "partial" or m["authors"] == "partial" or any(m[k] in ("partial", "no") for k in ("year", "journal", "pages", "doi")):
        return "MINOR_INCONSISTENCY", mf
    if m["title"] == "yes" and m["authors"] == "n/a" and m["year"] == "n/a" and m["doi"] == "n/a":
        return "MAJOR_INCONSISTENCY", mf
    if src in ("openalex", "crossref", "arxiv") and m["title"] == "n/a" and not (m["authors"] == "yes" and m["year"] == "yes"):
        return "MAJOR_INCONSISTENCY", mf
    return ("MINOR_INCONSISTENCY" if explicit == "MINOR_INCONSISTENCY" else "CORRECT"), mf

def _normalize_wrapped_lines(text):
    lf = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    return re.sub(r"(?<!\n)\n(?!\n|[ \t]*(?:[-*+•]|\d+[.)]|#)\s)", " ", lf)

def _extract_narrative(text, known_ids):
    cits, unres = [], []
    if not text.strip(): return cits, unres
    for sent in _SENTENCE_SPLIT_RE.sub(lambda m: f"{m.group(1) or ''}\x1f", _normalize_wrapped_lines(text)).split("\x1f"):
        s = sent.strip()
        if not s: continue
        rids, seen_u = [], set()
        for m in _CITATION_ANCHOR_RE.finditer(s):
            for part in re.split(r"[,;]+", m.group(1) or m.group(2) or ""):
                tok = part.strip()
                rm = re.match(r"^(\d+)\s*[-–—]\s*(\d+)$", tok)
                if rm:
                    s_n, e_n = int(rm.group(1)), int(rm.group(2))
                    if s_n <= e_n and (e_n - s_n) <= 50:
                        nums = list(range(s_n, e_n + 1))
                    else:
                        rid_bad = f"ref-{tok}"
                        if rid_bad not in seen_u: seen_u.add(rid_bad); unres.append({"ref_id": rid_bad, "snippet": s})
                        nums = []
                else:
                    nums = [int(tok)] if tok.isdigit() else []
                for n in nums:
                    rid = f"ref-{n}"
                    if rid in known_ids:
                        if rid not in rids: rids.append(rid)
                    elif rid not in seen_u:
                        seen_u.add(rid); unres.append({"ref_id": rid, "snippet": s})
        if rids:
            clean = re.sub(r"\s{2,}", " ", re.sub(r"<[^>]+>", "", _CITATION_ANCHOR_RE.sub("", s))).strip()
            if clean:
                cits.append({"attributed_points": [{"text": clean, "directly_verifiable": True, "unambiguously_attributed": len(rids) == 1, "snippet_index": 0}], "reference_ids": rids, "snippets": [s]})
    return cits, unres

def _viewer_path(p: Path) -> str:
    res = p.resolve()
    try:
        rel = res.relative_to(Path.cwd().resolve()).as_posix()
        return rel if "/" in rel else f"./{rel}"
    except ValueError:
        return res.name

def export_citations_viewer_audit(
    citations_verified, out_dir, narrative_text="", polish_mode="standard",
    manuscript_filename="manuscript.md", fail_on_major=True,
):
    items = list(citations_verified)
    _assert_zero_phi([narrative_text, items])
    refs, ver, fc, explicit_cits, major = [], [], [], [], []
    for idx, r in enumerate(items, 1):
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
        mf_raw = _build_mf(r, ext)
        src = r.get("matched_source")
        status, mf = _calc_status(mf_raw, src, r.get("status"))
        if src is None and status != "SKIPPED" and mf is not None:
            src = "openalex" if "doi" in ext else "web_search"
        ver.append({"ref_id": rid, "status": status, "matched_source": None if status == "SKIPPED" else src, "matched_fields": mf, "discrepancies": list(r.get("discrepancies", []))})
        if r.get("retracted") or status == "MAJOR_INCONSISTENCY": major.append(rid)
        for c in r.get("claims", []):
            v_up = str(c.get("verdict", "NO_FULLTEXT")).strip().upper()
            is_contra = bool(c.get("contradicted")) or v_up in _CONTRADICTED_VERDICTS
            if is_contra: major.append(rid)
            explicit_cits.append({"attributed_points": [{"text": c["claim"], "directly_verifiable": True, "unambiguously_attributed": True, "snippet_index": 0}], "reference_ids": [rid], "snippets": [c.get("snippet", c["claim"])]})
            if polish_mode == "full_polish":
                rat = str(c.get("rationale", "Verified against primary source."))
                if is_contra and not rat.upper().startswith("[CONTRADICTED]"): rat = f"[CONTRADICTED] {rat}"
                fc.append({"ref_id": rid, "claim": c["claim"], "verdict": "INCONCLUSIVE" if is_contra else c.get("verdict", "NO_FULLTEXT"), "evidence": list(c.get("evidence", [])), "rationale": rat})
    narr_cits, unres = _extract_narrative(narrative_text, {r["id"] for r in refs})
    major.extend(u["ref_id"] for u in unres)
    if fail_on_major and major: raise Gate6CitationError(f"Gate #6 failed closed: {major}")
    if polish_mode == "full_polish" and (narr_cits or unres):
        covered = {(e["ref_id"], e["claim"]) for e in fc}
        for cit in narr_cits:
            ct = cit["attributed_points"][0]["text"]
            for rid in cit["reference_ids"]:
                if (rid, ct) not in covered:
                    fc.append({"ref_id": rid, "claim": ct, "verdict": "NO_FULLTEXT", "evidence": [], "rationale": "Claim extracted from narrative; full-text entailment not yet attached."})
        for u in unres:
            fc.append({"ref_id": u["ref_id"], "claim": u["snippet"], "verdict": "NO_FULLTEXT", "evidence": [], "rationale": "Unresolved narrative citation not present in bibliography."})
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ep, vp, fcf = out / "extraction.json", out / "verification.json", out / "fact_check.json"
    ep.write_text(json.dumps({"references": refs, "citations": narr_cits + explicit_cits, "general_context": []}, indent=2), encoding="utf-8")
    vp.write_text(json.dumps(ver, indent=2), encoding="utf-8")
    args = {"extractionPath": _viewer_path(ep), "verificationPath": _viewer_path(vp), "tab": "BIBLIOGRAPHY"}
    fcp = None
    if polish_mode == "full_polish" and fc:
        fcp = fcf; fcp.write_text(json.dumps(fc, indent=2), encoding="utf-8")
        args["factCheckPath"], args["tab"] = _viewer_path(fcp), "CLAIMS"
    elif fcf.exists():
        fcf.unlink()
    mp = None
    if manuscript_filename and narrative_text:
        mp = out / manuscript_filename; mp.write_text(narrative_text, encoding="utf-8")
        args["manuscriptPath"] = _viewer_path(mp)
    return {"extraction_path": str(ep.resolve()), "verification_path": str(vp.resolve()), "fact_check_path": str(fcp.resolve()) if fcp else None, "manuscript_path": str(mp.resolve()) if mp else None, "load_audit_args": args, "n_references": len(refs), "n_fact_checks": len(fc) if fcp else 0, "n_unresolved_citations": len(unres)}


def audit_citations_for_profile(citations_verified, narrative_text="", profile=None, reference_lines=()):
    """Standalone parity helper matching ``medstat.reporting.citations.audit_citations_for_profile``."""
    omit_issue = str(profile or "").strip().upper() in {"THAI_BOARD_A4", "TCEP_THAI_2569"}
    prof_name = str(profile or "ICMJE_LETTER").strip().upper() or "ICMJE_LETTER"
    violations, warnings = [], []
    issue_re = re.compile(r"\b(?:19|20)\d{2}\s*;\s*\d+\s*\([^)]+\)\s*:")
    gaz_re = re.compile(r"Royal\s+Gazette|ราชกิจจานุเบกษา", re.I)
    vol_re, part_re, page_re = re.compile(r"เล่ม\s*\d+|\bVol(?:ume)?\.?\s*\d+", re.I), re.compile(r"ตอน|\bPart\b|\bSect(?:ion)?\.?", re.I), re.compile(r"หน้า\s*\d+|\bp\.?\s*\d+|:\s*\d+", re.I)
    rev_re = re.compile(r"\b(?:narrative|literature|scoping|systematic)\s+review\b", re.I)
    quant_re = re.compile(r"\d+(?:\.\d+)?\s*%|\b(?:OR|aOR|HR|aHR|RR|aRR|AUC|AUROC|CI)\s*[=:]?\s*\d", re.I)
    abs_re = re.compile(r"\[abstract\]|\bSuppl(?:ement)?\b", re.I)
    abs_disc_re = re.compile(r"\babstract\b|บทคัดย่อ", re.I)
    n_disc_re = re.compile(r"\b[nN]\s*=\s*\d+|\d+\s*(?:ราย|patients|subjects|participants)")
    ref_sents = {}
    _norm_txt = _normalize_wrapped_lines(narrative_text)
    _seg = _SENTENCE_SPLIT_RE.sub(lambda m: f"{m.group(1) or ''}\x1f", _norm_txt)
    for chunk in _seg.split("\x1f"):
        sent = chunk.strip()
        if not sent: continue
        for m in _CITATION_ANCHOR_RE.finditer(sent):
            expr = m.group(1) if m.group(1) is not None else m.group(2)
            for part in re.split(r"[,;]+", expr):
                tok = part.strip()
                if not tok: continue
                rm = re.fullmatch(r"(\d+)\s*[-–—]\s*(\d+)", tok)
                if rm:
                    a, b = int(rm.group(1)), int(rm.group(2))
                    if a <= b and (b - a) <= 50:
                        for num in range(a, b + 1): ref_sents.setdefault(f"ref-{num}", []).append(sent)
                elif tok.isdigit():
                    ref_sents.setdefault(f"ref-{int(tok)}", []).append(sent)
    for i, r in enumerate(citations_verified, 1):
        rid = str(r.get("id") or r.get("ref_id") or f"ref-{i}").strip()
        if rid.isdigit(): rid = f"ref-{int(rid)}"
        title, journal, vol, raw = str(r.get("title", "") or ""), str(r.get("journal", "") or ""), str(r.get("volume", "") or ""), str(r.get("raw_reference", "") or "")
        comb = " ".join(p for p in (title, journal, vol, raw) if p)
        pub_t = str(r.get("publication_type", "") or "").strip().lower()
        if (pub_t in {"review", "narrative_review", "literature_review", "scoping_review", "systematic_review"} or rev_re.search(title)) and not r.get("primary_meta_analysis", False):
            if any(quant_re.search(s) for s in ref_sents.get(rid, [])):
                warnings.append(f"{rid}: Secondary review cited for a quantitative point estimate. Unwrap primary cohort study.")
        if abs_re.search(comb) and ref_sents.get(rid):
            miss_disc = set()
            for s in ref_sents[rid]:
                if not abs_disc_re.search(s): miss_disc.add("abstract/บทคัดย่อ disclosure")
                if not n_disc_re.search(s): miss_disc.add("sample size (n=...)")
            if miss_disc:
                ordered = [lbl for lbl in ("abstract/บทคัดย่อ disclosure", "sample size (n=...)") if lbl in miss_disc]
                warnings.append(f"{rid}: Conference abstract prior missing {' and '.join(ordered)} in the citing narrative sentence.")
        if omit_issue:
            for m in issue_re.finditer(raw):
                violations.append(f"{rid}: Vancouver issue number '{m.group(0)}' violates {prof_name}.")
            if "(" in vol and ")" in vol:
                violations.append(f"{rid}: Volume field '{vol}' contains an issue number, violating {prof_name}.")
        if gaz_re.search(comb):
            miss = [lbl for rx, lbl in ((vol_re, "Volume (เล่ม)"), (part_re, "Part/Section (ตอน)"), (page_re, "Page (หน้า)")) if not rx.search(comb)]
            if miss: violations.append(f"{rid}: Incomplete Royal Gazette metadata — missing {', '.join(miss)}.")
    for idx, line in enumerate(reference_lines, 1):
        if not line or not line.strip(): continue
        if omit_issue:
            for m in issue_re.finditer(line):
                violations.append(f"Reference line {idx}: Vancouver issue number '{m.group(0)}' violates {prof_name}.")
        if gaz_re.search(line):
            miss = [lbl for rx, lbl in ((vol_re, "Volume (เล่ม)"), (part_re, "Part/Section (ตอน)"), (page_re, "Page (หน้า)")) if not rx.search(line)]
            if miss: violations.append(f"Reference line {idx}: Incomplete Royal Gazette metadata — missing {', '.join(miss)}.")
    return {"profile_name": prof_name, "passed": len(violations) == 0, "violations": violations, "warnings": warnings}
```
