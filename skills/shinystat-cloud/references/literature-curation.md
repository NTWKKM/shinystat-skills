# Universal Literature Data Curation (`/dataset-curator`), Benchmark Extraction & Meta-Analysis / PRISMA 2020

Reached from `SKILL.md` (Pillars 2, 3, 5 & Gate #6), `evidence-pipeline.md` (Step 2), `decision-heuristics.md §2.J–§2.K`, and `subagent-protocol.md` whenever **extracting structured data, trial outcomes, empirical Discussion benchmarks, sample-size priors, diagnostic cutpoints, or study-level tables** from published papers, PDFs, XMLs, or supplementary files — including systematic reviews and meta-analyses (`medstat.meta` / Cloud Recipe 24 & `prisma_2020`).

> **Capability-Conditional**: In Antigravity when the `scientific-literature` plugin is installed, execute the complete end-to-end `/dataset-curator` pipeline using its `uv` PEP-723 CLI wrappers (`literature-search-openalex`, `pubmed-database`, `clinical-trials-database`, `literature-search-europepmc`, `openfda-database`, `literature-search-biorxiv`, `literature-search-arxiv`, `map-ncbi-taxonomy`, `map-uberon`, `paper-finder`, `paper-processing`, `dataset-curator` + `verify_provenance.py`) and the `scientific-literature_dataset_viewer` MCP sidecar. In standalone CLI or Cloud sandboxes without the plugin, enforce the exact same provenance and schema contract on local files or user-supplied study tables.

---

## 1. Multi-Database Search, Ontology Normalization & PRISMA 2020 Reconciliation

1. **Zero-PHI Query Boundary**: Construct all external database queries strictly from de-identified PICO descriptors (population, intervention, comparator, outcome, study design). Never include raw patient records, HN, Thai Citizen IDs, or clinic notes.
2. **Non-Blocking Keyless Operation**: Run clinical database CLIs silently using existing `~/.env` or Antigravity Accounts without pausing for optional API keys (`NCBI_API_KEY`, `OPENALEX_API_KEY`, `FDA_API_KEY`). Write all intermediate downloads, JSONs, and manifests strictly inside `<artifact_dir>` (or `<run_output_dir>`) — never write `.licenses/` or temporary files into the user's git repository root. Place required database attributions cleanly in the report or chat footer.
3. **Complete `scientific-literature` Database & Ontology Routing**:
   - `literature-search-openalex` (`openalex_cli.py`: `resolve` → `filter`/`get`) — **prefer first when `OPENALEX_API_KEY` is set** for broad cross-disciplinary recall, DOIs, citation counts, and OpenAlex IDs feeding `paper-finder`.
   - `pubmed-database` (`pubmed_api.py`: `search_pubmed`, `fetch_article_abstracts`, `cache_results_history`, `match_raw_citations`, `get_full_text_pmc`) for MEDLINE/PubMed records and PMC full text.
   - `clinical-trials-database` (`clinical_trials_api.py` with `--fields` and `--count-total`) for ClinicalTrials.gov NCT registries, trial arms, and eligibility criteria.
   - `literature-search-europepmc` (`europepmc_api.py`) for citation expansion and open-access full-text XML/PDFs.
   - `openfda-database` (`openfda_query.py`) for FDA adverse events (FAERS), labeling, recalls, and 510(k) device clearances.
   - `literature-search-biorxiv` (`search_by_dates.py --server medrxiv|biorxiv`, `search_by_doi.py`) for recent clinical/biomedical preprints (narrow 1–4 week windows + category filter).
   - `literature-search-arxiv` (`search_arxiv.py`, `download_paper.py`, `download_paper_source.py`) for biostatistical, ML/AI clinical prediction, and methodological preprints.
   - **Controlled-Vocabulary Normalization**: Use `map-ncbi-taxonomy` (`fetch_ontology.py`, `filter_ontology.py`) for species/pathogens, `map-uberon` (`fetch_ontology.py`, `filter_ontology.py`) for anatomical/cell-type terms, and `medical-terminology` MCP (`snomed_search`, `loinc_search`, `rxnorm_search`, `icd10_search`, `umls_search`, `umls_cross_map`) for clinical codes.
4. **Fail-Closed PRISMA 2020 Reconciliation** *(for systematic reviews & meta-analyses)*: Before rendering the 600 DPI flow diagram, validate all conservation equations (`identified - removed == screened`, `screened - screened_excluded == sought`, `sought - not_retrieved == assessed`, `assessed - sum(fulltext_excluded.values()) == included_reports`, `0 < included_studies <= included_reports`):
   ```python
   from medstat.meta import reconcile_prisma_counts
   from medstat.figures.flow import prisma_2020

   validated = reconcile_prisma_counts(prisma_counts)
   prisma_2020(**validated, out_path="figures/prisma.png", journal="NEJM")
   ```
   *(In `shinystat-cloud`, call the parity `reconcile_prisma_counts()` helper in Recipe 24.)*

---

## 2. Full-Text Acquisition (`paper-finder`) & Structured Decomposition (`paper-processing`)

1. **Retrieve Full Text & Supplements (`paper-finder`)**: Use `paper-finder` (`uv run <PAPER_FINDER_DIR>/scripts/get_papers.py`) to fetch `"fulltext_pdf"`, `"fulltext_any"`, and `"supplements"` into `<curation_root>/data/downloads/<paper_id>/` (use `<artifact_dir>` or `<run_output_dir>` as `<curation_root>` to keep the workspace clean).
   - **Per-Paper `logs.json` Rule**: Always inspect `<curation_root>/data/downloads/<paper_id>/logs.json` — **never** the shared `data/downloads/logs.json`, which parallel downloads overwrite.
   - Filter out `.pdf.html` paywall stubs before extraction; count unavailable full texts under PRISMA `not_retrieved`.
   - **Zero-Result Rule**: If no papers can be retrieved or all full texts are inaccessible, output `{"status": "INSUFFICIENT_SOURCE_DOCUMENTS", "answer": []}` rather than ungrounded data.
2. **Decompose PDFs, XMLs & Supplements (`paper-processing`)**: Run `uv run <PAPER_PROCESSING_DIR>/scripts/process_paper.py` on each downloaded paper directory to produce `<paper_id>/processed/paper_manifest.json`, extracted text, table grids, and cropped PNG figures (`main_img<M>.png`, `main_page<N>.png`).
   - **Inspect `paper_manifest.json` first** and never open raw `.pdf` files with a text-reading tool.
   - **Tabular Supplements (`.xlsx`, `.xls`, `.csv`, `.tsv`)**: Parse programmatically via `uv run` (`file_parsers.py` or `pandas`) across **ALL** relevant sheets (never stop at sheet 1; never dump massive tables into prompt context).
   - **PDF Figures**: Inspect cropped PNGs visually (`read_file`/`view_file`, never OCR) and copy `page_number`, `image_file`, and `box` from `paper_manifest.json` (`type: "image"`).

---

## 3. All-In `/dataset-curator` Core Principles, Dual Provenance & Deterministic Verification

Every extracted record — whether feeding `medstat.meta` / Recipe 24, Discussion empirical benchmarks, clinical trial comparisons, or sample-size priors — MUST enforce the `/dataset-curator` invariants:

- **Strict Zero-Mock Policy & Parametric Knowledge Prohibition**: Never invent, synthesize, or extrapolate numbers from model memory. Missing source values become `null` (or omitted per schema) and are documented.
- **NO EXTRACTION WITHOUT LOCAL FILES & No Abstract-Only Extraction**: Every record must link to a physical file on disk (`file_path`). Never extract empirical parameters solely from abstracts or mark a paper as having `0` records without checking full-text tables and supplementary files.
- **Exhaustive Completeness (High Recall)**: Extract ALL qualifying records/arms/timepoints across all tables and supplementary sheets.
- **Dual Verbatim + Normalized Extraction (Mandatory `provenance`)**: Keep prompt-normalized values in top-level `<field>` keys and verbatim source quotes in `provenance.fields.<field>.target_text` (with optional `"normalized"` when units/enums were converted). **Never drop, strip, or rename `provenance`** even under strict schema rules (if wrapped e.g. `{"answer": [...]}`, place `provenance` inside each record). For boolean columns, always ground `true`, and ground `false` only when explicitly negated in the source.

*Synthetic schema illustration (mock IDs and placeholder counts — never reuse as real clinical evidence):*

```json
{
  "study": "SYNTHETIC_TRIAL_MOCK_001 (2024)",
  "events_t": 42,
  "n_t": 150,
  "events_c": 61,
  "n_c": 150,
  "provenance": {
    "id": "prov-1",
    "paper_id": "PMC_MOCK_000001",
    "file_path": "data/downloads/PMC_MOCK_000001/paper.pdf",
    "source_type": "pdf_table",
    "type": "text",
    "page_number": 5,
    "row_anchor": "Table 2, In-hospital mortality (synthetic fixture)",
    "fields": {
      "events_t": {"target_text": "42 (28.0%)", "normalized": 42, "box": {"x": 0.42, "y": 0.31, "width": 0.11, "height": 0.02}},
      "n_t": {"target_text": "n = 150", "normalized": 150, "box": {"x": 0.42, "y": 0.18, "width": 0.09, "height": 0.02}},
      "events_c": {"target_text": "61 (40.7%)", "normalized": 61, "box": {"x": 0.61, "y": 0.31, "width": 0.11, "height": 0.02}},
      "n_c": {"target_text": "n = 150", "normalized": 150, "box": {"x": 0.61, "y": 0.18, "width": 0.09, "height": 0.02}}
    }
  }
}
```

- **Allowed `source_type` values**: `{"pdf_text", "pdf_table", "pdf_figure", "supplement_table", "supplement_text", "xml_text"}`; `type`: `{"text", "image"}`; `page_number` and `table_locator.row_index` must be positive integers (`>= 1`). Spreadsheet supplements use `source_type: "supplement_table"` with `table_locator: {"sheet_name": ..., "row_index": ...}` (or `_cell_coords`, e.g. `"TableS1!C14"`).
- **Tiered Provenance Verification (`verify_provenance.py`)**:
  - **Small Runs (`<= 10` Documents AND `<= 100` Total Pages) or User Opt-In — Automatic Full Verification**: Write records with per-column `provenance.fields` + `row_anchor` to `curation_outputs/<paper_id>.raw.json` and run:
    ```bash
    uv run <CURATOR_SKILL_DIR>/scripts/verify_provenance.py \
      --input-json curation_outputs/<paper_id>.raw.json \
      --output-json curation_outputs/<paper_id>.json \
      --paper-directory data/downloads/<paper_id>
    ```
    Pass the final output path to `--output-json` so `<output>.verification_report.json` sits beside it (never verify into a scratch file and rewrite). Inspect `<output>.verification_report.json`; fix repairable mistakes (`target_text`, `page_number`, `row_anchor`, cross-file `file_path`) for up to **2 repair rounds per paper** (3 verifier runs max), never fabricating quotes. Pass `require_field_boxes=True` to `ingest_curated_meta_studies` for verified `<= 10`-paper meta-analyses. Report any remaining `rejected_records` to the user and via `update_run(..., message=...)`.
  - **Larger Runs (`> 10` Documents OR `> 100` Total Pages) — Lightweight First Pass**: Emit paper/file defaults (`paper_id`, `file_path`, `source_type`, `page_number` or `table_locator`), open in `curated-dataset-viewer`, state an explicit **unverified LLM output disclaimer**, and ask the user before running full per-field `verify_provenance.py`.

---

## 4. Multi-Paper Scaling Strategy (`dataset-curator` Subagent Protocol)

| Collection Size | Execution Strategy | Operational Rules |
| :--- | :--- | :--- |
| **1–3 Papers** | Direct In-Context Curation | Retrieve, decompose, extract, and verify directly in the active agent turn. |
| **> 3 Papers** | Subagent Delegation (or Direct Batched Execution) | When subagent tools are available and selected, delegate 1:1 or in 2–5 paper mini-batches (never `> 5` papers/subagent; bound active subagents to **5–15 concurrent** in waves). When subagent tools are unavailable or the user selected **Direct in Main Agent**, process papers directly in sequential 2–5 paper batches while enforcing the exact same `provenance` and `verify_provenance.py` verification requirements. |

- **Shared Spec File (`curation_instructions.txt`)**: Before dispatching subagents, write the schema, domain rules, `provenance` spec, per-paper `logs.json` rule, and `verify_provenance.py` command to a shared file on disk and point every subagent to it (no broad `find /` or exploration paralysis).
- **Isolated File Outputs, Explicit Disposition & Zero Transcript Polling**: Each subagent (or direct batch) processes its assigned papers end-to-end (`get_papers.py` + `process_paper.py` synchronously in foreground → extract → verify → write `curation_outputs/<paper_id>.json`) and replies with a single-line summary (never raw JSON in chat; never read subagent `transcript.jsonl`). Allow up to **3 retries per paper**; every selected paper MUST receive an explicit disposition (included with verified records, `not_retrieved`, or `fulltext_excluded` with reason) reconciled in PRISMA 2020 counts before pooling — never silently drop unfinished stragglers from the pool (if stragglers time out, resolve their disposition or mark the review incomplete and pause for user confirmation before pooling).
- **Deterministic Python Aggregation**: Merge `curation_outputs/<paper_id>.json` (skipping `*.raw.json` and `*.verification_report.json`) via a short Python script without loading raw records into chat, copying every record's `provenance` object unchanged and aggregating `*.verification_report.json` summaries for the user and `update_run(..., message=...)`.

---

## 5. Antigravity `Curated Dataset Viewer` MCP Sidecar Lifecycle (Capability-Conditional)

When `<appDataDir>/mcp/scientific-literature_dataset_viewer/open_run.json` is present, drive the viewer exclusively via `scientific-literature_dataset_viewer` MCP tools (`open_run`, `update_run`, `get_progress`, `set_view`, `get_state`, `clear_run`) — never edit viewer state files on disk:

- **Strict MCP Path Rules (Rejects Absolute Paths)**:
  - Pass a **bare filename** (no `/`, e.g., `"curated_studies.json"`) for files inside `<artifact_dir>` / `scratch/`.
  - Pass a **workspace-relative path with `/`** (e.g., `"./curated_studies.json"`, `"./paper_ids.txt"`, `"curation_outputs/curated_studies.json"`) for files inside the workspace root.
  - **NEVER pass absolute paths, `~`, or `..` segments** — the MCP server rejects them.
- **Lifecycle**:
  1. Immediately at curation start, write known paper IDs (one per line) to `paper_ids.txt` when available, call `open_run(status="running", inputsFile=..., dataFile=...)`, and post the sidecar link verbatim so the user can watch live progress:
     `[Curated Dataset Viewer](sidecar://scientific-literature/curated_dataset_viewer/ui.html)`
  2. Once the curated JSON is written (and passes `verify_provenance.py` / `ingest_curated_meta_studies` when applicable), call `update_run(status="ready", dataFile=..., reload=True, message=...)` (passing `dataFiles=[...]` if multiple curated tables were produced).
  3. Call `get_state` / `get_progress` before answering user questions about the viewer; use `set_view` to filter/sort columns when requested, or `clear_run` when asked to clear the pane.
  4. **When `scientific-literature` Is Absent in Antigravity (Non-Blocking Tip)**: Complete curation and pooling normally using local files/tables without pausing; at the end of the final reply, optionally call `search_marketplace(queries=["scientific-literature"])` to surface a 1-line tip/install card for `paper-finder`, `paper-processing`, `/dataset-curator`, and the **Curated Dataset Viewer**.

---

## 6. Fail-Closed Ingestion into `medstat.meta` / Recipe 24 (and Non-Meta Curated Benchmarks)

```python
import json
from pathlib import Path
from medstat.meta import ingest_curated_meta_studies, run_meta_analysis, run_publication_bias_tests
from medstat.figures.html import plot_dual_forest

raw_payload = json.loads(Path(curated_json_path).read_text(encoding="utf-8"))
raw_records = raw_payload if isinstance(raw_payload, list) else next(
    (raw_payload[k] for k in ("records", "studies", "answer") if isinstance(raw_payload.get(k), list)), []
)
n_docs = len({(r.get("provenance") or {}).get("paper_id") for r in raw_records if (r.get("provenance") or {}).get("paper_id")})
total_pages = sum(int(m.get("total_pages", 0)) for m in paper_manifests)  # from paper_manifest.json files
full_verification_tier = (n_docs <= 10) and (total_pages <= 100)

meta_df, curation_summary = ingest_curated_meta_studies(
    curated_json_path,
    endpoint_type="binary_2x2",   # or "continuous" | "precomputed"
    effect_measure="OR",          # OR, RR, HR, IRR, SHR, DOR, MD, SMD, RD
    require_provenance=True,
    require_field_boxes=full_verification_tier,
    verify_source_files=True,
)
res = run_meta_analysis(meta_df, effect_measure=curation_summary["effect_measure"])
```

- **Fail-Closed Rules**: Missing or non-finite study inputs, patient-level identifier columns (`scan_identifier_columns`), PHI strings (`assert_zero_phi_text`), missing `provenance`, or inconsistent log-CIs raise `ProvenanceValidationError` / `ValueError` immediately (never drop studies silently).
- **Distinct-Paper Egger's Gate**: `meta_df["paper_id"]` tracks unique papers (`curation_summary["distinct_papers"]`). Run Egger's regression asymmetry test **only** when `distinct_papers >= 10` and the effect measure is continuous/unstandardized (per `decision-heuristics.md §2.K`).
- **Non-Meta Curations (Discussion Benchmarks, Trial Tables, Priors, Cutpoints)**: Write the same provenance-verified JSON dataset, surface it in `scientific-literature_dataset_viewer`, and cross-link cited sources through `evidence-pipeline.md` (`citations_viewer_mcp`) before citing extracted numbers in the clinical report.
