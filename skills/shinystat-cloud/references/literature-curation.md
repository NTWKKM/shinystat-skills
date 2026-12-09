# Multi-Paper Literature Curation to Meta-Analysis & PRISMA 2020

Reached from `SKILL.md` Pillar 3 (Meta-Analysis), `decision-heuristics.md §2.K`, and `subagent-protocol.md` when synthesizing clinical evidence directly from multiple published papers, PDFs, or supplementary tables into `medstat.meta` / Cloud Recipe 24 and `prisma_2020`.

> **Capability-Conditional**: In Antigravity when the `scientific-literature` plugin is installed, invoke its `uv` PEP-723 CLI wrappers (`pubmed-database`, `clinical-trials-database`, `literature-search-openalex`, `literature-search-europepmc`, `paper-finder`, `paper-processing`, `dataset-curator`) and `scientific-literature_dataset_viewer` MCP sidecar. In standalone CLI or Cloud sandboxes without the plugin, execute the same schema contract using local files or user-supplied study tables.

---

## 1. Multi-Database Search, Deduplication & PRISMA 2020 Reconciliation

1. **Zero-PHI Query Boundary**: Construct all external database queries strictly from de-identified PICO descriptors (population, intervention, comparator, outcome, study design). Never include raw patient records, HN, Thai Citizen IDs, or clinic notes.
2. **Non-Blocking Keyless Operation**: Run clinical database CLIs silently using existing `~/.env` or Antigravity Accounts without pausing for optional API keys (`NCBI_API_KEY`, `OPENALEX_API_KEY`, `FDA_API_KEY`). Write all intermediate downloads, JSONs, and manifests strictly inside `<artifact_dir>` (or `<run_output_dir>`) — never write `.licenses/` or temporary files into the user's repository root. Place required database attributions cleanly in the report or chat footer.
3. **Database Routing**:
   - `pubmed-database` (`pubmed_api.py`: `search_pubmed`, `fetch_article_abstracts`, `cache_results_history`) for MEDLINE/PubMed records.
   - `clinical-trials-database` (`clinical_trials_api.py` with `--fields` and `--count-total`) for trial registries (ClinicalTrials.gov NCTs).
   - `literature-search-openalex` (`openalex_cli.py`: `resolve` -> `filter`/`get`) and `literature-search-europepmc` (`europepmc_api.py`) for citation expansion and open-access full text.
4. **Fail-Closed PRISMA 2020 Reconciliation**: Before rendering the 600 DPI flow diagram, validate all conservation equations (`identified - removed == screened`, `screened - screened_excluded == sought`, `sought - not_retrieved == assessed`, `assessed - sum(fulltext_excluded.values()) == included_reports`, `0 < included_studies <= included_reports`):
   ```python
   from medstat.meta import reconcile_prisma_counts
   from medstat.figures.flow import prisma_2020

   validated = reconcile_prisma_counts(prisma_counts)
   prisma_2020(**validated, out_path="figures/prisma.png", journal="NEJM")
   ```
   *(In `shinystat-cloud`, call the parity `reconcile_prisma_counts()` helper in Recipe 24.)*

---

## 2. Full-Text Acquisition & Table/Supplement Decomposition

1. **Download to Artifact Directory**: Use `paper-finder` (`get_papers.py`) to fetch open-access PDFs/XMLs into `<artifact_dir>/downloads/<paper_id>/`. Filter out `.pdf.html` paywall stubs before extraction; count unavailable full texts under PRISMA `not_retrieved`.
2. **Structured Decomposition**: Run `paper-processing` (`process_paper.py`) on each retrieved PDF and supplementary file (`.xlsx`, `.csv`, `.docx`) to extract structured text segments, table grids, and normalized `[0, 1]` bounding-box coordinates.

---

## 3. Dual Verbatim + Normalized Extraction & Provenance Contract

Every curated study record entering `medstat.meta` / Recipe 24 must carry a `provenance` object enforcing the **Zero-Mock** and **Zero-PHI** invariants:

```json
{
  "study": "Singer 2016 (Sepsis-3)",
  "events_t": 42,
  "n_t": 150,
  "events_c": 61,
  "n_c": 150,
  "provenance": {
    "paper_id": "PMC4968574",
    "file_path": "downloads/PMC4968574/paper.pdf",
    "source_type": "pdf_table",
    "page_number": 5,
    "row_anchor": "Table 2, In-hospital mortality",
    "fields": {
      "events_t": {"target_text": "42 (28.0%)", "box": {"x": 0.42, "y": 0.31, "width": 0.11, "height": 0.02}},
      "n_t": {"target_text": "n = 150", "box": {"x": 0.42, "y": 0.18, "width": 0.09, "height": 0.02}},
      "events_c": {"target_text": "61 (40.7%)", "box": {"x": 0.61, "y": 0.31, "width": 0.11, "height": 0.02}},
      "n_c": {"target_text": "n = 150", "box": {"x": 0.61, "y": 0.18, "width": 0.09, "height": 0.02}}
    }
  }
}
```

- For `<= 10`-paper verified runs, verify verbatim `target_text` and `[0, 1]` bounding boxes (`verify_provenance.py` when `dataset-curator` is installed) and pass `require_field_boxes=True` to `ingest_curated_meta_studies`.
- Spreadsheet supplements may supply `_cell_coords` (e.g. `"TableS1!C14"`) in place of `box`.

---

## 4. Antigravity `Curated Dataset Viewer` Sidecar Lifecycle (Capability-Conditional)

When `<appDataDir>/mcp/scientific-literature_dataset_viewer/open_run.json` is present:
1. Call `scientific-literature_dataset_viewer:open_run(status="running", ...)` at curation start so the user can monitor extraction progress.
2. Once `curated_studies.json` is written to `<artifact_dir>/curated_studies.json` and passes `ingest_curated_meta_studies`, call `scientific-literature_dataset_viewer:update_run(status="ready", dataFile="<artifact_dir>/curated_studies.json")`.
3. Include the clickable sidecar pill in the final reply:
   `[Curated Dataset Viewer](sidecar://scientific-literature/curated_dataset_viewer/ui.html)` (emitted verbatim in chat).
4. **When `scientific-literature` Is Absent in Antigravity (Non-Blocking Tip)**: Complete curation and pooling normally using local files/tables without pausing; at the end of the final reply, optionally call `search_marketplace(queries=["scientific-literature"])` to surface a 1-line tip/install card for `paper-finder`, `paper-processing`, and the **Curated Dataset Viewer**.

---

## 5. Fail-Closed Ingestion into `medstat.meta` / Recipe 24

```python
from medstat.meta import ingest_curated_meta_studies, run_meta_analysis, run_publication_bias_tests
from medstat.figures.html import plot_dual_forest

meta_df, curation_summary = ingest_curated_meta_studies(
    curated_json_path,
    endpoint_type="binary_2x2",   # or "continuous" | "precomputed"
    effect_measure="OR",          # OR, RR, HR, IRR, SHR, DOR, MD, SMD, RD
    require_provenance=True,
    require_field_boxes=(curation_summary_n <= 10),
)
res = run_meta_analysis(meta_df, effect_measure=curation_summary["effect_measure"])
```

- **Fail-Closed Rules**: Missing or non-finite study inputs, patient-level identifier columns (`scan_identifier_columns`), PHI strings (`assert_zero_phi_text`), missing `provenance`, or inconsistent log-CIs raise `ProvenanceValidationError` / `ValueError` immediately (never drop studies silently).
- **Distinct-Paper Egger's Gate**: `meta_df["paper_id"]` tracks unique papers (`curation_summary["distinct_papers"]`). Run Egger's regression asymmetry test **only** when `distinct_papers >= 10` and the effect measure is continuous/unstandardized (per `decision-heuristics.md §2.K`).
