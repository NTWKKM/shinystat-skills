# ARCHITECTURE.md — System Architecture & Structural Diary

System architecture and structural specifications for `medstat-core` and the `medstat` CLI in `shinystat-skills`.

## 1. High-Level Architecture Overview

`medstat` is a headless, production-ready biostatistical computation engine and CLI application designed for offline-first clinical research, electronic health records (EHR) analytics, and automated biomedical manuscript preparation.

```
                          ┌───────────────────────────┐
                          │      shinystat Skill      │
                          │ (Autonomous Decision Agent│
                          │   + Grilling Gate)        │
                          └─────────────┬─────────────┘
                                        │ adapts & writes
                                        ▼
                          ┌───────────────────────────┐
                          │  Custom Python Scripts &  │
                          │     medstat CLI / SAP     │
                          └─────────────┬─────────────┘
                                        │ executes
                                        ▼
      ┌─────────────────────────────────┴─────────────────────────────────┐
      │                      Core Calculation Modules                     │
      ├───────────────────┬───────────────────┬───────────────────────────┤
      │  medstat.data     │  medstat.models   │  medstat.diagnostic       │
      │  - clean          │  - glm / firth    │  - 2x2 contingency        │
      │  - missing (MICE) │  - survival (cox) │  - ROC & DeLong CIs       │
      │  - retention flow │  - splines (RCS)  │  - DCA net benefit        │
      ├───────────────────┼───────────────────┼───────────────────────────┤
      │  medstat.causal   │  medstat.meta     │  medstat.reporting        │
      │  - psm matching   │  - DL random-eff  │  - NEJM / JAMA / APA 7    │
      │  - balance & SMD  │  - forest data    │  - STROBE/CONSORT/TRIPOD  │
      │  - love plots     │  - Egger(cont>=10)│  - methods narrative      │
      ├───────────────────┴───────────────────┴───────────────────────────┤
      │                     medstat.agreement                             │
      │  - Bland-Altman LoA with Bland–Altman (1999) large-sample CIs     │
      │  - Pure-SciPy Intraclass Correlation Coefficient (ICC) (No GPL)   │
      │  - Cohen's & Fleiss' Kappa (Categorical Inter-Rater Agreement)    │
      └───────────────────────────────────────────────────────────────────┘
```

---

## 2. Module Seams & Responsibilities

### `medstat.data`
- **`loader.py`**: Universal clinical tabular ingestion (.csv, .tsv, .xlsx, .parquet) with auto-encoding detection, whitespace stripping, and fuzzy column suggestion.
- **`clean.py`**: Missingness auditing, Little's MCAR multivariate test, Winsorization / IQR outlier handling, strategy routing, and pre-flight observational bias guards (`audit_outcome_purity` Manski bounds + Wilson CIs, `audit_repeated_observations`; ADR 91).
- **`missing.py`**: Implementation of `complete-case`, `mice` (via Bayesian ridge chained equations), `knn`, and `indicator` methods. Raises `MissingStrategyRequiredError` if missing data exists without an explicit strategy and documented justification.
- **`retention.py`**: `SampleFlowTracker` recording participant retention ($N_{\text{initial}} \to N_{\text{excluded}} \to N_{\text{analyzed}}$) with categorized reasons.
- **`expressions.py`**: Row expressions for plan cohort filters and data-quality rules (`validate_row_expression`, `query_rows`, `eval_rows`): an allowlist of comparisons, boolean operators and named Series methods (`.str.contains` only as a literal match), evaluated with empty variable scopes; `query_rows` selects with a validated boolean mask, so a filter string cannot reach caller variables, arbitrary attributes or row labels (ADR 83).

### `medstat.models`
- **`glm.py`**: OLS linear regression and standard binary logistic regression via `statsmodels`.
- **`firth.py`**: Firth penalized logistic regression and penalized Cox proportional hazards via `firthmodels` (Jeffreys prior `penalty_weight=0.5`, parity with R logistf/coxphf; ADR 73) with profile likelihood confidence intervals.
- **`survival.py`**: Cox proportional hazards modeling via `lifelines` and Grambsch-Therneau Schoenfeld residual correlation tests with Bonferroni multiplicity control (`schoenfeld_diagnostics`), stratified baseline hazards for nuisance PH violators (`refit_cox_with_strata`), period-specific time-varying hazard ratios for exposure violators (`piecewise_hr`, fitted via episode-split `CoxTimeVaryingFitter` with model-based variance to avoid entry-time sandwich inflation; ADR 46), and unified survival suite (`fit_survival_analysis_suite`); Competing Risks survival analysis via non-parametric Aalen-Johansen Cumulative Incidence Functions (`fit_competing_risks_cif`, asymmetric log(−log) 95% CIs (ADR 73), probability conservation audit, $1 - \text{KM}$ overestimation evaluation) and dual-model regression (`fit_competing_risks_regression`: Cause-Specific Cox for etiology and Fine-Gray subdistribution hazards via IPCW counting process expansion with entry-aware cluster sandwich variance and score gap tie diagnostics).
- **`splines.py`**: Harrell restricted cubic splines (`build_harrell_rcs_basis`, k knots at Harrell's quantiles, k − 1 df) fitted on QR-orthonormalised columns and mapped back to the basis (`fit_cox_rcs`, `fit_logistic_rcs`) for Cox proportional hazards and multivariable logistic regression; same basis and procedure as cloud Recipe 22.
- **`sensitivity.py`**: VanderWeele & Ding E-value computation for point estimates and lower/upper confidence bounds.
- **`ordinal.py`**: Proportional odds logistic regression via `OrderedModel`, Brant's Wald test (Brant 1990) for parallel lines assumption, cutpoint-scale thresholds (delta-method SEs) in both `summary_df` and `threshold_df` (ADR 74), positional boolean masking, and multinomial logistic fallback.
- **`multilevel.py`**: Clustered data analysis via population-averaged Generalized Estimating Equations (GEE) with robust sandwich standard errors, random-intercept mixed models via direct design matrices (`sm.MixedLM`), cluster design effect (DEFF / ICC_cluster) calculation with numeric outcome verification, and strict covariate missingness detection.
- **`__init__.py`**: Public exports including `extract_primary_effect` for polymorphic extraction of effect estimates across GLM, Firth, Cox, and GEE models.

### `medstat.diagnostic`
- **`_inputs.py`**: `complete_cases` input sanitation shared by ROC, DeLong, 2x2, DCA and calibration: rows with a missing outcome or score are excluded and counted in a warning, never coded as non-events (ADR 73).
- **`accuracy.py`**: Complete 2x2 contingency metrics (Sensitivity, Specificity, PPV, NPV, LR+, LR-, DOR) with Wilson score confidence intervals, low-is-abnormal directionality handling, and `validate_gold_standard` reference standard integrity validation.
- **`roc.py`**: Non-parametric empirical ROC curve, Youden's J cutpoint, DeLong covariance matrix calculation for paired AUC comparisons, Continuous and Categorical Net Reclassification Improvement (`compute_reclassification_metrics`: NRI events, non-events, total, $K \times K$ contingency matrices), Integrated Discrimination Improvement (IDI), combined diagnostic model comparison (`compare_diagnostic_models`), and Cumulative/Dynamic IPCW Time-Dependent ROC (`compute_time_dependent_roc`: $\text{AUROC}(t)$ trajectory, optimal cutoffs, bootstrap CIs, competing risk control).
- **`dca.py`**: Vickers Decision Curve Analysis calculating net benefit across threshold probabilities relative to "Treat All" and "Treat None".
- **`calibration.py`**: Model calibration assessment: Brier score (with scaled Brier), calibration slope & intercept via logistic recalibration, Integrated Calibration Index (ICI / E50 / E90 / Emax) per Austin & Steyerberg (2019), Hosmer-Lemeshow goodness-of-fit test, and Plotly calibration plot generation.
- **`validation.py`**: TRIPOD+AI optimism-corrected bootstrap internal validation (`bootstrap_internal_validation`) calculating apparent, bootstrap, test, and optimism-corrected metrics (AUROC, Brier score, Nagelkerke $R^2$, calibration intercept and slope), uniform shrinkage factor $\hat{s}$ estimation, shrunk logistic regression coefficients, and clinical guardrails (EPP < 10, severe overfitting, non-convergence). Model recalibration (`recalibrate_prediction_model`) evaluating validation data across intercept-only (calibration-in-the-large) and logistic recalibration (intercept and slope updates) with pre- vs post-updating calibration indices.

### `medstat.causal`
- **`psm.py`**: Propensity score estimation (`calculate_propensity_score(method=...)`: maximum-likelihood `'logistic'` or `'firth'`, named by the caller and never substituted; a rank-deficient design raises for either method, and a separated or non-converging `"logistic"` fit raises while `"firth"` returns scores only when its estimates are finite and converged; ADR 82), greedy 1:1 / 1:k nearest neighbor matching in descending propensity order (largest first, row-order invariant; ADR 75) with logit standard deviation caliper, and matched cohort extraction.
- **`iptw.py`**: Inverse Probability of Treatment Weighting (`compute_iptw_weights`, `fit_iptw_outcome_model`) supporting ATE, ATT, ATC, and Overlap Weights (ATO; Li et al., 2018), stabilized weights, winsorized quantile truncation, Kish's effective sample size ($N_{\text{eff}}$), positivity audits ($PS < 0.05$ or $> 0.95$), the propensity estimator in `diagnostics["ps_method"]` (ADR 82), and robust Huber-White outcome models (WLS, Logistic GLM with probability `var_weights` (ADR 73), Cox PH); an unrecognised `outcome_type` / `model_type` raises instead of falling back to WLS (ADR 75).
- **`balance.py`**: Standardized Mean Difference (SMD) calculation for continuous and binary variables with Bessel-corrected weighted sample variance (also via `calculate_smd(df, treatment, covariate, weights)`), multi-cohort balance tables (unadjusted, matched, weighted), and Austin 2009 Love plot data generation with multi-marker traces.
- **`mediation.py`**: Parametric causal mediation analysis with quasi-Bayesian Monte Carlo confidence intervals for ACME and ADE: product of coefficients when mediator and outcome models are linear; Imai et al. (2010) g-computation of $E[Y(t, M(t'))]$ on the risk-/mean-difference scale with a logistic mediator and/or outcome model (ADR 74).

### `medstat.meta`
- **`models.py`**: Fixed-effects inverse variance and DerSimonian-Laird random-effects meta-analysis, Cochran's Q test, and Higgins $I^2$; display scale resolved by `exponentiate` → `is_ratio` column → `effect_measure` → `log_*` effect column (same rule as Recipe 24; ADR 75).
- **`forest.py`**: Forest plot structured data generation.
- **`bias.py`**: Egger's linear regression test for funnel plot asymmetry (applicable when $k \ge 10$ distinct studies with unstandardized continuous effect measures such as mean difference; SMD is not supported because its effect estimate and standard error are artifactually correlated, and it is not recommended for binary log odds ratios for the same reason).

### `medstat.agreement`
- **`bland_altman.py`**: Paired measurement difference analysis and limits of agreement with Bland–Altman (1999) large-sample approximate CIs. Supports both wide paired columns and long-format rater data.
- **`icc.py`**: Pure SciPy/NumPy two-way ANOVA decomposition computing Shrout & Fleiss (1979) forms (ICC1, ICC2, ICC3, ICC1k, ICC2k, ICC3k) with exact F-distribution confidence intervals.
- **`kappa.py`**: Cohen's Kappa (unweighted, linear, quadratic with non-null and null SEs) and Fleiss' generalized multi-rater Kappa for discrete categories.

### `medstat.power`
- **`sample_size.py`**: Sample size determinations for clinical trials and observational prediction models. Implements Riley et al. (BMJ 2020;368:m441) 4-criteria sample size for multivariable prediction model development (`calculate_riley_sample_size`: global shrinkage factor $\ge 0.90$, small margin in apparent vs adjusted $R^2$, precise intercept estimation, small MAPE evaluated at $\min(\phi, 1-\phi)$ for any prevalence) with automated numerical transformation of C-statistic or Nagelkerke $R^2$ to Cox-Snell $R^2_{CS}$ and max possible $R^2_{CS,\max}$. Diagnostic AUROC sample size (`calculate_diagnostic_auroc_sample_size`) per Obuchowski (1998, 2004) and Hanley & McNeil (1982) with case-to-control prevalence allocation.

### `medstat._phi`
- **`_phi.py`**: SSOT for HIPAA/PDPA Protected Health Information detection. Defines compiled regular expressions (`PHI_PATTERNS`) for Hospital Numbers (`HN: ...`), 13-digit Thai National Citizen IDs, telephone numbers, birth dates, and honorific-prefixed names (`Mr.`, `Mrs.`, `Ms.`, `Dr.`, `นาย`, `นาง`, `นางสาว`, `นพ.`, `พญ.`, `ดร.`), exposed via `assert_zero_phi_text`, plus `scan_identifier_columns` (`IDENTIFIER_COLUMN_PATTERN`) for exported data files.

### `medstat.figures`
- **`base.py`**: Extended `FigureResult(png_path, alt_text, caption, source_df, csv_path, vector_path, svg_path, qa)` contract supporting automated multi-format bundle export (300/600 DPI PNG, TrueType vector PDF, SVG, CSV).
- **`journal.py`**: Journal House Styles engine defining target specifications for **NEJM**, **JAMA**, **LANCET**, **BMJ**, and **CLINICAL/Nature** (`JOURNAL_SPECS`). Provides canvas geometry mapping (`TARGET_WIDTHS`: single, 1.5, double column), `apply_journal_theme` (setting TrueType `pdf.fonttype=42`), L-frame axis spines with outward ticks (`style_axis`), and clinical report formatters (`format_estimate`, `format_p_value`).
- **`flow.py`**: Top-down programmatic layout cursor (`Flow`) for publication-grade study flowcharts with strict mathematical reconciliation (raises on count mismatches). Implements templates for CONSORT 2025 (reporting participants analyzed for primary outcome per Item 13c) and 2010 (`consort_rct`), PRISMA 2020 single- and dual-stream (`prisma_2020`), STARD 2015 diagnostic accuracy with $2 \times 2$ cells (`stard_flow`), STROBE observational cohort flow (`cohort_flow`, `cohort_flow_from_tracker` linked directly to `SampleFlowTracker`), and analytical methods pipelines (`methods_pipeline`). Exports 600 DPI PNG, vector PDF, SVG, and coordinate CSV.
- **`illustration.py`**: Vector-first scientific schematic engine (`Scene`) powered by semantic art palette (`SEM`: erythrocyte red, platelet amber, neutrophil red, macrophage purple, fibroblast green, stratified tissue colors, wound beds). Generates biological cells, tissue cross-sections, wound healing phases, pressure injury staging (NPUAP/EPUAP Stages 1–4), vascular stenosis % calculations, and signaling pathways. Automatically enforces conceptual schematic disclaimer, 600 DPI, vector PDF, SVG, and coordinate CSV.
- **`qa.py`**: Publication quality assurance gate module: text layout collision detection (`qa_layout`), color vision deficiency simulation (`cvd_check` for deuteranopia/protanopia/tritanopia), and Zero-PHI verification (`assert_zero_phi_text`).
- **`matrix_testing`**: Matrix test suite (`tests/unit/test_all_figures_matrix.py`, `scripts/test_all_figures_matrix.py`) validating all 7 figure categories across 5 journal house styles, geometry profiles, 4 QA gates, and complete multi-format bundle outputs (PNG 300/600 DPI, TrueType PDF `fonttype=42`, SVG, audited `_source.csv`, Dual View Plotly HTML).
- **`styles.py`**: Baseline publication styling (300 DPI, Okabe-Ito/Tol colorblind palettes, Thai typography fallback: `font.family` = first installed Latin face + first installed Thai face (`thai_fallback_family`, ADR 85)) and `save_figure_bundle`.
- **`forest.py`**: Forest plots for OR/HR/RR multivariable models and meta-analyses with 3-zone layout and journal styling.
- **`survival.py`**: Stratified Kaplan-Meier survival curves with aligned Numbers at Risk table and log-rank p-value, optional NEJM low-event zoomed inset (`nejm_inset_ylim`), and risk table CSV export; Cumulative Incidence Function (`plot_cif`) step curves under competing risks with Greenwood 95% CIs and Naive $1 - \text{KM}$ overestimation overlay.
- **`roc.py`**: ROC curves with 45-degree chance diagonal, Youden optimal cutpoint, DeLong 95% CIs, paired overlay, Risk Reclassification scatter plots (`plot_reclassification`, `plot_dual_reclassification`), and Time-Dependent ROC trajectory and multi-horizon curve plots (`plot_time_dependent_roc`, `plot_dual_time_dependent_roc`).
- **`calibration.py`**: Decile calibration plots with Wilson CIs, LOESS curves, Brier score, and ICI; Model Recalibration comparison plots (`plot_recalibration_comparison`, `plot_dual_recalibration_comparison`) with 45-degree ideal diagonal; Bootstrap Optimism grouped bar/dumbbell plots (`plot_bootstrap_optimism`, `plot_dual_bootstrap_optimism`).
- **`dca.py`**: Decision Curve Analysis with Net Benefit comparison against Treat All and Treat None with journal styling.
- **`agreement.py`**: Bland-Altman agreement plots with mean bias, 95% Limits of Agreement, and 1999 large-sample CIs with journal styling.
- **`balance.py`**: Austin 2009 Love plots for PSM and IPTW covariate balance with 0.10 SMD threshold and flexible column alias mapping.
- **`retention.py`**: Pure-Matplotlib STROBE / CONSORT participant retention flowcharts, with optional journal house style.
- **`diagnostics.py`**: Missingness heatmaps, Schoenfeld proportional hazards residuals, and MICE density overlays.
- **`html/`**: Dedicated mirror submodule for Dual / Toggle View (`DualFigureResult`, `plot_dual_roc_curve`, `plot_dual_reclassification`, `plot_dual_time_dependent_roc`, `plot_dual_kaplan_meier`, `plot_dual_cif`, `plot_dual_calibration`, `plot_dual_recalibration_comparison`, `plot_dual_bootstrap_optimism`, `plot_dual_dca`, `plot_dual_bland_altman`, `plot_dual_forest`, `plot_dual_love`) and pure-Python Plotly spec styling synchronization with journal styles (`sync_plotly_to_journal`). Every `plot_dual_*` takes `journal` / `canvas` and passes them to its static figure. Produces companion Plotly interactive visualizations (primary view) alongside "Publication 300 DPI Figure (Static)" Matplotlib images with instant toggle switching and direct journal download links.

### `medstat.reporting`
- **`table1.py`**: `generate_table_one` baseline table: Welch t / Mann-Whitney (2 groups), ANOVA / Kruskal-Wallis (>2), Pearson $\chi^2$ with Fisher's exact test for 2×2 tables with any expected count < 5; categorical percentages and SMDs on non-missing denominators with per-variable `(Missing: n)` labels (ADR 74). Optional `optional_test_cols` prepends `Tested, n (%)` above `Positive among tested, n (%)` and flags `differential_verification_bias` in `attrs["warnings"]`; `attrs["missing_denominators"]` and `attrs["missing_footnote"]` capture per-arm denominators (ADR 91). A P value or SMD that cannot be computed is listed with its reason in `attrs["unavailable"]` (ADR 84).
- **`tables.py`**: Journal-compliant polymorphic HTML table rendering (NEJM, JAMA, APA 7) with strict border rules, no vertical dividers, and support for Table 1, Regression, Diagnostic accuracy, Reclassification tables (`format_reclassification_table`), Time-Dependent ROC tables (`format_time_dependent_roc_table`), Bland-Altman, ICC, Covariate balance (unadjusted, matched, weighted), Competing Risks (`render_competing_risks_table`), Bootstrap internal validation (`format_internal_validation_table`), Recalibration (`format_recalibration_table`), and Riley sample size (`format_riley_sample_size_table`).
- **`narrative.py`**: Automated biomedical Methods and Results narrative generation.
- **`checklists.py`**: Audited item checklists for STROBE, CONSORT, TRIPOD, STARD (diagnostic studies), and PRISMA (systematic reviews).
- **`profiles.py`**: Declarative `ManuscriptProfile` registry (`ICMJE_LETTER`, `THAI_BOARD_A4`, `TCEP_THAI_2569`, `get_profile`) specifying page geometry, OpenXML font/size rules, abstract/length/reference caps, Vancouver issue-number rules, and board PDF submission checklists (ADR 91).
- **`ir.py`**: Report Intermediate Representation (IR) acting as Single Source of Truth (`ReportDocument` including optional `manifest`, `lineage`, and cover-only `cover_metadata`, `Block`, `HeadingBlock`, `ParagraphBlock`, `TableBlock`, `FigureBlock`, `CalloutBlock`). `add_table` auto-appends `df.attrs["missing_footnote"]` when present (ADR 91).
- **`provenance.py`**: Zero-PHI `RunManifest` (`hash_dataframe`, `hash_plan`, `plan_delta`, `build_run_manifest`), `AnalysisLineage` (`AnalysisNode` with frozen answered nodes, sensitivity plan deltas, and `REPAIR_CAP = 2` enforcing Gate #7), and `add_reproducibility_appendix` (ADR 87).
- **`renderers/`**: Multi-format document renderers:
  - `markdown.py`: GitHub Flavored Markdown + linked assets directory (`render_markdown`).
  - `html.py`: Self-contained single-file HTML with embedded base64 figures, ICMJE 3-rule table styling, Output Format Alignment Gate defaults, Dual / Toggle View (`render_html`), and safe inline superscript citation formatting (`<sup>1</sup>`, `<a href="#ref-X">`).
  - `docx.py`: Native Microsoft Word `.docx` with OpenXML `<w:tblBorders>` 3-rule borders, profile-aware page geometry/typography (`ICMJE_LETTER`, `THAI_BOARD_A4`, `TCEP_THAI_2569`), 4-slot complex-script fonts (`ascii`, `hAnsi`, `eastAsia`, `cs`) + `w:sz`/`w:szCs`, `<w:cantSplit/>`, `<w:tblHeader/>`, `keep_with_next`, 44% Column-0 sizing, non-breaking `[\u00a0]` checkboxes, usable-width figures, hanging-indent references, and native superscript runs (`render_docx`; ADR 91).
  - `pagination_qa.py`: Zero-new-dependency two-layer DOCX QA: always-on deterministic OpenXML checks (`audit_docx_xml_structure`) plus PDF orphan-page / cover-overflow / Thai body-page-cap inspection via Poppler `pdftotext` (optional `pypdf` fallback) when LibreOffice or opt-in macOS Word is available (`audit_docx_pagination`, `auto_tighten_docx_pagination`; ADR 91).
  - `pptx.py`: Native PowerPoint 16:9 widescreen presentation with 1 figure per slide layout, structured takeaway cards, and clean Unicode superscript citation formatting (`render_pptx`).
  - `pdf.py`: High-fidelity PDF rendering via Playwright headless Chromium with LibreOffice fallback (`render_pdf`).
- **`integrity.py`**: Pillar 5 Reporting Integrity audit (`verify_report_integrity`): numerical traceability to `results_dict` ($\pm 0.02$), Zero-PHI regex scan (HN, Thai citizen ID, phone, names), observational causal inference / E-value caveat enforcement, structural citation / reference / `sha256:` marker recognition (`_is_structural_context`), and `RunManifest` / `AnalysisLineage` verification (`data=` hash match, answered primary, sensitivity delta, lineage PHI). Optional `profile` triggers `audit_manuscript_polish` (placeholder hard-fail `PLACEHOLDER_PATTERNS`, English abstract word/heading gate, bilingual numeric parity with BE↔CE `543` offset, named software check, CRF critical endpoint warnings, table+figure/ref caps, and optional DOCX XML min-font-size check; ADR 91). `delivered_text` (an In-Chat Summary reply) is audited with the document, and `exported_files` (CSV, TSV, XLSX, Parquet; any other format fails closed) are scanned for identifier columns and PHI (ADR 81, ADR 87).

---

## 3. Data Flow & Contract Interfaces

```mermaid
flowchart TD
    Data[Clinical Ingestion: CSV / XLSX / TSV / Parquet] --> Profile[medstat profile: Data Health & Design Inference]
    Profile --> Clean[medstat.data.clean: Little's MCAR + Missing Strategy]
    Clean -->|Audited Cohort + Flow| Model[medstat.models / causal / diag / agreement]
    Model -->|Results Dict + Source Data| Figures[medstat.figures: 300 DPI Medical Figures + CSV]
    Model -->|Results Dict| Provenance[medstat.reporting.provenance: RunManifest + AnalysisLineage]
    Provenance -->|Manifest + Lineage| IR[medstat.reporting.ir: ReportDocument SSOT]
    Figures -->|FigureResult Blocks| IR
    IR --> Integrity[medstat.reporting.integrity: Pillar 5 Audit]
    Integrity --> Renderers[medstat.reporting.renderers]
    Renderers --> MD[Markdown .md]
    Renderers --> HTML[Self-contained HTML]
    Renderers --> DOCX[Word .docx]
    Renderers --> PPTX[PowerPoint .pptx]
    Renderers --> PDF[Publication PDF]
```

All subcommands and renderers emit structured contracts allowing deterministic composition into pipelines, agent tools, and manuscript packages.

---

## 4. Canonical Skill Tree & SSOT Seam

```
┌────────────────────────────────────────────────────────┐
│               src/medstat/ (Package SSOT)              │
└───────────────────────────┬────────────────────────────┘
                            │ relative symlink (install-skills.sh)
                            ▼
┌────────────────────────────────────────────────────────┐
│         skills/shinystat/scripts/medstat/ (Link)       │
└────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────┐
│          skills/_shared/references/ (Shared SSOT)      │
└─────────────┬───────────────────────────┬──────────────┘
              │ all *.md                  │ all *.md except figures.md
              ▼                           ▼
┌───────────────────────────┐ ┌──────────────────────────┐
│skills/shinystat/references│ │skills/shinystat-cloud/...│
└───────────────────────────┘ └──────────────────────────┘
```

- **SSOT Integrity & Physical Skill Vendoring (ADR 69)**: `src/medstat/` and `skills/_shared/references/` are the canonical Single Source of Truth. `skills/shinystat/` and `skills/shinystat-cloud/` vendor these files physically (including `skills/shinystat/scripts/medstat/`) and are tracked in Git, ensuring complete out-of-the-box functionality when installed via `npx skills add` without dangling symlinks or missing dependencies. Zero drift is guaranteed via `./scripts/sync-skills.sh --check` in CI.
- **Progressive Disclosure Recipes**: `skills/shinystat-cloud/references/recipes/` divides 24 standalone zero-`medstat` recipes into 7 focused modules, each within one 2000-line read (`01-data-missing-table1`, `02-regression-firth-ordinal`, `03-survival-competing-risks`, `04-causal-iptw-psm`, `05-diagnostic-accuracy-agreement`, `06-reclassification-tdroc`, `07-validation-samplesize-meta`; ADR 75), routed contextually by `SKILL.md`.
- **Shared Reference Repository & Cloud Figures Separation**: Common references (`analysis-lineage.md`, `decision-heuristics.md`, `evidence-pipeline.md`, `flows.md`, `house-styles.md`, `illustration.md`, `literature-curation.md`, `report-builder.md`, `report-plotly-specs.md`, `subagent-protocol.md`) are centralized in `skills/_shared/references/` and synced via `./scripts/sync-skills.sh`, while `skills/shinystat-cloud/references/figures.md` is maintained as a dedicated zero-`medstat` cloud reference. `skills/shinystat/references/api-quickref.md` is local-only (engine call signatures, held equal to `inspect.signature` by `test_api_quickref_matches_engine`). Both `SKILL.md` files open with an explicit 6-step **Run Sequence** (`§0`) with checkable `*Done when*` completion criteria.
- **Self-Healing CLI & Pre-Flight Validation**: `medstat_cli.py` exposes `--schema` and `--validate-only <plan.yaml>`, returning structured JSON with `agent_remediation` hints for automatic self-correction.

---

## 5. Multi-Agent Subagents & Autonomous Verification

Specialized subagents are defined in `agents/` (and optionally installed globally under `~/.gemini/config/agents/` via `./scripts/install-skills.sh --global`) to provide autonomous verification, peer review, and domain validation:

- **`figure-tester`** (*Lead Figure QA & Verification Specialist*):
  - **Purpose**: Autonomous, exhaustive validation of clinical figures across all 7 figure families (Survival/CIF, Forest, Diagnostic/Prediction, Causal/Agreement, Study Flow, Vector Scientific Schematics, Diagnostics/Missingness), 5 journal house styles (`NEJM`, `JAMA`, `LANCET`, `BMJ`, `CLINICAL`), canvas column geometries (`single_col`, `one_half_col`, `double_col`, `docx`, `pptx`), and export bundle formats (PNG 300/600 DPI, TrueType PDF `fonttype=42`, SVG, audited `_source.csv`, Dual View Plotly HTML).
  - **QA Gates Enforced**:
    1. `qa_layout`: Automated bounding-box collision detection and axis label clipping prevention.
    2. `cvd_check`: Color Vision Deficiency contrast simulation across Deuteranopia, Protanopia, and Tritanopia.
    3. `assert_zero_phi_text`: Strict regex audit screening for patient identifiers (HN, Thai National ID, phone, DOB, honorific names).
    4. Mathematical flow reconciliation: Strict node count conservation for CONSORT 2025, PRISMA 2020 dual-stream, and STARD 2015.
  - **Execution Mode**: Runs both pytest suites (`tests/unit/test_all_figures_matrix.py`) and standalone figure generator matrices (`scripts/test_all_figures_matrix.py`), auditing artifact existence, byte sizes, vector conformance, and generating structured markdown audit reports.

---

## 6. Scientific Literature & Provenance-Verified Curation Adapters

- **`medstat.reporting.citations`** (`src/medstat/reporting/citations.py`): Pure-Python Zero-PHI schema adapter exporting `extraction.json`, `verification.json`, and optional `fact_check.json` conforming to `scientific-literature`'s `citations_viewer_mcp` (`load_audit`). Capability-conditionally surfaced in Antigravity (`BIBLIOGRAPHY` tab for Standard mode, `CLAIMS` tab for Full Polish; bare artifact or workspace-relative MCP paths) alongside full-suite `scientific-literature` search/verification routing (`citation-checker`, OpenAlex, PubMed, ClinicalTrials.gov, EuropePMC, openFDA, bioRxiv/medRxiv, arXiv, NCBI Taxonomy, UBERON) and standalone parity in `skills/_shared/references/evidence-pipeline.md` (ADR 89, ADR 90).
- **`medstat.meta.curation`** (`src/medstat/meta/curation.py`): Pure-Python provenance validator bridging `/dataset-curator` / `paper-finder` / `paper-processing` study records (`ingest_curated_meta_studies`) and PRISMA 2020 conservation equations (`reconcile_prisma_counts`) into `medstat.meta` and `medstat.figures.flow.prisma_2020`, with standalone parity in Cloud Recipe 24 (`skills/shinystat-cloud/references/recipes/07-validation-samplesize-meta.md`) and universal `/dataset-curator` extraction, verification (`verify_provenance.py`), scaling, and `scientific-literature_dataset_viewer` MCP lifecycle protocol in `skills/_shared/references/literature-curation.md` (ADR 89, ADR 90).
