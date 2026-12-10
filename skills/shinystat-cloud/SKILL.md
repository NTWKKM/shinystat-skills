---
name: shinystat-cloud
description: "Cloud-sandbox clinical biostatistics via standalone recipes, zero medstat install. Use in hosted sandboxes (ChatGPT, Claude.ai, Gemini) or when medstat is unavailable: Table 1, logistic regression, Firth, ordinal/GEE/splines, survival (Kaplan-Meier, Cox, Competing Risks), diagnostics (ROC, NRI/IDI), prediction validation (calibration, DCA, recalibration), causal inference (PSM, IPTW), agreement (Bland-Altman, ICC), meta-analysis, MICE, sample size, flow diagrams, journal figures, and reports (html, docx, pptx, md, pdf)."
---

# Shinystat Cloud: Autonomous Biostatistical Decision Agent

Execute clinical biostatistics via **Run Sequence** (§0) and **The 5 Decision Pillars** (§1) using standalone recipes, halting at **The Deterministic Grilling Gate** (§2).

---

## 0. Run Sequence

1. **Inspect**: Run **Pillar 1** **pre-flight** profile (`df.info()`, `df.describe().T.to_string()`, missingness, numeric `0/1` coding; `Recipe 8` when any model variable is missing, scope per §2.B). *Done when* every model variable's dtype, missingness count, and coding are printed in sandbox output.
2. **Ask**: Present one consolidated turn holding every triggered pre-flight gate (§2: `#1`–`#4`) plus every unspecified **Output Alignment Gate** axis (`#5a`–`#5d`) via `ask_question` when available. *Done when* the user has answered every triggered `#1`–`#4` question and `#5a`–`#5d` axis (or, for an explicitly non-interactive run, every triggered `#1`–`#4` gate has an explicit user decision and each unspecified Gate `#5` axis has its logged default recorded).
3. **Plan**: Map archetype to model (**Pillar 2**, [decision-heuristics.md §1](references/decision-heuristics.md#1-clinical-study-archetype-to-statistical-model-mapping)), load recipe (`references/recipes/`), compute **pre-flight** $\text{EPV}_{\text{binary}}$ / $\text{EPV}_{\text{Cox}}$ (**Pillar 3**; "N/A" if non-logistic/Cox), and build `RunManifest` + `primary` node ([analysis-lineage.md](references/analysis-lineage.md), [report-builder.md §4](references/report-builder.md#4-standalone-run-manifest--analysis-lineage)). *Done when* `Recipe #`, missingness (**Pillar 4**), EPV, manifest, and primary node are recorded.
4. **Execute**: Run **Pillar 3** recipes (or subagents per [subagent-protocol.md](references/subagent-protocol.md) on `#5d` **Subagent Offload**); repair provisional nodes (cap 2), freeze answered nodes, and branch sensitivity children (`plan_delta`). *Done when* models converge (no Recipe 11 Cox warnings) and diagnostics pass or carry remedies; halt at `#3`, `#4`, or `#7` (§2) mid-run.
5. **Render**: Generate **Pillar 5** 300/600 DPI figures in `#5b` **house style** and compile `#5a` deliverable via [report-builder.md](references/report-builder.md) ([evidence-pipeline.md](references/evidence-pipeline.md) if citations/#5c active; follow [analysis-lineage.md §8–§9](references/analysis-lineage.md#8-output-artifact-folder-layout); persist standalone `run_manifest.json` and `analysis_lineage.json` in `<run_output_dir>/` alongside the deliverable). *Done when* each primary estimate is plotted on disk (undefined primary estimates are exempt from plotting, provided the deliverable includes the `NaN` estimate and its fail-closed reason) and deliverable exists (In-Chat Summary: chat reply).
6. **Audit**: Run `verify_standalone_integrity` ([report-builder.md §3](references/report-builder.md#3-standalone-reporting-integrity-verification)) passing `delivered_text` (In-Chat Summary reply) with every data file written as `exported_files` (plus `manifest=`, `lineage=`, `data=`; audit a file's chat message too); re-run after any post-audit edit to an exported file, and check **§3**. *Done when* `passed == True` and every §3 box is verified.

---

## Context-Efficient Reference Routing (Progressive Disclosure)

Load only the recipe file and reference matching your active analytical branch:

### A. Statistical Code Recipes (`references/recipes/`): Recipe Index

| Recipe # | Recipe Title | Recipe File |
| :--- | :--- | :--- |
| **Recipe 1** | Table 1 Baseline Characteristics & SMD | `01-data-missing-table1.md` |
| **Recipe 2** | 2x2 Diagnostic Accuracy with Wilson Score & Log-Scale 95% CIs | `05-diagnostic-accuracy-agreement.md` |
| **Recipe 3** | Empirical ROC, Optimal Cutoff & DeLong 95% CIs | `05-diagnostic-accuracy-agreement.md` |
| **Recipe 4** | Model Calibration & Vickers Decision Curve Analysis (DCA) | `05-diagnostic-accuracy-agreement.md` |
| **Recipe 5** | Observer Agreement: Bland-Altman & ICC | `05-diagnostic-accuracy-agreement.md` |
| **Recipe 6** | Propensity Score Matching (PSM) & Balance | `04-causal-iptw-psm.md` |
| **Recipe 7** | Firth's Penalized Likelihood Logistic Regression | `02-regression-firth-ordinal.md` |
| **Recipe 8** | Little's MCAR Multivariate Missingness Test | `01-data-missing-table1.md` |
| **Recipe 9** | VanderWeele Sensitivity E-Value | `02-regression-firth-ordinal.md` |
| **Recipe 10** | Multivariable Logistic Regression Table | `02-regression-firth-ordinal.md` |
| **Recipe 11** | Survival Analysis: KM, Log-Rank & Cox PH | `03-survival-competing-risks.md` |
| **Recipe 12** | Multiple Imputation (MICE) & Rubin's Rules | `01-data-missing-table1.md` |
| **Recipe 13** | Publication HTML Table Renderer (NEJM / JAMA) | `01-data-missing-table1.md` |
| **Recipe 14** | IPTW Weighting & Weighted Balance | `04-causal-iptw-psm.md` |
| **Recipe 15** | Competing Risks (Aalen-Johansen CIF & Fine-Gray) | `03-survival-competing-risks.md` |
| **Recipe 16** | Diagnostic Risk Reclassification (NRI & IDI) | `06-reclassification-tdroc.md` |
| **Recipe 17** | Time-Dependent ROC: IPCW Estimator (AUROC(t)) | `06-reclassification-tdroc.md` |
| **Recipe 18** | TRIPOD+AI Bootstrap Internal Validation & Uniform Shrinkage | `07-validation-samplesize-meta.md` |
| **Recipe 19** | Model Recalibration & Updating (Logistic) | `07-validation-samplesize-meta.md` |
| **Recipe 20** | Prediction Sample Size (Riley 2020) & Diagnostic AUROC (Obuchowski 1998) | `07-validation-samplesize-meta.md` |
| **Recipe 21** | Proportional Odds Ordinal Logistic & Brant | `02-regression-firth-ordinal.md` |
| **Recipe 22** | Restricted Cubic Splines (Harrell RCS) | `02-regression-firth-ordinal.md` |
| **Recipe 23** | Clustered GEE with Robust Sandwich SEs, ICC & Design Effect ($\text{DEFF}$) | `02-regression-firth-ordinal.md` |
| **Recipe 24** | Fixed & Random-Effects Meta-Analysis (PRISMA) | `07-validation-samplesize-meta.md` |

Each file is self-contained except: E-values after `Recipe 6` / `Recipe 14` need `Recipe 9`; validation (`Recipe 18`–`19`) fits its model with `Recipe 10`.

> **Fallback:** If `references/recipes/` is unavailable, report that recipes are unavailable and stop.

### B. Methodological & Formatting References (`references/`)

| Need | Target File |
| :--- | :--- |
| Study design routing & assumption trees (§2.A–§2.K) | `references/decision-heuristics.md` |
| Statistical charts (ROC, Forest, KM, CIF, Love, Calibration, DCA) | `references/figures.md` |
| CONSORT / STROBE / PRISMA flow diagrams | `references/flows.md` |
| Journal typography, column widths & CVD palettes | `references/house-styles.md` |
| Schematic anatomical / conceptual vector illustrations | `references/illustration.md` |
| Multi-format report generators & integrity verifier | `references/report-builder.md` |
| Interactive Plotly specs for the HTML report (`build_plotly_*_spec`) | `references/report-plotly-specs.md` |
| Literature search, verification, extraction & citations (Gate #6) | `references/evidence-pipeline.md` |
| Full `/dataset-curator` extraction, benchmarks & Meta/PRISMA | `references/literature-curation.md` |
| Subagent execution & citation offload (Gate #5d) | `references/subagent-protocol.md` |
| Frozen primary, sensitivity deltas, repair cap & manifest (Gate #7) | `references/analysis-lineage.md` |

---

## 1. The 5 Decision Pillars (Cloud Sandbox Edition)

1. **Pillar 1: Data Reality Inspection (Autonomous Profiling)**
   - Run **pre-flight** checks on geometry, headers, dtypes, missingness, and distributions (`df.info()`, `df.describe()`), isolating cohorts from embedded summaries, multi-line headers, and Thai/regional text.
   - Choose summaries by shape (Mean (SD) symmetric; Median [IQR] when skewed per `pd.Series.skew()`) and tests by design/estimand (Mann–Whitney U tests rank-sum shifts, not medians, if group shapes differ).
   - Compute **pre-flight** $\text{EPV}_{\text{binary}}$ or $\text{EPV}_{\text{Cox}}$ once outcome and event coding are clear (or after **Gate #1 / #2**).

2. **Pillar 2: Research & Estimand Triangulation (Autonomous Selection)**
   - Align PICO/PECO and clinical archetype via [decision-heuristics.md §1](references/decision-heuristics.md#1-clinical-study-archetype-to-statistical-model-mapping).
   - **Effect Scale**: One headline measure per estimand (requested, else OR logistic / HR Cox); one stated unit per continuous predictor—per 10 years (age in years), per 1 SD (other continuous), or `"unit not stated"` if data omits units (never invent units)—across tables, text and figures.

3. **Pillar 3: Adaptive Standalone Python Scripting (Autonomous Biostatistical Authority)**
   - **Cloud Sandbox Protocol**: Run standalone `references/recipes/` (`Recipe 1`–`Recipe 24`, no `medstat` imports) via `uv run --with pandas --with numpy --with scipy --with statsmodels --with scikit-learn --with lifelines --with matplotlib python <script.py>` (avoid chaining `mkdir && uv run`).
   - **Subagent Context-Offload**: When **Subagent Offload** is selected at **Gate #5d**, execute [subagent-protocol.md](references/subagent-protocol.md).
   - **EPV & Sparse-Data Routing** ([decision-heuristics.md §2.A](references/decision-heuristics.md#a-events-per-variable-epv-sparse-data--separation)):
     - $\text{EPV}_{\text{binary}} = \min(N_{\text{events}}, N_{\text{non-events}}) / P_{\text{parameters}}$; $\text{EPV}_{\text{Cox}} = N_{\text{failures}} / P_{\text{parameters}}$ ($k-1$ factor levels and spline df; no intercept).
     - Monotone separation $\longrightarrow$ **Grilling Gate #3** (§2). For $\text{EPV}_{\text{binary}} \ge 10$ without separation: `Recipe 10`. For $\text{EPV} < 10$ without separation: `Recipe 7` (Firth logistic) for etiological ORs, L2 shrinkage for prediction, or scale-aware L2 Cox (`Recipe 11`) / risk score reduction for survival.
   - **Autonomous Upgrades & Diagnostics** (load only the active branch in `decision-heuristics.md`):
     - *Observational causal (`Recipe 6` PSM, `Recipe 14` IPTW, `Recipe 9` E-values)* $\longrightarrow$ [§2.D](references/decision-heuristics.md#d-observational-causal-inference-psm-vs-iptw-vs-overlap-weights).
     - *Survival PH remedies (`Recipe 11`) & competing risks (`Recipe 15` CIF, csHR, Fine-Gray SHR)* $\longrightarrow$ [§2.E](references/decision-heuristics.md#e-time-to-event-analysis-under-competing-risks--proportional-hazards-violations).
     - *Reclassification (`Recipe 16` NRI & IDI, `Recipe 3` paired DeLong) & IPCW tdROC (`Recipe 17`)* $\longrightarrow$ [§2.F](references/decision-heuristics.md#f-diagnostic-risk-reclassification--incremental-value), [§2.G](references/decision-heuristics.md#g-time-dependent-roc-in-longitudinal-follow-up).
     - *TRIPOD+AI bootstrap (`Recipe 18`), calibration/DCA (`Recipe 4`), recalibration (`Recipe 19`) & sample size (`Recipe 20`)* $\longrightarrow$ [§2.H](references/decision-heuristics.md#h-tripodai-prediction-model-internal-validation--uniform-shrinkage), [§2.I](references/decision-heuristics.md#i-minimum-sample-size-for-clinical-prediction-models-riley-et-al-2020).
     - *Ordinal & Brant (`Recipe 21`), Harrell RCS (`Recipe 22`), clustered GEE $\text{DEFF}$ (`Recipe 23`) & meta-analysis (`Recipe 24`)* $\longrightarrow$ [§2.K](references/decision-heuristics.md#k-ordinal-regression-restricted-cubic-splines-clustered-gee--meta-analysis).

4. **Pillar 4: Biostatistical Safety Invariants**
   - **Numeric 0/1 Encoding**: Map binary/survival events to `0/1` (`1 = Event`, `0 = Non-event / Censored`) and competing risks to `0 = Censored, 1 = Event of Interest, 2+ = Competing Event` during **pre-flight** cleaning.
   - **Sample Retention Flow**: Track **reconciled** *($N_{\text{initial}} = N_{\text{excluded}} + N_{\text{analyzed}}$)* cohort retention across every step.
   - **Identifier-Free Exports**: Exported data files carry no patient identifier column.
   - **Zero Silent Deletion & Missing-Data Routing** ([decision-heuristics.md §2.B](references/decision-heuristics.md#b-missing-data-strategy)):
     - Run **pre-flight** Little's MCAR test (`Recipe 8`; $H_0: \text{MCAR}$); name tested variables (untested or df 0 ≠ MCAR). Missing primary outcomes $\longrightarrow$ **Grilling Gate #1**.
     - *Triage*: $< 5\%$ complete-case with sensitivity notes; $5\%\text{--}40\%$ MAR $\longrightarrow$ [Recipe 12](references/recipes/01-data-missing-table1.md#12-multiple-imputation-by-chained-equations-mice--rubins-rules) ($M = \max(10, \lceil \max\%\text{ missing} \rceil)$ for $\le 30\%$, $M \ge 20$ for $> 30\%$) primary, Complete-Case sensitivity; $> 40\%$ exposure or covariate missingness or plausible MNAR $\longrightarrow$ **Grilling Gate #4** (§2).
   - **Standard CIs**: Wilson score 95% CIs (`Recipe 2`), DeLong CIs (`Recipe 3`), exact F CIs (`Recipe 5`), profile likelihood CIs (`Recipe 7`).

5. **Pillar 5: Reporting Integrity, Publication Figures & Multi-Format Documents**
   - **Figures & House Styles (300/600 DPI)**: Statistical plots (300 DPI) in [figures.md](references/figures.md); **house styles** (`NEJM`, `JAMA`, `LANCET`, `BMJ`, `CLINICAL`, `OKABE_ITO`) and TrueType PDF (`fonttype=42`) in [house-styles.md](references/house-styles.md); **reconciled** study flows (600 DPI) in [flows.md](references/flows.md); **schematic** illustrations (600 DPI) in [illustration.md](references/illustration.md).
   - **Multi-Format Export & Citations**: Read [report-builder.md](references/report-builder.md) to compile `.html`, `.docx`, `.pptx`, `.pdf`, or `.md` deliverables (`generate_html_report`, `generate_docx_report`, `generate_pptx_report`, `generate_pdf_report`, `generate_markdown_report`) and run [evidence-pipeline.md](references/evidence-pipeline.md) for citations.
   - **Integrity Verification**: Run `verify_standalone_integrity` ([report-builder.md §3](references/report-builder.md#3-standalone-reporting-integrity-verification)) for **Zero-PHI**, causal/E-value caveats, and traceability (`len(untraced_numbers) == 0`).

---

## 2. The Deterministic Grilling Gate

### Autonomous Execution (Decide, Execute, and Document)
- Decide routine biostatistical mechanics autonomously: test choice, Mean (SD)/Median [IQR], PH/Brant tests, low-EPV penalization, $< 40\%$ MAR, splines, Youden cutpoints, NEJM/JAMA/APA table styling.

### Situations Requiring Mandatory Grilling / Inquiry
After **Pillar 1** pre-flight, ask all triggered gates (`#1`–`#4`; `#4` for $> 40\%$ missingness or clinically plausible MNAR without sensitivity analysis, plus unspecified `#5` axes) in a **single consolidated turn**, one question per gate/axis (computing EPV after `#1`/`#2` resolution). When your tools include `ask_question`, send the consolidated turn through it (recommended option first; split if capped, naming extra options in text; subagents: reply in plain text, never `send_message` to parent). **NEVER assume defaults or infer non-interactive mode from detailed statistical instructions**—wait for the user/caller, or skip Gate #5 ONLY when the prompt explicitly authorizes an **explicitly non-interactive run** AND specifies `#5a`–`#5d` (logging any chosen defaults). If `#2`–`#4` first found mid-run, `#6`, or `#7` triggers, halt directly (**Direct in Main Agent**) or per [subagent-protocol.md](references/subagent-protocol.md) (**Subagent Offload**):
1. **Outcome, Event Direction, or Missing Outcome Ambiguity**: Primary event definition, censoring code, pooled effect scale (log ratio vs difference), biomarker direction not fixed by [decision-heuristics.md §2.C](references/decision-heuristics.md#c-diagnostic-test-directionality--cutpoint-selection), or missing primary outcome disposition is unspecified.
2. **Proposal vs Data Geometry Mismatch**: Survival modeling without follow-up time/censoring status, clustered modeling without cluster IDs, or a flow diagram arm without observed receipt/analysis counts.
3. **Severe Sparse Data & Monotone Separation**: Monotone separation in logistic or Cox regression; confirm between Firth/penalized estimation (`Recipe 7` / `Recipe 11`) vs covariate reduction.
4. **High Missingness ($> 40\%$) or Plausible MNAR without Sensitivity Analysis**: Missingness $> 40\%$ in the exposure or any covariate (Little's test cannot lift it) or clinically plausible MNAR lacks a pattern-mixture / delta-adjustment sensitivity analysis.
5. **Output Alignment Gate** (Mandatory Inquiry per Unspecified Axis): Gate #5 has four independent **axes**. Ask one separate question per axis the prompt leaves unspecified, listing every option (auto-activating Gate #6 Full Polish when the prompt explicitly requests literature evidence, e.g. "หาหลักฐานมาประกอบ", "find evidence"):
   - **5a. Deliverable Format**: **(Recommended) Self-Contained HTML Report (`.html`) with Dual / Toggle View**, **Word (`.docx`)**, **PowerPoint (`.pptx`)**, **PDF (`.pdf`)**, **Markdown (`.md`)**, or **In-Chat Summary**.
   - **5b. Figure House Style** ([house-styles.md](references/house-styles.md)): **(Recommended) `NEJM`**, `JAMA`, `LANCET`, `BMJ`, `CLINICAL`, or `OKABE_ITO` (CVD-safe); offer each as its own option.
   - **5c. Manuscript Polish Mode** ([evidence-pipeline.md](references/evidence-pipeline.md)): **(Standard) Skip Polish (User-Scoped References)** (Step 2A; omit References if none provided) vs **(Optional) Full Publication Polish (Execute Gate #6)** (Steps 1–5).
   - **5d. Execution Context Mode** (**HARD STOP — DO NOT SKIP**: *ask when unspecified, tools include a subagent tool, e.g. `invoke_subagent`, `Agent`, or `Task`, and the run fits ≥2 distinct estimands (a primary model and its sensitivity re-fits count as one) or uses Full Polish, even when every other axis is specified; otherwise record **Direct in Main Agent***): **(Recommended for multi-model/polish runs) Subagent Offload** ([subagent-protocol.md](references/subagent-protocol.md)) vs. **Direct in Main Agent**.
6. **Polish Grilling Gate (Evidence-Base Verification & Superscript Citations)**: Route all literature search, verify, extract & citing via [evidence-pipeline.md](references/evidence-pipeline.md) & [literature-curation.md](references/literature-curation.md) (`scientific-literature` MCPs & `dataset-curator`); halt on unverified/retracted/contradicted sources (Anti-Phantom Citation).
7. **Repair Cap (2 Provisional Failures)**: Halt and ask user after 2 consecutive un-answered repairs on a node or a repeated setup error ([analysis-lineage.md §4](references/analysis-lineage.md#4-repair-cap-2-attempts--gate-7)).

---

## 3. Completion Criteria

Complete when every box is verified against an artifact or tool output:
- [ ] **Pre-Flight Data Audit**: Model dtypes, missingness, summary, numeric `0/1` (`0/1/2+`) coding, and **pre-flight** $\text{EPV}_{\text{binary}}$ / $\text{EPV}_{\text{Cox}}$ ("N/A" if unused) in sandbox output.
- [ ] **Grilling Gate Resolution**: Triggered **Grilling Gate** (`#1`–`#4`) conditions have explicit user decisions before final modeling.
- [ ] **Deliverable Format, House Style & Polish Mode Aligned**: Format, **house style**, polish, and execution context mode confirmed via prompt, Gate `#5`, or logged defaults (explicitly non-interactive run); under **Subagent Offload**, Main-Agent verification and external / `.scratch_checkpoint/` cleanup ([subagent-protocol.md](references/subagent-protocol.md)) done.
- [ ] **Evidence & Reference Grounding**: Citations satisfy [evidence-pipeline.md](references/evidence-pipeline.md) (`Gate #6`).
- [ ] **Model Convergence & Diagnostics**: Script exits `0`; models converge (`converged == True`, or warning-free Recipe 11 Cox) with finite CIs; diagnostics pass or carry remedies; separation resolved (**Gate #3**).
- [ ] **Reconciled Cohort Retention**: Every step records a **reconciled** `retention_audit` dict.
- [ ] **Exhaustive Tables**: Primary and sensitivity models (MICE primary, complete-case for $5\%\text{--}40\%$ missingness) formatted into 3-rule tables (`Recipe 13`) with estimates, 95% CIs, $P$-values, and units.
- [ ] **Methods & Retention Narrative**: Dedicated Statistical Methods and cohort retention flow sections written in narrative.
- [ ] **Traceable Figures & Deliverable**: Statistical (300 DPI) and **reconciled** flow / **schematic** figures (600 DPI) in **house style** with TrueType PDF (`fonttype=42`), **Zero-PHI**, **schematic** disclaimer, and **traceable** `_source.csv`; deliverable on disk if `#5a` requested one (In-Chat Summary: chat reply).
- [ ] **Lineage & Manifest**: `has_manifest == True`, `lineage_violations == []`, primary `answered` and frozen, sensitivity `plan_delta` recorded, `data=` hash matches.
- [ ] **Pillar 5 Integrity Audit Passed**: `verify_standalone_integrity(narrative_text, results_dict, table_dfs, allowed_untraced=..., study_design=study_design, manifest=..., lineage=..., data=...)` ([report-builder.md §3](references/report-builder.md#3-standalone-reporting-integrity-verification)) returns `passed == True`:
  1. *Zero-PHI*: `len(phi_violations) == 0` across narrative and tables; synthetic IDs only.
  2. *Numerical Traceability*: `traceability_passed == True` (`len(untraced_numbers) == 0`, `allowed_untraced` whitelisted) plus table-to-results reconciliation against `results_dict`.
  3. *Causal & E-value Check*: `has_causal_caveat == True` for observational/causal runs or causal claims.
