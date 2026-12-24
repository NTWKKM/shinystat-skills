# CONTEXT.md — Domain Vocabulary & Naming Diary

Domain vocabulary, mathematical definitions, entity models, and clinical conventions for `medstat-core`.

## 1. Domain Terminology

| Term | Symbol / Code | Definition & Clinical Context |
| :--- | :--- | :--- |
| **Complete-Case** | `complete-case` | Analysis restricted exclusively to records with zero missing values. Validity is conditional on assessing the missingness mechanism, target estimand, and sensitivity analysis; may also be appropriate when missingness is trivial and clinically uninformative, rather than stating validity strictly under MCAR. |
| **MICE** | `mice` | Multiple Imputation by Chained Equations. Iterative imputation using series of regression models under Missing at Random (MAR). |
| **Sample Flow Tracker** | `SampleFlowTracker` | CONSORT/STROBE audit tracker recording participant transitions: $N_{\text{initial}} \to N_{\text{excluded}} \to N_{\text{analyzed}}$. |
| **Standardized Mean Difference** | `SMD` | Difference in means or proportions divided by pooled standard deviation. Evaluates baseline balance; $\text{SMD} < 0.10$ signifies negligible imbalance. |
| **Firth Penalization** | `firth` | Penalization of the log-likelihood by Jeffrey's invariant prior $\frac{1}{2}\ln\lvert I(\beta)\rvert$, removing first-order bias and resolving monotone separation in small/sparse cohorts. |
| **Proportional Hazards** | `cox_ph` | Cox survival model assuming constant hazard ratios over time. Assessed in standard Cox CLI runs via Schoenfeld residual correlation test (`--schoenfeld`; Firth Cox runs do not compute this test); $p > 0.05$ indicates insufficient evidence against PH but does not establish proportionality — review residual plots and model context. |
| **Restricted Cubic Splines** | `rcs` | Piecewise cubic polynomials constrained to be linear past outer boundary knots, modeling non-linear biomarker curves. |
| **E-Value** | `e_value` | The minimum strength of association on the risk ratio scale that an unmeasured confounder must have with both exposure and outcome to fully explain away an observed association. |
| **Wilson Score Interval** | `wilson` | Asymmetric confidence interval for binomial proportions providing nominal coverage even near boundary proportions ($p \approx 0$ or $1$). |
| **DeLong Test** | `delong` | Non-parametric placement-value covariance estimation for ROC AUC standard errors and paired comparative testing. |
| **Decision Curve Analysis** | `dca` | Vickers decision-analytic metric evaluating clinical net benefit across threshold probabilities ($p_t$) against "Treat All" and "Treat None". |
| **Propensity Score Matching** | `psm` | Logistic regression modeling treatment probability followed by caliper-bounded nearest neighbor pairing. The propensity model is maximum-likelihood logistic by default or Firth when named (`ps_method`); a rank-deficient design raises for either method, and a separated or non-converging `logistic` fit raises while `firth` returns scores only when its estimates are finite and converged (ADR 82). |
| **Limits of Agreement** | `bland_altman` | Bland-Altman interval $\bar{d} \pm 1.96 \cdot s_d$ containing 95% of paired measurement differences, accompanied by Bland–Altman (1999) large-sample approximate CIs. |
| **Intraclass Correlation** | `icc` | Variance partition ratio quantifying reliability and agreement among clinical observers based on two-way ANOVA decomposition. |
| **DerSimonian-Laird** | `dl` | Non-iterative method of moments estimator for between-study variance ($\tau^2$) in random-effects meta-analysis. |
| **Egger's Test** | `egger` | Linear regression of standardized effect against precision; the **intercept** (not the slope, which estimates the pooled effect) tests funnel plot asymmetry and publication bias. |
| **Brier Score** | `brier_score` | Mean squared prediction error for probabilistic forecasts ($\text{Brier} = \frac{1}{N}\sum(y_i - \hat{p}_i)^2$); lower is better. Scaled Brier adjusts for baseline prevalence. |
| **Calibration Slope** | `calibration_slope` | Logistic recalibration coefficient: ideal slope = 1. Slope $\lt 1$ indicates overfitting; slope $\gt 1$ indicates underfitting. Paired with calibration intercept (ideal = 0). |
| **Integrated Calibration Index** | `ici` | Austin & Steyerberg (2019) mean absolute difference between LOWESS-smoothed observed and predicted probabilities, with E50, E90, and Emax quantiles. |
| **Hosmer-Lemeshow** | `hosmer_lemeshow` | Goodness-of-fit $\chi^2$ test across decile risk groups assessing logistic model calibration. Low power limits its use as a sole calibration indicator. |
| **Proportional Odds** | `proportional_odds` | Cumulative link model for ordinal outcomes assuming equal covariate effects across all threshold cuts: $\text{logit}(P(Y \ge j)) = \alpha_j + \beta^T X$. |
| **Brant Test** | `brant_test` | Wald-type hypothesis test (Brant 1990) assessing parallel slopes across ordinal cutpoints ($H_0: \beta_1 = \dots = \beta_{K-1}$). Omnibus and per-variable statistics. |
| **Cumulative Odds Ratio** | `cumulative_or` | Exponentiated slope $\exp(\beta)$ representing the odds ratio of being in a higher versus lower category per unit increase in predictor. |
| **Design Effect** | `design_effect` | Variance inflation factor from clustering: $\text{DEFF} = 1 + (\bar{m} - 1)\text{ICC}_{\text{cluster}}$. Quantifies effective sample size $N_{\text{eff}} = N / \text{DEFF}$. |
| **Cluster ICC** | `icc_cluster` | Intraclass correlation coefficient quantifying the proportion of total variance attributable to between-cluster differences in multi-center cohorts. |
| **Generalized Estimating Equations** | `gee` | Semi-parametric population-averaged regression accounting for within-cluster correlation using empirical robust (sandwich) standard errors. |
| **Random-Intercept Model** | `random_intercept` | Linear mixed-effects model decomposing outcome variance into fixed covariate effects and cluster-specific random shifts ($u_i \sim \mathcal{N}(0, \sigma_u^2)$). |
| **Shinystat Skill** | `shinystat` | Unified autonomous biostatistical intelligence skill that triangulates data reality with research questions, generates adaptive Python scripts, and enforces mandatory Grilling on ambiguity. |
| **Statistical Analysis Plan** | `SAP` | Formal specification of primary estimand, data cleaning/retention strategy, planned models, and reporting standards before execution. |
| **Gold Standard Validation** | `validate_gold_standard` | Pre-flight validation that drops missing values, rejects observed values outside $\{0, 1\}$ (and boolean types), and requires both classes only when `require_both_classes=True`. |
| **Primary Effect Extraction** | `extract_primary_effect` | Helper accepting an estimates map and returning a finite point estimate, or `np.nan` when no supported or unambiguous estimate is found. |
| **Zero-Variance SMD** | `smd_zero_variance` | Boundary condition in covariate balance: when pooled SD is 0 and group means differ, SMD is mathematically undefined and returns `np.nan` (rather than masking extreme imbalance as `0.0`), serialized as JSON `null`. |
| **Distinct Study Count** | `distinct_studies` | Independent sample size threshold ($k_{\text{distinct}} \ge 10$) and uniqueness verification enforced before running Egger's linear regression test to prevent spurious validity from multi-effect studies. |
| **Positional Boolean Masking** | `valid_mask` | Decoupling numpy design matrix slicing from pandas DataFrame index state via `.notna().to_numpy()` to prevent index misalignment across custom or non-standard indices. |
| **Autonomous Authority** | `autonomous_authority` | Agent mandate to independently execute sound biostatistical mechanics (normality testing, model upgrading to Firth/splines/GEE, missing data handling, 95% CIs) without halting to ask trivial user permission. |
| **Output Alignment Gate** | `output_alignment_gate` | Gate #5 inquiry asking one separate question per unspecified axis (5a deliverable format, 5b house style, 5c polish mode, 5d execution context when a subagent tool exists), recommending the Dual / Toggle View HTML report and `NEJM`. |
| **Dual / Toggle View** | `dual_toggle_view` | Publication architecture placing interactive Plotly.js charts as the primary active view, with a tab or toggle button to switch to "Publication 300 DPI Figure (Static)" for journal submission and downloads. |
| **Publication 300 DPI Figure** | `pub_static_figure` | Journal-compliant 300 DPI static figure rendered via Matplotlib with colorblind-safe palettes and Thai typography fallback chain (`Sarabun`, `Thonburi`, `Sukhumvit Set`). |
| **Inverse Probability Weighting** | `iptw` | Propensity score weighting reweighting observational cohorts to create pseudo-populations where treatment assignment is independent of measured baseline covariates. Weights enter outcome models as probability weights (robust sandwich variance), never as frequency weights. ATT / ATC truncation clips only the re-weighted group (the reference group keeps weight 1.0), identically in engine and Recipe 14. |
| **Propensity Estimands** | `ate_att_atc_ato` | Target causal estimands in IPTW: ATE (whole eligible population), ATT (treated population), ATC (control population), and ATO (Overlap Weights, emphasizing clinical equipoise). |
| **Effective Sample Size** | `kish_neff` | Kish's effective sample size $N_{\text{eff}} = \frac{(\sum w_i)^2}{\sum w_i^2}$ evaluating statistical precision loss and variance inflation induced by unequal weighting. |
| **Cumulative Incidence Function** | `cif_aalen_johansen` | Non-parametric event probability estimator under competing risks ($\text{CIF}_k(t) = \int_0^t \hat{S}(u^-) d\hat{\Lambda}_k(u)$), avoiding the systematic upward bias of $1 - \text{Kaplan-Meier}$; 95% CIs use the asymmetric log(−log) transform. |
| **Self-Contained Skill Vendoring** | `self_contained_skills` | Architectural pattern where `skills/shinystat/` and `skills/shinystat-cloud/` contain physically committed copies of shared references and the `medstat` core engine, eliminating broken symlinks and cross-directory dependencies when installed via package managers (`npx skills add`) or git clones. |
| **Skill Synchronization** | `sync_skills` | Deterministic synchronization script (`scripts/sync-skills.sh`) copying canonical SSOT assets (`src/medstat` and `skills/_shared/references/`) into vendored skill directories, enforcing zero git drift via `--check` in CI. |
| **Cause-Specific Hazard Ratio** | `cshr` | Cox model treating competing events as right-censored at failure time, estimating the instantaneous relative event rate among subjects currently event-free (etiological inference). |
| **Fine-Gray Hazard Ratio** | `fine_gray_shr` | Subdistribution hazard model maintaining subjects experiencing competing events in the risk set with decaying IPCW weights, estimating overall cumulative incidence (prognostic inference). |
| **Probability Conservation** | `cif_conservation` | Mandatory audit ensuring the sum of all cause-specific CIFs plus overall event-free survival probability equals unity ($\sum_k \text{CIF}_k(t) + \hat{S}(t) \approx 1.0$) across all follow-up horizons. |
| **Net Reclassification Improvement** | `nri` | Pencina et al. (2008, 2011) reclassification metric measuring net upward movement in events and net downward movement in non-events; supports both Category-Free (continuous) and Categorical NRI with $K \times K$ contingency matrices. |
| **Integrated Discrimination Improvement** | `idi` | Difference in discrimination slopes between updated and baseline risk models ($\text{IDI} = (\bar{p}_{\text{new}, e} - \bar{p}_{\text{old}, e}) - (\bar{p}_{\text{new}, ne} - \bar{p}_{\text{old}, ne})$). |
| **Time-Dependent ROC** | `time_dependent_roc` | Cumulative/Dynamic IPCW ROC estimator (Uno et al., 2007; Heagerty et al., 2000) evaluating longitudinal discrimination trajectories ($\text{AUROC}(t)$) across milestone horizons under right-censoring. |
| **TRIPOD+AI Internal Validation** | `bootstrap_internal_validation` | Harrell's bootstrap optimism correction protocol recommended by TRIPOD+AI (2024). Fits models in $B$ bootstrap resamples, tests on resamples and original cohort, and calculates optimism $\mathcal{O} = \frac{1}{B}\sum(M_{\text{boot}} - M_{\text{test}})$ to derive optimism-corrected performance ($M_{\text{apparent}} - \mathcal{O}$). |
| **Uniform Shrinkage Factor** | `shrinkage_factor` | Post-estimation shrinkage multiplier $\hat{s}$ (Copas 1983; van Houwelingen & le Cessie 1990) derived from average bootstrap calibration slope to prevent extreme overfitting in logistic models: $\hat{\beta}_{\text{shrunk}} = \hat{s} \cdot \hat{\beta}_{\text{orig}}$. |
| **Model Recalibration** | `recalibrate_prediction_model` | Model updating methodology (Steyerberg 2019) for validating prediction rules on new populations: Intercept-only updating (calibration-in-the-large, fixing slope $\beta=1.0$) vs Logistic recalibration (estimating updated $\alpha$ and $\beta$). |
| **Riley Sample Size Criteria** | `riley_sample_size` | Riley et al. (BMJ 2020; 368:m441) 4-criteria formulation for clinical prediction models: Criterion 1 (small margin in intercept), Criterion 2 (small MAPE $\le 0.05$), Criterion 3 (global shrinkage $\ge 0.90$), and Criterion 4 (small difference in apparent vs adjusted $R^2$). |
| **Obuchowski AUROC Power** | `diagnostic_auroc_sample_size` | Non-parametric sample size formulation for diagnostic ROC curves per Obuchowski (1998, 2004) and Hanley & McNeil (1982), accounting for case prevalence $\phi$ and control-to-case allocation ratio $R$. |
| **Reconciled** | `reconciled` | Mandatory mathematical integrity in flow diagrams: cohort participant counts must satisfy $N_{\text{parent}} - \sum N_{\text{excluded}} = \sum N_{\text{branches}}$ at every transition; any mismatch raises an immediate programmatic error. |
| **Traceable** | `traceable` | Numerical transparency invariant: every plotted point, error bar, and narrative figure coordinate originates from an audited `_source.csv` or `results_dict` within numerical tolerance ($\pm 0.02$). |
| **Schematic** | `schematic` | Conceptual medical and scientific illustrations (cells, tissues, wound stages, vessels, pathways) that depict biological principles without claiming to be diagnostic or patient-derived imaging. Mandates an automated conceptual disclaimer banner. |
| **House Style** | `house_style` | Publication-specific artwork and typography engines (`NEJM`, `JAMA`, `LANCET`, `BMJ`, `CLINICAL`, `OKABE_ITO`) using `ggsci`-inspired palettes, calibrated `TARGET_WIDTHS` (`single_col` 3.5", `one_half_col` 5.0", `double_col` 7.0", `docx` 6.5", `pptx` 11.5", `web` 7.5"), TrueType vector fonts (`pdf.fonttype=42`), and L-frame spines. |
| **Zero-PHI Compliance** | `zero_phi` | Complete prohibition of Protected Health Information (Hospital Numbers, Thai National IDs, telephone numbers, birth dates, and unmasked patient names) enforced via SSOT regex patterns (`medstat._phi.PHI_PATTERNS`) across tables, narratives, and figure annotations. |
| **Figure Verification Subagent** | `figure-tester` | Specialized autonomous subagent enforcing publication standards across all figure families, journal house styles, bundle formats, and multi-format outputs. |
| **Layout QA Collision Gate** | `qa_layout` | Automated post-render bounding-box collision detection evaluating overlapping text elements, legend encroachments, and margin clipping. |
| **Color Vision Deficiency Gate** | `cvd_check` | Contrast ratio and color discernibility verification simulating Deuteranopia, Protanopia, and Tritanopia color blindness on figure palettes. |
| **Schoenfeld Violator Remedy** | `schoenfeld_violator_remedy` | Mandatory rule (decision-heuristics.md §2.E, ADR 46) requiring that every covariate violating proportional hazards ($P \le 0.05$) carry an actionable remedy: stratification (`refit_cox_with_strata`) for nuisance covariates, or period-specific time-varying HR (`piecewise_hr`) or RMST for exposure. |
| **Bonferroni PH Multiplicity** | `bonferroni_ph_multiplicity` | Multiple-testing correction threshold $\alpha_{\text{Bonferroni}} = 0.05 / k$ for $k$ tested covariates, partitioning violations into strong ($P \le \alpha_{\text{Bonferroni}}$) and weak ($\alpha_{\text{Bonferroni}} < P \le 0.05$). Known limitation: rank time transform can miss non-monotone effects, requiring residual plot inspection (`plot_schoenfeld_residuals`). |
| **Piecewise Hazard Ratio** | `piecewise_hr` | Period-specific exposure HR estimation via counting-process episode splitting and lifelines `CoxTimeVaryingFitter`, taking standard errors strictly from model-based variance to avoid entry-time sandwich variance inflation. |
| **Polish Grilling Gate** | `polish_grilling_gate` | Optional gating checkpoint activated during report polish and manuscript review that reconciles narrative claims against analyzed data, verifies real-world literature evidence, and formats superscript citations. |
| **User-Scoped References** | `user_scoped_references` | Standard Mode reference boundary rule restricting the Reference list strictly to sources explicitly provided by the user (omitted if none provided), prohibiting unsolicited external citations in standard deliverables. |
| **Dynamic Bibliographic MCP Routing** | `dynamic_mcp_bibliographic_routing` | Automatic discovery and prioritized querying of available literature/medical MCP servers (e.g., PubMed, PRISMA, NEJM, Cochrane, Semantic Scholar) with graceful fallback to `search_web`. |
| **Online Empirical Comparison** | `online_empirical_comparison` | Mandatory verification querying online literature (MCPs/PubMed/search_web) for user-provided sources (even when local full text is provided) to extract authentic empirical benchmark effect sizes, control rates, and sample sizes when reported and supporting Discussion claims matching estimand, population, outcome, and time horizon; authenticated local full text with accepted provenance signal satisfies verification when online literature services are unavailable. |
| **Source-Appropriate Metadata** | `source_appropriate_metadata` | Bibliographic verification requiring fields appropriate to source type: journal articles (full author list, title, journal, year, volume, and pages or article number / e-locator, DOI); guidelines, consensus statements, and government reports (issuing body, title, year, version/report identifier, and official URL when no DOI exists); books/pre-DOI works (author/editor, title, publisher, year). |
| **Literature Enrichment** | `literature_enrichment` | Full Publication Polish mode feature actively retrieving additional authentic, relevant published studies matching the user's research question, population, and findings to enrich the Discussion and References, extracting empirical figures only when directly supporting Discussion claims. |
| **Evidence Grounding** | `evidence_grounding` | Verification of cited literature against authoritative sources (WebSearch, PubMed, medical MCP databases) to ensure factual accuracy and alignment with narrative claims. |
| **Superscript Citations** | `superscript_citations` | In-text citation formatting in sequential Vancouver / ICMJE style (`<sup>1</sup>`, native Word `.docx` superscript runs, Markdown footnotes) linked to an audited reference list. |
| **Anti-Phantom Citation** | `anti_phantom_citation` | Mandatory zero-hallucination invariant prohibiting fabricated studies, synthetic DOIs, or misattributed literature claims; fails closed with an explicit halt when verification is unavailable from both online services and authenticated local full text carrying an accepted provenance signal. |
| **Zero-PHI Literature Query Boundary** | `zero_phi_literature_boundary` | Privacy invariant prohibiting the transmission of raw user materials, clinical-note text, or patient identifiers (HN, name, DOB, Thai National ID, phone) to external literature MCPs or web searches, requiring queries to be constructed exclusively from de-identified bibliographic metadata and medical concept descriptors. |
| **Subagent Context-Offload Protocol** | `subagent_context_offload` | Capability-conditional execution mode (`subagent-protocol.md`) selected at Grilling Gate #5 when the runtime exposes a subagent tool. Dispatches parallel literature verification (`Subagent A`) and biostatistical execution (`Subagent B`) via an on-disk Zero-PHI `sap_handoff.json` contract, enforces mid-run `HALT_FOR_GRILLING_GATE` role-specific checkpointing (`checkpoint_state_<role>.json`) with external restricted row-level staging outside `<output_dir>`, and mandates independent Main-Agent on-disk integrity verification. |
| **Run Sequence** | `run_sequence` | Ordered 6-step execution spine (`SKILL.md §0`: `1. Inspect` -> `2. Ask` -> `3. Plan` -> `4. Execute` -> `5. Render` -> `6. Audit`), where each step ends on an observable `*Done when*` completion criterion and delegates reference rules to Pillars 1–5 and Gate §2. |
| **Run Manifest** | `RunManifest` | Zero-PHI provenance record capturing `data_sha256` (column-order independent, row/dtype-sensitive), `n_rows`, `n_cols`, `plan_sha256`, `seed`, package versions, Python version, and `Asia/Bangkok` timestamp without paths or column names (ADR 87). |
| **Analysis Lineage** | `AnalysisLineage` | Directed provenance record tying the single pre-specified `primary` node to sensitivity-analysis child nodes via explicit `plan_delta` diffs and separately labelled `exploratory` nodes. |
| **Analysis Node** | `AnalysisNode` | Single analysis unit in `AnalysisLineage` carrying `node_id`, `role` (`primary` / `sensitivity` / `exploratory`), `question`, `plan`, `plan_sha256`, `parent_id`, `plan_delta`, `status` (`provisional` / `answered`), `headline`, and `failed_attempts`. |
| **Answered** | `answered` | Frozen terminal state of an `AnalysisNode` once a run yields an estimate (significant or non-significant) or `NaN` with an explicit fail-closed reason; answered nodes cannot be edited or repaired in place. |
| **Provisional** | `provisional` | Mutable pre-answer state of an `AnalysisNode` during script errors, non-convergence, or halted gates; repairable in place up to `REPAIR_CAP`. |
| **Plan Delta** | `plan_delta` | Sorted dictionary of dotted-path parameter/strategy differences (`(parent_val, child_val)`, using `"<absent>"` for added/removed keys) distinguishing a sensitivity child from its parent. |
| **Repair Cap** | `REPAIR_CAP` | Maximum of 2 provisional repair attempts on a single `AnalysisNode` (or a repeated setup failure across nodes) before halting and asking the user via Grilling Gate #7 (`RepairCapExceededError`). |
| **Exploratory Analysis** | `exploratory` | Post-hoc or data-driven analysis explicitly labelled hypothesis-generating; cannot parent sensitivity nodes and cannot be silently promoted to primary. |


---

## 2. Entity Models & Data Structures

- **`SampleFlowTracker`**:
  - `initial_count: int`
  - `exclusions: list[tuple[str, int]]` (reason, count)
  - `final_count: int`
  - `to_dict() -> dict[str, Any]`
- **`Estimate`**:
  - `term: str` (covariate name)
  - `label: str` (display name)
  - `point_estimate: float`
  - `ci_lower: float`
  - `ci_upper: float`
  - `p_value: float`
  - `metric: str` ("OR", "HR", "Beta", "MD")
- **`EstimateTable`**:
  - `estimates: list[Estimate]`
  - `meta: ModelMeta` (model type, outcome, sample flow counts)
- **`IPTWResult`**:
  - `df_weighted: pd.DataFrame` (cohort augmented with `propensity_score` and `weight`)
  - `weights: np.ndarray`, `propensity_scores: np.ndarray`
  - `effective_sample_size: float`, `effective_sample_size_treated: float`, `effective_sample_size_control: float`
  - `diagnostics: dict[str, Any]` (estimand, `ps_method`, stabilized, truncated, extreme weight flags, positivity violations)
  - Supports tuple unpacking: `df_weighted, diagnostics = iptw_result`
- **`CompetingRisksCIFResult`**:
  - `cif_table: pd.DataFrame` (time, CIF, Greenwood lower/upper CIs, standard error per event type)
  - `event_types: list[int]` (e.g. `[1, 2]`)
  - `horizons: dict[float, dict[int, dict[str, float]]]` (CIF estimates and 95% CIs at requested landmark times)
  - `overestimation_vs_km: dict[int, dict[float, float]]` (percentage point difference between Naive $1 - \text{KM}$ and Aalen-Johansen CIF)
  - `conservation_audit: pd.DataFrame` (verifies $\sum \text{CIF}_k + \hat{S} \approx 1.0$)
- **`DiagnosticResult`**:
  - `sensitivity: float`, `sensitivity_ci: tuple[float, float]`
  - `specificity: float`, `specificity_ci: tuple[float, float]`
  - `ppv: float`, `npv: float`
  - `lr_pos: float`, `lr_neg: float`, `dor: float`
- **`FigureResult`**:
  - `png_path: str` (path to 300/600 DPI exported image)
  - `alt_text: str` (accessibility text for web/markdown)
  - `caption: str` (publication caption with clinical/statistical notes)
  - `source_df: pd.DataFrame` (exact plotted data coordinates or flow/scene manifest)
  - `csv_path: str` (audit trail data export)
  - `vector_path: str | None` (path to TrueType PDF `fonttype=42` vector export)
  - `svg_path: str | None` (path to SVG vector export)
  - `qa: dict[str, Any] | None` (layout collision, clipping, and font-size QA results)
- **`ReportDocument` (Report IR)**:
  - `title: str`, `authors: list[str]`, `date: str`, `institution: str`, `study_design: str | None`
  - `blocks: list[Block]` (`HeadingBlock`, `ParagraphBlock`, `TableBlock`, `FigureBlock`, `CalloutBlock`)
  - `results_dict: dict[str, Any]` (immutable source of truth for narrative numbers)
  - `manifest: RunManifest | None`, `lineage: AnalysisLineage | None`, `cover_metadata: dict[str, str] | None` (cover-only Thai/English metadata exempt from narrative patient-PHI scan; ADR 91)
- **`ManuscriptProfile`**: Immutable preset (`ICMJE_LETTER`, `THAI_BOARD_A4`, `TCEP_THAI_2569`) defining page geometry, 4-slot OpenXML typography, abstract/page/table/ref limits, Vancouver issue-number rules, and board PDF submission checklists (ADR 91).
- **`OutcomePurityAudit` / `RepeatedObsAudit`**: Pre-flight bias audits detecting composite negative arms containing unverified rows (Wilson 95% CIs on Manski bounds) and repeated participant visits requiring first-visit sensitivity (ADR 91).
- **`CitationProfileAudit` / `PolishAuditReport` / `PaginationAuditResult`**: Profile-aware Gate #6 citation hygiene, pre-submission polish (placeholders, bilingual abstract numeric parity, CRF endpoint warnings, count caps, min-font XML audit), and two-layer DOCX pagination audit results (ADR 91).
- **`IntegrityReport`**:
  - `passed: bool`, `untraced_numbers: list[float]`, `phi_violations: list[str]`
  - `warnings: list[str]`, `has_methods: bool`, `has_retention_flow: bool`, `has_causal_caveat: bool`
  - `has_manifest: bool`, `lineage_violations: list[str]`, `polish_violations: list[str]`

---

## 3. Formatting & Precision Invariants

- **Intermediate Calculations**: Always retain full float precision (`float64`); never round intermediate numbers.
- **Odds / Hazard Ratios**: Display with 2 decimal places: `1.45 (95% CI, 1.12–1.88)`.
- **Percentages**: Display with 1 decimal place: `24.3%`.
- **P-Values**:
  - NEJM: $P = 0.04$, $P = 0.003$, $P < 0.001$ (with leading zero).
  - JAMA: $P = .04$, $P = .008$, $P < .001$ (no leading zero).
- **Units**: Must be explicitly rendered on continuous clinical variables (`mg/dL`, `mmHg`, `mL/min/1.73m²`).
- **Binary & Event Outcome Encoding**: Binary outcomes and survival event indicators must be strictly encoded as numeric `0` and `1` (`1 = Event`, `0 = Non-event`) across all CLI commands, YAML SAP specifications, and data cleaning pipelines. Text outcomes (`'Dead'`/`'Alive'`, `'Yes'`/`'No'`) are rejected to eliminate clinical event inversion.
- **Figure Standards**: 300 DPI minimum resolution, colorblind-safe palettes (Okabe-Ito / Tol), Thai typography fallbacks (`Sarabun`, `Thonburi`, `Sukhumvit Set`), and 1 figure per slide in presentation outputs.
- **Numerical Traceability**: All non-structural narrative numbers are audited against `results_dict` within a half-unit tolerance of the claimed decimal precision: `abs(val - kn) <= 0.5 * 10**(-d) + 1e-9`, where `d` is the number of displayed decimal digits ($d=0$ for integers; scientific notation derives `d` from mantissa decimals minus exponent). Percentage-scale matching against `kn * 100` is strictly restricted to tokens with an explicit `%` sign. Common structural constants (table/figure/tier/step counters, explicit $\alpha$-level thresholds accompanied by threshold keywords, CI levels, standard 0–100 scale constants, calendar years with bounded bibliographic/date context, bounded citation markers `<sup>12</sup>`, `[12]`, `^[12]`, `Ref 12`, `12. Author`, and P-value inequalities `<, <=, >, >=` verified against recorded p-values) are bypassed while preserving clinical values (`[250]`, `[12-15 days]`, `P = 0.001`). Strict zero-tolerance (`len(untraced_numbers) == 0`) is enforced for `passed = True`, with an optional explicit `allowed_untraced` whitelist audited under the identical half-unit decimal precision tolerance.
- **Zero-PHI Compliance**: Automated regex enforcement screens text, table cells, headers, and figure metadata for Hospital Numbers (`HN`), 13-digit Thai National IDs, phone numbers, dates of birth, and honorific-prefixed names (`Mr.`, `Mrs.`, `Ms.`, `Dr.`, `นาย`, `นาง`, `นพ.`, `พญ.`). Because arbitrary patient names without honorifics cannot be reliably detected by regex, automated passing does not prove absolute zero-PHI; manual de-identification review remains mandatory before external release.
- **Citations Viewer Audit Bundle**: The Zero-PHI JSON bundle (`extraction.json`, `verification.json`, optional `fact_check.json`) emitted by `medstat.reporting.citations.export_citations_viewer_audit` (and its `evidence-pipeline.md` Cloud parity helper) for Antigravity's `citations_viewer_mcp` sidecar.
- **Dual-Tier Citation Verification**: Gate `#5c` Standard Mode (user-provided references > 0) exports bibliography verification only (`tab="BIBLIOGRAPHY"`, no `fact_check.json`), whereas Full Publication Polish (Gate #6) adds full-text claim entailment (`fact_check.json`, `tab="CLAIMS"`).
- **Provenance-Verified Literature & Meta Curation (`/dataset-curator`)**: Universal fail-closed extraction of empirical benchmarks, trial metrics, and multi-paper study records (`literature-curation.md`, `medstat.meta.curation.ingest_curated_meta_studies` / Cloud Recipe 24) enforcing `NO EXTRACTION WITHOUT LOCAL FILES`, `No Abstract-Only Extraction`, non-empty `provenance`, `verify_provenance.py` (`<= 10` docs & `<= 100` pages auto-verified with `[0, 1]` bounding boxes), Zero-PHI screening, `scientific-literature_dataset_viewer` MCP relative/bare paths, and PRISMA 2020 count reconciliation (`reconcile_prisma_counts`) before pooling.
- **Universal Scientific Literature Routing**: All-pillar Tier 1 routing (`evidence-pipeline.md`, ADR 90) dispatching every literature search, reference/claim audit (`citation-checker` + `citations_viewer_mcp`), reference data extraction (`/dataset-curator` + `dataset_viewer`), and external citation through the complete `scientific-literature` plugin suite when installed, while preserving Gate `#5c` Standard Mode's zero-unsolicited-references boundary and Tier 2/3 offline/cloud fallbacks.
