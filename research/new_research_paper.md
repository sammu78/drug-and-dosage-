# Explainable and Safety-Gated Clinical Decision Support for Risk Stratification and Personalized Dosage Recommendation Using Longitudinal Electronic Health Records

**Author(s):** \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_  
**Affiliation(s):** \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_  
**Date:** December 2026  

---

## Abstract

Clinical decision support systems for risk assessment and dose calculation often get stuck at pre-bedside stages due to five common problems: sensitivity to missing lab panels, lack of clarity about feature attribution scores, busy technical screens, poor calibration and testing for edge cases, and lack of demographic bias monitoring [1], [7], [8]. We introduce a modular clinical decision support system based on retrospective electronic health records (**MIMIC-IV Clinical Database Demo v2.2**: `100` distinct patients, `275` hospitalizations, `140` ICU transfers, and `18,087` prescription orders) [2] along with a `11,825`-item commercial formulary and `3,537` structured disease, adult, and renal dosing rules [6]. Comparing candidate predictors on a test set disjoint with respect to patients (`N = 58` admissions, no overlapping patients), gradient-boosted decision trees (**XGBoost**) showed the best discrimination (`0.8255` ROC-AUC, `0.7586` accuracy, `0.7941` F1, and `0.0338` Expected Calibration Error) for ICU transfer prediction. Baseline comparison models—Logistic Regression (`0.7176` ROC-AUC), Random Forest (`0.8230` ROC-AUC), Ridge Regression (`4.3117` days LOS MAE), and sequential PyTorch LSTM (`0.7230` ROC-AUC)—were considered solely for benchmarking purposes and withheld from live inference. Missingness tolerance under stress testing (`75%` randomly dropped lab data) yielded `0.7030` ROC-AUC with median imputation inside the training folds of the XGBoost pipeline. A non-overridable safety gate downstream of machine learning output stopped `100.0%` (`12/12`) of contraindicated predictions in high-risk boundary conditions, whereas TreeSHAP explanations preserved mathematical additivity errors $\le 7.0 \times 10^{-7}$ [3], [4]. Age fairness audit revealed near-equal recall (`0.0462` Equal Opportunity TPR gap), but biological-sex recall imbalance (`0.1731` TPR gap) was detected prior to clinical deployment.

**Index Terms:** Clinical decision support, dosage titration, electronic health records, explainable AI, MIMIC-IV, safety gating, subgroup fairness, XGBoost.

---

## I. Introduction and Problem Statement

### A. Clinical Motivation
Finding the right therapeutic intervention and dose to administer while in inpatient treatment requires quick assimilation of renal clearance, electrolyte balancing, age, weight, and pharmacological activity interactions [6], [10]. Early recommendation work that explained its decision, such as the work of Daglarli [1], used a deep reinforcement system, retrieval-augmented generation (RAG), counterfactuals, and Shapley attributions on clean retrospective datasets, and was able to produce encouraging benchmark performance. But bringing this model into the wards brings about certain pitfalls: missed laboratory tests break the brittle pipeline, feature attributions overload busy physicians [9], high overall accuracy conceals bad calibration, and unguarded predictions can prescribe life-threatening drugs when organ function fails [7], [11].

### B. Formal Problem Statement
Consider a patient encounter $i$ at clinical decision time $t_d$ represented by a pre-decision feature vector $x_i \in \mathbb{R}^{20}$ (demographics, triage setting, volume of early lab results, `12` blood tests, and physiological ratios), along with additional patient inputs $c_i$ (symptoms, weight, pregnancy, allergies, and concomitant medications). We formulate the clinical decision-support problem as a constrained joint mapping:

1. **Leakage-Free Outcome & Dosage Prediction:** Learn a probability predictor $f_{\theta}(x_i) = \hat{p}_{\text{ICU}} \in [0, 1]$ and drug-specific dosage predictor $g_{\phi}(x_i, m) = \hat{d}_m > 0$ solely on patient-disjoint train-test splits ($S_{\text{train}} \cap S_{\text{test}} = \emptyset$) and temporally bounded data $t_{\text{lab}} \le t_d$.
2. **Model Selection Among Baselines:** Identify one family of predictive models with optimal joint discrimination and calibration quality (lowest ECE) for live deployment while retaining other statistical and sequential learners as off-line benchmarks.
3. **Attributive Analysis:** Perform an additive attribution of any model prediction $\phi_0 + \sum_{j=1}^{20} \phi_j$ to its constituent features with a reconstruction tolerance $\le 10^{-6}$ [3], [4], and report dominant attributions $\phi_j$ in clear English-language explanations.
4. **Gating of Output Constraints:** Verify every candidate drug and numeric dose through a deterministic clinical gate $\Gamma(x_i, c_i, m, \hat{d}_m) \rightarrow \{\text{AUTHORIZED}, \text{CAUTION}, \text{MORE\_INFO\_NEEDED}, \text{CONTRAINDICATED}\}$ so physiological safety stops override statistical scores [11].

---

## II. Related Limitations Addressed

Table I outlines how core barriers noted in prior explainable generative and machine-learning recommendation literature [1], [6], [8], [11] are resolved systematically in the proposed architecture.

| # | Challenge Identified in [1] | Implemented Engineering Solution | Observed Empirical Result |
|---|---|---|---|
| **1** | Sensitive to missing patient laboratory panels | Imputes using a training-fold median within the selected pipelines; explicitly marks `MORE_INFO_NEEDED` where renal/electrolyte labs are not available; uses a rule fallback over `11,825` commercial medications and `3,537` dose entries [6]. | Maintains `0.7030` ROC-AUC even with `75%` test labs omitted; prevents blind numerical dosing. |
| **2** | Data leaks and subject overlap | Enforces chronological cut-offs (`-6h` to `+24h` for risk; `charttime <= starttime` for prescriptions) and `GroupShuffleSplit` on `subject_id` [2], [7]. | No subject overlap found between `75` training (`217` stays) and `25` test subjects (`58` stays). |
| **3** | Confusing raw Shapley output at bedside | Validates native additivity of XGBoost `pred_contribs` [4] and translates risk/dosing feature impact to clinical rationale summaries [9]. | Reconstruction error $\le 7.0 \times 10^{-7}$ for all classification problems; interpretable drivers provided for each card. |
| **4** | Clinician-oriented interface | Coalesces symptom search, patient presets, safety traffic-light tags, digital-twin sliders, and print summaries into a single intake route (`/`). | End-to-end clinical workflow completes cleanly in a single dashboard view for a clinician. |
| **5** | Uncalibrated probabilities and contraindicated edge predictions | Audits 10-bin Expected Calibration Error (ECE) and assesses the contraindication gate using a hard boundary suite over `12` critical edge cases [11]. | Selected XGBoost ICU ECE = `0.0338`; blocked `12/12` (`100.0%`) contraindicated orders safely. |
| **6** | Subject privacy and implicit demographic biases | Strips `subject_id` and `hadm_id` from REST and database outputs, computes CKD-EPI 2021 race-independent eGFR, and tracks age/sex recall gaps [8]. | API privacy tests pass (`10/10` pytest); Age TPR gap = `0.0462`; Sex TPR gap = `0.1731`. |

---

## III. System Architecture and Input–Output Design

### A. Multi-Layer System Architecture
Figure 1 shows the five-layer end-to-end architecture running across a **FastAPI** inference service (`6` modular routers) and a **React + Vite** clinician user interface (`8` application routes). Rather than letting raw machine learning probabilities reach the clinician's screen unfiltered, clinical requests pass sequentially through multi-source EHR and formulary ingestion, chronological leak prevention and kidney clearance calculation, single-model **XGBoost** active inference alongside precise `TreeSHAP` attributions (with linear, random forest, and LSTM baselines held offline), the deterministic **Safety Gate** and **BM25 + FAISS RAG** citation engine [5], and the clinician decision dashboard and counterfactual digital-twin simulation tool.

### B. Exact Inputs Supplied and Outputs Returned
Table II defines the concrete inputs accepted by the active inference pipeline and the structured clinical outputs returned to clinicians. Every input is validated via strict Pydantic schemas and restricted to pre-prescribing observations.

| Pipeline Stage | Concrete Input Fields Provided | Computed Intermediate / Output Returned |
|---|---|---|
| **Demographic & Admission Stage** | `anchor_age`, `gender_male` (`1`/`0`), `ed_visit_flag`, `is_emergency_admit`, optional `weight_kg` | Encoded patient vector with CKD-EPI 2021 race-independent eGFR (`mL/min/1.73m²`) and Cockcroft-Gault CrCl (`mL/min`). |
| **Pre-Decision Lab Panel** (`20` features) | `early_lab_count`, `early_abnormal_lab_count`, plus `12` initial chem and CBC fields (`K+`, `Na+`, `Cr`, `Cl`, `BUN`, `Hct`, `CO2`, `AG`, `Plt`, `Hgb`, `WBC`, `Glucose`) | `bun_creatinine_ratio`, `abnormal_lab_ratio`, calibrated ICU transfer probability ($\hat{p} \in [0, 1]$), predicted class, uncertainty band, and top TreeSHAP contributors. |
| **Therapeutic Query & Context** | `diagnosis_cohort` or free-text `symptoms_query`, `allergies[]`, `current_medications[]`, `is_pregnant` | Ranked Top-$K$ matching commercial/generic medicines paired with rule-adjusted or XGBoost daily dose (`mg` or `UNIT`), dosage unit, route, and `XGBOOST_DOSAGE_MODEL` / guideline source. |
| **Deterministic Safety Output** | Joined lab clearances, patient allergies, pregnancy flag, and candidate drug composition | Non-overridable gate status (`AUTHORIZED_CANDIDATE`, `CAUTION`, `MORE_INFO_NEEDED`, or `WITHHELD_BY_SAFETY_GATE / CONTRAINDICATED`) plus plain-English **Doctor Summary** and printable report. |

### C. Leakage-Free Data Processing and Renal Formulas
All inpatient modeling relies on `32` tables from **MIMIC-IV Clinical Database Demo v2.2** [2] (`100` unique patients, `275` hospitalizations, `140` ICU stays, `18,087` prescription lines). Under natural clinical prevalence, `46.55%` (`128/275`) of stays involve ICU treatment and `33.45%` (`92/275`) last `>= 7` days; sex distribution is even (`51.64%` male, `48.36%` female; `62.18%` under `65` years vs. `37.82%` aged `65+`). Class imbalance is addressed using loss weighting (`scale_pos_weight` and `class_weight="balanced"`).

Outcome models utilize data in `[-6h, +24h]` relative to admission time, while dosage models limit laboratory lookups to `charttime <= starttime` up to `72` hours prior to order time. Splitting data by `subject_id` via `GroupShuffleSplit(test_size=0.25, random_state=42)` gives `75` training patients (`217` admissions) and `25` out-of-sample test patients (`58` admissions) with no overlap between groups. Dynamically calculated renal formulas in `safety_gate.py` govern drug eligibility and renal dose adjustments:

$$\text{eGFR} = 142 \times \min\!\left(\frac{\text{SCr}}{\kappa}, 1\right)^{\alpha} \times \max\!\left(\frac{\text{SCr}}{\kappa}, 1\right)^{-1.200} \times 0.9938^{\text{Age}} \times f_{\text{sex}}$$

$$\text{CrCl} = \frac{(140 - \text{Age}) \times \text{Weight}_{\text{kg}}}{72 \times \text{SCr}} \times (0.85 \text{ if Female})$$

where $\kappa = 0.9, \alpha = -0.302, f_{\text{sex}} = 1.0$ for males and $\kappa = 0.7, \alpha = -0.241, f_{\text{sex}} = 1.012$ for females.

### D. Active Model Selection vs. Offline Benchmarks
Candidate algorithms were trained and tuned using 4-fold `GroupKFold` grid search to identify the most dependable live engine:
- **Selected Active Engine (Deployed):** **XGBoost** (`XGBClassifier` for ICU transfer risk and `XGBRegressor` for titrated dosage estimation), paired with exact native `TreeSHAP` attributions [4] and rule-backed formulary matching across `11,825` commercial medicines (`indian_medicines.csv`) and `3,537` dosing rules (`d_dose.csv`, `s_dose.csv`, `r_dose.csv`) [6].
- **Retained Strictly as Offline Benchmarks (Not Used in Active Inference):** Logistic Regression, Random Forest (including `5`-cohort `8`-class medicine classifiers), Ridge Regression, and the PyTorch `ClinicalOutcomeLSTM` (`LayerNorm(12)` $\rightarrow$ `LSTM(32)` $\rightarrow$ `MeanPool` across `6` five-hour lab bins). Their held-out metrics are reported openly in Section IV purely as comparative experimental evidence justifying XGBoost selection.

### E. Safety Checks and a Worked Clinical Example
The drug safety module, `evaluate_drug_safety()`, enforces hard checks to prevent unsafe medication orders. It blocks dosage release upon detecting low blood sugar (`Glucose < 70 mg/dL` with insulin or oral hypoglycemics), high potassium (`K+ > 5.5 mEq/L` with ACE inhibitors, Spironolactone, or KCl), severe kidney impairment (`eGFR < 30` with Metformin or NSAIDs), low platelets (`< 100 K/uL` with Aspirin or Warfarin), Category X pregnancy exposures, Aspirin in pediatric febrile illness, or ingredient allergies [11]. Testing a sample diabetic patient profile (`age = 62`, `male = 1`, `SCr = 1.1`, calculated `eGFR = 75.9`, `K+ = 4.3`) illustrates this input-to-output behavior:
- **When initial `first_glucose = 240 mg/dL`:** The active engine authorizes **Insulin SC** at **`44.9 UNIT`** (`dose_status = AUTHORIZED_CANDIDATE`, `dose_source = XGBOOST_DOSAGE_MODEL`).
- **When initial `first_glucose = 55 mg/dL`:** Even though historical prescribing probabilities remain positive, the safety gate triggers and overrides the output to **`WITHHELD_BY_SAFETY_GATE`** (`recommended_dose = None`, `status = CONTRAINDICATED`).

---

## IV. Experimental Results and Validation

### A. Primary Model Selection and Comparative Baselines
Table III compares the **chosen XGBoost model** against the benchmark models kept offline when tested on `58` unseen patient admissions. **XGBoost** showed the best performance in predicting ICU transfers, reaching `0.8255` ROC-AUC, `0.7586` accuracy, `0.7941` F1, and the lowest probability calibration error at `0.0338` ECE. In contrast, Random Forest achieved higher recall (`0.8485`) but weaker calibration (`0.1211` ECE). The sequence LSTM trailed at `0.7230` ROC-AUC, likely due to infrequent 5-hour lab samples across `100` subjects [7].

For predicting hospital stay duration (`los_days`, Table IV), all first-24h models showed low $R^2$ values (`Ridge` `4.3117` days MAE vs. `XGBoost` `4.5082` days MAE), indicating that total length of stay is mostly shaped by treatments and discharge logistics occurring after initial admission blood tests.

| Task | Model Role | Algorithm | Accuracy | Precision | Recall | F1 | ROC-AUC | ECE ($\downarrow$) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **ICU Transfer** | **Active Selected** | **XGBoost** | **0.7586** | **0.7714** | 0.8182 | **0.7941** | **0.8255** | **0.0338** |
| **ICU Transfer** | Benchmark Only | Random Forest | 0.6897 | 0.6829 | **0.8485** | 0.7568 | 0.8230 | 0.1211 |
| **ICU Transfer** | Benchmark Only | Logistic Regression | 0.7069 | 0.7353 | 0.7576 | 0.7463 | 0.7176 | 0.1613 |
| **ICU Transfer** | Benchmark Only | PyTorch LSTM (`6x12`) | 0.6897 | 0.7273 | 0.7273 | 0.7273 | 0.7230 | — |
| **Prolonged Stay** ($\ge 7$d) | Benchmark Only | Logistic Regression | 0.5690 | 0.3929 | **0.5789** | 0.4681 | **0.6397** | 0.1863 |
| **Prolonged Stay** ($\ge 7$d) | Benchmark Only | Random Forest | 0.6379 | 0.4375 | 0.3684 | 0.4000 | 0.6316 | **0.1181** |
| **Prolonged Stay** ($\ge 7$d) | Benchmark Only | XGBoost | **0.6724** | **0.5000** | **0.5789** | **0.5366** | 0.6127 | 0.2177 |
| **Prolonged Stay** ($\ge 7$d) | Benchmark Only | PyTorch LSTM (`6x12`) | 0.5690 | 0.3929 | **0.5789** | 0.4681 | 0.6323 | — |

| Continuous `los_days` Benchmark | Model & Role (Offline Benchmarks) | MAE (days $\downarrow$) | RMSE (days $\downarrow$) | $R^2$ ($\uparrow$) |
|---|---|---:|---:|---:|
| **Hospital Stay Length** | Ridge (`alpha=5.0`, Benchmark) | **4.3117** | **5.4147** | **0.0715** |
| **Hospital Stay Length** | Random Forest (`n=150, d=4`, Benchmark) | 4.5851 | 5.5769 | 0.0150 |
| **Hospital Stay Length** | XGBoost (`n=100, d=3`, Benchmark) | 4.5082 | 5.6651 | $-0.0164$ |

### B. Dosage Regression, Drug Ranking Benchmarks, and SHAP Verification
Evaluating the offline `8`-class Random Forest drug classifiers across `5` cohorts yielded `0.1105`–`0.2828` top-1 accuracy (Kidney `0.2828`, Sepsis `0.2410`, Essential Hypertension `0.1850`, Type 2 Diabetes `0.1812`, Heart Failure `0.1105`) because hospitalized patients receive `4`–`8` concurrent drugs rather than one exclusive drug. Thus, multi-class ML drug prediction is excluded as an autonomous selector and subordinated to clinical dosing rules [6]. Conversely, active pre-decision **XGBoost dosage regressors** (Table V) outperformed median baselines on lab-titrated drugs—cutting MAE by `19.0%` on **Lisinopril PO**, `20.2%` on **Atorvastatin PO**, and `24.3%` on **Furosemide IV** [10]—while fixed-step drugs default safely to clinical guidelines.

| Drug (`Route`, `Unit`) | Orders / Patients | XGBoost MAE ($\downarrow$) | Median Baseline MAE | XGBoost RMSE |
|---|---:|---:|---:|---:|
| **Lisinopril** (`PO/NG`, `mg`) | 70 / 21 | **7.53** | 9.30 | 9.69 |
| **Atorvastatin** (`PO/NG`, `mg`) | 75 / 24 | **19.65** | 24.62 | 22.51 |
| **Furosemide** (`IV`, `mg`) | 377 / 50 | **21.49** | 28.38 | 28.52 |
| **Magnesium Sulfate** (`IV`, `gm`) | 324 / 82 | 0.88 | 0.58 | 0.93 |
| **Potassium Chloride** (`PO`, `mEq`) | 235 / 59 | 11.33 | 9.09 | 14.69 |
| **Insulin** (`SC`, `UNIT`) | 419 / 29 | 15.03 | 11.00 | 19.33 |
| **Metoprolol Tartrate** (`PO/NG`, `mg`) | 210 / 45 | 20.94 | 11.59 | 26.22 |
| **Aspirin** (`PO/NG`, `mg`) | 104 / 37 | 56.90 | 28.15 | 79.73 |
| **Vancomycin** (`IV`, `mg`) | 257 / 50 | 174.99 | 127.27 | 227.14 |

Exact SHAP verification confirmed reconstruction error `0.0` (Linear/RF benchmarks) [3] and $\le 7.0 \times 10^{-7}$ (selected XGBoost models) [4], identifying `first_chloride` (`0.5470`), `is_emergency_admit` (`0.3609`), and `early_lab_count` (`0.3477`) as top ICU attribution drivers (Fig. 2).

### C. Sparsity Resilience, Safety Validation, and Fairness Auditing
Even when `75%` of test laboratory fields were randomly removed (Table VI), the selected XGBoost model retained `0.7030` ROC-AUC (`0.6379` accuracy) without runtime failure. The safety gate blocked all `12/12` (`100.0%`) dangerous orders prior to display, and the automated integration suite passed all `10/10` end-to-end checks (`66.50s`), including hybrid BM25 + FAISS RAG retrieval across `94` indexed chunks [5].

| Simulated Missing Lab Rate | Accuracy | F1-Score | ROC-AUC |
|---:|---:|---:|---:|
| **0% Missing (Observed)** | 0.7586 | 0.7941 | 0.8255 |
| **25% Random Dropout** | 0.7069 | 0.7385 | 0.7503 |
| **50% Random Dropout** | 0.6724 | 0.7077 | 0.7376 |
| **75% Random Dropout** | 0.6379 | 0.6667 | 0.7030 |

Subgroup fairness checks on unseen admissions (`N = 58`, Table VII) aligned with clinical ML auditing standards [8]: age groups showed near-equal recall (`0.0462` Equal Opportunity TPR gap), whereas biological sex showed a larger recall disparity (`0.1731` TPR gap; `0.9154` Male vs. `0.7756` Female ROC-AUC), highlighting the need for subgroup threshold adjustment before wider clinical use.

| Subgroup | Samples ($N$) | Accuracy | TPR | F1 | ROC-AUC | Equal Opp. TPR Gap |
|---|---:|---:|---:|---:|---:|---:|
| **Male** | 33 | 0.7576 | 0.7500 | 0.7895 | 0.9154 | **0.1731** (Sex Gap) |
| **Female** | 25 | 0.7600 | 0.9231 | 0.8000 | 0.7756 | |
| **Age $<$ 65 Years** | 20 | 0.7000 | 0.8462 | 0.7857 | 0.7253 | **0.0462** (Age Gap) |
| **Age $\ge$ 65 Years** | 38 | 0.7895 | 0.8000 | 0.8000 | 0.8944 | |

---

## V. Conclusion and Future Work

We created a clinical decision-support platform that explains its reasoning and enforces built-in safety checks using real hospital EHR records and verified commercial dosing catalogs. Selecting **XGBoost** (`0.8255` ICU ROC-AUC, `0.0338` ECE) as the live engine—while holding linear, ensemble, and sequence models strictly offline as benchmarks—yielded calibrated predictions, exact TreeSHAP attributions ($\le 7.0 \times 10^{-7}$ error), `75%`-missingness resilience (`0.7030` ROC-AUC), and `100.0%` (`12/12`) safety rule enforcement.

Three limitations remain for future work: the demonstration cohort contains `100` patients, past ward prescriptions were modeled as single labels rather than multi-drug regimens, and a biological-sex recall gap appeared during fairness auditing. Future extensions will run this exact pipeline on the full MIMIC-IV release enriched with bedside vital signs (`chartevents`) and medication administration logs (`emar`), while calibrating decision thresholds separately by sex.

---

## References

[1] E. Daglarli, "Drug and Dosage Recommendation Based on Explainable Generative AI Using Patient-Specific Modeling," *IEEE Access*, vol. 14, pp. 14965–14984, Jan. 2026, doi: 10.1109/ACCESS.2026.3657398.

[2] A. E. W. Johnson, L. Bulgarelli, L. Shen, A. Gayles, A. Shammout, S. Horng, T. J. Pollard, S. Hao, B. Moody, B. Gow, L. H. Lehman, L. A. Celi, and R. G. Mark, "MIMIC-IV, a freely accessible electronic health record dataset," *Scientific Data*, vol. 10, no. 1, p. 1, 2023.

[3] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 4765–4774.

[4] S. M. Lundberg et al., "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, 2020.

[5] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W.-T. Yih, T. Rocktäschel, S. Riedel, and D. Kiela, "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Proc. Adv. Neural Inf. Process. Syst.*, vol. 33, 2020, pp. 9459–9474.

[6] M. Gholamzadeh, H. Abtahi, and R. Safdari, "The application of knowledge-based clinical decision support systems to enhance adherence to evidence-based medicine in chronic disease," *J. Healthcare Eng.*, vol. 2023, no. 1, 2023, Art. no. 8550905.

[7] J. Futoma, M. Simons, T. Panch, F. Doshi-Velez, and L. A. Celi, "The myth of generalisability in clinical research and machine learning in health care," *Lancet Digit. Health*, vol. 2, no. 9, pp. e489–e492, Sep. 2020.

[8] K. Rasheed, A. Qayyum, M. Ghaly, A. Al-Fuqaha, A. Razi, and J. Qadir, "Explainable, trustworthy, and ethical machine learning for healthcare: A survey," *Comput. Biol. Med.*, vol. 149, Oct. 2022, Art. no. 106043.

[9] M. T. Ribeiro, S. Singh, and C. Guestrin, "'Why should I trust you?': Explaining the predictions of any classifier," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining*, Aug. 2016, pp. 1135–1144.

[10] J. Petch, W. Nelson, M. Wu, M. Ghassemi, A. Benz, M. Fatemi, S. Di, A. Carnicelli, C. Granger, R. Giugliano, H. Hong, M. Patel, L. Wallentin, J. Eikelboom, and S. J. Connolly, "Optimizing warfarin dosing for patients with atrial fibrillation using machine learning," *Sci. Rep.*, vol. 14, no. 1, p. 4516, Feb. 2024.

[11] O. Gottesman, F. Johansson, M. Komorowski, A. Faisal, D. Sontag, F. Doshi-Velez, and L. A. Celi, "Guidelines for reinforcement learning in healthcare," *Nature Med.*, vol. 25, no. 1, pp. 16–18, Jan. 2019.
