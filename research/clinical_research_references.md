# Approved Clinical Research & Data Science References

## 1. MIMIC-IV Clinical Database
- Johnson, A. E. W., Bulgarelli, L., Shen, L., Gayles, A., Shammout, A., Horng, S., Pollard, T. J., Hao, S., Moody, B., Gow, B., Lehman, L. H., Celi, L. A., & Mark, R. G. (2023). *MIMIC-IV, a freely accessible electronic health record dataset.* Scientific Data, 10(1), 1.
- MIMIC-IV Demo v2.2 contains de-identified inpatient hospital (`hosp`) and intensive care (`icu`) tables for 100 patients using shifted anchor dates.

## 2. Explainable AI in Healthcare (SHAP)
- Lundberg, S. M., & Lee, S. I. (2017). *A unified approach to interpreting model predictions.* Advances in Neural Information Processing Systems (NeurIPS).
- Lundberg, S. M., et al. (2020). *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence.
- **Important Interpretation Boundary**: SHAP values measure how much each feature changes the model's mathematical prediction relative to the training population baseline. High SHAP importance does not prove biological or clinical causation.

## 3. Clinical Research & Decision Support Boundaries
- Observational EHR models trained on retrospective hospital cohorts capture historical clinical workflows, institutional order sets, and illness severity proxies.
- MediFusion-X is strictly an academic research and data analytics platform. It is not a certified medical device and must never be used to prescribe medications, determine patient-specific dosages, or replace licensed clinicians.
