# Prediction_of-30-Day_All-Cause_Hospital_Readmissions_in_Geriatric_Patients
30-day readmission prediction for patients aged 75+ on MIMIC-IV: Logistic Regression, Random Forest and XGBoost with cross-validated tuning, confusion-matrix and threshold analysis, and feature-importance/SHAP interpretation. Best tuned model ROC-AUC 0.595.

### Logistic Regression, Random Forest and XGBoost on MIMIC-IV admissions for patients aged 75 and over

![Topic](https://img.shields.io/badge/topic-30--day%20readmission-orange)
![Cohort](https://img.shields.io/badge/cohort-age%20%E2%89%A5%2075-blue)
![Dataset](https://img.shields.io/badge/data-MIMIC--IV-lightgrey)
![Models](https://img.shields.io/badge/models-LR%20%7C%20Random%20Forest%20%7C%20XGBoost-informational)
![Explainability](https://img.shields.io/badge/explainability-feature%20importance%20%7C%20SHAP-purple)
![Status](https://img.shields.io/badge/status-research%20manuscript-lightgrey)
![License](https://img.shields.io/badge/code%20license-MIT-green)

> Can structured hospital records predict which patients aged 75+ will be readmitted within 30 days? This project builds a MIMIC-IV cohort, trains and tunes three classifiers, and inspects what drives their predictions. The answer is "only weakly": the best model, a tuned XGBoost, reaches a **test ROC-AUC of 0.595** (Random Forest 0.583, Logistic Regression 0.573), which shows the limits of structured data alone for geriatric readmission risk.

**Manuscript:** *Explainable Machine Learning-Based Prediction of 30-Day All-Cause Hospital Readmissions in Geriatric Patients* — Alao-Olatunji, Ogunlola, Ekejiuba, Abiola, Samuel and Oparinde, Research and Doctoral College, University of Greater Manchester, UK.
**Publication status:** manuscript; venue and DOI to be added here once available.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Data Sources](#data-sources)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Key Insights](#key-insights)
- [Conclusion](#conclusion)
- [Scope, Limitations and Reproducibility Notes](#scope-limitations-and-reproducibility-notes)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Key References](#key-references)
- [Citation](#citation)
- [Authors](#authors)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

**Background.** Thirty-day hospital readmissions are a major quality and cost concern, and older adults account for a disproportionate share of them. Traditional risk scores such as LACE and HOSPITAL discriminate only modestly in complex, multimorbid elderly patients. Machine learning can capture non-linear interactions, but most published work targets single diseases or adult populations rather than geriatric patients in general.

**What this project does.**

- Builds a **geriatric cohort** from MIMIC-IV: every admission of a patient aged 75 or over (`anchor_age ≥ 75`).
- Labels each admission **`readmit_30d`**: 1 if the same patient's next admission starts within 30 days of discharge.
- Engineers **nine predictors** from admissions, ICU stays, prescriptions and lab events: age, gender, length of stay, ICU-stay count, medication count and lab mean/max/min.
- Trains **Logistic Regression, Random Forest and XGBoost**, first with default parameters and then tuned with 5-fold cross-validation.
- Evaluates on held-out data with ROC-AUC, accuracy, F1 and confusion matrices, and examines **decision thresholds** for the imbalanced outcome (about 18.6% readmitted).
- Inspects predictors with **built-in feature importances**, **logistic-regression coefficients** and a **SHAP** summary plot.

**Who it is for.** Researchers building readmission models on EHR data, and clinical-informatics teams who want an honest baseline for what structured fields alone can deliver for older patients.

**Tech stack.** Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn; run in Google Colab.


*ROC-AUC for each model at three stages: default parameters, 5-fold cross-validation during tuning, and the tuned model on a held-out test set. Every value is between 0.55 and 0.60.*

---

## Objectives

1. **Implement** Logistic Regression, Random Forest and XGBoost for 30-day readmission, with hyperparameter tuning by cross-validation.
2. **Assess** discrimination on held-out data (ROC-AUC, accuracy, F1, confusion matrices) and compare the models.
3. **Explain** the best model and rank the most influential risk factors (ICU stay, medication count, length of stay, labs).
4. **Analyse the limits** of structured EHR data and suggest richer inputs, such as unstructured clinical notes.

---

## Data Sources

| Item | Detail |
|---|---|
| **Source** | [MIMIC-IV](https://physionet.org/content/mimiciv/) (Johnson et al., 2023), de-identified EHR data from Beth Israel Deaconess Medical Center; the manuscript cites version 2.2 |
| **Access** | Credentialed access on PhysioNet under a data-use agreement. **Do not commit or redistribute MIMIC data.** |
| **Tables used** | `patients`, `admissions`, `icustays`, `prescriptions`, `labevents` (`diagnoses_icd` and `transfers` are loaded but not used for features) |
| **Cohort filter** | `anchor_age ≥ 75` |
| **Size** | 51,395 patients and 109,389 admissions; 4,502,584 prescription rows and 30,578,065 lab-event rows for these patients |
| **Modelling table** | **97,519 admissions** with complete features (rows missing lab features are dropped) |
| **Outcome prevalence** | about 18.6% (5,435 of 29,256 in the first hold-out; 2,536 of 13,653 in the tuned test set) |

---

## Methodology

### 1. Label and features

| Variable | Definition in the notebook |
|---|---|
| `readmit_30d` (target) | 1 if the next admission of the same `subject_id` starts within 30 days of discharge (admissions sorted by patient and admit time) |
| `anchor_age` | age from MIMIC-IV `patients` |
| `gender` | one-hot encoded |
| `los` | length of stay in whole days (`dischtime − admittime`) |
| `icu_count` | number of ICU stays linked to the admission (`icustays`), 0 if none |
| `med_count` | number of prescription records linked to the admission |
| `lab_mean`, `lab_max`, `lab_min` | mean, maximum and minimum `valuenum` over lab events with item IDs 50912, 50971, 50882, 50983 and 50893, pooled into one set of three values per admission |

`subject_id` and `hadm_id` are dropped before modelling. Missing values are removed with `dropna()`, which reduces 109,389 admissions to 97,519.

### 2. Data splits

| Step | Rows | Use |
|---|---|---|
| Stratified 70 / 30 split (`random_state=42`) | 68,263 / 29,256 | default-parameter baselines are scored on the 29,256-row hold-out |
| The 68,263 training rows are split again 60 / 20 / 20 | about 41,000 train, 13,653 validation, **13,653 test** | tuning uses the train part; **tuned models are scored on the 13,653-row test set** |

Because baseline and tuned models are scored on different hold-out sets, compare them as indicative, not exact.

### 3. Models and tuning

| Model | Default configuration | Tuning (5-fold CV, scoring = ROC-AUC) | Selected |
|---|---|---|---|
| **Logistic Regression** | `max_iter=500`, class-weight balanced, L2 | grid over `C` ∈ {0.01, 0.1, 1, 10} | `C = 1` (CV AUC 0.5615) |
| **Random Forest** | 200 trees, class-weight balanced | grid over trees {100, 200}, depth {None, 10}, min split {2, 5}, min leaf {1, 2}, balanced weights | 100 trees, depth 10, split 5, leaf 1 (CV AUC 0.5802) |
| **XGBoost** | `scale_pos_weight` = negatives / positives, log-loss | randomised search, 10 iterations, over trees {100, 200, 300}, depth {3, 5, 7}, learning rate {0.01, 0.05, 0.1}, subsample {0.6, 0.8, 1.0} | 200 trees, depth 3, learning rate 0.05, subsample 0.8, `scale_pos_weight` 4.38 (CV AUC 0.5850) |

The tuned Logistic Regression is fitted without class weights, so at the 0.5 threshold it flags almost no one as high risk (see the confusion matrices below).

### 4. Interpretation

- **XGBoost and Random Forest:** built-in `feature_importances_`.
- **Logistic Regression:** coefficients (features are unscaled, so magnitudes are not comparable across variables).
- **SHAP:** `TreeExplainer` on the XGBoost classifier with a summary plot.

---

## Evaluation Metrics

| Metric | Use |
|---|---|
| **ROC-AUC** | Primary measure of discrimination, threshold-independent |
| **Accuracy, F1** | Reported at the 0.5 threshold, but accuracy is misleading with an 18.6% positive class |
| **Precision, recall (sensitivity), specificity** | Derived from confusion matrices to show the false-alert trade-off |
| **Threshold sweep** | Lowering the threshold to 0.3 to see the sensitivity–specificity trade-off |

---

## Results

### Model comparison

| Model | Stage | Test rows | ROC-AUC | Accuracy | F1 (readmitted) |
|---|---|---|---|---|---|
| Logistic Regression | default | 29,256 | 0.5653 | 0.56 | 0.31 |
| Random Forest | default | 29,256 | 0.5505 | 0.81 | 0.01 |
| XGBoost | default | 29,256 | 0.5618 | 0.60 | 0.30 |
| Logistic Regression | **tuned** | 13,653 | 0.5734 | 0.8138 | 0.0016 |
| Random Forest | **tuned** | 13,653 | 0.5830 | 0.6353 | 0.3109 |
| **XGBoost** | **tuned** | 13,653 | **0.5953** | 0.5693 | **0.3292** |

Cross-validated ROC-AUC on the training portion: Logistic Regression 0.5615, Random Forest 0.5802, XGBoost 0.5850. XGBoost is best at every stage after tuning, but the gaps between models are small and all values are close to chance (0.50). Accuracy figures reflect how many patients each model flags, not skill: the default Random Forest flags almost no one (accuracy 0.81, recall 0.005), and so does the tuned Logistic Regression.

### Confusion matrices at the 0.5 threshold (tuned models, 13,653-row test set)

<img width="1490" height="515" alt="image" src="https://github.com/user-attachments/assets/46f7a731-e48d-4807-86de-a3eab729edce" />


| Model | TN | FP | FN | TP | Flagged high-risk | Recall (sensitivity) | Specificity | Precision |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 11,109 | 8 | 2,534 | 2 | 10 | 0.001 | 0.999 | 0.20 |
| Random Forest | 7,551 | 3,566 | 1,413 | 1,123 | 4,689 | 0.443 | 0.679 | 0.24 |
| **XGBoost** | 6,329 | 4,788 | 1,093 | 1,443 | 6,231 | **0.569** | 0.569 | 0.23 |

At the default threshold XGBoost catches 1,443 of 2,536 readmissions, but 4,788 patients who were not readmitted are also flagged, so about four in five alerts would be false.

**Threshold effect.** For the default-parameter XGBoost on the 29,256-row hold-out, lowering the threshold to 0.3 raises recall to 0.91, with precision 0.19, but specificity falls to 0.12 and accuracy to 0.27.

### Which predictors matter?


<img width="989" height="590" alt="image" src="https://github.com/user-attachments/assets/6b967b97-a678-4cce-be12-253bf0583933" />

*Built-in importances printed in the notebook (default-parameter models).*

- **XGBoost** ranks `icu_count` first (0.205), then `med_count` (0.132), `gender_F` (0.121), `los` (0.118) and the lab summaries and age (about 0.10–0.11 each).
- **Random Forest** ranks `lab_mean` first (0.274), then `med_count` (0.189), with `icu_count` near the bottom (0.011).
- **Logistic Regression** gives `icu_count` a *negative* coefficient (−0.351), so the direction of the ICU effect is not settled by these outputs.
- **Medication count is the one predictor that ranks second in both tree models.**


<img width="1189" height="690" alt="image" src="https://github.com/user-attachments/assets/94ea8e6b-c42d-437d-9102-53395aac4833" />

---

## Key Insights

1. **Structured EHR data alone discriminate weakly.** The best tuned model reaches ROC-AUC 0.595, and the cross-validated value is 0.585, so risk stratification from these nine fields would be of limited clinical value.
2. **Tuning helps a little.** XGBoost improves from 0.562 to 0.595 and Random Forest from 0.551 to 0.583 (on different hold-out sets, so indicative only).
3. **The false-alert burden is high.** At the default threshold the best model's precision is 0.23 for an 18.6% base rate; a hospital would need to accept roughly four false alerts for each true one.
4. **The threshold is a policy decision.** Moving to 0.3 captures 91% of readmissions but flags nearly everyone; the right operating point depends on how costly follow-up is.
5. **Predictor rankings are not stable across models.** Medication count is consistently important; the ranking of ICU stays, labs and gender changes with the algorithm, so conclusions about "the strongest predictor" need SHAP values and direction-of-effect checks.
6. **Richer inputs are the obvious next step.** Prior admissions, diagnoses and comorbidity scores, discharge disposition, and unstructured clinical notes are not in the feature set.

<img width="1389" height="617" alt="image" src="https://github.com/user-attachments/assets/77765e92-ca53-485c-99ac-297bbd672ad8" />
<img width="1489" height="820" alt="image" src="https://github.com/user-attachments/assets/c43b1cf2-66ab-4fb5-be3f-be1ffaa1d452" />
<img width="1191" height="790" alt="image" src="https://github.com/user-attachments/assets/a7471cac-9479-4d79-abd5-2ffc0435d79e" />


---

## Conclusion

The study provides a reproducible pipeline for geriatric 30-day readmission prediction on MIMIC-IV, from cohort construction through tuned models to interpretation. Tuned XGBoost performs best (ROC-AUC 0.595), but discrimination is only modest, which indicates that structured variables alone miss factors such as functional status, social support, cognitive decline and discharge-planning quality.

**Limitations.** Structured data only; a single-centre database (Beth Israel Deaconess Medical Center), which limits generalisability.

**Future work.** Add unstructured clinical notes through NLP; integrate social determinants of health and post-discharge care indicators; validate externally on multi-institution data; build hybrid decision-support tools that combine model output with established clinical risk scores.

```python
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve

# models_tuned: dict of fitted pipelines; X_test_clean, y_test: the 13,653-row test set
for name, model in models_tuned.items():
    p = model.predict_proba(X_test_clean)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, p):.3f})")
plt.plot([0, 1], [0, 1], "k--"); plt.legend(); plt.show()

p = models_tuned["XGBoost"].predict_proba(X_test_clean)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_test, p)  # real threshold sweep

# SHAP: save the real summary plot that the notebook already computes
# shap.summary_plot(shap_values, X_test_transformed, feature_names=feature_names)
```

---

## Getting Started

```bash
# Clone the repository
git clone https://github.com/<jogunlola >/<Prediction_of-30-Day_All-Cause_Hospital_Readmissions_in_Geriatric_Patients>.git
cd <repo-name>

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

`requirements.txt`:

```text
pandas
numpy
scikit-learn
xgboost
shap
matplotlib
seaborn
jupyter
```

**Data.** Obtain credentialed access to [MIMIC-IV](https://physionet.org/content/mimiciv/), then place these files in one folder: `admissions.csv.gz`, `patients.csv.gz`, `icustays.csv.gz`, `prescriptions.csv.gz`, `labevents.csv.gz` (plus `diagnoses_icd.csv.gz` and `transfers.csv.gz`, which the notebook loads). The notebook reads them from `/content/mimic_subset/mimic_subset/` in Colab and mounts Google Drive in its first cell; edit `base_path` and the Drive mount for a local run.

**Run.**

```bash
jupyter notebook notebooks/Readmission_Analysis.ipynb
```

Run all cells in order. `labevents` is read in 250,000-row chunks to limit memory use.

---

## Repository Structure

```text
├── notebooks/
│   └── Readmission_Analysis.ipynb   # cohort → features → models → tuning → importance / SHAP
├── data/                            # MIMIC-IV files (never committed; credentialed access only)
├── images/                          # figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Key References

1. A. E. W. Johnson *et al.*, "MIMIC-IV, a freely accessible electronic health record dataset," *Scientific Data*, 10, 2023. [doi:10.1038/s41597-022-01899-7](https://doi.org/10.1038/s41597-022-01899-7)
2. M. Glans *et al.*, "Risk factors for hospital readmission in older adults within 30 days of discharge – a comparative retrospective study," *BMC Geriatrics*, 20, 467, 2020. [doi:10.1186/s12877-020-01867-3](https://doi.org/10.1186/s12877-020-01867-3)
3. S. D. Mohanty *et al.*, "Machine learning for predicting readmission risk among the frail: Explainable AI for healthcare," *Patterns*, 3(1), 100395, 2022. [doi:10.1016/j.patter.2021.100395](https://doi.org/10.1016/j.patter.2021.100395)
4. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)
5. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," *KDD*, 2016. [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
6. F. Rahimian *et al.*, "Predicting the risk of emergency admission with machine learning," *PLOS Medicine*, 15(11), e1002695, 2018. [doi:10.1371/journal.pmed.1002695](https://doi.org/10.1371/journal.pmed.1002695)

The manuscript's own reference list is the authoritative source for the remaining citations.

---

## Citation

If you use this work, please cite the manuscript (update once published):

> B. A. Alao-Olatunji, J. O. Ogunlola, O. S. Ekejiuba, B. A. Abiola, D. N. Samuel and M. O. Oparinde, "Explainable Machine Learning-Based Prediction of 30-Day All-Cause Hospital Readmissions in Geriatric Patients," manuscript, Research and Doctoral College, University of Greater Manchester, UK.

```bibtex
@unpublished{alaoolatunji_geriatric_readmission_xai,
  author = {Alao-Olatunji, Blessing Alice and Ogunlola, John Olalere and Ekejiuba, Ogechi Smart and Abiola, Babatunde Alexander and Samuel, Daniel Ndifreke and Oparinde, Mariam Omolola},
  title  = {Explainable Machine Learning-Based Prediction of 30-Day All-Cause Hospital Readmissions in Geriatric Patients},
  note   = {Manuscript. Venue, year and DOI to be added.}
}
```

---

## Authors

| Author | Affiliation | ORCID |
|---|---|---|
| Blessing Alice Alao-Olatunji | Research and Doctoral College, University of Greater Manchester, UK | [0009-0005-5665-8164](https://orcid.org/0009-0005-5665-8164) |
| John Olalere Ogunlola | Research and Doctoral College, University of Greater Manchester, UK | [0009-0001-1546-1526](https://orcid.org/0009-0001-1546-1526) |
| Ogechi Smart Ekejiuba | Research and Doctoral College, University of Greater Manchester, UK | [0009-0005-4520-8379](https://orcid.org/0009-0005-4520-8379) |
| Babatunde Alexander Abiola | Research and Doctoral College, University of Greater Manchester, UK | [0009-0004-8193-440X](https://orcid.org/0009-0004-8193-440X) |
| Daniel Ndifreke Samuel | Research and Doctoral College, University of Greater Manchester, UK | [0009-0001-2271-6590](https://orcid.org/0009-0001-2271-6590) |
| Mariam Omolola Oparinde | Research and Doctoral College, University of Greater Manchester, UK | [0009-0007-4167-633X](https://orcid.org/0009-0007-4167-633X) |

**Contact:** open an issue on this repository.

---

## License

The code is distributed under the MIT License. See [`LICENSE`](LICENSE) for details. MIMIC-IV is governed by the PhysioNet credentialed health data license and its data-use agreement; no patient data are included in this repository.

---

## Acknowledgements

Thanks to the MIT Laboratory for Computational Physiology and Beth Israel Deaconess Medical Center for MIMIC-IV, to PhysioNet for hosting it, and to the open-source communities behind pandas, scikit-learn, XGBoost, SHAP and Matplotlib. MIMIC-IV is de-identified; the manuscript notes that its collection was covered by IRB approvals from Beth Israel Deaconess Medical Center and MIT, with a waiver of informed consent, and that the analysis complies with the data-use agreement.
