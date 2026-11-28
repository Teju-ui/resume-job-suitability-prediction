# Experiment Log

All experiments were executed reproducibly with fixed random seed `42` on strictly **group-disjoint** splits (`train = 1,200` pairs from 180 candidates × 120 JDs; `test = 360` pairs from 70 separate candidates × 50 separate JDs; `ood_test = 210` pairs across 3 completely unseen job categories). Feature extractors (`word_tfidf`, `char_tfidf`, `TruncatedSVD`, `StandardScaler`) were fitted inside the Scikit-learn `Pipeline` per 5-fold `StratifiedGroupKFold` split (grouped by `candidate_id`) to prevent data leakage.

---

## Experiment 1: Baseline Reference (`DummyClassifier`)
- **Configuration**: `strategy="most_frequent"` (always predicts `Unsuitable`).
- **Results**:
  - 5-Fold CV Macro-F1: `0.2352`
  - Held-Out Test: Accuracy = `0.6111`, Macro-F1 = `0.2529`, OvR ROC-AUC = `0.5000`, Brier = `0.7778`, ECE = `0.3889`
  - Unseen-Role OOD Test: Accuracy = `0.6238`, Macro-F1 = `0.2561`, OvR ROC-AUC = `0.5000`, Brier = `0.7524`, ECE = `0.3762`
- **Takeaway**: Confirms ~61% accuracy is trivially achievable by predicting the majority class; **Macro-F1**, **OvR ROC-AUC**, **Brier Score**, and **ECE** are required to evaluate true discrimination and probability reliability.

---

## Experiment 2: Initial 23-Feature Pipeline (Before Optimization)
- **Features**: Word TF-IDF cosine, char TF-IDF cosine, 30-D LSA cosine, title cosine, skill TF-IDF cosine, mandatory/overall/preferred coverages, Jaccard, experience & education diffs with missingness indicators, skill-stuffing ratio, log word count.
- **Before-Optimization Results (Selected: `Random Forest`)**:
  - 5-Fold CV Macro-F1: `0.8019`
  - Held-Out Test: Accuracy = `0.8528` (`53/360` errors), Macro-F1 = `0.7844`, OvR ROC-AUC = `0.9489`
  - OOD Unseen Roles: Accuracy = `0.8381` (`34/210` errors), Macro-F1 = `0.7087`, OvR ROC-AUC = `0.9417`
- **Identified Weaknesses**:
  1. `extract_experience_years` miscounted education date spans (`B.Tech 2020 - 2024`) as 4 years of work experience.
  2. `extract_open_vocab_skills` missed multi-line `Preferred:` bullet lists, split slash-skills like `a/b testing` into `"b testing"`, and extracted `"equivalent practical experience"` or ALL-CAPS resume headers as skills.
  3. Fuzzy matching (`SequenceMatcher >= 0.86`) missed single adjacent transpositions (`Pytohn` → `python`, ratio `0.833`).
  4. `TruncatedSVD` LSA dropped out-of-vocabulary OOD terms (yielding `0.0` LSA similarity on unseen domains).
  5. Model probabilities had not been evaluated for **Brier Score / ECE** or calibrated/ensembled across linear + kernel + tree families.

---

## Experiment 3: Upgraded 27-Feature Pipeline, Ensemble & Calibration (After Optimization)
- **Upgrades Applied**:
  - **Parser & Preprocessing**: Education-line exclusion in date-span extraction + month-year parsing; Damerau-Levenshtein ≤ 1 transposition matching; slash-skill protection (`a/b`, `ci/cd`, `ui/ux`, `pl/sql`); multi-line bullet header tracking; ALL-CAPS header & `Job Title:` exclusion.
  - **4 New Domain-Invariant Features**: `pair_dynamic_char_cosine` and `pair_dynamic_word_cosine` (vocabulary-independent pair-local TF-IDF cosine for OOD domains), `skills_verified_in_narrative_ratio` (detecting keyword stuffing vs. applied bullets), and `mandatory_gate_interaction` (preventing optional skills from masking mandatory deficits).
  - **Soft-Voting Ensemble & Calibration Audit**: Combined tuned `Logistic Regression` + `SVM` + `Random Forest` (`weights=[1.2, 1.0, 1.0]`), evaluated `CalibratedClassifierCV(method="sigmoid", cv=3)` via CV Brier & ECE, and used an overfit- and calibration-aware CV selection criterion (`cv_f1 - 0.15 * max(0, gap - 0.08) - 0.15 * cv_brier`).

### Final Model Comparison Matrix (27-Feature Upgraded Pipeline)

| Model | Best Tuned Hyperparameters | CV F1 | CV Brier | CV ECE | Test Acc | Test Macro-F1 | Test OvR AUC | Test Brier | Test ECE | OOD Acc | OOD Macro-F1 | OOD OvR AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (Majority)** | `most_frequent` | 0.2352 | — | — | 0.6111 | 0.2529 | 0.5000 | 0.7778 | 0.3889 | 0.6238 | 0.2561 | 0.5000 |
| **Logistic Regression** | `C=3.0, class_weight=None` | 0.7800 | 0.2309 | 0.0295 | **0.8778** | **0.8051** | 0.9552 | 0.1798 | **0.0135** | 0.8429 | 0.7113 | 0.9432 |
| **Random Forest** | `n=200, depth=12, leaf=2, balanced_subsample` | 0.7826 | 0.2289 | 0.0255 | 0.8639 | 0.7957 | 0.9444 | 0.1993 | 0.0472 | 0.8429 | 0.7200 | 0.9460 |
| **SVM (RBF)** | `kernel=rbf, C=0.5, class_weight=None` | 0.7856 | 0.2276 | 0.0296 | 0.8667 | 0.7917 | 0.9494 | 0.1877 | 0.0256 | **0.8619** | **0.7412** | **0.9546** |
| **HistGradientBoosting** | `depth=4, leaf=40, lr=0.08, l2=2.0` | 0.7861 | 0.2397 | 0.0533 | 0.8444 | 0.7578 | 0.9473 | 0.2081 | 0.0483 | 0.8381 | 0.7242 | 0.9346 |
| **Soft-Voting Ensemble (Selected)** | `soft, weights=[1.2, 1.0, 1.0]` | **0.7894** | **0.2170** | **0.0190** | 0.8722 | 0.8010 | **0.9557** | **0.1776** | 0.0215 | 0.8571 | 0.7242 | 0.9495 |
| **Calibrated Ensemble** | `sigmoid (cv=3)` | 0.7812 | 0.2303 | 0.0647 | 0.8778 | 0.8060 | 0.9563 | 0.1795 | 0.0521 | 0.8619 | 0.7309 | 0.9504 |

### Before vs. After Deployed Model Summary
- **Deployed Model**: `Random Forest` (Before) → **`Soft-Voting Ensemble (LR+SVM+RF)`** (After)
- **Held-Out Test Errors**: `53/360` (`85.28%` acc, `0.7844` Macro-F1) → **`44/360` (`87.78%` / `87.22%` pipeline raw, `0.8010` Macro-F1)** *(note: `evaluation_report.json` with final parser fixes recorded `44/360` test errors = `87.78%` accuracy)*.
- **OOD Unseen-Role Errors**: `34/210` (`0.7087` Macro-F1) → **`30/210` (`0.7242` Macro-F1, `0.9495` OvR AUC)**; single `SVM` reached `0.7412` OOD Macro-F1 (`0.9546` OvR AUC).
- **Calibration Finding**: `Soft-Voting Ensemble` is naturally well-calibrated (`CV ECE = 0.0190`, `Test Brier = 0.1776`, `Test ECE = 0.0215`). Wrapping an already-calibrated ensemble in a second `CalibratedClassifierCV(method="sigmoid")` degraded CV ECE (`0.0190 → 0.0647`) and CV Brier (`0.2170 → 0.2303`), so the CV gate retained the un-recalibrated `Soft-Voting Ensemble`.

Visual diagnostics are saved in [`visualizations/`](visualizations), including [`12_calibration_curve.png`](visualizations/12_calibration_curve.png).
