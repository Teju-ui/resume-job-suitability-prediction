# Model Evaluation & Error Analysis

This report analyzes the deployed **`Soft-Voting Ensemble (LR+SVM+RF)`** across the held-out test set (**46 errors / 360 pairs**, `87.22%` accuracy) and the unseen-role OOD set (**30 errors / 210 pairs**, `85.71%` accuracy), using exact outputs from [`models/evaluation_report.json`](models/evaluation_report.json).

---

## 1. Cross-Split Duplicate & Leakage Audit

Verified via `audit_cross_split_duplicates` in [`src/model_evaluation.py`](src/model_evaluation.py):
- `candidate_id_overlap`: **0**
- `job_id_overlap`: **0**
- `exact_resume_text_overlap`: **0**
- `exact_jd_text_overlap`: **0**
- `near_duplicate_resumes (TF-IDF cosine >= 0.90)`: **0** (max cross-split cosine = `0.8824`)
- `near_duplicate_jds (TF-IDF cosine >= 0.90)`: **0** (max cross-split cosine = `0.8787`)

---

## 2. Error Distribution Summary (Held-Out Test Set)

| Error Category | Count (Before → After) | Share of Current Test Errors |
|---|---:|---:|
| **Boundary Swaps (`Suitable` ↔ `Partially Suitable`)** | 32 → **31** | 67.4% |
| **False Positives (`Unsuitable` → `Partially Suitable`)** | 16 → **9** | 19.6% |
| **False Negatives (`Partially Suitable` → `Unsuitable`)** | 5 → **6** | 13.0% |
| **Catastrophic Errors (`Unsuitable` ↔ `Suitable`)** | 0 → **0** | 0.0% |

Every error occurs strictly between adjacent ordinal tiers (`0` extreme `Unsuitable` ↔ `Suitable` inversions).

---

## 3. Detailed Case-by-Case Investigation (6 Challenging Cases)

### Case 1 (False Positive — `TE_C0021` × `TE_J0041`, Senior Data Scientist)
- **Input Characteristics**: Same-domain `Data Scientist` candidate (`2.4` yrs experience vs. `6.0+` yrs required; `High School` vs. `Master's Degree` required; `80%` mandatory skills listed in `Technical Skills:` with `0%` verified in experience bullets).
- **Expected**: `Unsuitable` | **Actual**: `Partially Suitable` (`P = [0.410, 0.517, 0.074]`).
- **Root Cause**: High keyword overlap (`mandatory_skill_coverage = 0.80`, `lsa_semantic_cosine = 0.519`) pulled `LR` and `RF` probabilities above `0.50` despite `exp_diff = -4.0`, `edu_diff = -3.0`, and `skills_verified_in_narrative_ratio = 0.0`.
- **Proposed Improvement**: Add explicit interaction penalty combining `skills_verified_in_narrative_ratio == 0` with `exp_deficit_flag == 1` to suppress keyword-only resumes applying to senior roles.

### Case 2 (False Positive — `TE_C0057` × `TE_J0007`, Senior Product Manager)
- **Input Characteristics**: Same-domain `Product Manager` with `0.9` yrs experience vs. `5.0+` yrs required (`exp_diff = -4.0`), matching `Master's` degree, `80%` mandatory skills, `0%` narrative verification.
- **Expected**: `Unsuitable` | **Actual**: `Partially Suitable` (`P = [0.095, 0.740, 0.164]`).
- **Root Cause**: High lexical/LSA similarity (`word_tfidf = 0.299`, `lsa = 0.543`) and matching degree masked the severe 4-year seniority deficit, because the ground-truth rubric penalizes `exp_gap > 3` heavily (`-0.22`) while linear features treat `exp_diff = -4` smoothly.
- **Proposed Improvement**: Add a piecewise hinge feature `max(0, req_exp - cand_exp - 2.0)` to capture steep non-linear senior experience thresholds.

### Case 3 (False Negative — `TE_C0018` × `TE_J0002`, Mid-Level Backend Software Engineer)
- **Input Characteristics**: Cross-domain `QA Automation Engineer` (`4.0` yrs vs. `2.0+` yrs required), matching `57.1%` of mandatory backend skills (`java`, `sql`, `communication`), `word_tfidf_cosine = 0.042`, `lsa_semantic_cosine = 0.053`.
- **Expected**: `Partially Suitable` | **Actual**: `Unsuitable` (`P = [0.675, 0.315, 0.010]`).
- **Root Cause**: The resume narrative describes QA frameworks (`Playwright`, `Selenium`, `Postman`) rather than backend API engineering, driving full-text cosine (`0.042`) and narrative verification (`0.0`) near zero even though hard coding skills overlap.
- **Proposed Improvement**: Incorporate pre-trained local sentence embeddings to capture semantic transferability between QA automation and backend engineering.

### Case 4 (False Negative — `TE_C0024` × `TE_J0006`, Mid-Level Cybersecurity Analyst)
- **Input Characteristics**: Adjacent-domain `DevOps / Cloud Engineer` (`3.4` yrs vs. `2.0+` yrs required, matching Bachelor's degree), `50%` mandatory cybersecurity coverage (`linux`, `incident response`, `communication`).
- **Expected**: `Partially Suitable` | **Actual**: `Unsuitable` (`P = [0.502, 0.474, 0.024]`).
- **Root Cause**: Narrow borderline call (`0.502` vs `0.474`) caused by low `overall_skill_coverage = 0.333` and `0.0` narrative verification (`DevOps` resume listed skills without security bullets).
- **Proposed Improvement**: Tune ordinal probability threshold (`P(Unsuitable) >= 0.55` for adjacent-domain applicants when `mandatory_skill_coverage >= 0.50`).

### Case 5 (Boundary Swap — `TE_C0009` × `TE_J0009`, Mid-Level Business / Data Analyst)
- **Input Characteristics**: Same-domain analyst with `5.1` yrs vs. `2.0+` yrs required, `100%` mandatory skills (`mandatory_gate_interaction = 1.0`), `87.5%` overall coverage, `Bachelor's` vs. `Master's` required (`edu_diff = -1.0`).
- **Expected**: `Partially Suitable` | **Actual**: `Suitable` (`P = [0.001, 0.054, 0.945]`).
- **Root Cause**: Strong skill and `+3` yr experience surplus dominated the single-tier degree gap (`Bachelor's` vs. non-flexible `Master's`), combined with synthetic label boundary noise ($\sigma = 0.045$).
- **Proposed Improvement**: Upweight `edu_deficit_flag` when `education_flexible == False` in JDs requiring graduate degrees.

### Case 6 (OOD Boundary Error — `OOD_C0027` × `OOD_J0000`, Mid-Level Robotics & Embedded AI)
- **Input Characteristics**: Unseen-role candidate (`3.3` yrs vs `3.0+` yrs, `PhD` vs `Master's`), `75%` mandatory skills (`c++20`, `slam`, `ros2`, `lidar`), missing `cuda`, `word_tfidf_cosine = 0.054`, `lsa_semantic_cosine = 0.088`.
- **Expected**: `Suitable` | **Actual**: `Partially Suitable` (`P = [0.049, 0.514, 0.438]`).
- **Root Cause**: Out-of-vocabulary robotics keywords depressed `word_tfidf_cosine` (`0.054`) and `lsa_semantic_cosine` (`0.088`), keeping `P(Suitable)` at `0.438` vs `P(Partially Suitable) = 0.514` even though `pair_dynamic_char_cosine = 0.381` and `overall_skill_coverage = 0.818` were high.
- **Proposed Improvement**: Increase reliance on `pair_dynamic_char_cosine` / `pair_dynamic_word_cosine` (or frozen subword embeddings) when training-corpus OOV rate is high.

---

## 4. Subgroup Performance Breakdown

- **By Missing Metadata**:
  - `complete_metadata` (`n=246`): Accuracy = **`0.8699`**, Macro-F1 = **`0.7933`**
  - `has_missing_metadata` (`n=114`): Accuracy = **`0.8772`**, Macro-F1 = **`0.8135`**
  - Confirms missing resume/JD fields incur **zero performance penalty**.
- **By Domain Archetype**:
  - `cross_domain` (`n=93`): `97.85%` accuracy (`0.4946` Macro-F1 due to near-zero positive support)
  - `adjacent_domain` (`n=124`): `94.35%` accuracy (`0.7516` Macro-F1)
  - `same_domain` (`n=143`): `74.13%` accuracy (`0.7210` Macro-F1 — up from `69.93%` / `0.4778` before!)
- **Strongest & Weakest Job Categories**:
  - Strongest: `Machine Learning Engineer` (`96.97%` acc, `0.9487` F1), `Business / Data Analyst` (`94.29%` acc, `0.8413` F1), `Data Engineer` (`90.70%` acc, `0.8130` F1), `Product Manager` (`85.71%` acc, `0.8096` F1).
  - `Data Scientist` improved dramatically from `53.33%` acc (`0.5390` F1) → **`80.00%` acc (`0.8013` F1)**!
  - Weakest Macro-F1: `Frontend Developer` (`86.96%` acc, `0.6171` F1 due to `Partially Suitable` minority boundary variance).
- **OOD Unseen Categories (`n=210`)**:
  - `Bioinformatics & Computational Biology`: `85.33%` acc, `0.6847` F1
  - `Robotics & Embedded AI Engineer`: `92.00%` acc, `0.7712` F1
  - `Site Reliability & FinOps Engineer`: `78.33%` acc, `0.6724` F1
