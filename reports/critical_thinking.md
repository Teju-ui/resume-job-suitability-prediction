# Critical Thinking & Engineering Analysis

## 1. How would you verify whether a model reporting 98% accuracy is reliable?

In an imbalanced, entity-grouped NLP matching task, **98% headline accuracy is treated as suspicious until verified across five empirical checks**:

1. **Majority-Class & Per-Class Baseline Comparison**: In our dataset, `Unsuitable` makes up `56.0%` of training pairs (`61.1%` of test), so a naive `DummyClassifier(strategy="most_frequent")` achieves `61.11%` accuracy with **`0.2529` Macro-F1** (`0.0` recall on `Suitable` and `Partially Suitable`). Always audit per-class F1, confusion matrices, and Macro-F1.
2. **Entity, Exact-Text, and Near-Duplicate Leakage Audit**: Random row splits allow the same candidate resume or JD to appear in both train and test, letting models memorize identity phrasing and report 95–99% accuracy. We enforced group-disjoint pools and ran `audit_cross_split_duplicates`, proving **`0` candidate ID overlap, `0` job ID overlap, `0` exact text overlap, and `0` near-duplicates (`TF-IDF cosine >= 0.90`, max `0.8824`)**, alongside `StratifiedGroupKFold` CV grouped by `candidate_id`.
3. **Target / Metadata Leakage Check**: Ensure the inference transformer receives **only** raw `resume_text` and `job_description`—never pre-labeled CSV columns such as `mandatory_skills` or `match_archetype`.
4. **Train–CV–Test Gap & Calibration Check**: Inspect training vs. CV vs. test Macro-F1 alongside **Brier Score** and **ECE**. Earlier, unregularized `HistGradientBoosting` hit `1.000` training Macro-F1 while dropping to `0.7488` test Macro-F1—showing high training accuracy masked memorization. Our deployed `Soft-Voting Ensemble` achieves `CV Macro-F1 = 0.7894`, `Test Macro-F1 = 0.8010`, `Test OvR AUC = 0.9557`, `Test Brier = 0.1776`, and `Test ECE = 0.0215`.
5. **Out-of-Distribution (OOD) & Adversarial Slice Testing**: Evaluate on unseen job categories (`ood_test.csv`: `85.71%` acc, `0.9495` OvR AUC), incomplete resumes (`has_missing_metadata`: `87.72%` acc, `0.8135` F1), and independent unseen scenarios (`9/9` passed).

---

## 2. How would you identify the root cause of incorrect predictions?

I use a systematic 4-step debugging pipeline implemented in [`src/model_evaluation.py`](src/model_evaluation.py) and [`reports/error_analysis.md`](reports/error_analysis.md):

1. **Error Stratification by Severity & Subgroup**: Separate extreme errors (`Unsuitable` ↔ `Suitable`: **0** in our test set) from ordinal boundary swaps (`29/44`), false positives (`9/44`), and false negatives (`6/44`), and slice Macro-F1 by `job_category`, `match_archetype`, and `missing_metadata`.
2. **Feature-Level Inspection of Individual Failures**: Log raw inputs, parsed attributes, predicted probabilities, and all 27 feature values for mispredicted cases. This directly exposed multiple upstream root causes during our iterations:
   - *Open-vocab parser bug*: `"Strong proficiency in rnaseq, samtools..."` missed the initial trigger regex, holding initial Bioinformatics OOD Macro-F1 to `0.3937` (fixing it raised Bioinformatics to `0.7226` / `0.6958` ensemble).
   - *Slash-skill & degree-bullet bug*: `"A/B Testing"` split into `"b testing"` and `"- Master's Degree ... or equivalent practical experience"` extracted `"equivalent practical experience"` as a fake mandatory skill, pulling an Analyst→DS partial match down to `Unsuitable (25/100)` until fixed (`Partially Suitable, 40/100`).
   - *Education date-span bug*: `B.Tech (2020 - 2024)` inflated fresher work experience to `4.0` years until `_strip_education_lines` was added.
   - *RBF tail sensitivity*: Single `RBF SVM` misclassified pipe-delimited short resumes (`45/100`), whereas `Soft-Voting Ensemble (LR+SVM+RF)` scored `79/100 (Suitable)`.
3. **Global Attribution**: Permutation importance confirms `mandatory_gate_interaction` (`0.1039`) and `mandatory_skill_coverage` (`0.0818`) drive predictions as intended.
4. **Irreducible Noise Separation**: Distinguish fixable parser/feature failures from label subjectivity noise (`TE_C0009` with `100%` mandatory coverage and `+3` yrs experience).

---

## 3. How would you improve performance without collecting additional data?

1. **Domain-Invariant Pair-Local Representations**: Adding `pair_dynamic_char_cosine`, `pair_dynamic_word_cosine`, `skills_verified_in_narrative_ratio`, and `mandatory_gate_interaction` on the exact same `1,200` training rows reduced test errors from `53/360` → **`44/360`** (`85.28%` → **`87.78%`**) and raised `Data Scientist` Macro-F1 from `0.5390` → **`0.7744`**.
2. **Ensembling Diverse Model Families**: Combining linear (`LogisticRegression`), kernel (`RBF SVC`), and tree (`RandomForest`) inductive biases in `Soft-Voting Ensemble (LR+SVM+RF)` achieved lower CV Brier (`0.2170`) and higher CV Macro-F1 (`0.7894`) than any individual estimator on identical training data.
3. **Ordinal Modeling & Threshold Calibration**: Replacing nominal 3-class classification with two ordered binary tasks (`P(y >= Partially Suitable)` and `P(y == Suitable)`) or tuning class probability thresholds on CV folds directly targets the `29/44` `Suitable` ↔ `Partially Suitable` boundary errors.
4. **Hinge Non-Linearities for Senior Experience**: Adding piecewise deficits like `max(0, req_exp - cand_exp - 2.0)` helps linear and ensemble models capture steep senior-role experience cutoffs (Case 2).

---

## 4. How would your solution handle unseen skills, job roles, and candidate profiles?

1. **Domain-Agnostic Pairwise Similarity (No Raw Bag-of-Words Classifier Features)**: Instead of feeding raw TF-IDF vocabulary columns directly to the classifier (which memorizes training job titles), all TF-IDF and LSA vectors are converted into **pairwise cosine similarities**, plus **vocabulary-independent pair-local cosine features** (`pair_dynamic_char_cosine`, `pair_dynamic_word_cosine`) that never collapse to `0.0` on unseen domains.
2. **Open-Vocabulary & Transposition-Tolerant Skill Extraction**: Combines canonical aliases (`K8s -> kubernetes`, `JS -> javascript`), Damerau-Levenshtein ≤ 1 spelling tolerance (`Pytohn -> python`), alphanumeric/CamelCase/acronym extraction (`C++20`, `ROS2`, `BioPython`, `eBPF`), and multi-line JD requirement section parsing (`Mandatory:` / `Preferred:`), passing `jd.all_skills` as `extra_vocab` when parsing resumes.
3. **Missingness-Safe Modeling**: Unconventional profiles omitting dates or education trigger `cand_exp_missing = 1` / `cand_edu_missing = 1` and explicit `"Not mentioned in resume"` reporting rather than `0`-imputation penalties.
4. **Empirical Evidence**: Across 210 OOD pairs in 3 unseen roles, the ensemble achieved **`85.71%` accuracy** and **`0.9495` OvR ROC-AUC** (`0.7242` Macro-F1), and passed **9/9** independent unseen scenarios (`Quantum Software Engineer: 79/100 Suitable`, `Site Reliability & FinOps without exp/edu: 72/100 Suitable`, `Pipe-delimited + typos: 76/100 Suitable`).

---

## 5. How would you monitor model performance and detect degradation after deployment?

1. **Input & Parser Health Telemetry (Real-Time / Daily)**:
   - Monitor PDF extraction failure rate (scanned/corrupted uploads), fraction of JDs with `0` extracted mandatory skills, `cand_exp_missing` / `cand_edu_missing` rates, and training-TF-IDF OOV token rate (spikes signal emerging roles/skills).
2. **Feature & Score Drift (Weekly)**:
   - Compute Population Stability Index (PSI) and KS-tests on top features (`mandatory_gate_interaction`, `mandatory_skill_coverage`, `word_tfidf_cosine`, `pair_dynamic_char_cosine`) and track rolling `matching_score` quantiles and `suitability` class proportions.
3. **Confidence & Calibration Drift**:
   - Monitor the share of `"Low confidence / borderline case"` predictions (`max_prob < 0.52` or margin `< 0.12`) and reliability-guard trigger frequency.
4. **Lagging Ground-Truth & Subgroup Auditing**:
   - Join anonymized prediction logs with downstream recruiter shortlist/interview decisions to compute weekly Macro-F1, FNR on qualified candidates, Brier score, and ECE sliced across job categories and missing-metadata profiles, triggering shadow retraining when PSI > `0.25` or Macro-F1 drops > `3%`.

---

## 6. What are the three most significant limitations of your implementation, and how would you address them?

1. **Synthetic Dataset Scope vs. Real-World HR Diversity**:
   - *Limitation*: While our synthetic dataset (`1,560` + `210` OOD pairs) injects missingness, aliases, terse styles, keyword stuffing, and label noise, real resumes include multi-column PDFs, embedded tables, scanned images (no OCR), and subtle prose accomplishments without explicit tool names.
   - *Mitigation*: Validate and fine-tune on anonymized, human-annotated real recruiting logs, add OCR fallback (`pytesseract`), and adopt layout-aware PDF block ordering.
2. **Bag-of-Ngrams / LSA Blindness to Deep Paraphrase Semantics**:
   - *Limitation*: Without pretrained dense embeddings, paraphrased competencies not in `SKILL_ALIASES` (e.g., *"container orchestration at scale"* vs. *"Kubernetes"*) rely on subword/word overlap and yield lower similarity in unseen domains (Case 6).
   - *Mitigation*: Integrate frozen local sentence embeddings (e.g., `sentence-transformers/all-MiniLM-L6-v2` or `BAAI/bge-small-en-v1.5`) offline alongside the existing TF-IDF features.
3. **Heuristic Narrative Skill Verification & Coarse Boundary Separation**:
   - *Limitation*: `skills_verified_in_narrative_ratio` strips `Technical Skills:` header lines heuristically; resumes using non-standard section layouts can still undercount narrative verification (Case 3/4), and `same_domain` `Suitable` ↔ `Partially Suitable` boundaries account for `29/44` errors.
   - *Mitigation*: Build a section-segmentation parser mapping every bullet to `Experience`, `Projects`, or `Skills`, and upgrade to an ordinal calibrated classifier.
