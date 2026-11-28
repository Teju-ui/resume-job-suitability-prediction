# Exploratory Data Analysis (EDA) Findings

## 1. Dataset Overview & Data Origin Disclosure

- **Data Origin**: **100% synthetic** (`data_origin = "synthetic"`), generated deterministically (`seed = 42`) via [`src/dataset_builder.py`](src/dataset_builder.py) to guarantee zero licensing ambiguity, complete reproducibility, and controlled injection of realistic HR data imperfections.
- **In-Distribution Dataset** ([`data/raw/resumes_jobs_raw.csv`](data/raw/resumes_jobs_raw.csv)): **1,560** resume–job pairs across **10** distinct job categories, partitioned into strictly **group-disjoint** splits (`train = 1,200` from 180 candidates × 120 JDs; `test = 360` from 70 separate candidates × 50 separate JDs) with zero candidate or JD overlap.
- **Out-of-Distribution (OOD) Generalization Dataset** ([`data/raw/ood_generalization_raw.csv`](data/raw/ood_generalization_raw.csv)): **210** pairs across **3 completely unseen job categories** (`Robotics & Embedded AI Engineer`, `Bioinformatics & Computational Biology`, `Site Reliability & FinOps Engineer`) containing novel niche skills (`ROS2`, `SLAM`, `Biopython`, `Nextflow`, `eBPF`, `OpenTofu`, etc.).

## 2. Key EDA Findings (Supported by Visualizations)

### Finding 1: Moderate Class Imbalance Reflects Real-World Applicant Funnel Skew
- **Observed distribution** (`1,560` in-distribution pairs): `Unsuitable` = **874 (56.0%)**, `Suitable` = **365 (23.4%)**, `Partially Suitable` = **321 (20.6%)** (and `210` OOD pairs: `131` Unsuitable, `53` Suitable, `26` Partially Suitable).
- **Implication**: Accuracy alone can be misleading (a naive majority classifier already achieves ~61.1% test accuracy). We therefore optimize and compare models primarily using **Macro F1-score** and **One-vs-Rest ROC-AUC** so the minority `Partially Suitable` boundary class is weighted equally.
- **Visualization**: [01_class_and_category_distribution.png](visualizations/01_class_and_category_distribution.png)

### Finding 2: Mandatory Skill Coverage Dominates Alignment, While Raw Skill Count & Resume Length Are Misleading
- **Correlation with numerical suitability (`0/1/2`)**:
  - `mandatory_coverage`: **$r = 0.8611$** (mean = `0.9345` for `Suitable`, `0.7303` for `Partially Suitable`, `0.1837` for `Unsuitable`)
  - `overall_skill_coverage`: **$r = 0.8475$**
  - `skill_jaccard`: **$r = 0.8368$**
  - `cand_skill_count` (total listed skills): **$r = 0.1293$**
  - `resume_word_count`: **$r = 0.0014$** (mean word count is nearly identical across classes: `58.8` Suitable, `57.9` Partially Suitable, `58.6` Unsuitable)
- **Implication**: Keyword-stuffed or verbose resumes do not indicate suitability. Feature engineering must measure **targeted JD requirement coverage** and **skill-to-narrative density** rather than raw length or unnormalized skill count.
- **Visualizations**: [02_skill_distribution.png](visualizations/02_skill_distribution.png), [05_skill_job_relevance.png](visualizations/05_skill_job_relevance.png), [07_correlations_and_misleading_signals.png](visualizations/07_correlations_and_misleading_signals.png)

### Finding 3: Missing Metadata Is Common (~12–16%) and Does NOT Imply Unsuitability
- **Observed missing rates**: `experience_years` = **12.37%**, `required_experience_years` = **12.50%**, `education_qualification` = **14.29%**, `required_education` = **16.47%**.
- **Suitability when experience is missing vs. present**:
  - Experience mentioned: `Suitable` = **23.48%**, `Partially Suitable` = **19.82%**, `Unsuitable` = **56.69%**.
  - Experience NOT mentioned: `Suitable` = **22.80%**, `Partially Suitable` = **25.91%**, `Unsuitable` = **51.30%**.
- **Implication**: Imputing missing experience as `0` or missing education as `0` would falsely penalize ~48.7% of viable candidates who omitted dates/degrees. Our pipeline uses **explicit binary missingness indicators** (`cand_exp_missing`, `cand_edu_missing`, etc.) and neutralizes gap features when values are absent.
- **Visualization**: [06_missing_values_and_quality.png](visualizations/06_missing_values_and_quality.png)

### Finding 4: Experience Gap Matters Asymmetrically (Confirmed Deficits Hurt More Than Extra Years Help)
- Mean `exp_gap` (`candidate - required`) is **+2.59 years** for `Suitable`, **+0.29 years** for `Partially Suitable`, and **+0.55 years** for `Unsuitable` (with overall correlation $r = 0.2277$).
- Why is `Unsuitable` mean `exp_gap` positive (`+0.55`)? Because **senior candidates applying to unrelated roles** (e.g., 8-year Frontend Developer applying to Cybersecurity Analyst) still have high experience surpluses! Thus experience surplus cannot compensate for missing core domain skills, whereas a confirmed experience deficit (`exp_deficit_flag`) in a skill-matched applicant pushes `Suitable` down to `Partially Suitable` or `Unsuitable`.
- **Visualization**: [03_experience_distribution.png](visualizations/03_experience_distribution.png)

### Finding 5: Adjacent-Domain Applicants Create the Hardest `Partially Suitable` Boundary Cases
- Breakdown by pairing archetype:
  - `same_domain`: **52.92%** Suitable, **39.33%** Partially Suitable, **7.75%** Unsuitable.
  - `adjacent_domain` (e.g., Data Analyst → Data Scientist, Backend → DevOps): **0.61%** Suitable, **10.25%** Partially Suitable, **89.14%** Unsuitable.
  - `cross_domain`: **0.00%** Suitable, **0.52%** Partially Suitable, **99.48%** Unsuitable.
- Similarly, formal education alone (`edu_diff`, $r = 0.0052$) is weakly correlated overall because many JDs allow equivalent practical experience and cross-domain PhD/Master's holders still fail domain skill requirements.
- **Visualizations**: [04_qualification_distribution.png](visualizations/04_qualification_distribution.png), [05_skill_job_relevance.png](visualizations/05_skill_job_relevance.png)

## 3. Ground-Truth Labeling Methodology, Assumptions, Biases & Limitations

- **Ground-Truth Methodology**: Labels (`Suitable`, `Partially Suitable`, `Unsuitable`) are assigned from a structured latent evaluation rubric combining mandatory skill coverage (primary gate), preferred skill alignment, role-domain proximity, confirmed experience/education compatibility (skipping penalties when fields are omitted), keyword-stuffing skepticism for junior resumes, and Gaussian boundary subjectivity noise ($\sigma = 0.045$).
- **Key Assumptions**:
  1. Mandatory skills in JDs carry higher hiring weight than preferred/bonus skills.
  2. Omitted resume metadata (dates/degrees) represents *unverified* information rather than a confirmed negative qualification.
  3. Skill aliases (`JS` = `JavaScript`, `K8s` = `Kubernetes`) represent equivalent technical competencies.
- **Potential Biases & Data Limitations**:
  1. **Synthetic Regularity**: Although resumes use varied templates, aliases, terse formats, and missingness, real-world resumes exhibit wider layout diversity (multi-column PDFs, tables, scanned images, non-English idioms).
  2. **Taxonomy Coverage**: Known skill extraction is strongest for standard tech/product terms; completely novel domain terms rely on open-vocabulary regex heuristics and character n-gram TF-IDF similarity.
  3. **Subjectivity Calibration**: Real hiring bar varies across companies; the $\sigma = 0.045$ noise models borderline ambiguity but cannot capture company-specific cultural preferences.

