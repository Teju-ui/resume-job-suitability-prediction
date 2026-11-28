"""Exploratory Data Analysis (EDA) script.

Generates publication-quality visualizations in visualizations/ and outputs
exact quantitative summary metrics for findings documentation.
Uses ONLY training + raw exploratory overview (clearly separating train vs test
counts where relevant) to respect evaluation hygiene.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_preprocessing import canonicalize_skill

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": 140,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})

LABEL_ORDER = ["Unsuitable", "Partially Suitable", "Suitable"]
LABEL_PALETTE = {
    "Unsuitable": "#d9534f",
    "Partially Suitable": "#f0ad4e",
    "Suitable": "#2e8b57",
}


def _split_skills(val: object) -> List[str]:
    if not isinstance(val, str) or not val.strip():
        return []
    return [canonicalize_skill(s) for s in val.split(",") if s.strip()]


def run_eda(base_dir: Path | str | None = None) -> Dict:
    """Run comprehensive EDA on the raw & training dataset and save plots."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    raw_path = root / "data" / "raw" / "resumes_jobs_raw.csv"
    ood_path = root / "data" / "raw" / "ood_generalization_raw.csv"
    viz_dir = root / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    ood_df = pd.read_csv(ood_path)

    # Derive exploratory analytical signals (without touching ML model training)
    df["cand_skill_list"] = df["candidate_skills"].apply(_split_skills)
    df["req_skill_list"] = df["required_skills"].apply(_split_skills)
    df["mand_skill_list"] = df["mandatory_skills"].apply(_split_skills)

    df["cand_skill_count"] = df["cand_skill_list"].apply(len)
    df["req_skill_count"] = df["req_skill_list"].apply(len)
    df["resume_word_count"] = df["resume_text"].fillna("").apply(lambda x: len(x.split()))
    df["jd_word_count"] = df["job_description"].fillna("").apply(lambda x: len(x.split()))

    def _coverage(row, col):
        req = set(row[col])
        cand = set(row["cand_skill_list"])
        return len(req & cand) / len(req) if req else 0.0

    def _jaccard(row):
        a = set(row["cand_skill_list"])
        b = set(row["req_skill_list"])
        return len(a & b) / len(a | b) if (a | b) else 0.0

    df["mandatory_coverage"] = df.apply(lambda r: _coverage(r, "mand_skill_list"), axis=1)
    df["overall_skill_coverage"] = df.apply(lambda r: _coverage(r, "req_skill_list"), axis=1)
    df["skill_jaccard"] = df.apply(_jaccard, axis=1)
    df["exp_gap"] = df["experience_years"] - df["required_experience_years"]

    edu_map = {
        "High School": 1,
        "Associate Degree": 2,
        "Bachelor's Degree": 3,
        "Master's Degree": 4,
        "PhD": 5,
    }
    df["cand_edu_rank"] = df["education_qualification"].map(edu_map)
    df["req_edu_rank"] = df["required_education"].map(edu_map)
    df["edu_diff"] = df["cand_edu_rank"] - df["req_edu_rank"]

    label_num_map = {"Unsuitable": 0, "Partially Suitable": 1, "Suitable": 2}
    df["suitability_numeric"] = df["suitability_label"].map(label_num_map)

    # 1. Class & Job Category Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    cls_counts = df["suitability_label"].value_counts().reindex(LABEL_ORDER)
    sns.barplot(
        x=cls_counts.index,
        y=cls_counts.values,
        hue=cls_counts.index,
        palette=LABEL_PALETTE,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Suitability Class Distribution (In-Distribution Dataset)")
    axes[0].set_ylabel("Number of Resume-JD Pairs")
    axes[0].set_xlabel("Suitability Label")
    for idx, val in enumerate(cls_counts.values):
        axes[0].text(idx, val + 10, f"{val} ({val/len(df)*100:.1f}%)", ha="center", fontsize=9)

    cat_ct = pd.crosstab(df["job_category"], df["suitability_label"])[LABEL_ORDER]
    cat_ct.plot(
        kind="barh",
        stacked=True,
        color=[LABEL_PALETTE[c] for c in LABEL_ORDER],
        ax=axes[1],
    )
    axes[1].set_title("Job Category Distribution by Suitability Label")
    axes[1].set_xlabel("Count of Pairs")
    axes[1].set_ylabel("")
    axes[1].legend(title="Suitability", loc="lower right")
    plt.tight_layout()
    plt.savefig(viz_dir / "01_class_and_category_distribution.png", bbox_inches="tight")
    plt.close()

    # 2. Skill Distribution (Top Candidate vs Required Skills)
    cand_counter = Counter(s for lst in df["cand_skill_list"] for s in lst)
    req_counter = Counter(s for lst in df["req_skill_list"] for s in lst)
    top_skills = [s for s, _ in req_counter.most_common(18)]
    skill_df = pd.DataFrame({
        "Skill": top_skills,
        "Candidate Mentions": [cand_counter[s] for s in top_skills],
        "JD Required Mentions": [req_counter[s] for s in top_skills],
    }).melt(id_vars="Skill", var_name="Source", value_name="Count")

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=skill_df, y="Skill", x="Count", hue="Source", ax=ax)
    ax.set_title("Top 18 Technical & Soft Skills: Candidate Supply vs. Job Demand")
    ax.set_xlabel("Frequency Across Pairs")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(viz_dir / "02_skill_distribution.png", bbox_inches="tight")
    plt.close()

    # 3. Experience Distribution & Experience Gap by Suitability
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(
        data=df.dropna(subset=["experience_years"]),
        x="suitability_label",
        y="experience_years",
        order=LABEL_ORDER,
        hue="suitability_label",
        palette=LABEL_PALETTE,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Candidate Experience (Years) by Suitability")
    axes[0].set_xlabel("Suitability Label")
    axes[0].set_ylabel("Candidate Experience (Years)")

    sns.boxplot(
        data=df.dropna(subset=["exp_gap"]),
        x="suitability_label",
        y="exp_gap",
        order=LABEL_ORDER,
        hue="suitability_label",
        palette=LABEL_PALETTE,
        legend=False,
        ax=axes[1],
    )
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1, label="Meets Requirement (Gap=0)")
    axes[1].set_title("Experience Gap (Candidate - Required) by Suitability")
    axes[1].set_xlabel("Suitability Label")
    axes[1].set_ylabel("Experience Gap (Years)")
    axes[1].legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(viz_dir / "03_experience_distribution.png", bbox_inches="tight")
    plt.close()

    # 4. Qualification Distribution & Suitability Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    edu_order = ["High School", "Associate Degree", "Bachelor's Degree", "Master's Degree", "PhD"]
    edu_df = df.copy()
    edu_df["education_qualification"] = edu_df["education_qualification"].fillna("Not Mentioned")
    edu_ct = pd.crosstab(
        edu_df["education_qualification"],
        edu_df["suitability_label"],
        normalize="index",
    )[LABEL_ORDER] * 100
    order_with_missing = [e for e in edu_order if e in edu_ct.index] + (["Not Mentioned"] if "Not Mentioned" in edu_ct.index else [])
    edu_ct = edu_ct.reindex(order_with_missing)
    edu_ct.plot(
        kind="bar",
        stacked=True,
        color=[LABEL_PALETTE[c] for c in LABEL_ORDER],
        ax=axes[0],
    )
    axes[0].set_title("Suitability Share by Candidate Qualification (Incl. Missing)")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(title="Suitability", loc="upper right")

    req_edu_counts = df["required_education"].fillna("Not Specified").value_counts()
    sns.barplot(x=req_edu_counts.values, y=req_edu_counts.index, color="#4c72b0", ax=axes[1])
    axes[1].set_title("Required Education Distribution in Job Descriptions")
    axes[1].set_xlabel("Count of Pairs")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig(viz_dir / "04_qualification_distribution.png", bbox_inches="tight")
    plt.close()

    # 5. Skill-Job Relevance & Domain Archetype Analysis
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.violinplot(
        data=df,
        x="suitability_label",
        y="mandatory_coverage",
        order=LABEL_ORDER,
        hue="suitability_label",
        palette=LABEL_PALETTE,
        legend=False,
        cut=0,
        ax=axes[0],
    )
    axes[0].set_title("Mandatory Skill Coverage vs. Suitability Label")
    axes[0].set_xlabel("Suitability Label")
    axes[0].set_ylabel("Mandatory Skill Coverage Ratio")

    arch_ct = pd.crosstab(df["match_archetype"], df["suitability_label"], normalize="index")[LABEL_ORDER] * 100
    sns.heatmap(arch_ct, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1])
    axes[1].set_title("Suitability (%) Across Role Alignment Archetypes")
    axes[1].set_xlabel("Suitability Label")
    axes[1].set_ylabel("Domain Archetype")
    plt.tight_layout()
    plt.savefig(viz_dir / "05_skill_job_relevance.png", bbox_inches="tight")
    plt.close()

    # 6. Missing Values & Data Quality Audit
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    cols_to_check = [
        "experience_years",
        "required_experience_years",
        "education_qualification",
        "required_education",
        "candidate_skills",
        "required_skills",
    ]
    missing_pct = (df[cols_to_check].isna().mean() * 100).sort_values(ascending=True)
    sns.barplot(x=missing_pct.values, y=missing_pct.index, color="#dd8452", ax=axes[0])
    axes[0].set_title("Missing Metadata Rate (%) Across Dataset Fields")
    axes[0].set_xlabel("Missing Percentage (%)")
    axes[0].set_ylabel("")
    for idx, val in enumerate(missing_pct.values):
        axes[0].text(val + 0.3, idx, f"{val:.1f}%", va="center", fontsize=9)

    miss_df = df.copy()
    miss_df["exp_status"] = np.where(miss_df["experience_years"].isna(), "Exp Not Mentioned", "Exp Mentioned")
    miss_ct = pd.crosstab(miss_df["exp_status"], miss_df["suitability_label"], normalize="index")[LABEL_ORDER] * 100
    miss_ct.plot(kind="bar", stacked=True, color=[LABEL_PALETTE[c] for c in LABEL_ORDER], ax=axes[1])
    axes[1].set_title("Suitability Distribution When Experience Is Missing vs. Present")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Suitability", loc="upper right")
    plt.tight_layout()
    plt.savefig(viz_dir / "06_missing_values_and_quality.png", bbox_inches="tight")
    plt.close()

    # 7. Correlations & Misleading Signals (e.g., resume length / raw skill count vs true fit)
    corr_cols = [
        "mandatory_coverage",
        "overall_skill_coverage",
        "skill_jaccard",
        "exp_gap",
        "experience_years",
        "edu_diff",
        "cand_skill_count",
        "resume_word_count",
        "suitability_numeric",
    ]
    corr_mat = df[corr_cols].corr()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
    axes[0].set_title("Feature Correlation Matrix (Numeric & Derived Signals)")

    sns.scatterplot(
        data=df.sample(min(500, len(df)), random_state=42),
        x="cand_skill_count",
        y="mandatory_coverage",
        hue="suitability_label",
        hue_order=LABEL_ORDER,
        palette=LABEL_PALETTE,
        alpha=0.75,
        ax=axes[1],
    )
    axes[1].set_title("Misleading Signal: Total Listed Skills vs. Mandatory Coverage")
    axes[1].set_xlabel("Total Candidate Skills Listed (incl. Padding/Stuffing)")
    axes[1].set_ylabel("JD Mandatory Skill Coverage")
    plt.tight_layout()
    plt.savefig(viz_dir / "07_correlations_and_misleading_signals.png", bbox_inches="tight")
    plt.close()

    # Collect exact statistics for documentation
    summary = {
        "n_in_dist_rows": int(len(df)),
        "n_train_rows": int((df["split"] == "train").sum()),
        "n_test_rows": int((df["split"] == "test").sum()),
        "n_ood_rows": int(len(ood_df)),
        "class_distribution": df["suitability_label"].value_counts().to_dict(),
        "ood_class_distribution": ood_df["suitability_label"].value_counts().to_dict(),
        "job_categories": df["job_category"].value_counts().to_dict(),
        "missing_rates_pct": {k: round(float(v), 2) for k, v in (df[cols_to_check].isna().mean() * 100).items()},
        "mean_mandatory_coverage_by_class": {
            k: round(float(v), 4)
            for k, v in df.groupby("suitability_label")["mandatory_coverage"].mean().items()
        },
        "mean_exp_gap_by_class": {
            k: round(float(v), 3)
            for k, v in df.groupby("suitability_label")["exp_gap"].mean().items()
        },
        "mean_resume_words_by_class": {
            k: round(float(v), 1)
            for k, v in df.groupby("suitability_label")["resume_word_count"].mean().items()
        },
        "correlations_with_suitability": {
            k: round(float(v), 4)
            for k, v in corr_mat["suitability_numeric"].drop("suitability_numeric").items()
        },
        "suitability_when_exp_missing_pct": {
            idx: {col: round(float(val), 2) for col, val in row.items()}
            for idx, row in miss_ct.iterrows()
        },
        "archetype_suitability_pct": {
            idx: {col: round(float(val), 2) for col, val in row.items()}
            for idx, row in arch_ct.iterrows()
        },
    }

    with open(root / "data" / "processed" / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    stats = run_eda()
    print(json.dumps(stats, indent=2))

