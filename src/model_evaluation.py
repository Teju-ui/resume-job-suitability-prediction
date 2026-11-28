"""Model evaluation, cross-split duplicate audit, calibration diagnostics, and error analysis.

Evaluates all trained candidate models + ensemble + calibration on the held-out
Test set and OOD unseen-roles set, audits exact & near-duplicate leakage between
train and test, saves diagnostic plots to visualizations/, and extracts concrete
misclassified cases for error analysis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, auc, f1_score, roc_curve
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import label_binarize

from src.feature_engineering import FEATURE_NAMES

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 140, "axes.titlesize": 11, "axes.titleweight": "bold"})

CLASSES = ["Unsuitable", "Partially Suitable", "Suitable"]


def _reorder_proba(proba: np.ndarray, model_classes: np.ndarray, target_classes: List[str]) -> np.ndarray:
    col_idx = [list(model_classes).index(c) for c in target_classes]
    return proba[:, col_idx]


def audit_cross_split_duplicates(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict:
    """Verify zero entity, exact-text, or near-duplicate (>=0.90 cosine) leakage across train/test."""
    cand_overlap = len(set(train_df["candidate_id"]) & set(test_df["candidate_id"]))
    job_overlap = len(set(train_df["job_id"]) & set(test_df["job_id"]))

    train_res = train_df["resume_text"].astype(str).unique().tolist()
    test_res = test_df["resume_text"].astype(str).unique().tolist()
    exact_res_overlap = len(set(train_res) & set(test_res))

    train_jds = train_df["job_description"].astype(str).unique().tolist()
    test_jds = test_df["job_description"].astype(str).unique().tolist()
    exact_jd_overlap = len(set(train_jds) & set(test_jds))

    # Near-duplicate detection via TF-IDF cosine similarity >= 0.90 across splits
    vec_res = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    tr_r_mat = vec_res.fit_transform(train_res)
    te_r_mat = vec_res.transform(test_res)
    res_sim = cosine_similarity(te_r_mat, tr_r_mat)
    max_res_sim = float(np.max(res_sim)) if res_sim.size else 0.0
    near_dup_res = int(np.sum(np.max(res_sim, axis=1) >= 0.90)) if res_sim.size else 0

    vec_jd = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    tr_j_mat = vec_jd.fit_transform(train_jds)
    te_j_mat = vec_jd.transform(test_jds)
    jd_sim = cosine_similarity(te_j_mat, tr_j_mat)
    max_jd_sim = float(np.max(jd_sim)) if jd_sim.size else 0.0
    near_dup_jds = int(np.sum(np.max(jd_sim, axis=1) >= 0.90)) if jd_sim.size else 0

    return {
        "candidate_id_overlap": cand_overlap,
        "job_id_overlap": job_overlap,
        "exact_resume_text_overlap": exact_res_overlap,
        "exact_jd_text_overlap": exact_jd_overlap,
        "near_duplicate_resumes_cos_ge_090": near_dup_res,
        "max_cross_split_resume_cosine": round(max_res_sim, 4),
        "near_duplicate_jds_cos_ge_090": near_dup_jds,
        "max_cross_split_jd_cosine": round(max_jd_sim, 4),
    }


def run_evaluation(base_dir: Path | str | None = None) -> Dict:
    """Generate evaluation plots, duplicate audit, calibration curves, and error cases."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    proc_dir = root / "data" / "processed"
    models_dir = root / "models"
    viz_dir = root / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(proc_dir / "train.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")
    ood_df = pd.read_csv(proc_dir / "ood_test.csv")

    dup_audit = audit_cross_split_duplicates(train_df, test_df)

    with open(models_dir / "training_results.json", "r", encoding="utf-8") as f:
        train_results = json.load(f)

    bundle = joblib.load(models_dir / "trained_model.pkl")
    candidate_models: Dict = joblib.load(models_dir / "candidate_models.pkl")

    selected_name = bundle["model_name"]
    base_winner_name = bundle.get("base_model_name", selected_name)
    best_pipe = bundle["pipeline"]

    X_test = test_df[["resume_text", "job_description"]]
    y_test = test_df["suitability_label"]
    X_ood = ood_df[["resume_text", "job_description"]]
    y_ood = ood_df["suitability_label"]

    # 1. Model Comparison Plot (In-Dist Test vs OOD Unseen Roles)
    comp_rows = []
    for m_name, info in train_results["models"].items():
        tm = info["test_metrics"]
        om = info["ood_metrics"]
        comp_rows.append({
            "Model": m_name.replace("Support Vector Machine (SVM)", "SVM").replace("Soft-Voting Ensemble (LR+SVM+RF)", "Voting Ensemble"),
            "Test Accuracy": tm["accuracy"],
            "Test Macro-F1": tm["macro_f1"],
            "Test ROC-AUC": tm["roc_auc_ovr_macro"] or 0.5,
            "OOD Macro-F1": om["macro_f1"],
        })
    comp_df = pd.DataFrame(comp_rows)

    melted = comp_df.melt(
        id_vars="Model",
        value_vars=["Test Accuracy", "Test Macro-F1", "Test ROC-AUC", "OOD Macro-F1"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(13, 5.5))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax)
    ax.set_ylim(0, 1.09)
    ax.set_title("Model Comparison: Held-Out Test vs. Unseen-Role OOD Set")
    ax.tick_params(axis="x", rotation=18)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)
    plt.tight_layout()
    plt.savefig(viz_dir / "08_model_comparison_metrics.png", bbox_inches="tight")
    plt.close()

    # 2. Confusion Matrices (Core ML Models on Test + Deployed Winner on Test & OOD)
    display_keys = [
        k for k in [
            "Logistic Regression",
            "Random Forest",
            "Support Vector Machine (SVM)",
            "HistGradientBoosting",
            "Soft-Voting Ensemble (LR+SVM+RF)",
        ]
        if k in candidate_models
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.ravel()
    for i, m_name in enumerate(display_keys[:5]):
        cm = np.array(train_results["models"][m_name]["test_metrics"]["confusion_matrix"])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
        disp.plot(ax=axes_flat[i], cmap="Blues", colorbar=False, values_format="d")
        short = m_name.replace("Support Vector Machine (SVM)", "SVM").replace("Soft-Voting Ensemble (LR+SVM+RF)", "Ensemble")
        axes_flat[i].set_title(f"{short} (Test)\nMacro-F1={train_results['models'][m_name]['test_metrics']['macro_f1']:.3f}")
        axes_flat[i].tick_params(axis="x", rotation=18)

    cm_ood = np.array(train_results["models"][selected_name]["ood_metrics"]["confusion_matrix"])
    disp_ood = ConfusionMatrixDisplay(confusion_matrix=cm_ood, display_labels=CLASSES)
    disp_ood.plot(ax=axes_flat[5], cmap="Greens", colorbar=False, values_format="d")
    axes_flat[5].set_title(f"{selected_name} (OOD Unseen)\nMacro-F1={train_results['models'][selected_name]['ood_metrics']['macro_f1']:.3f}")
    axes_flat[5].tick_params(axis="x", rotation=18)

    plt.tight_layout()
    plt.savefig(viz_dir / "09_confusion_matrices.png", bbox_inches="tight")
    plt.close()

    # 3. OvR ROC Curves for Deployed Model (Test & OOD)
    test_proba = _reorder_proba(best_pipe.predict_proba(X_test), best_pipe.classes_, CLASSES)
    ood_proba = _reorder_proba(best_pipe.predict_proba(X_ood), best_pipe.classes_, CLASSES)
    y_test_bin = label_binarize(y_test, classes=CLASSES)
    y_ood_bin = label_binarize(y_ood, classes=CLASSES)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#d9534f", "#f0ad4e", "#2e8b57"]
    for idx, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_test_bin[:, idx], test_proba[:, idx])
        axes[0].plot(fpr, tpr, color=colors[idx], lw=2, label=f"{cls} (AUC = {auc(fpr, tpr):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title(f"One-vs-Rest ROC (Held-Out Test) — {selected_name}")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    for idx, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_ood_bin[:, idx], ood_proba[:, idx])
        axes[1].plot(fpr, tpr, color=colors[idx], lw=2, label=f"{cls} (AUC = {auc(fpr, tpr):.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_title(f"One-vs-Rest ROC (OOD Unseen Roles) — {selected_name}")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(viz_dir / "10_roc_curves.png", bbox_inches="tight")
    plt.close()

    # 4. Permutation Feature Importance on Held-Out Test Set
    X_test_feats = best_pipe.named_steps["features"].transform(X_test)
    X_test_scaled = best_pipe.named_steps["scaler"].transform(X_test_feats)
    clf = best_pipe.named_steps["clf"]
    perm = permutation_importance(
        clf,
        X_test_scaled,
        y_test,
        n_repeats=15,
        random_state=42,
        scoring="f1_macro",
    )
    imp_df = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "Importance": perm.importances_mean,
        "Std": perm.importances_std,
    }).sort_values("Importance", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    top_imp = imp_df.head(15).iloc[::-1]
    ax.barh(top_imp["Feature"], top_imp["Importance"], xerr=top_imp["Std"], color="#4c72b0")
    ax.set_title(f"Top 15 Permutation Feature Importances (Test Macro-F1 Drop) — {selected_name}")
    ax.set_xlabel("Mean Decrease in Macro-F1")
    plt.tight_layout()
    plt.savefig(viz_dir / "11_feature_importance.png", bbox_inches="tight")
    plt.close()

    # 5. Calibration Reliability Curve (Uncalibrated Base Winner vs. Calibrated Model)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    uncal_pipe = candidate_models.get(base_winner_name, best_pipe)
    uncal_proba = _reorder_proba(uncal_pipe.predict_proba(X_test), uncal_pipe.classes_, CLASSES)
    cal_key = f"Calibrated {base_winner_name}"
    cal_pipe = candidate_models.get(cal_key, best_pipe)
    cal_proba = _reorder_proba(cal_pipe.predict_proba(X_test), cal_pipe.classes_, CLASSES)

    for label_txt, probs, style in [
        (f"Uncalibrated {base_winner_name} (Suitable)", uncal_proba[:, 2], "o-"),
        (f"Sigmoid-Calibrated {base_winner_name} (Suitable)", cal_proba[:, 2], "s-"),
        (f"Uncalibrated {base_winner_name} (Unsuitable)", uncal_proba[:, 0], "^--"),
        (f"Sigmoid-Calibrated {base_winner_name} (Unsuitable)", cal_proba[:, 0], "d--"),
    ]:
        pos_idx = 2 if "Suitable)" in label_txt else 0
        y_cls = (y_test == CLASSES[pos_idx]).astype(int)
        prob_true, prob_pred = calibration_curve(y_cls, probs, n_bins=8, strategy="uniform")
        ax.plot(prob_pred, prob_true, style, lw=1.8, label=label_txt)

    ax.set_title("Probability Calibration Reliability Curve (Held-Out Test)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(viz_dir / "12_calibration_curve.png", bbox_inches="tight")
    plt.close()

    # 6. Subgroup Breakdown & Error Extraction
    test_pred = best_pipe.predict(X_test)
    ood_pred = best_pipe.predict(X_ood)

    test_eval_df = test_df.copy()
    test_eval_df["pred"] = test_pred
    for i, c in enumerate(CLASSES):
        test_eval_df[f"prob_{c}"] = np.round(test_proba[:, i], 4)
    test_eval_df["correct"] = test_eval_df["suitability_label"] == test_eval_df["pred"]

    category_perf = {
        cat: {
            "count": int(len(grp)),
            "accuracy": round(float(grp["correct"].mean()), 4),
            "macro_f1": round(float(f1_score(grp["suitability_label"], grp["pred"], average="macro", zero_division=0)), 4),
        }
        for cat, grp in test_eval_df.groupby("job_category")
    }

    archetype_perf = {
        arch: {
            "count": int(len(grp)),
            "accuracy": round(float(grp["correct"].mean()), 4),
            "macro_f1": round(float(f1_score(grp["suitability_label"], grp["pred"], average="macro", zero_division=0)), 4),
        }
        for arch, grp in test_eval_df.groupby("match_archetype")
    }

    test_eval_df["missing_profile"] = np.where(
        test_eval_df["experience_years"].isna() | test_eval_df["education_qualification"].isna(),
        "has_missing_metadata",
        "complete_metadata",
    )
    missing_perf = {
        mp: {
            "count": int(len(grp)),
            "accuracy": round(float(grp["correct"].mean()), 4),
            "macro_f1": round(float(f1_score(grp["suitability_label"], grp["pred"], average="macro", zero_division=0)), 4),
        }
        for mp, grp in test_eval_df.groupby("missing_profile")
    }

    ood_eval_df = ood_df.copy()
    ood_eval_df["pred"] = ood_pred
    for i, c in enumerate(CLASSES):
        ood_eval_df[f"prob_{c}"] = np.round(ood_proba[:, i], 4)
    ood_eval_df["correct"] = ood_eval_df["suitability_label"] == ood_eval_df["pred"]

    ood_cat_perf = {
        cat: {
            "count": int(len(grp)),
            "accuracy": round(float(grp["correct"].mean()), 4),
            "macro_f1": round(float(f1_score(grp["suitability_label"], grp["pred"], average="macro", zero_division=0)), 4),
        }
        for cat, grp in ood_eval_df.groupby("job_category")
    }

    errors_df = test_eval_df[~test_eval_df["correct"]].copy()
    ood_errors_df = ood_eval_df[~ood_eval_df["correct"]].copy()

    def _serialize_cases(df_sub: pd.DataFrame, feats_mat: np.ndarray, orig_df: pd.DataFrame, max_cases: int = 10) -> List[Dict]:
        cases = []
        for idx, row in df_sub.head(max_cases).iterrows():
            pos = orig_df.index.get_loc(idx)
            feat_map = {fn: round(float(feats_mat[pos, j]), 4) for j, fn in enumerate(FEATURE_NAMES)}
            cases.append({
                "candidate_id": row["candidate_id"],
                "job_id": row["job_id"],
                "job_category": row["job_category"],
                "candidate_primary_role": row["candidate_primary_role"],
                "match_archetype": row["match_archetype"],
                "true_label": row["suitability_label"],
                "predicted_label": row["pred"],
                "probabilities": {c: float(row[f"prob_{c}"]) for c in CLASSES},
                "experience_years_raw": None if pd.isna(row["experience_years"]) else float(row["experience_years"]),
                "required_exp_raw": None if pd.isna(row["required_experience_years"]) else float(row["required_experience_years"]),
                "education_raw": None if pd.isna(row["education_qualification"]) else str(row["education_qualification"]),
                "required_edu_raw": None if pd.isna(row["required_education"]) else str(row["required_education"]),
                "key_features": {
                    k: feat_map[k]
                    for k in [
                        "mandatory_skill_coverage",
                        "overall_skill_coverage",
                        "pair_dynamic_char_cosine",
                        "pair_dynamic_word_cosine",
                        "skills_verified_in_narrative_ratio",
                        "mandatory_gate_interaction",
                        "word_tfidf_cosine",
                        "lsa_semantic_cosine",
                        "exp_diff",
                        "exp_deficit_flag",
                        "cand_exp_missing",
                        "edu_diff",
                    ]
                },
                "resume_excerpt": str(row["resume_text"])[:320],
                "jd_excerpt": str(row["job_description"])[:320],
            })
        return cases

    X_ood_feats = best_pipe.named_steps["features"].transform(X_ood)

    fp_cases = errors_df[
        (errors_df["suitability_label"] == "Unsuitable")
        & (errors_df["pred"].isin(["Suitable", "Partially Suitable"]))
    ]
    fn_cases = errors_df[
        (errors_df["suitability_label"].isin(["Suitable", "Partially Suitable"]))
        & (errors_df["pred"] == "Unsuitable")
    ]
    boundary_cases = errors_df[
        (
            (errors_df["suitability_label"] == "Suitable")
            & (errors_df["pred"] == "Partially Suitable")
        )
        | (
            (errors_df["suitability_label"] == "Partially Suitable")
            & (errors_df["pred"] == "Suitable")
        )
    ]

    report = {
        "selected_model": selected_name,
        "duplicate_and_leakage_audit": dup_audit,
        "test_total": int(len(test_eval_df)),
        "test_errors": int(len(errors_df)),
        "ood_total": int(len(ood_eval_df)),
        "ood_errors": int(len(ood_errors_df)),
        "error_breakdown": {
            "false_positives_unsuitable_promoted": int(len(fp_cases)),
            "false_negatives_viable_rejected": int(len(fn_cases)),
            "suitable_partial_boundary_swaps": int(len(boundary_cases)),
        },
        "top_features_permutation": imp_df.head(12).to_dict(orient="records"),
        "subgroup_job_category": category_perf,
        "subgroup_archetype": archetype_perf,
        "subgroup_missing_metadata": missing_perf,
        "ood_job_category": ood_cat_perf,
        "sample_false_positives": _serialize_cases(fp_cases, X_test_feats, test_df, 3),
        "sample_false_negatives": _serialize_cases(fn_cases, X_test_feats, test_df, 3),
        "sample_boundary_errors": _serialize_cases(boundary_cases, X_test_feats, test_df, 3),
        "sample_ood_errors": _serialize_cases(ood_errors_df, X_ood_feats, ood_df, 3),
    }

    with open(models_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"Duplicate audit: cand_overlap={dup_audit['candidate_id_overlap']}, "
        f"jd_overlap={dup_audit['job_id_overlap']}, "
        f"near_dup_resumes={dup_audit['near_duplicate_resumes_cos_ge_090']}, "
        f"near_dup_jds={dup_audit['near_duplicate_jds_cos_ge_090']}"
    )
    print(f"Evaluation complete: Test errors={len(errors_df)}/{len(test_eval_df)}, OOD errors={len(ood_errors_df)}/{len(ood_eval_df)}")
    return report


if __name__ == "__main__":
    run_evaluation()
