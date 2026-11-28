"""Model training, hyperparameter optimization, calibration, and comparison pipeline.

Trains a Baseline (Majority Class) plus four genuine ML classifiers
(Logistic Regression, Random Forest, SVM, HistGradientBoosting) inside
leakage-free Scikit-learn Pipelines using 5-fold StratifiedGroupKFold CV
grouped by candidate_id. Also evaluates a Soft-Voting Ensemble and
sigmoid probability calibration (CalibratedClassifierCV), measuring
Macro-F1, OvR ROC-AUC, Brier Score, Log-Loss, and Expected Calibration Error.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

from src.feature_engineering import FEATURE_NAMES, ResumeJobFeatureExtractor

SEED = 42
CLASSES = ["Unsuitable", "Partially Suitable", "Suitable"]


def compute_multiclass_brier_and_ece(
    y_true: pd.Series,
    y_proba: np.ndarray,
    classes: List[str],
    n_bins: int = 10,
) -> Dict[str, float]:
    """Compute multi-class Brier score and confidence-based ECE."""
    y_bin = label_binarize(y_true, classes=classes)
    brier = float(np.mean(np.sum((y_proba - y_bin) ** 2, axis=1)))

    # Confidence ECE: compare max predicted probability against empirical accuracy per bin
    confidences = np.max(y_proba, axis=1)
    pred_idx = np.argmax(y_proba, axis=1)
    true_idx = np.array([classes.index(lbl) for lbl in y_true])
    correct = (pred_idx == true_idx).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        if b0 == 0.0:
            mask = (confidences >= b0) & (confidences <= b1)
        else:
            mask = (confidences > b0) & (confidences <= b1)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confidences[mask])))

    return {"brier_score": round(brier, 4), "ece": round(float(ece), 4)}


def _reorder_proba(proba: np.ndarray, model_classes: np.ndarray, target_classes: List[str]) -> np.ndarray:
    col_idx = [list(model_classes).index(c) for c in target_classes]
    return proba[:, col_idx]


def _evaluate_predictions(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    classes: List[str],
) -> Dict:
    """Compute comprehensive multi-class classification & calibration metrics."""
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=classes, output_dict=True, zero_division=0
        ),
    }

    if y_proba is not None:
        try:
            y_bin = label_binarize(y_true, classes=classes)
            auc_ovr = roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro")
            metrics["roc_auc_ovr_macro"] = round(float(auc_ovr), 4)
        except Exception:
            metrics["roc_auc_ovr_macro"] = None
        try:
            sorted_classes = sorted(classes)
            sorted_idx = [classes.index(c) for c in sorted_classes]
            proba_sorted = np.clip(y_proba[:, sorted_idx], 1e-6, 1.0)
            proba_sorted = proba_sorted / np.sum(proba_sorted, axis=1, keepdims=True)
            metrics["log_loss"] = round(float(log_loss(y_true, proba_sorted, labels=sorted_classes)), 4)
        except Exception:
            metrics["log_loss"] = None
        cal = compute_multiclass_brier_and_ece(y_true, y_proba, classes)
        metrics["brier_score"] = cal["brier_score"]
        metrics["ece"] = cal["ece"]
    else:
        metrics["roc_auc_ovr_macro"] = None
        metrics["log_loss"] = None
        metrics["brier_score"] = None
        metrics["ece"] = None

    return metrics


def train_and_compare_models(base_dir: Path | str | None = None) -> Dict:
    """Train, tune, calibrate, and compare baseline + ML models without leakage."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    proc_dir = root / "data" / "processed"
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(proc_dir / "train.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")
    ood_df = pd.read_csv(proc_dir / "ood_test.csv")

    X_train = train_df[["resume_text", "job_description"]]
    y_train = train_df["suitability_label"]
    groups_train = train_df["candidate_id"]

    X_test = test_df[["resume_text", "job_description"]]
    y_test = test_df["suitability_label"]

    X_ood = ood_df[["resume_text", "job_description"]]
    y_ood = ood_df["suitability_label"]

    cv = StratifiedGroupKFold(n_splits=5)

    # 1. Baseline Dummy Classifier
    baseline_pipe = Pipeline([
        ("features", ResumeJobFeatureExtractor(max_word_features=2000, max_char_features=2000, lsa_components=30, random_state=SEED)),
        ("scaler", StandardScaler()),
        ("clf", DummyClassifier(strategy="most_frequent")),
    ])
    baseline_pipe.fit(X_train, y_train)
    base_pred = baseline_pipe.predict(X_test)
    base_proba = _reorder_proba(baseline_pipe.predict_proba(X_test), baseline_pipe.classes_, CLASSES)
    base_ood_pred = baseline_pipe.predict(X_ood)
    base_ood_proba = _reorder_proba(baseline_pipe.predict_proba(X_ood), baseline_pipe.classes_, CLASSES)

    results: Dict[str, Dict] = {
        "Baseline (Majority Class)": {
            "best_params": {"strategy": "most_frequent"},
            "cv_macro_f1": round(float(f1_score(y_train, baseline_pipe.predict(X_train), average="macro", zero_division=0)), 4),
            "train_time_sec": 0.1,
            "test_metrics": _evaluate_predictions(y_test, base_pred, base_proba, CLASSES),
            "ood_metrics": _evaluate_predictions(y_ood, base_ood_pred, base_ood_proba, CLASSES),
        }
    }

    # 2. Candidate ML models
    model_specs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=SEED),
            {
                "clf__C": [0.25, 1.0, 3.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {
                "clf__n_estimators": [200],
                "clf__max_depth": [8, 12],
                "clf__min_samples_leaf": [2, 5],
                "clf__class_weight": [None, "balanced_subsample"],
            },
        ),
        "Support Vector Machine (SVM)": (
            SVC(probability=True, random_state=SEED),
            {
                "clf__kernel": ["linear", "rbf"],
                "clf__C": [0.5, 2.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=SEED),
            {
                "clf__learning_rate": [0.05, 0.08],
                "clf__max_depth": [3, 4],
                "clf__min_samples_leaf": [25, 40],
                "clf__l2_regularization": [2.0],
            },
        ),
    }

    trained_pipelines: Dict[str, Pipeline] = {}
    best_model_name = ""
    best_selection_score = -1.0
    best_cv_score = -1.0

    for name, (estimator, param_grid) in model_specs.items():
        print(f"Training & tuning {name}...")
        t0 = time.time()
        pipe = Pipeline([
            ("features", ResumeJobFeatureExtractor(
                max_word_features=2000,
                max_char_features=2000,
                lsa_components=30,
                random_state=SEED,
            )),
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ])

        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=1,
            refit=True,
            return_train_score=True,
            verbose=0,
        )
        search.fit(X_train, y_train, groups=groups_train)
        elapsed = round(time.time() - t0, 2)

        best_pipe = search.best_estimator_
        trained_pipelines[name] = best_pipe

        train_pred = best_pipe.predict(X_train)
        train_f1 = round(float(f1_score(y_train, train_pred, average="macro")), 4)

        test_pred = best_pipe.predict(X_test)
        test_proba = _reorder_proba(best_pipe.predict_proba(X_test), best_pipe.classes_, CLASSES)

        ood_pred = best_pipe.predict(X_ood)
        ood_proba = _reorder_proba(best_pipe.predict_proba(X_ood), best_pipe.classes_, CLASSES)

        cv_score = round(float(search.best_score_), 4)
        best_idx = int(search.best_index_)
        cv_train_score = float(search.cv_results_["mean_train_score"][best_idx])
        overfit_gap = max(0.0, cv_train_score - cv_score)

        # Compute OOF CV probability calibration (Brier & ECE) strictly on training folds
        oof_proba = _reorder_proba(
            cross_val_predict(best_pipe, X_train, y_train, cv=cv, groups=groups_train, method="predict_proba"),
            best_pipe.classes_,
            CLASSES,
        )
        oof_cal = compute_multiclass_brier_and_ece(y_train, oof_proba, CLASSES)
        excess_overfit = max(0.0, overfit_gap - 0.08)
        selection_score = round(cv_score - 0.15 * excess_overfit - 0.15 * oof_cal["brier_score"], 4)

        results[name] = {
            "best_params": search.best_params_,
            "cv_macro_f1": cv_score,
            "cv_train_macro_f1": round(cv_train_score, 4),
            "cv_brier_score": oof_cal["brier_score"],
            "cv_ece": oof_cal["ece"],
            "train_macro_f1": train_f1,
            "overfit_penalized_cv_score": selection_score,
            "train_time_sec": elapsed,
            "test_metrics": _evaluate_predictions(y_test, test_pred, test_proba, CLASSES),
            "ood_metrics": _evaluate_predictions(y_ood, ood_pred, ood_proba, CLASSES),
        }

        print(
            f"  -> {name}: CV F1={cv_score:.4f}, CV Brier={oof_cal['brier_score']:.4f} (sel={selection_score:.4f}) | "
            f"Test Acc={results[name]['test_metrics']['accuracy']:.4f}, "
            f"Test F1={results[name]['test_metrics']['macro_f1']:.4f} | "
            f"OOD F1={results[name]['ood_metrics']['macro_f1']:.4f} ({elapsed}s)"
        )

        if selection_score > best_selection_score:
            best_selection_score = selection_score
            best_cv_score = cv_score
            best_model_name = name

    # 3. Soft-Voting Ensemble (Logistic Regression + SVM + Random Forest)
    print("Evaluating Soft-Voting Ensemble (LogReg + SVM + RF)...")
    t0 = time.time()
    lr_est = clone(trained_pipelines["Logistic Regression"].named_steps["clf"])
    svm_est = clone(trained_pipelines["Support Vector Machine (SVM)"].named_steps["clf"])
    rf_est = clone(trained_pipelines["Random Forest"].named_steps["clf"])

    ensemble_clf = VotingClassifier(
        estimators=[("lr", lr_est), ("svm", svm_est), ("rf", rf_est)],
        voting="soft",
        weights=[1.2, 1.0, 1.0],
    )
    ens_pipe = Pipeline([
        ("features", ResumeJobFeatureExtractor(
            max_word_features=2000, max_char_features=2000, lsa_components=30, random_state=SEED
        )),
        ("scaler", StandardScaler()),
        ("clf", ensemble_clf),
    ])
    ens_pipe.fit(X_train, y_train)
    ens_oof_proba = _reorder_proba(
        cross_val_predict(ens_pipe, X_train, y_train, cv=cv, groups=groups_train, method="predict_proba"),
        ens_pipe.classes_,
        CLASSES,
    )
    ens_oof_pred = [CLASSES[i] for i in np.argmax(ens_oof_proba, axis=1)]
    ens_cv_f1 = round(float(f1_score(y_train, ens_oof_pred, average="macro")), 4)
    ens_oof_cal = compute_multiclass_brier_and_ece(y_train, ens_oof_proba, CLASSES)

    ens_train_f1 = round(float(f1_score(y_train, ens_pipe.predict(X_train), average="macro")), 4)
    ens_overfit_gap = max(0.0, ens_train_f1 - ens_cv_f1)
    ens_excess_overfit = max(0.0, ens_overfit_gap - 0.08)
    ens_sel_score = round(ens_cv_f1 - 0.15 * ens_excess_overfit - 0.15 * ens_oof_cal["brier_score"], 4)

    ens_test_pred = ens_pipe.predict(X_test)
    ens_test_proba = _reorder_proba(ens_pipe.predict_proba(X_test), ens_pipe.classes_, CLASSES)
    ens_ood_pred = ens_pipe.predict(X_ood)
    ens_ood_proba = _reorder_proba(ens_pipe.predict_proba(X_ood), ens_pipe.classes_, CLASSES)

    trained_pipelines["Soft-Voting Ensemble (LR+SVM+RF)"] = ens_pipe
    results["Soft-Voting Ensemble (LR+SVM+RF)"] = {
        "best_params": {"voting": "soft", "weights": [1.2, 1.0, 1.0]},
        "cv_macro_f1": ens_cv_f1,
        "cv_train_macro_f1": ens_train_f1,
        "cv_brier_score": ens_oof_cal["brier_score"],
        "cv_ece": ens_oof_cal["ece"],
        "train_macro_f1": ens_train_f1,
        "overfit_penalized_cv_score": ens_sel_score,
        "train_time_sec": round(time.time() - t0, 2),
        "test_metrics": _evaluate_predictions(y_test, ens_test_pred, ens_test_proba, CLASSES),
        "ood_metrics": _evaluate_predictions(y_ood, ens_ood_pred, ens_ood_proba, CLASSES),
    }
    print(
        f"  -> Ensemble: CV F1={ens_cv_f1:.4f}, CV Brier={ens_oof_cal['brier_score']:.4f} (sel={ens_sel_score:.4f}) | "
        f"Test Acc={results['Soft-Voting Ensemble (LR+SVM+RF)']['test_metrics']['accuracy']:.4f}, "
        f"Test F1={results['Soft-Voting Ensemble (LR+SVM+RF)']['test_metrics']['macro_f1']:.4f} | "
        f"OOD F1={results['Soft-Voting Ensemble (LR+SVM+RF)']['ood_metrics']['macro_f1']:.4f}"
    )

    if ens_sel_score > best_selection_score:
        best_selection_score = ens_sel_score
        best_cv_score = ens_cv_f1
        best_model_name = "Soft-Voting Ensemble (LR+SVM+RF)"

    # 4. Calibrate probabilities of the selected winning model via Sigmoid (Platt) calibration
    # Compare CV Brier & Log-Loss before vs. after calibration strictly on training folds
    print(f"Checking Sigmoid Probability Calibration for {best_model_name}...")
    uncal_pipe = trained_pipelines[best_model_name]
    cal_pipe = Pipeline([
        ("features", clone(uncal_pipe.named_steps["features"])),
        ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(
            estimator=clone(uncal_pipe.named_steps["clf"]),
            method="sigmoid",
            cv=3,
        )),
    ])

    uncal_oof_proba = _reorder_proba(
        cross_val_predict(uncal_pipe, X_train, y_train, cv=cv, groups=groups_train, method="predict_proba"),
        uncal_pipe.classes_ if hasattr(uncal_pipe, "classes_") else np.array(CLASSES),
        CLASSES,
    )
    cal_pipe.fit(X_train, y_train)
    cal_oof_proba = _reorder_proba(
        cross_val_predict(cal_pipe, X_train, y_train, cv=cv, groups=groups_train, method="predict_proba"),
        cal_pipe.classes_,
        CLASSES,
    )

    uncal_cv_cal = compute_multiclass_brier_and_ece(y_train, uncal_oof_proba, CLASSES)
    cal_cv_cal = compute_multiclass_brier_and_ece(y_train, cal_oof_proba, CLASSES)

    cal_test_pred = cal_pipe.predict(X_test)
    cal_test_proba = _reorder_proba(cal_pipe.predict_proba(X_test), cal_pipe.classes_, CLASSES)
    cal_ood_pred = cal_pipe.predict(X_ood)
    cal_ood_proba = _reorder_proba(cal_pipe.predict_proba(X_ood), cal_pipe.classes_, CLASSES)

    cal_label = f"Calibrated {best_model_name}"
    trained_pipelines[cal_label] = cal_pipe
    results[cal_label] = {
        "best_params": {"base_model": best_model_name, "calibration": "sigmoid (cv=3)"},
        "cv_macro_f1": round(float(f1_score(y_train, [CLASSES[i] for i in np.argmax(cal_oof_proba, axis=1)], average="macro")), 4),
        "cv_brier_uncalibrated": uncal_cv_cal["brier_score"],
        "cv_brier_calibrated": cal_cv_cal["brier_score"],
        "cv_ece_uncalibrated": uncal_cv_cal["ece"],
        "cv_ece_calibrated": cal_cv_cal["ece"],
        "train_time_sec": 0.0,
        "test_metrics": _evaluate_predictions(y_test, cal_test_pred, cal_test_proba, CLASSES),
        "ood_metrics": _evaluate_predictions(y_ood, cal_ood_pred, cal_ood_proba, CLASSES),
    }
    print(
        f"  -> Calibration CV Brier: {uncal_cv_cal['brier_score']:.4f} -> {cal_cv_cal['brier_score']:.4f} | "
        f"CV ECE: {uncal_cv_cal['ece']:.4f} -> {cal_cv_cal['ece']:.4f}"
    )

    # Deploy calibrated version if it improves (or matches) CV Brier without hurting CV Macro-F1
    use_calibrated = (
        cal_cv_cal["brier_score"] <= uncal_cv_cal["brier_score"]
        and results[cal_label]["cv_macro_f1"] >= best_cv_score - 0.015
    )
    final_model_name = cal_label if use_calibrated else best_model_name
    winning_pipeline = trained_pipelines[final_model_name]

    artifact = {
        "model_name": final_model_name,
        "base_model_name": best_model_name,
        "is_calibrated": use_calibrated,
        "pipeline": winning_pipeline,
        "classes": CLASSES,
        "feature_names": FEATURE_NAMES,
        "cv_macro_f1": results[final_model_name]["cv_macro_f1"],
        "seed": SEED,
    }
    joblib.dump(artifact, models_dir / "trained_model.pkl")
    joblib.dump(trained_pipelines, models_dir / "candidate_models.pkl")

    summary = {
        "selected_model": final_model_name,
        "base_winner_before_calibration": best_model_name,
        "calibration_applied": use_calibrated,
        "selection_criterion": "Highest 5-fold StratifiedGroupKFold CV Macro-F1 penalized for train-CV overfit gap and CV Brier score + sigmoid calibration check (zero test-set peeking)",
        "classes": CLASSES,
        "models": results,
    }
    with open(models_dir / "training_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSelected final deployed model: {final_model_name}")
    return summary


if __name__ == "__main__":
    train_and_compare_models()
