"""Prediction API with reliability guards, missing-info handling, and requirement explanations.

Exposes predict(resume, job_description) backed by the trained Scikit-learn
pipeline stored in models/trained_model.pkl.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import FEATURE_NAMES
from src.resume_parser import (
    assess_requirement_evidence,
    extract_text_from_pdf,
    find_skill_matches,
    parse_job_description,
    parse_resume,
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.pkl"
CLASSES = ["Unsuitable", "Partially Suitable", "Suitable"]

_MODEL_CACHE: Dict[str, Any] = {}


def load_model_bundle(model_path: Path | str = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Load and cache the trained model artifact from disk."""
    key = str(Path(model_path).resolve())
    if key not in _MODEL_CACHE:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {path}. Run `python -m src.model_training` first."
            )
        _MODEL_CACHE[key] = joblib.load(path)
    return _MODEL_CACHE[key]


def _build_experience_assessment(
    cand_exp: Optional[float],
    req_exp: Optional[float],
    max_exp: Optional[float],
) -> str:
    """Assess experience compatibility while distinguishing missing info from mismatch."""
    if req_exp is None and cand_exp is None:
        return "Not mentioned in either the resume or the job description (cannot be confidently extracted; no mismatch assumed)."
    if req_exp is None and cand_exp is not None:
        return f"Candidate states ~{cand_exp:g} year(s) of experience; job description does not specify a minimum years requirement."
    if cand_exp is None and req_exp is not None:
        return (
            f"Not mentioned in resume: candidate experience duration is unstated, so it cannot be "
            f"verified against the job requirement ({req_exp:g}+ years) and is not treated as a confirmed mismatch."
        )

    assert cand_exp is not None and req_exp is not None
    req_str = f"{req_exp:g}-{max_exp:g}" if max_exp is not None else f"{req_exp:g}+"
    if cand_exp >= req_exp:
        return f"Meets requirement: candidate has ~{cand_exp:g} year(s) vs. {req_str} years required."
    if cand_exp + 1.0 >= req_exp:
        return f"Near requirement: candidate has ~{cand_exp:g} year(s) vs. {req_str} years required (minor gap)."
    return (
        f"Confirmed experience mismatch: candidate states ~{cand_exp:g} year(s), "
        f"which is below the required {req_str} years."
    )


def _build_qualification_assessment(
    cand_edu: Optional[int],
    cand_edu_label: str,
    cand_field: Optional[str],
    cand_edu_status: str,
    cand_grad_year: Optional[int],
    req_edu: Optional[int],
    req_edu_label: str,
    req_edu_status: str,
    edu_flexible: bool,
) -> str:
    """Assess education compatibility, distinguishing pursuing vs. completed vs. unstated."""
    field_txt = f" ({cand_field})" if cand_field else ""
    yr_txt = f" (expected {cand_grad_year})" if cand_grad_year and cand_edu_status == "pursuing" else ""
    if cand_edu is None:
        cand_desc = "Not mentioned"
    elif cand_edu_status == "pursuing":
        cand_desc = f"currently pursuing {cand_edu_label}{field_txt}{yr_txt}"
    elif cand_edu_status == "completed":
        cand_desc = f"completed {cand_edu_label}{field_txt}"
    else:
        cand_desc = f"{cand_edu_label}{field_txt}"

    if req_edu is None and cand_edu is None:
        return "Not mentioned in either the resume or the job description (cannot be confidently extracted; no mismatch assumed)."
    if req_edu is None and cand_edu is not None:
        prefix = "Candidate is " if cand_edu_status == "pursuing" else "Candidate holds "
        return f"{prefix}{cand_desc}; job description does not specify a formal degree requirement."
    if cand_edu is None and req_edu is not None:
        return (
            f"Not mentioned in resume: formal education is unstated against the job requirement "
            f"({req_edu_label}); not treated as a confirmed mismatch."
        )

    assert cand_edu is not None and req_edu is not None
    if cand_edu > req_edu:
        prefix = "Candidate is " if cand_edu_status == "pursuing" else "Candidate holds "
        return f"Meets requirement: {prefix}{cand_desc} (required: {req_edu_label})."

    if cand_edu == req_edu:
        if cand_edu_status == "pursuing":
            if req_edu_status == "pursuing_or_completed":
                return (
                    f"Meets requirement: candidate is {cand_desc}, satisfying the requirement "
                    f"for candidates pursuing {req_edu_label}."
                )
            return (
                f"In progress: candidate is {cand_desc} (degree not yet completed; "
                f"job description states {req_edu_label})."
            )
        return f"Meets requirement: candidate holds {cand_desc} (required: {req_edu_label})."

    # cand_edu < req_edu
    if edu_flexible:
        return (
            f"Below stated degree ({cand_desc} vs. {req_edu_label}), but job description allows "
            f"equivalent practical experience."
        )
    prefix = "candidate is " if cand_edu_status == "pursuing" else "candidate holds "
    return (
        f"Confirmed qualification mismatch: {prefix}{cand_desc}, "
        f"while the job requires {req_edu_label}."
    )


def _compute_matching_score(proba_ordered: np.ndarray) -> int:
    """Convert [P(Unsuitable), P(Partially Suitable), P(Suitable)] into 0-100 score.

    Expected-suitability score:
      score = round(100 * (0.0 * P(Unsuitable) + 0.50 * P(Partially Suitable) + 1.0 * P(Suitable)))
    Bounded strictly to [0, 100].
    """
    weights = np.array([0.0, 0.50, 1.0], dtype=np.float64)
    raw = float(np.dot(proba_ordered, weights) * 100.0)
    return int(np.clip(round(raw), 0, 100))


def _apply_mandatory_reliability_guard(
    suitability: str,
    matching_score: int,
    n_mandatory: int,
    mand_cov: float,
    confirmed_exp_gap: Optional[float],
) -> Tuple[str, int, Optional[str]]:
    """Prevent optional skill matches from masking severe mandatory requirement failures."""
    if n_mandatory >= 3 and mand_cov < 0.25:
        if suitability != "Unsuitable":
            return (
                "Unsuitable",
                min(matching_score, 35),
                f"Reliability guard applied: fewer than 25% of mandatory JD requirements ({mand_cov*100:.0f}%) matched.",
            )
    if n_mandatory >= 2 and mand_cov < 0.50 and suitability == "Suitable":
        return (
            "Partially Suitable",
            min(matching_score, 68),
            f"Reliability guard applied: 'Suitable' downgraded because mandatory requirement coverage is {mand_cov*100:.0f}% (<50%).",
        )
    if confirmed_exp_gap is not None and confirmed_exp_gap >= 3.0 and suitability == "Suitable":
        return (
            "Partially Suitable",
            min(matching_score, 68),
            f"Reliability guard applied: confirmed experience deficit of {confirmed_exp_gap:g} years prevents 'Suitable'.",
        )
    return suitability, matching_score, None


def _confidence_label(proba_ordered: np.ndarray) -> str:
    """Classify calibrated prediction confidence from probability margin."""
    sorted_p = np.sort(proba_ordered)
    top1 = float(sorted_p[-1])
    margin = float(sorted_p[-1] - sorted_p[-2])
    if top1 >= 0.72 and margin >= 0.25:
        return "High confidence"
    if top1 >= 0.52 and margin >= 0.12:
        return "Moderate confidence"
    return "Low confidence / borderline case"


def predict(resume: str, job_description: str, model_path: Path | str = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Predict candidate suitability for a job description.

    Args:
        resume: Raw resume text (or path to an existing .pdf resume file).
        job_description: Raw job description text.
        model_path: Optional override path to the joblib model artifact.

    Returns:
        JSON-serializable dictionary with matching_score, suitability,
        matched_skills, missing_mandatory_requirements, experience_assessment,
        qualification_assessment, and explanation.
    """
    if not isinstance(resume, str) or not resume.strip():
        raise ValueError("Resume text must be a non-empty string.")
    if not isinstance(job_description, str) or not job_description.strip():
        raise ValueError("Job description must be a non-empty string.")

    resume_text = resume.strip()
    if resume_text.lower().endswith(".pdf") and Path(resume_text).is_file():
        resume_text = extract_text_from_pdf(resume_text)

    jd_text = job_description.strip()
    if len(resume_text.split()) < 3:
        raise ValueError("Resume text is too short to evaluate reliably.")
    if len(jd_text.split()) < 3:
        raise ValueError("Job description is too short to evaluate reliably.")

    bundle = load_model_bundle(model_path)
    pipeline = bundle["pipeline"]
    model_name = bundle.get("model_name", "Trained ML Model")

    pair_df = pd.DataFrame([{"resume_text": resume_text, "job_description": jd_text}])
    raw_proba = pipeline.predict_proba(pair_df)[0]
    cls_list = list(pipeline.classes_)
    proba_ordered = np.array([raw_proba[cls_list.index(c)] for c in CLASSES], dtype=np.float64)

    suitability = CLASSES[int(np.argmax(proba_ordered))]
    matching_score = _compute_matching_score(proba_ordered)
    confidence_txt = _confidence_label(proba_ordered)

    # Structured parsing & deduplicated requirement-item evaluation
    pjd = parse_job_description(jd_text)
    pr = parse_resume(resume_text, jd_extra_vocab=pjd.all_skills)

    mand_eval = assess_requirement_evidence(resume_text, pr.skills, pjd.mandatory_requirements)
    pref_eval = assess_requirement_evidence(resume_text, pr.skills, pjd.preferred_requirements)

    # Collect clean matched canonical skills across JD skills + resume matches
    matched_all, _ = find_skill_matches(resume_text, pr.skills, pjd.all_skills)
    matched_display = sorted(set(matched_all) | (set(pr.known_skills) & set(pjd.all_skills)))

    feat_vec = pipeline.named_steps["features"].transform(pair_df)[0]
    feat_map = dict(zip(FEATURE_NAMES, feat_vec))

    confirmed_exp_gap: Optional[float] = None
    if pjd.required_experience_years is not None and pr.experience_years is not None:
        confirmed_exp_gap = pjd.required_experience_years - pr.experience_years

    mand_total = mand_eval["total_count"]
    mand_matched = mand_eval["matched_count"]
    mand_cov = mand_matched / mand_total if mand_total > 0 else 0.5

    suitability, matching_score, guard_note = _apply_mandatory_reliability_guard(
        suitability,
        matching_score,
        n_mandatory=mand_total,
        mand_cov=mand_cov,
        confirmed_exp_gap=confirmed_exp_gap,
    )

    missing_mandatory_items: List[str] = list(mand_eval["missing_items"])
    if (
        pjd.required_experience_years is not None
        and pr.experience_years is not None
        and pr.experience_years + 0.5 < pjd.required_experience_years
    ):
        missing_mandatory_items.append(
            f"Minimum {pjd.required_experience_years:g}+ years experience (resume states ~{pr.experience_years:g} yrs)"
        )
    if (
        pjd.required_education_level is not None
        and pr.education_level is not None
        and pr.education_level < pjd.required_education_level
        and not pjd.education_flexible
    ):
        missing_mandatory_items.append(
            f"{pjd.required_education_label} (resume states {pr.education_label})"
        )

    exp_assessment = _build_experience_assessment(
        pr.experience_years, pjd.required_experience_years, pjd.max_experience_years
    )
    qual_assessment = _build_qualification_assessment(
        pr.education_level,
        pr.education_label,
        pr.education_field,
        pr.education_status,
        pr.expected_graduation_year,
        pjd.required_education_level,
        pjd.required_education_label,
        pjd.required_education_status,
        pjd.education_flexible,
    )

    # Requirement-level transparent explanation
    prob_str = (
        f"Suitable: {proba_ordered[2]*100:.1f}%, "
        f"Partially Suitable: {proba_ordered[1]*100:.1f}%, "
        f"Unsuitable: {proba_ordered[0]*100:.1f}%"
    )
    if mand_total > 0:
        mand_summary = f"{mand_matched}/{mand_total} mandatory requirements satisfied ({mand_cov*100:.0f}%)"
    else:
        mand_summary = (
            "explicit mandatory skill list could not be confidently extracted from JD "
            "(relying on semantic & subword text alignment)"
        )

    pref_total = pref_eval["total_count"]
    pref_matched = pref_eval["matched_count"]
    pref_summary = (
        f"{pref_matched}/{pref_total} preferred requirements satisfied"
        if pref_total > 0
        else "no separate preferred skills listed"
    )

    notes: List[str] = [
        f"Predicted '{suitability}' (score {matching_score}/100, {confidence_txt}) by {model_name} [{prob_str}].",
        f"Score drivers — Mandatory: {mand_summary}; Preferred: {pref_summary}; Semantic similarity (word TF-IDF={feat_map['word_tfidf_cosine']:.2f}, pair subword={feat_map['pair_dynamic_char_cosine']:.2f}, LSA={feat_map['lsa_semantic_cosine']:.2f}).",
    ]
    if mand_eval["matched_explicit"]:
        notes.append(f"Explicit mandatory matches: {', '.join(mand_eval['matched_explicit'])}.")
    if mand_eval["matched_inferred"] or pref_eval["matched_inferred"]:
        inf_strs = [
            f"{d['requirement']} ({d['evidence']})"
            for d in (mand_eval["matched_inferred"] + pref_eval["matched_inferred"])
        ]
        notes.append(f"Contextual/inferred evidence (not assumed beyond resume facts): {'; '.join(inf_strs)}.")
    if guard_note:
        notes.append(guard_note)
    if mand_eval["missing_items"]:
        notes.append(f"Confirmed missing mandatory requirements: {', '.join(mand_eval['missing_items'])}.")
    if pref_eval["missing_items"]:
        notes.append(f"Unmatched preferred requirements (not counted as mandatory): {', '.join(pref_eval['missing_items'])}.")
    if pjd.responsibilities:
        notes.append(
            f"JD responsibilities ({len(pjd.responsibilities)} role duties separated from technical skill requirements) were not treated as missing skills."
        )
    if pr.experience_years is None or pr.education_level is None:
        unmentioned = []
        if pr.experience_years is None:
            unmentioned.append("experience duration")
        if pr.education_level is None:
            unmentioned.append("education qualification")
        notes.append(
            f"Not mentioned in resume ({', '.join(unmentioned)}): treated as unverified rather than a confirmed mismatch."
        )
    if not pr.skills and not pjd.all_skills:
        notes.append(
            "Information extraction note: neither document yielded explicit skill tags; prediction relies on full-text similarity."
        )
    if feat_map["skill_stuffing_ratio"] > 3.2 and feat_map["skills_verified_in_narrative_ratio"] < 0.4:
        notes.append(
            "Caution: high skill-keyword density with low verification inside experience/project bullets detected."
        )

    return {
        "matching_score": int(matching_score),
        "suitability": str(suitability),
        "matched_skills": [str(s) for s in matched_display],
        "missing_mandatory_requirements": [str(m) for m in missing_mandatory_items],
        "experience_assessment": str(exp_assessment),
        "qualification_assessment": str(qual_assessment),
        "explanation": " ".join(notes),
    }
