"""Leakage-free NLP & domain feature engineering pipeline.

Fits TF-IDF (word n-grams, char_wb n-grams) and TruncatedSVD (LSA) strictly on
training text, then transforms any (resume_text, job_description) pair into a
domain-invariant feature vector combining:
- Pairwise lexical & semantic text similarity (TF-IDF + LSA)
- Mandatory vs. preferred skill alignment (including open-vocab unseen skills)
- Experience and education compatibility with explicit missingness indicators
  (never assuming missing data equals a confirmed mismatch)
- Contextual credibility signals (e.g., skill-to-context ratio)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import paired_cosine_distances

from src.data_preprocessing import clean_text, extract_all_skills, preprocess_for_tfidf
from src.resume_parser import (
    assess_requirement_evidence,
    extract_experience_narrative,
    find_skill_matches,
    parse_job_description,
    parse_resume,
)

FEATURE_NAMES: List[str] = [
    "word_tfidf_cosine",
    "char_tfidf_cosine",
    "lsa_semantic_cosine",
    "title_headline_cosine",
    "skill_text_tfidf_cosine",
    "pair_dynamic_char_cosine",
    "pair_dynamic_word_cosine",
    "mandatory_skill_coverage",
    "overall_skill_coverage",
    "preferred_skill_coverage",
    "has_preferred_skills",
    "skill_jaccard",
    "skills_verified_in_narrative_ratio",
    "mandatory_gate_interaction",
    "matched_mandatory_log",
    "missing_mandatory_log",
    "exp_diff",
    "exp_ratio",
    "exp_deficit_flag",
    "cand_exp_missing",
    "req_exp_missing",
    "edu_diff",
    "edu_deficit_flag",
    "cand_edu_missing",
    "req_edu_missing",
    "skill_stuffing_ratio",
    "resume_log_words",
]


def _extract_pairs(X: Union[pd.DataFrame, Iterable[Tuple[str, str]], List[dict]]) -> Tuple[List[str], List[str]]:
    """Normalize input container into parallel lists of (resumes, job_descriptions)."""
    if isinstance(X, pd.DataFrame):
        resumes = X["resume_text"].fillna("").astype(str).tolist()
        jds = X["job_description"].fillna("").astype(str).tolist()
        return resumes, jds

    resumes, jds = [], []
    for item in X:
        if isinstance(item, dict):
            resumes.append(str(item.get("resume_text", item.get("resume", "")) or ""))
            jds.append(str(item.get("job_description", "") or ""))
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            resumes.append(str(item[0] or ""))
            jds.append(str(item[1] or ""))
        else:
            raise ValueError("Each input item must be a dict or (resume, job_description) tuple.")
    return resumes, jds


def _paired_cosine_sim(mat_a, mat_b) -> np.ndarray:
    """Compute row-wise cosine similarity safely (0.0 when either vector is zero norm)."""
    sims = 1.0 - paired_cosine_distances(mat_a, mat_b)
    sims = np.nan_to_num(sims, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(sims, 0.0, 1.0)


@lru_cache(maxsize=8192)
def _cached_preprocess_single(text: str) -> Tuple[str, str]:
    """Stateless per-document text normalization cache (zero cross-row state)."""
    return clean_text(text), preprocess_for_tfidf(text)


def _pair_local_cosine(text_a: str, text_b: str, char_level: bool = False) -> float:
    """Compute vocabulary-independent TF-IDF cosine strictly between two texts.

    Requires zero training-corpus vocabulary, guaranteeing non-zero subword and
    lexical similarity even on completely unseen OOD job roles and rare skills.
    """
    if not text_a.strip() or not text_b.strip():
        return 0.0
    try:
        if char_level:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True)
        else:
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        mat = vec.fit_transform([text_a, text_b])
        sim = float((mat[0] @ mat[1].T).toarray()[0, 0])
        return float(np.clip(sim, 0.0, 1.0))
    except ValueError:
        return 0.0


@lru_cache(maxsize=8192)
def _cached_parse_pair_structured(resume_text: str, jd_text: str) -> Tuple[str, str, str, str, Tuple[float, ...]]:
    """Stateless per-pair structured parsing cache (zero cross-row or label state).

    Returns (headline_norm, title_norm, res_skills_str, jd_skills_str, numeric_22_tuple).
    """
    pjd = parse_job_description(jd_text)
    pr = parse_resume(resume_text, jd_extra_vocab=pjd.all_skills)

    # Evaluate deduplicated RequirementItems (supports OR-groups & contextual evidence without double penalties)
    mand_eval = assess_requirement_evidence(pr.raw_text, pr.skills, pjd.mandatory_requirements)
    pref_eval = assess_requirement_evidence(pr.raw_text, pr.skills, pjd.preferred_requirements)
    all_reqs = pjd.mandatory_requirements + pjd.preferred_requirements
    all_eval = assess_requirement_evidence(pr.raw_text, pr.skills, all_reqs)

    matched_all, _ = find_skill_matches(pr.raw_text, pr.skills, pjd.all_skills)

    mand_total = mand_eval["total_count"]
    mand_matched = mand_eval["matched_count"]
    mand_missing = mand_total - mand_matched

    mand_cov = mand_matched / mand_total if mand_total > 0 else 0.5
    all_cov = all_eval["matched_count"] / all_eval["total_count"] if all_eval["total_count"] > 0 else -1.0
    has_pref = 1.0 if pref_eval["total_count"] > 0 else 0.0
    pref_cov = pref_eval["matched_count"] / pref_eval["total_count"] if pref_eval["total_count"] > 0 else 0.5

    union_skills = set(pr.skills) | set(pjd.all_skills)
    jaccard = len(matched_all) / len(union_skills) if union_skills else 0.0

    # Pair-local vocabulary-free similarity (OOD-resilient)
    clean_res, norm_res = _cached_preprocess_single(resume_text)
    clean_jd, norm_jd = _cached_preprocess_single(jd_text)
    pair_dyn_char = _pair_local_cosine(clean_res, clean_jd, char_level=True)
    pair_dyn_word = _pair_local_cosine(norm_res, norm_jd, char_level=False)

    # Check how many matched skills are evidenced inside experience/project narrative
    narrative_text = extract_experience_narrative(resume_text)
    if matched_all and narrative_text.strip():
        narr_skills = extract_all_skills(narrative_text, extra_vocab=matched_all)
        narr_matched, _ = find_skill_matches(narrative_text, narr_skills, matched_all)
        verified_ratio = len(narr_matched) / len(matched_all)
    else:
        verified_ratio = 0.0

    cand_exp = pr.experience_years
    req_exp = pjd.required_experience_years
    cand_exp_miss = 1.0 if cand_exp is None else 0.0
    req_exp_miss = 1.0 if req_exp is None else 0.0
    if cand_exp is not None and req_exp is not None:
        exp_diff = float(np.clip(cand_exp - req_exp, -10.0, 10.0))
        exp_ratio = float(np.clip(cand_exp / max(req_exp, 1.0), 0.0, 3.0))
        exp_deficit = 1.0 if (cand_exp + 0.5 < req_exp) else 0.0
    else:
        exp_diff = 0.0
        exp_ratio = 1.0
        exp_deficit = 0.0

    # Mandatory gate interaction: optional skill matches cannot mask missing mandatory skills or severe exp deficit
    mand_gate = float(
        mand_cov * (1.0 - 0.35 * exp_deficit) - 0.25 * (1.0 - mand_cov) * pref_cov
    )

    cand_edu = pr.education_level
    req_edu = pjd.required_education_level
    cand_edu_miss = 1.0 if cand_edu is None else 0.0
    req_edu_miss = 1.0 if req_edu is None else 0.0
    if cand_edu is not None and req_edu is not None:
        edu_diff = float(cand_edu - req_edu)
        if cand_edu == req_edu and pr.education_status == "pursuing" and pjd.required_education_status == "completed":
            # Mild in-progress adjustment when a completed degree is expected
            edu_diff = -0.5
        edu_deficit = 1.0 if (cand_edu < req_edu and not pjd.education_flexible) else 0.0
    else:
        edu_diff = 0.0
        edu_deficit = 0.0

    stuffing_ratio = float(np.clip(len(pr.skills) / max(pr.word_count / 10.0, 1.0), 0.0, 5.0))
    log_words = float(np.log1p(pr.word_count))

    num_tuple = (
        pair_dyn_char,
        pair_dyn_word,
        float(mand_cov),
        float(all_cov),
        float(pref_cov),
        float(has_pref),
        float(jaccard),
        float(verified_ratio),
        mand_gate,
        float(np.log1p(mand_matched)),
        float(np.log1p(mand_missing)),
        exp_diff,
        exp_ratio,
        exp_deficit,
        cand_exp_miss,
        req_exp_miss,
        edu_diff,
        edu_deficit,
        cand_edu_miss,
        req_edu_miss,
        stuffing_ratio,
        log_words,
    )
    return (
        preprocess_for_tfidf(pr.headline),
        preprocess_for_tfidf(pjd.title),
        " ".join(pr.skills),
        " ".join(pjd.all_skills),
        num_tuple,
    )


class ResumeJobFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer for resume-JD pair feature extraction."""

    def __init__(
        self,
        max_word_features: int = 4000,
        max_char_features: int = 4000,
        lsa_components: int = 40,
        random_state: int = 42,
    ) -> None:
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.lsa_components = lsa_components
        self.random_state = random_state

    def fit(self, X, y=None):
        """Fit TF-IDF vectorizers and LSA reducer strictly on training documents."""
        resumes, jds = _extract_pairs(X)
        res_pairs = [_cached_preprocess_single(r) for r in resumes]
        jd_pairs = [_cached_preprocess_single(j) for j in jds]
        clean_resumes = [p[0] for p in res_pairs]
        norm_resumes = [p[1] for p in res_pairs]
        clean_jds = [p[0] for p in jd_pairs]
        norm_jds = [p[1] for p in jd_pairs]

        corpus_word = norm_resumes + norm_jds
        corpus_char = clean_resumes + clean_jds

        self.word_vectorizer_ = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=self.max_word_features,
            sublinear_tf=True,
        )
        word_mat = self.word_vectorizer_.fit_transform(corpus_word)

        self.char_vectorizer_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            min_df=3,
            max_features=self.max_char_features,
            sublinear_tf=True,
        )
        self.char_vectorizer_.fit(corpus_char)

        n_comp = min(self.lsa_components, max(2, word_mat.shape[1] - 1), max(2, word_mat.shape[0] - 1))
        self.svd_ = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        self.svd_.fit(word_mat)

        self.feature_names_out_ = list(FEATURE_NAMES)
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.feature_names_out_)

    def transform(self, X) -> np.ndarray:
        """Transform resume-JD pairs into a 2D numpy feature matrix."""
        resumes, jds = _extract_pairs(X)
        if not resumes:
            return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)

        res_pairs = [_cached_preprocess_single(r) for r in resumes]
        jd_pairs = [_cached_preprocess_single(j) for j in jds]
        clean_resumes = [p[0] for p in res_pairs]
        norm_resumes = [p[1] for p in res_pairs]
        clean_jds = [p[0] for p in jd_pairs]
        norm_jds = [p[1] for p in jd_pairs]

        res_word = self.word_vectorizer_.transform(norm_resumes)
        jd_word = self.word_vectorizer_.transform(norm_jds)
        word_cos = _paired_cosine_sim(res_word, jd_word)

        res_char = self.char_vectorizer_.transform(clean_resumes)
        jd_char = self.char_vectorizer_.transform(clean_jds)
        char_cos = _paired_cosine_sim(res_char, jd_char)

        res_lsa = self.svd_.transform(res_word)
        jd_lsa = self.svd_.transform(jd_word)
        res_norm = np.linalg.norm(res_lsa, axis=1, keepdims=True) + 1e-12
        jd_norm = np.linalg.norm(jd_lsa, axis=1, keepdims=True) + 1e-12
        lsa_cos = np.clip(np.sum((res_lsa / res_norm) * (jd_lsa / jd_norm), axis=1), 0.0, 1.0)

        parsed = [_cached_parse_pair_structured(r, j) for r, j in zip(resumes, jds)]
        headlines = [p[0] for p in parsed]
        titles = [p[1] for p in parsed]
        res_skill_strs = [p[2] for p in parsed]
        jd_skill_strs = [p[3] for p in parsed]

        title_cos = _paired_cosine_sim(
            self.word_vectorizer_.transform(headlines),
            self.word_vectorizer_.transform(titles),
        )
        skill_tfidf_cos = _paired_cosine_sim(
            self.char_vectorizer_.transform(res_skill_strs),
            self.char_vectorizer_.transform(jd_skill_strs),
        )

        rows = []
        for idx, p in enumerate(parsed):
            num = list(p[4])
            # Index 3 in num_tuple is overall_skill_coverage (-1 signals JD had 0 explicit skills)
            if num[3] < 0.0:
                num[3] = float(word_cos[idx])
            rows.append([
                float(word_cos[idx]),
                float(char_cos[idx]),
                float(lsa_cos[idx]),
                float(title_cos[idx]),
                float(skill_tfidf_cos[idx]),
                *num,
            ])

        return np.asarray(rows, dtype=np.float64)
