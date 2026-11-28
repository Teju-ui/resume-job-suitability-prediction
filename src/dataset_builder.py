"""Synthetic dataset generator for Resume and Job Suitability Prediction.

Generates realistic, noisy, multi-domain resume-job pairs with explicit
ground-truth methodology, group-disjoint train/test pools (zero candidate or
JD overlap between splits), intentional real-world data imperfections (missing
fields, skill aliases, varied formatting, keyword stuffing, boundary cases),
and an out-of-distribution (OOD) set of unseen roles and unfamiliar skills.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SEED = 42

# Role blueprints for main (in-distribution) dataset
ROLE_PROFILES: Dict[str, Dict] = {
    "Machine Learning Engineer": {
        "core": ["python", "machine learning", "scikit-learn", "pytorch", "sql", "docker"],
        "secondary": ["tensorflow", "mlflow", "mlops", "feature engineering", "aws", "fastapi", "kubernetes", "git", "pandas", "numpy"],
        "soft": ["problem solving", "cross-functional collaboration", "communication"],
        "adjacent_roles": ["Data Scientist", "Data Engineer", "Backend Software Engineer"],
        "typical_edu": ["Bachelor's Degree", "Master's Degree", "PhD"],
        "synonyms": {"scikit-learn": ["sklearn", "scikit-learn"], "machine learning": ["ML", "machine learning"], "kubernetes": ["k8s", "Kubernetes"]},
        "projects": [
            "Built end-to-end fraud detection pipeline serving 50k predictions/day with sub-40ms latency",
            "Trained and deployed transformer-based document classifier with automated drift monitoring",
            "Optimized feature store ingestion and model retraining workflows using containerized microservices",
        ],
    },
    "Data Scientist": {
        "core": ["python", "machine learning", "statistics", "sql", "pandas", "scikit-learn"],
        "secondary": ["a/b testing", "xgboost", "lightgbm", "numpy", "seaborn", "matplotlib", "tableau", "deep learning", "nlp", "spark"],
        "soft": ["stakeholder management", "communication", "analytical thinking"],
        "adjacent_roles": ["Machine Learning Engineer", "Business / Data Analyst", "Data Engineer"],
        "typical_edu": ["Bachelor's Degree", "Master's Degree", "PhD"],
        "synonyms": {"natural language processing": ["NLP", "natural language processing"], "scikit-learn": ["sklearn", "scikit-learn"]},
        "projects": [
            "Designed randomized A/B experiments across 2M users improving checkout conversion by 4.2%",
            "Developed customer churn propensity models and presented ROI insights to executive stakeholders",
            "Conducted time-series demand forecasting reducing regional inventory stockouts by 18%",
        ],
    },
    "Backend Software Engineer": {
        "core": ["python", "java", "sql", "rest api", "postgresql", "git"],
        "secondary": ["django", "fastapi", "spring boot", "docker", "redis", "microservices", "kafka", "aws", "ci/cd", "linux"],
        "soft": ["system design", "code review", "communication", "problem solving"],
        "adjacent_roles": ["DevOps / Cloud Engineer", "Data Engineer", "Frontend Developer"],
        "typical_edu": ["Bachelor's Degree", "Master's Degree"],
        "synonyms": {"postgresql": ["Postgres", "PostgreSQL"], "rest api": ["RESTful APIs", "REST API"], "ci/cd": ["CI/CD", "continuous integration"]},
        "projects": [
            "Architected high-throughput payment APIs handling 3,000 RPS with 99.95% uptime",
            "Migrated monolithic billing service into event-driven microservices with Redis caching",
            "Reduced P95 database query latency by 55% through indexing and connection pooling",
        ],
    },
    "Frontend Developer": {
        "core": ["javascript", "typescript", "react", "html", "css", "git"],
        "secondary": ["next.js", "tailwind css", "node.js", "graphql", "rest api", "jest", "playwright", "figma", "ui/ux design"],
        "soft": ["cross-functional collaboration", "communication", "attention to detail"],
        "adjacent_roles": ["Backend Software Engineer", "QA Automation Engineer", "Product Manager"],
        "typical_edu": ["Bachelor's Degree", "Associate Degree"],
        "synonyms": {"javascript": ["JS", "JavaScript", "ECMAScript"], "typescript": ["TS", "TypeScript"], "react": ["ReactJS", "React"]},
        "projects": [
            "Built responsive SaaS analytics dashboard in React and TypeScript with WCAG AA accessibility",
            "Improved Core Web Vitals LCP from 3.4s to 1.3s via code-splitting and memoization",
            "Developed reusable design system component library shared across 4 product squads",
        ],
    },
    "DevOps / Cloud Engineer": {
        "core": ["aws", "docker", "kubernetes", "terraform", "linux", "ci/cd"],
        "secondary": ["github actions", "jenkins", "ansible", "prometheus", "grafana", "python", "bash", "nginx", "helm", "gcp"],
        "soft": ["incident response", "communication", "mentoring"],
        "adjacent_roles": ["Backend Software Engineer", "Cybersecurity Analyst", "Data Engineer"],
        "typical_edu": ["Bachelor's Degree", "Associate Degree"],
        "synonyms": {"kubernetes": ["K8s", "Kubernetes"], "aws": ["Amazon Web Services", "AWS"], "ci/cd": ["CI/CD", "CICD"]},
        "projects": [
            "Automated multi-region EKS cluster provisioning using Terraform modules and GitOps",
            "Reduced deployment lead time from 2 hours to 12 minutes with CI/CD pipelines",
            "Implemented Prometheus/Grafana alerting reducing MTTR by 40% across production services",
        ],
    },
    "Data Engineer": {
        "core": ["python", "sql", "spark", "airflow", "etl", "data warehousing"],
        "secondary": ["kafka", "dbt", "snowflake", "bigquery", "postgresql", "aws", "docker", "data modeling", "redshift"],
        "soft": ["analytical thinking", "cross-functional collaboration", "documentation"],
        "adjacent_roles": ["Backend Software Engineer", "Machine Learning Engineer", "Business / Data Analyst"],
        "typical_edu": ["Bachelor's Degree", "Master's Degree"],
        "synonyms": {"spark": ["PySpark", "Apache Spark", "Spark"], "airflow": ["Apache Airflow", "Airflow"]},
        "projects": [
            "Engineered batch and streaming ETL pipelines ingesting 4TB daily clickstream data into Snowflake",
            "Rebuilt legacy SQL transformations with dbt and automated data quality assertions",
            "Cut Spark cluster compute cost by 32% through partitioning and broadcast joins",
        ],
    },
    "Cybersecurity Analyst": {
        "core": ["network security", "siem", "incident response", "vulnerability assessment", "linux", "owasp"],
        "secondary": ["splunk", "penetration testing", "cloud security", "iam", "zero trust", "threat modeling", "python", "firewalls"],
        "soft": ["communication", "analytical thinking", "documentation"],
        "adjacent_roles": ["DevOps / Cloud Engineer", "Backend Software Engineer"],
        "typical_edu": ["Bachelor's Degree", "Master's Degree", "Associate Degree"],
        "synonyms": {"siem": ["SIEM", "Splunk SIEM"], "iam": ["IAM", "Identity and Access Management"]},
        "projects": [
            "Triaged and contained Tier-2 SOC security incidents using Splunk SIEM correlation rules",
            "Led quarterly web application penetration testing and remediated OWASP Top 10 findings",
            "Hardened AWS IAM policies and automated vulnerability scanning across 200+ instances",
        ],
    },
    "Product Manager": {
        "core": ["product management", "roadmap planning", "agile", "scrum", "stakeholder management", "user research"],
        "secondary": ["jira", "confluence", "a/b testing", "sql", "data visualization", "kanban", "figma", "communication", "leadership"],
        "soft": ["leadership", "cross-functional collaboration", "analytical thinking"],
        "adjacent_roles": ["Business / Data Analyst", "Frontend Developer"],
        "typical_edu": ["Bachelor's Degree", "Master's Degree"],
        "synonyms": {"product management": ["Product Management", "PM"]},
        "projects": [
            "Owned B2B onboarding roadmap increasing 30-day activation rate by 19%",
            "Conducted 40+ customer discovery interviews and authored PRDs for 3 engineering squads",
            "Prioritized backlog across Q1-Q4 releases balancing ARR impact and technical debt",
        ],
    },
    "QA Automation Engineer": {
        "core": ["test automation", "selenium", "pytest", "api testing", "python", "ci/cd"],
        "secondary": ["playwright", "cypress", "postman", "jmeter", "java", "git", "sql", "agile", "jira", "performance testing"],
        "soft": ["attention to detail", "communication", "problem solving"],
        "adjacent_roles": ["Frontend Developer", "Backend Software Engineer"],
        "typical_edu": ["Bachelor's Degree", "Associate Degree"],
        "synonyms": {"test automation": ["QA Automation", "test automation"], "ci/cd": ["CI/CD", "continuous integration"]},
        "projects": [
            "Built cross-browser Playwright & Pytest regression suite cutting manual QA cycle by 70%",
            "Automated REST API contract and load testing in CI/CD pipelines using Postman and JMeter",
            "Reduced escaped production defects by 45% through shift-left test coverage",
        ],
    },
    "Business / Data Analyst": {
        "core": ["sql", "excel", "tableau", "data visualization", "business intelligence", "statistics"],
        "secondary": ["power bi", "python", "pandas", "looker", "a/b testing", "communication", "stakeholder management", "data modeling"],
        "soft": ["stakeholder management", "communication", "analytical thinking"],
        "adjacent_roles": ["Data Scientist", "Data Engineer", "Product Manager"],
        "typical_edu": ["Bachelor's Degree", "Master's Degree"],
        "synonyms": {"power bi": ["PowerBI", "Power BI"], "business intelligence": ["BI", "business intelligence"]},
        "projects": [
            "Created executive Tableau and Power BI KPI dashboards tracking $40M regional revenue",
            "Wrote complex SQL cohort queries to identify high-LTV acquisition channels",
            "Automated weekly finance reporting in Excel and Python saving 10 analyst hours/week",
        ],
    },
}

# Completely unseen roles and unfamiliar niche skills for Out-Of-Distribution evaluation
OOD_ROLE_PROFILES: Dict[str, Dict] = {
    "Robotics & Embedded AI Engineer": {
        "core": ["c++20", "ros2", "rtos", "slam", "lidar", "cuda"],
        "secondary": ["gazebo", "kalman filtering", "embedded linux", "python", "opencv", "can bus"],
        "soft": ["problem solving", "cross-functional collaboration"],
        "adjacent_roles": ["Machine Learning Engineer", "Backend Software Engineer"],
        "typical_edu": ["Master's Degree", "Bachelor's Degree", "PhD"],
        "synonyms": {},
        "projects": [
            "Implemented real-time LiDAR SLAM localization stack in C++20 and ROS2 on Jetson Orin",
            "Simulated autonomous warehouse navigation in Gazebo with deterministic RTOS motor control",
        ],
    },
    "Bioinformatics & Computational Biology": {
        "core": ["biopython", "snakemake", "nextflow", "rnaseq", "gatk", "samtools"],
        "secondary": ["python", "r", "linux", "genomics", "variant calling", "docker"],
        "soft": ["analytical thinking", "documentation"],
        "adjacent_roles": ["Data Scientist", "Data Engineer"],
        "typical_edu": ["Master's Degree", "PhD"],
        "synonyms": {},
        "projects": [
            "Developed reproducible RNAseq differential expression workflows in Nextflow and Snakemake",
            "Automated germline variant calling pipelines using GATK, Samtools, and Biopython",
        ],
    },
    "Site Reliability & FinOps Engineer": {
        "core": ["ebpf", "opentofu", "cilium", "kubecost", "victoriametrics", "chaos mesh"],
        "secondary": ["kubernetes", "go", "prometheus", "linux", "terraform", "sre"],
        "soft": ["incident response", "stakeholder management"],
        "adjacent_roles": ["DevOps / Cloud Engineer", "Backend Software Engineer"],
        "typical_edu": ["Bachelor's Degree"],
        "synonyms": {},
        "projects": [
            "Deployed eBPF network observability with Cilium and automated Chaos Mesh fault injection",
            "Reduced multi-cloud Kubernetes spend by 28% using Kubecost, OpenTofu, and VictoriaMetrics",
        ],
    },
}

EDU_RANK = {
    "High School": 1,
    "Associate Degree": 2,
    "Bachelor's Degree": 3,
    "Master's Degree": 4,
    "PhD": 5,
}

EDU_TEXT_VARIANTS = {
    "High School": ["High School Diploma", "Secondary School Certificate"],
    "Associate Degree": ["Associate Degree in Information Technology", "Diploma in Software Systems"],
    "Bachelor's Degree": ["B.S. in Computer Science", "B.Tech in Information Technology", "Bachelor's Degree in Engineering"],
    "Master's Degree": ["M.S. in Computer Science", "M.Tech in Data Science", "Master's Degree in Software Engineering"],
    "PhD": ["Ph.D. in Computer Science", "Doctorate in Machine Learning"],
}


def _apply_synonym(skill: str, synonyms: Dict[str, List[str]], rng: random.Random) -> str:
    if skill in synonyms and rng.random() < 0.45:
        return rng.choice(synonyms[skill])
    return skill


def _generate_candidate_pool(
    n_candidates: int,
    role_profiles: Dict[str, Dict],
    rng: random.Random,
    id_prefix: str,
) -> List[Dict]:
    roles = list(role_profiles.keys())
    candidates = []
    for idx in range(n_candidates):
        primary_role = roles[idx % len(roles)]
        prof = role_profiles[primary_role]

        # Pick seniority bucket
        seniority = rng.choices(["junior", "mid", "senior"], weights=[0.30, 0.45, 0.25])[0]
        if seniority == "junior":
            exp_years = round(rng.uniform(0.5, 2.5), 1)
        elif seniority == "mid":
            exp_years = round(rng.uniform(2.5, 5.5), 1)
        else:
            exp_years = round(rng.uniform(5.5, 12.0), 1)

        # Pick education
        edu = rng.choices(
            ["High School", "Associate Degree", "Bachelor's Degree", "Master's Degree", "PhD"],
            weights=[0.03, 0.08, 0.54, 0.28, 0.07],
        )[0]

        # Build skills: core + random secondary + soft + occasional noise skill from adjacent role
        n_core = rng.randint(max(2, len(prof["core"]) - 2), len(prof["core"]))
        cand_core = rng.sample(prof["core"], k=n_core)
        n_sec = rng.randint(2, min(6, len(prof["secondary"])))
        cand_sec = rng.sample(prof["secondary"], k=n_sec)
        cand_soft = rng.sample(prof["soft"], k=rng.randint(1, len(prof["soft"])))

        # Sometimes add cross-domain skills
        extra_skills: List[str] = []
        if rng.random() < 0.30 and prof.get("adjacent_roles"):
            adj = rng.choice(prof["adjacent_roles"])
            if adj in ROLE_PROFILES:
                extra_skills = rng.sample(ROLE_PROFILES[adj]["core"], k=rng.randint(1, 2))

        all_skills = sorted(set(cand_core + cand_sec + cand_soft + extra_skills))

        # Occasional keyword-stuffed / terse / missing-info style
        omit_exp = rng.random() < 0.14
        omit_edu = rng.random() < 0.14
        is_terse = rng.random() < 0.18
        is_stuffed = (seniority == "junior") and (rng.random() < 0.10)

        display_skills = [_apply_synonym(s, prof.get("synonyms", {}), rng) for s in all_skills]
        bullets = rng.sample(prof["projects"], k=min(2, len(prof["projects"])))

        # Render resume text in varied realistic formats
        lines = []
        role_title_text = primary_role if not is_terse else primary_role.split("/")[0].strip()
        lines.append(f"{role_title_text} Candidate")
        if not omit_exp:
            if rng.random() < 0.55:
                lines.append(f"Summary: {role_title_text} with {exp_years:.0f}+ years of hands-on experience delivering production systems.")
            else:
                start_yr = max(2010, int(2026 - round(exp_years)))
                lines.append(f"Work History: {role_title_text} ({start_yr} - Present)")
        else:
            lines.append(f"Summary: Motivated {role_title_text} focused on building reliable software and analytical solutions.")

        lines.append("Technical Skills: " + ", ".join(display_skills))
        if not is_terse:
            lines.append("Experience Highlights:")
            for b in bullets:
                lines.append(f"- {b}")
            if is_stuffed:
                lines.append("Familiar with: kubernetes, terraform, kafka, pytorch, spark, microservices, system design")
        if not omit_edu:
            edu_str = rng.choice(EDU_TEXT_VARIANTS[edu])
            lines.append(f"Education: {edu_str}")

        resume_text = "\n".join(lines)

        candidates.append({
            "candidate_id": f"{id_prefix}_C{idx:04d}",
            "primary_role": primary_role,
            "skills": all_skills,
            "exp_years": exp_years,
            "omit_exp": omit_exp,
            "education": edu,
            "omit_edu": omit_edu,
            "is_stuffed": is_stuffed,
            "resume_text": resume_text,
        })
    return candidates


def _generate_jd_pool(
    n_jds: int,
    role_profiles: Dict[str, Dict],
    rng: random.Random,
    id_prefix: str,
) -> List[Dict]:
    roles = list(role_profiles.keys())
    jds = []
    for idx in range(n_jds):
        role = roles[idx % len(roles)]
        prof = role_profiles[role]

        level = rng.choices(["Junior", "Mid-Level", "Senior"], weights=[0.25, 0.50, 0.25])[0]
        if level == "Junior":
            req_exp = rng.choice([0.0, 1.0, 2.0])
        elif level == "Mid-Level":
            req_exp = rng.choice([2.0, 3.0, 4.0])
        else:
            req_exp = rng.choice([5.0, 6.0, 7.0])

        omit_req_exp = rng.random() < 0.12
        omit_req_edu = rng.random() < 0.15
        req_edu = rng.choice(prof["typical_edu"])
        edu_flexible = rng.random() < 0.35

        mandatory = rng.sample(prof["core"], k=rng.randint(3, min(5, len(prof["core"]))))
        preferred = rng.sample(prof["secondary"], k=rng.randint(2, min(4, len(prof["secondary"]))))
        soft_req = rng.sample(prof["soft"], k=1)

        disp_mand = [_apply_synonym(s, prof.get("synonyms", {}), rng) for s in mandatory]
        disp_pref = [_apply_synonym(s, prof.get("synonyms", {}), rng) for s in preferred]

        lines = [f"Job Title: {level} {role}"]
        lines.append(f"We are seeking a {level} {role} to design, build, and scale impactful solutions.")
        lines.append("Mandatory Requirements:")
        if not omit_req_exp:
            lines.append(f"- {int(req_exp)}+ years of relevant industry experience")
        lines.append(f"- Strong proficiency in {', '.join(disp_mand)}")
        lines.append(f"- Demonstrated {soft_req[0]}")
        if not omit_req_edu:
            flex_txt = " or equivalent practical experience" if edu_flexible else ""
            lines.append(f"- {req_edu} in Computer Science or a related technical field{flex_txt}")
        lines.append("Preferred / Nice to Have:")
        lines.append(f"- Experience with {', '.join(disp_pref)}")

        jds.append({
            "job_id": f"{id_prefix}_J{idx:04d}",
            "job_category": role,
            "level": level,
            "mandatory_skills": mandatory,
            "preferred_skills": preferred,
            "all_required_skills": sorted(set(mandatory + preferred)),
            "req_exp": req_exp,
            "omit_req_exp": omit_req_exp,
            "req_edu": req_edu,
            "omit_req_edu": omit_req_edu,
            "edu_flexible": edu_flexible,
            "job_description": "\n".join(lines),
        })
    return jds


def _compute_ground_truth_label(cand: Dict, jd: Dict, rng: random.Random) -> Tuple[str, str]:
    """Deterministic latent suitability rubric + small realistic boundary noise.

    Models ground-truth hiring evaluation:
    - Mandatory skill coverage is primary driver
    - Confirmed experience deficit hurts suitability, while omitted experience
      does NOT automatically trigger an Unsuitable penalty
    - Education deficit matters only when JD requires it without flexibility
    - Keyword-stuffed junior resumes receive lower contextual credibility
    """
    cand_skills = set(cand["skills"])
    mand_skills = set(jd["mandatory_skills"])
    pref_skills = set(jd["preferred_skills"])

    mand_cov = len(cand_skills & mand_skills) / max(len(mand_skills), 1)
    pref_cov = len(cand_skills & pref_skills) / max(len(pref_skills), 1)

    same_role = cand["primary_role"] == jd["job_category"]
    adjacent_role = cand["primary_role"] in ROLE_PROFILES.get(jd["job_category"], OOD_ROLE_PROFILES.get(jd["job_category"], {})).get("adjacent_roles", [])

    # Latent continuous alignment score in [0, 1]
    score = 0.56 * mand_cov + 0.16 * pref_cov
    if same_role:
        score += 0.12
    elif adjacent_role:
        score += 0.04
    else:
        score -= 0.08

    # Experience evaluation (only penalize confirmed gap, not omitted info)
    exp_gap = jd["req_exp"] - cand["exp_years"]
    if not jd["omit_req_exp"] and not cand["omit_exp"]:
        if exp_gap <= 0:
            score += 0.12
        elif exp_gap <= 1.5:
            score += 0.04
        elif exp_gap <= 3.0:
            score -= 0.10
        else:
            score -= 0.22
    else:
        # Missing info: neutral/mild uncertainty adjustment
        score += 0.03

    # Education evaluation
    if not jd["omit_req_edu"] and not cand["omit_edu"]:
        edu_diff = EDU_RANK[cand["education"]] - EDU_RANK[jd["req_edu"]]
        if edu_diff >= 0:
            score += 0.05
        elif jd["edu_flexible"]:
            score -= 0.02
        else:
            score -= 0.09

    # Keyword stuffing penalty (surface keywords without real role alignment)
    if cand["is_stuffed"] and exp_gap > 2.0:
        score -= 0.08

    # Realistic evaluation subjectivity / boundary noise (~sigma=0.045)
    noisy_score = score + rng.gauss(0.0, 0.045)

    # Hard guard: very low mandatory coverage cannot be Suitable
    if mand_cov < 0.35:
        label = "Unsuitable"
    elif noisy_score >= 0.72 and mand_cov >= 0.65:
        label = "Suitable"
    elif noisy_score >= 0.44 and mand_cov >= 0.35:
        label = "Partially Suitable"
    else:
        label = "Unsuitable"

    if same_role:
        archetype = "same_domain"
    elif adjacent_role:
        archetype = "adjacent_domain"
    else:
        archetype = "cross_domain"

    return label, archetype


def _pair_pools(
    candidates: List[Dict],
    jds: List[Dict],
    n_pairs: int,
    rng: random.Random,
) -> pd.DataFrame:
    """Pair candidates and JDs across same-role, adjacent-role, and mismatch cases."""
    jds_by_role: Dict[str, List[Dict]] = {}
    for jd in jds:
        jds_by_role.setdefault(jd["job_category"], []).append(jd)

    rows = []
    seen_pairs = set()
    attempts = 0
    max_attempts = n_pairs * 12

    while len(rows) < n_pairs and attempts < max_attempts:
        attempts += 1
        cand = rng.choice(candidates)
        role = cand["primary_role"]
        # Balance pairing across same role (45%), adjacent role (30%), unrelated role (25%)
        mode = rng.choices(["same", "adjacent", "other"], weights=[0.45, 0.30, 0.25])[0]
        prof = ROLE_PROFILES.get(role, OOD_ROLE_PROFILES.get(role, {}))
        adj_roles = [r for r in prof.get("adjacent_roles", []) if r in jds_by_role]

        if mode == "same" and role in jds_by_role:
            jd = rng.choice(jds_by_role[role])
        elif mode == "adjacent" and adj_roles:
            jd = rng.choice(jds_by_role[rng.choice(adj_roles)])
        else:
            other_roles = [r for r in jds_by_role if r != role]
            jd = rng.choice(jds_by_role[rng.choice(other_roles)]) if other_roles else rng.choice(jds)

        pair_key = (cand["candidate_id"], jd["job_id"])
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        label, archetype = _compute_ground_truth_label(cand, jd, rng)

        rows.append({
            "candidate_id": cand["candidate_id"],
            "job_id": jd["job_id"],
            "job_category": jd["job_category"],
            "candidate_primary_role": cand["primary_role"],
            "resume_text": cand["resume_text"],
            "job_description": jd["job_description"],
            "candidate_skills": ", ".join(cand["skills"]),
            "required_skills": ", ".join(jd["all_required_skills"]),
            "mandatory_skills": ", ".join(jd["mandatory_skills"]),
            "experience_years": np.nan if cand["omit_exp"] else cand["exp_years"],
            "required_experience_years": np.nan if jd["omit_req_exp"] else jd["req_exp"],
            "education_qualification": np.nan if cand["omit_edu"] else cand["education"],
            "required_education": np.nan if jd["omit_req_edu"] else jd["req_edu"],
            "suitability_label": label,
            "match_archetype": archetype,
            "data_origin": "synthetic",
        })

    return pd.DataFrame(rows)


def build_and_save_datasets(base_dir: Path | str | None = None, seed: int = SEED) -> Dict[str, pd.DataFrame]:
    """Generate raw, group-disjoint train/test, and OOD datasets and persist to CSV."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    # Disjoint candidate and JD pools for train vs test -> zero entity leakage
    train_cands = _generate_candidate_pool(180, ROLE_PROFILES, rng, id_prefix="TR")
    train_jds = _generate_jd_pool(120, ROLE_PROFILES, rng, id_prefix="TR")
    train_df = _pair_pools(train_cands, train_jds, n_pairs=1200, rng=rng)

    test_cands = _generate_candidate_pool(70, ROLE_PROFILES, rng, id_prefix="TE")
    test_jds = _generate_jd_pool(50, ROLE_PROFILES, rng, id_prefix="TE")
    test_df = _pair_pools(test_cands, test_jds, n_pairs=360, rng=rng)

    # Out-of-distribution unseen roles & skills dataset
    ood_cands = _generate_candidate_pool(45, OOD_ROLE_PROFILES, rng, id_prefix="OOD")
    ood_jds = _generate_jd_pool(30, OOD_ROLE_PROFILES, rng, id_prefix="OOD")
    ood_df = _pair_pools(ood_cands, ood_jds, n_pairs=210, rng=rng)

    # Combined in-distribution raw dataset (with explicit split column for traceability)
    train_df_copy = train_df.copy()
    train_df_copy["split"] = "train"
    test_df_copy = test_df.copy()
    test_df_copy["split"] = "test"
    raw_df = pd.concat([train_df_copy, test_df_copy], ignore_index=True)

    raw_df.to_csv(raw_dir / "resumes_jobs_raw.csv", index=False)
    ood_df.to_csv(raw_dir / "ood_generalization_raw.csv", index=False)
    train_df.to_csv(proc_dir / "train.csv", index=False)
    test_df.to_csv(proc_dir / "test.csv", index=False)
    ood_df.to_csv(proc_dir / "ood_test.csv", index=False)

    return {
        "raw": raw_df,
        "train": train_df,
        "test": test_df,
        "ood": ood_df,
    }


if __name__ == "__main__":
    datasets = build_and_save_datasets()
    for name, df in datasets.items():
        print(f"=== {name.upper()} ({len(df)} rows) ===")
        print(df["suitability_label"].value_counts().to_dict())

