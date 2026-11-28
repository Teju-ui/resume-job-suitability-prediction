"""Comprehensive automated test suite covering all 12 evaluator scenarios.

Tests:
1. Valid resume and valid job description
2. Empty resume
3. Empty job description
4. Invalid PDF file (non-PDF renamed to .pdf)
5. Corrupted PDF file
6. Resume containing unfamiliar skills
7. Resume without experience information
8. Resume without qualification information
9. Completely unrelated resume and job description
10. Very long resume and job description
11. Different job categories
12. Repeated prediction requests (determinism)
Plus: Education-date span non-inflation, spelling variations, optional-skill masking guard, and PDF stream workflow.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from reportlab.pdfgen import canvas

from src.prediction import predict
from src.resume_parser import extract_experience_years, extract_text_from_pdf

REQUIRED_KEYS = {
    "matching_score",
    "suitability",
    "matched_skills",
    "missing_mandatory_requirements",
    "experience_assessment",
    "qualification_assessment",
    "explanation",
}
VALID_SUITABILITY = {"Suitable", "Partially Suitable", "Unsuitable"}


def _assert_valid_prediction_output(res: dict) -> None:
    assert set(res.keys()) == REQUIRED_KEYS
    assert isinstance(res["matching_score"], int)
    assert 0 <= res["matching_score"] <= 100
    assert res["suitability"] in VALID_SUITABILITY
    assert isinstance(res["matched_skills"], list)
    assert isinstance(res["missing_mandatory_requirements"], list)
    assert isinstance(res["experience_assessment"], str) and res["experience_assessment"]
    assert isinstance(res["qualification_assessment"], str) and res["qualification_assessment"]
    assert isinstance(res["explanation"], str) and res["explanation"]
    serialized = json.dumps(res)
    assert isinstance(serialized, str)


# 1. Valid resume and valid job description
def test_1_valid_resume_and_job_description():
    resume = (
        "Senior Backend Engineer\n"
        "5+ years of experience designing distributed Python and SQL APIs.\n"
        "Skills: Python, SQL, FastAPI, PostgreSQL, Docker, REST API, Git\n"
        "Experience:\n"
        "- Architected Python/FastAPI microservices backed by PostgreSQL and Docker.\n"
        "Education: Bachelor's Degree in Computer Science"
    )
    jd = (
        "Job Title: Backend Software Engineer\n"
        "Mandatory Requirements:\n"
        "- 3+ years of backend engineering experience\n"
        "- Proficiency in Python, SQL, PostgreSQL, REST API, and Docker\n"
        "- Bachelor's Degree in Computer Science\n"
        "Preferred:\n"
        "- FastAPI, Redis"
    )
    res = predict(resume, jd)
    _assert_valid_prediction_output(res)
    assert res["suitability"] in {"Suitable", "Partially Suitable"}
    assert res["matching_score"] >= 60


# 2. Empty resume
@pytest.mark.parametrize("bad_resume", ["", "   \n\t  ", "ok"])
def test_2_empty_or_too_short_resume_rejected(bad_resume: str):
    with pytest.raises(ValueError):
        predict(bad_resume, "Valid job description requiring Python, SQL, and Docker.")


# 3. Empty job description
@pytest.mark.parametrize("bad_jd", ["", "   \n  ", "dev"])
def test_3_empty_or_too_short_jd_rejected(bad_jd: str):
    with pytest.raises(ValueError):
        predict("Experienced Python software engineer with SQL and Docker.", bad_jd)


# 4. Invalid PDF file (non-PDF text masquerading as .pdf)
def test_4_invalid_pdf_file_raises_clear_error(tmp_path: Path):
    fake_pdf = tmp_path / "not_a_pdf.pdf"
    fake_pdf.write_text("This is plain text pretending to be a PDF resume.", encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)invalid pdf|header"):
        extract_text_from_pdf(fake_pdf)


# 5. Corrupted PDF file
def test_5_corrupted_pdf_raises_clear_error(tmp_path: Path):
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /BrokenBytes \xff\xfe\x00")
    with pytest.raises(ValueError):
        extract_text_from_pdf(corrupt_pdf)


# 6. Resume containing unfamiliar skills
def test_6_unfamiliar_skills_handled_gracefully():
    resume = (
        "Autonomous Robotics Engineer\n"
        "4+ years of experience developing perception stacks.\n"
        "Skills: C++20, ROS2, SLAM, LiDAR, CUDA, K8s, JS\n"
        "Implemented real-time LiDAR SLAM in C++20 and ROS2.\n"
        "Education: Master's Degree in Robotics"
    )
    jd = (
        "Job Title: Robotics & Embedded AI Engineer\n"
        "Mandatory Requirements:\n"
        "- 3+ years of experience\n"
        "- Proficiency in C++20, ROS2, SLAM, LiDAR, Kubernetes, JavaScript\n"
        "- Master's Degree in Robotics"
    )
    res = predict(resume, jd)
    _assert_valid_prediction_output(res)
    matched_lower = {s.lower() for s in res["matched_skills"]}
    assert "kubernetes" in matched_lower
    assert "javascript" in matched_lower
    assert {"ros2", "slam", "lidar", "c++20"} & matched_lower
    assert res["suitability"] in {"Suitable", "Partially Suitable"}


# 7. Resume without experience information
def test_7_resume_without_experience_not_confirmed_mismatch():
    resume = (
        "Data Engineer\n"
        "Summary: Built scalable batch and streaming data pipelines.\n"
        "Skills: Python, SQL, Spark, Airflow, ETL, Data Warehousing, Snowflake\n"
        "Education: Bachelor's Degree in Computer Science"
    )
    jd = (
        "Job Title: Data Engineer\n"
        "Mandatory Requirements:\n"
        "- 4+ years of industry experience\n"
        "- Proficiency in Python, SQL, Spark, Airflow, ETL\n"
        "- Bachelor's Degree in Computer Science"
    )
    res = predict(resume, jd)
    _assert_valid_prediction_output(res)
    assert "not mentioned in resume" in res["experience_assessment"].lower()
    assert "not treated as a confirmed mismatch" in res["experience_assessment"].lower()
    joined_missing = " ".join(res["missing_mandatory_requirements"]).lower()
    assert "years experience" not in joined_missing


# 8. Resume without qualification information
def test_8_resume_without_qualification_not_confirmed_mismatch():
    resume = (
        "Backend Software Engineer\n"
        "Summary: 4+ years of experience building scalable REST APIs and microservices.\n"
        "Skills: Python, Java, SQL, PostgreSQL, Docker, Git"
    )
    jd = (
        "Job Title: Backend Software Engineer\n"
        "Mandatory Requirements:\n"
        "- 3+ years of experience\n"
        "- Proficiency in Python, SQL, PostgreSQL, Docker\n"
        "- Bachelor's Degree in Computer Science"
    )
    res = predict(resume, jd)
    _assert_valid_prediction_output(res)
    assert "not mentioned in resume" in res["qualification_assessment"].lower()
    assert "not treated as a confirmed mismatch" in res["qualification_assessment"].lower()
    joined_missing = " ".join(res["missing_mandatory_requirements"]).lower()
    assert "bachelor" not in joined_missing


# 9. Completely unrelated resume and job description
def test_9_completely_unrelated_resume_and_jd():
    resume = (
        "Pastry Chef and Culinary Manager\n"
        "6+ years leading commercial bakery operations, menu planning, and food safety.\n"
        "Skills: Baking, Inventory Control, HACCP, Food Safety, Team Scheduling\n"
        "Education: Associate Degree in Culinary Arts"
    )
    jd = (
        "Job Title: Senior Cybersecurity Analyst\n"
        "Mandatory Requirements:\n"
        "- 4+ years in security operations\n"
        "- Proficiency in SIEM, Splunk, Incident Response, OWASP, Network Security, Linux\n"
        "- Bachelor's Degree in Cybersecurity or Computer Science"
    )
    res = predict(resume, jd)
    _assert_valid_prediction_output(res)
    assert res["suitability"] == "Unsuitable"
    assert res["matching_score"] <= 40
    assert len(res["missing_mandatory_requirements"]) >= 4


# 10. Very long resume and job description
def test_10_very_long_resume_and_jd():
    filler_bullets = "\n".join(
        f"- Delivered scalable distributed microservice module #{i} using Python, SQL, Docker, and Kubernetes."
        for i in range(180)
    )
    long_resume = (
        "Principal Platform Engineer\n"
        "8+ years of experience designing cloud-native platforms.\n"
        "Skills: Python, AWS, Docker, Kubernetes, Terraform, Linux, CI/CD, SQL\n"
        f"Experience:\n{filler_bullets}\n"
        "Education: Master's Degree in Computer Science"
    )
    jd_bullets = "\n".join(
        f"- Collaborate across engineering squad #{i} to uphold reliability and SLOs."
        for i in range(80)
    )
    long_jd = (
        "Job Title: Senior DevOps / Cloud Engineer\n"
        "Mandatory Requirements:\n"
        "- 5+ years of cloud infrastructure experience\n"
        "- Proficiency in AWS, Docker, Kubernetes, Terraform, Linux, CI/CD\n"
        f"{jd_bullets}\n"
        "- Bachelor's Degree in Computer Science"
    )
    assert len(long_resume.split()) > 1500
    res = predict(long_resume, long_jd)
    _assert_valid_prediction_output(res)
    assert res["suitability"] in {"Suitable", "Partially Suitable"}


# 11. Different job categories
@pytest.mark.parametrize(
    "resume,jd",
    [
        (
            "Product Manager with 5+ years leading B2B SaaS roadmaps.\n"
            "Skills: Product Management, Roadmap Planning, Agile, Scrum, User Research, Stakeholder Management, Jira, SQL\n"
            "Education: MBA",
            "Job Title: Product Manager\nMandatory Requirements:\n- 3+ years experience\n"
            "- Proficiency in Product Management, Agile, Scrum, Roadmap Planning, User Research, Stakeholder Management\n"
            "- Master's Degree or MBA",
        ),
        (
            "Cybersecurity Analyst with 4+ years in SOC triage and pen-testing.\n"
            "Skills: Network Security, SIEM, Splunk, Incident Response, OWASP, Vulnerability Assessment, Linux\n"
            "Education: B.S. in Information Security",
            "Job Title: Cybersecurity Analyst\nMandatory Requirements:\n- 3+ years experience\n"
            "- Proficiency in Network Security, SIEM, Incident Response, OWASP, Linux\n"
            "- Bachelor's Degree",
        ),
    ],
)
def test_11_different_job_categories(resume: str, jd: str):
    res = predict(resume, jd)
    _assert_valid_prediction_output(res)
    assert res["suitability"] in {"Suitable", "Partially Suitable"}


# 12. Repeated prediction requests (determinism & consistency)
def test_12_repeated_predictions_deterministic():
    resume = "Software Engineer with 3+ years experience in Python, Django, SQL, Docker. B.S. in Computer Science."
    jd = "Backend Engineer requiring 2+ years experience in Python, SQL, Docker, Django. Bachelor's Degree."
    outputs = [predict(resume, jd) for _ in range(4)]
    for out in outputs:
        _assert_valid_prediction_output(out)
        assert out == outputs[0]


# Additional Regression & Reliability Tests
def test_education_dates_not_counted_as_work_experience():
    fresher_resume = (
        "Computer Science Graduate\n"
        "Summary: Seeking entry-level software role.\n"
        "Skills: Python, Java, Git\n"
        "Education:\n"
        "B.Tech in Computer Science (2020 - 2024)"
    )
    yrs, _ = extract_experience_years(fresher_resume, is_job_description=False)
    assert yrs == 0.5  # Entry-level cue, NOT 4.0 years from 2020-2024 degree dates

    no_exp_resume = (
        "Computer Science Graduate\n"
        "Skills: Python, Java, Git\n"
        "Education:\n"
        "B.Tech in Computer Science (2020 - 2024)"
    )
    yrs_none, _ = extract_experience_years(no_exp_resume, is_job_description=False)
    assert yrs_none is None


def test_optional_skills_cannot_mask_major_mandatory_deficit():
    resume = (
        "Frontend Specialist\n"
        "4+ years building UI components.\n"
        "Skills: AWS, FastAPI, MLflow, Git, Pandas, NumPy, React, CSS\n"
        "Education: B.S. in Computer Science"
    )
    jd = (
        "Job Title: Senior ML Engineer\n"
        "Mandatory Requirements:\n"
        "- 4+ years experience\n"
        "- Proficiency in PyTorch, TensorFlow, Scikit-learn, CUDA, MLOps\n"
        "Preferred:\n"
        "- AWS, FastAPI, MLflow, Pandas, NumPy"
    )
    res = predict(resume, jd)
    _assert_valid_prediction_output(res)
    assert res["suitability"] != "Suitable"
    assert len(res["missing_mandatory_requirements"]) >= 4


def test_spelling_variations_matched():
    resume = (
        "Web Developer with 3+ years experience.\n"
        "Skills: Javscript, Typescrpt, Kubernets, Postrgresql, React, Docker\n"
        "Education: Bachelor's Degree"
    )
    jd = (
        "Job Title: Full-Stack Developer\n"
        "Mandatory Requirements:\n"
        "- 2+ years experience\n"
        "- Proficiency in JavaScript, TypeScript, Kubernetes, PostgreSQL, React, Docker\n"
        "- Bachelor's Degree"
    )
    res = predict(resume, jd)
    _assert_valid_prediction_output(res)
    matched_lower = {s.lower() for s in res["matched_skills"]}
    assert {"javascript", "typescript", "kubernetes", "postgresql", "react", "docker"} <= matched_lower


def test_pdf_extraction_stream_and_file_workflow(tmp_path: Path):
    pdf_file = tmp_path / "candidate_resume.pdf"
    c = canvas.Canvas(str(pdf_file))
    c.drawString(72, 750, "Data Scientist Candidate")
    c.drawString(72, 730, "Experience: 4+ years in statistical modeling and machine learning")
    c.drawString(72, 710, "Skills: Python, SQL, Machine Learning, Statistics, Pandas, Scikit-learn")
    c.drawString(72, 690, "Education: Master's Degree in Data Science")
    c.save()

    # Path workflow
    extracted_from_path = extract_text_from_pdf(pdf_file)
    assert "Scikit-learn" in extracted_from_path

    # BytesIO stream workflow (simulating Streamlit UploadedFile)
    extracted_from_stream = extract_text_from_pdf(io.BytesIO(pdf_file.read_bytes()))
    assert extracted_from_stream == extracted_from_path

    jd = (
        "Job Title: Data Scientist\n"
        "Mandatory Requirements:\n"
        "- 3+ years experience\n"
        "- Proficiency in Python, SQL, Machine Learning, Statistics, Scikit-learn\n"
        "- Master's Degree"
    )
    res = predict(str(pdf_file), jd)
    _assert_valid_prediction_output(res)
    assert res["suitability"] in {"Suitable", "Partially Suitable"}
    assert res["matching_score"] >= 50


def test_software_developer_intern_resume_and_jd_no_false_missing_skills():
    """Regression test for the user's Software Developer Intern resume & JD."""
    resume = (
        "Software Developer Intern Candidate\n"
        "Summary: Computer Science student building full-stack applications and ML projects.\n"
        "Technical Skills: Java, JavaScript, Python, React.js, Node.js, Express.js, Flask, "
        "HTML, CSS, MySQL, MongoDB, Git, GitHub, OOP, Data Structures and Algorithms, "
        "Pandas, NumPy, Scikit-learn, NLP\n"
        "Projects:\n"
        "- Built an interactive e-commerce platform with React.js UI components, Node.js/Express.js "
        "server logic, and MySQL/MongoDB storage.\n"
        "- Built a Flask NLP text analyzer in Python using Pandas, NumPy, and Scikit-learn.\n"
        "Education: B.Tech in Computer Science (2022 - 2026)"
    )
    jd = (
        "Job Title: Software Developer Intern\n"
        "Mandatory Requirements:\n"
        "- Proficiency in Java or JavaScript\n"
        "- Strong Python programming skills\n"
        "- Experience building frontend components using HTML, CSS and React\n"
        "- Experience building backend services with Node.js or Flask\n"
        "- SQL fundamentals and relational databases\n"
        "- Web development and Git version control\n"
        "- OOP and Data Structures and Algorithms\n"
        "Preferred / Nice to Have:\n"
        "- REST APIs, Debugging, MongoDB, Machine Learning"
    )
    res = predict(resume, jd)
    _assert_valid_prediction_output(res)

    # None of the falsely flagged requirements may appear as missing
    missing_lower = {m.lower() for m in res["missing_mandatory_requirements"]}
    for falsely_flagged in [
        "java or javascript",
        "python",
        "python programming",
        "frontend development",
        "frontend components",
        "backend development",
        "building backend",
        "sql",
        "web development",
    ]:
        assert falsely_flagged not in missing_lower

    assert res["missing_mandatory_requirements"] == []
    assert res["suitability"] == "Suitable"
    assert res["matching_score"] >= 70

    # Preserve distinction between MySQL familiarity and explicit SQL querying,
    # and never overclaim REST API or Debugging
    expl_lower = res["explanation"].lower()
    assert "mysql" in expl_lower
    assert "explicit sql querying" in expl_lower
    assert "unmatched preferred requirements" in expl_lower
    assert "rest api" in expl_lower
    assert "debugging" in expl_lower


def test_compound_or_and_no_overclaim_guards():
    # Case A: Candidate has ONLY Java (not JavaScript) -> "Java or JavaScript" still satisfied
    resume_java_only = (
        "Junior Developer\n"
        "Skills: Java, Python, MySQL, HTML, CSS, React.js, Git\n"
        "Built web application with React.js and Java backend.\n"
        "Education: B.S. in Computer Science"
    )
    jd = (
        "Job Title: Software Developer Intern\n"
        "Mandatory Requirements:\n"
        "- Java or JavaScript\n"
        "- Python programming\n"
        "- HTML, CSS and React\n"
        "- REST APIs and Debugging"
    )
    res_a = predict(resume_java_only, jd)
    _assert_valid_prediction_output(res_a)
    missing_a = {m.lower() for m in res_a["missing_mandatory_requirements"]}
    assert "java or javascript" not in missing_a
    assert "python" not in missing_a
    assert "html" not in missing_a and "css" not in missing_a and "react" not in missing_a
    # Strict no-overclaim: REST API and Debugging are NOT mentioned -> must stay missing
    assert "rest api" in missing_a
    assert "debugging" in missing_a

    # Case B: Candidate has NEITHER Java NOR JavaScript -> "Java or JavaScript" reported missing once
    resume_no_java_js = (
        "Junior Python Developer\n"
        "Skills: Python, Flask, MySQL, HTML, CSS, Git\n"
        "Education: B.S. in Computer Science"
    )
    res_b = predict(resume_no_java_js, jd)
    missing_b = {m.lower() for m in res_b["missing_mandatory_requirements"]}
    assert "java or javascript" in missing_b
    assert "java" not in missing_b and "javascript" not in missing_b


def test_technova_company_responsibilities_dbms_and_pursuing_education():
    """Regression test covering all 6 critical bugs from the 41/100 screenshot."""
    resume = (
        "Software Developer Intern Candidate\n"
        "Summary: Undergraduate student skilled in full-stack web development and machine learning.\n"
        "Technical Skills: Java, JavaScript, Python, React.js, Node.js, Express.js, Flask, "
        "HTML, CSS, MySQL, MongoDB, Git, GitHub, OOP, Data Structures and Algorithms, "
        "DBMS, Cloud Computing, Pandas, NumPy, Scikit-learn, NLP\n"
        "Projects:\n"
        "- Built full-stack web application using React.js, Node.js, Express.js, HTML, CSS, MySQL, and MongoDB.\n"
        "- Built Flask NLP application using Python, Pandas, NumPy, and Scikit-learn.\n"
        "Education:\n"
        "Pursuing B.E. in Computer Science (2023 - 2027)"
    )
    jd = (
        "Software Developer Intern\n"
        "Company: TechNova\n"
        "Location: Remote\n\n"
        "About TechNova:\n"
        "TechNova builds scalable cloud computing and enterprise software products.\n\n"
        "Responsibilities:\n"
        "- Design and implement solutions for web applications\n"
        "- Maintain technical documentation and collaborate with engineering teams\n"
        "- Assist with debugging and testing\n\n"
        "Mandatory Requirements:\n"
        "- Currently pursuing B.E./B.Tech in Computer Science or related field\n"
        "- Proficiency in Java or JavaScript, Python programming\n"
        "- Experience with HTML, CSS, React, Node.js or Flask\n"
        "- Understanding of DBMS, SQL, OOP, and Data Structures and Algorithms\n"
        "- Git and GitHub\n\n"
        "Preferred / Nice to Have:\n"
        "- Familiarity with SDLC and debugging\n"
        "- Knowledge of MongoDB and cloud computing"
    )
    res = predict(resume, jd)
    _assert_valid_prediction_output(res)

    missing_lower = {m.lower() for m in res["missing_mandatory_requirements"]}
    for bad_item in [
        "technova",
        "implement solutions",
        "maintain technical documentation",
        "documentation",
        "understanding of dbms",
        "dbms",
        "sdlc",
        "debugging",
    ]:
        assert bad_item not in missing_lower

    assert res["missing_mandatory_requirements"] == []
    assert "dbms" in {s.lower() for s in res["matched_skills"]}
    assert res["suitability"] == "Suitable"
    assert res["matching_score"] >= 70

    # Qualification assessment must say pursuing, NEVER holds Bachelor's Degree
    qual_lower = res["qualification_assessment"].lower()
    assert "pursuing" in qual_lower
    assert "holds" not in qual_lower
    assert "2027" in qual_lower


def test_dbms_alias_and_pursuing_vs_completed_fulltime_degree():
    # 1. Database Management Systems <-> DBMS equivalence
    resume_dbms_full = (
        "Backend Intern\n"
        "Skills: Python, Database Management Systems, JavaScript, React.js, Git\n"
        "Education: Pursuing B.E. in Computer Science (2023 - 2027)"
    )
    jd_fulltime = (
        "Job Title: Junior Software Engineer\n"
        "Mandatory Requirements:\n"
        "- Completed Bachelor's Degree in Computer Science\n"
        "- Understanding of DBMS\n"
        "- Python programming, React, JS, Git"
    )
    res = predict(resume_dbms_full, jd_fulltime)
    _assert_valid_prediction_output(res)
    missing_lower = {m.lower() for m in res["missing_mandatory_requirements"]}
    assert "dbms" not in missing_lower
    assert "understanding of dbms" not in missing_lower
    assert "dbms" in {s.lower() for s in res["matched_skills"]}

    # Full-time JD requiring completed degree should report in-progress, NOT "holds" or "meets"
    qual_lower = res["qualification_assessment"].lower()
    assert "pursuing" in qual_lower
    assert "holds" not in qual_lower
    assert "in progress" in qual_lower or "not yet completed" in qual_lower


def test_responsibility_bullets_with_required_or_minimum_words_not_treated_as_mandatory():
    resume = (
        "Backend Intern\n"
        "Skills: Python, SQL, PostgreSQL, Docker, Git\n"
        "Projects:\n"
        "- Built REST API services in Python and PostgreSQL.\n"
        "Education: B.Tech in Computer Science (2023 - 2027)"
    )
    jd = (
        "Job Title: Backend Intern\n"
        "Responsibilities:\n"
        "- Maintain minimum API latency and write required documentation for Kubernetes or Terraform rollout\n"
        "- Collaborate with QA on required release checklists\n"
        "Mandatory Requirements:\n"
        "- Proficiency in Python, SQL, PostgreSQL, Docker, Git\n"
    )
    res = predict(resume, jd)
    _assert_valid_prediction_output(res)
    missing_lower = {m.lower() for m in res["missing_mandatory_requirements"]}
    assert "kubernetes" not in missing_lower
    assert "terraform" not in missing_lower
    assert "documentation" not in missing_lower
    assert res["missing_mandatory_requirements"] == []
    assert res["suitability"] == "Suitable"
