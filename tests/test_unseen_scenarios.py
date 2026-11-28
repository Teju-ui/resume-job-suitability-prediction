"""Unseen scenario evaluation simulating CampusPe's independent evaluation.

Tests unseen candidate profiles, unseen job descriptions, diverse domains,
different qualification & experience levels, incomplete resumes, noisy
irrelevant text, spelling variants, and unfamiliar skill combinations without
retraining for individual inputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from src.prediction import predict

UNSEEN_SCENARIOS: List[Dict] = [
    {
        "name": "Unseen Domain: Quantum Software Engineer (Strong Fit)",
        "resume": (
            "Quantum Algorithms Researcher\n"
            "Summary: 4+ years developing hybrid quantum-classical circuits and error mitigation.\n"
            "Skills: Qiskit, Cirq, PennyLane, Python, Linear Algebra, NumPy, C++, Git\n"
            "Experience:\n"
            "- Implemented variational quantum eigensolver workflows in Qiskit and PennyLane.\n"
            "- Built noise-mitigation simulation pipelines in Python and C++.\n"
            "Education: Ph.D. in Physics"
        ),
        "jd": (
            "Job Title: Quantum Software Engineer\n"
            "Mandatory Requirements:\n"
            "- 3+ years of quantum computing software experience\n"
            "- Proficiency in Qiskit, PennyLane, Python, C++\n"
            "- Master's Degree or PhD in Physics or Computer Science\n"
            "Preferred:\n"
            "- Cirq, Linear Algebra"
        ),
        "expected_suitability_in": ["Suitable", "Partially Suitable"],
        "min_score": 65,
    },
    {
        "name": "Fresher Resume Applying to Entry-Level Backend Role (with Degree Dates)",
        "resume": (
            "Software Engineering Graduate\n"
            "Summary: Recent graduate passionate about backend APIs.\n"
            "Skills: Python, FastAPI, SQL, PostgreSQL, Git, Docker\n"
            "Projects:\n"
            "- Built REST API task manager with FastAPI, PostgreSQL, and Docker.\n"
            "Education:\n"
            "B.Tech in Computer Science (2022 - 2026)"
        ),
        "jd": (
            "Job Title: Junior Backend Developer\n"
            "Mandatory Requirements:\n"
            "- Entry-level / 0+ years experience\n"
            "- Proficiency in Python, SQL, PostgreSQL, Git\n"
            "- Bachelor's Degree in Computer Science\n"
            "Preferred:\n"
            "- FastAPI, Docker"
        ),
        "expected_suitability_in": ["Suitable", "Partially Suitable"],
        "min_score": 55,
    },
    {
        "name": "Fresher Applying to Senior Staff Architect (Confirmed Experience Mismatch)",
        "resume": (
            "Recent Graduate\n"
            "Summary: Fresher seeking engineering opportunities.\n"
            "Skills: Python, SQL, Git\n"
            "Education: B.S. in Computer Science (2022 - 2026)"
        ),
        "jd": (
            "Job Title: Principal Cloud Architect\n"
            "Mandatory Requirements:\n"
            "- 8+ years of industry experience\n"
            "- Proficiency in AWS, Kubernetes, Terraform, Go, Microservices, System Design\n"
            "- Master's Degree in Computer Science"
        ),
        "expected_suitability_in": ["Unsuitable"],
        "max_score": 40,
    },
    {
        "name": "Incomplete Resume (Missing Exp & Edu) with Strong Unfamiliar Stack",
        "resume": (
            "FinOps & Observability Specialist\n"
            "Hands-on practitioner optimizing multi-cluster Kubernetes workloads.\n"
            "Skills: eBPF, Cilium, OpenTofu, Kubecost, VictoriaMetrics, Go, Kubernetes"
        ),
        "jd": (
            "Job Title: Site Reliability & FinOps Engineer\n"
            "Mandatory Requirements:\n"
            "- 3+ years experience\n"
            "- Proficiency in eBPF, Cilium, OpenTofu, Kubecost, Kubernetes\n"
            "- Bachelor's Degree"
        ),
        "expected_suitability_in": ["Suitable", "Partially Suitable"],
        "must_contain_in_exp": "not mentioned in resume",
        "must_contain_in_qual": "not mentioned in resume",
    },
    {
        "name": "Resume with Heavy Irrelevant Content & Missing Mandatory Skills",
        "resume": (
            "Experienced Event Coordinator & Marathon Runner\n"
            "Summary: 6+ years organizing corporate conferences, catering, logistics, and travel.\n"
            "Hobbies: Photography, Chess, Mountain Climbing, Cooking, Volunteering.\n"
            "Skills: Excel, Communication, Event Planning, Vendor Negotiation\n"
            "Education: B.A. in Communications"
        ),
        "jd": (
            "Job Title: Machine Learning Infrastructure Engineer\n"
            "Mandatory Requirements:\n"
            "- 4+ years experience\n"
            "- Proficiency in Python, PyTorch, CUDA, Kubernetes, Docker, MLflow\n"
            "- Bachelor's Degree in Computer Science"
        ),
        "expected_suitability_in": ["Unsuitable"],
        "max_score": 35,
    },
    {
        "name": "Different Formatting (Pipe-delimited + Spelling Variations)",
        "resume": (
            "ALEX RIVERA | SENIOR DATA ENGINEER\n"
            "Experience: Jan 2020 - Present\n"
            "Core Stack | Pytohn | Postrgresql | Apche Spark | Airflow | Snowflake | ETL | AWS\n"
            "Built enterprise Snowflake data pipelines using Airflow and Spark.\n"
            "Degree: M.S. in Data Science"
        ),
        "jd": (
            "Job Title: Senior Data Engineer\n"
            "Mandatory Requirements:\n"
            "- 4+ years experience\n"
            "- Proficiency in Python, PostgreSQL, Spark, Airflow, ETL\n"
            "- Bachelor's Degree\n"
            "Preferred:\n"
            "- Snowflake, AWS"
        ),
        "expected_suitability_in": ["Suitable", "Partially Suitable"],
        "min_score": 55,
    },
    {
        "name": "Software Developer Intern (Full-Stack + ML Student Profile)",
        "resume": (
            "Software Developer Intern Candidate\n"
            "Summary: CS undergraduate experienced in full-stack web apps and NLP.\n"
            "Technical Skills: Java, JavaScript, Python, React.js, Node.js, Express.js, Flask, "
            "HTML, CSS, MySQL, MongoDB, Git, GitHub, OOP, Data Structures and Algorithms, "
            "Pandas, NumPy, Scikit-learn, NLP\n"
            "Projects:\n"
            "- Built e-commerce web app with React.js UI components, Node.js/Express.js server, and MySQL.\n"
            "- Built Flask NLP classifier in Python.\n"
            "Education: B.Tech in Computer Science (2022 - 2026)"
        ),
        "jd": (
            "Job Title: Software Developer Intern\n"
            "Mandatory Requirements:\n"
            "- Proficiency in Java or JavaScript\n"
            "- Strong Python programming skills\n"
            "- Experience building frontend components using HTML, CSS and React\n"
            "- Experience building backend services with Node.js or Flask\n"
            "- SQL fundamentals and relational databases\n"
            "- Web development and Git version control\n"
            "- OOP and Data Structures and Algorithms\n"
            "Preferred:\n"
            "- REST APIs, Debugging, MongoDB, Machine Learning"
        ),
        "expected_suitability_in": ["Suitable"],
        "min_score": 70,
    },
    {
        "name": "Unseen Profile: Backend Intern Missing Frontend & SQL Evidence",
        "resume": (
            "Systems & CLI Developer\n"
            "Summary: Built command-line automation tools in Rust and Go.\n"
            "Technical Skills: Rust, Go, Linux, Docker, Git\n"
            "Education: B.S. in Computer Engineering"
        ),
        "jd": (
            "Job Title: Full-Stack Web Intern\n"
            "Mandatory Requirements:\n"
            "- Java or JavaScript\n"
            "- HTML, CSS and React\n"
            "- Building backend with Node.js or Flask\n"
            "- SQL fundamentals"
        ),
        "expected_suitability_in": ["Unsuitable"],
        "max_score": 35,
    },
    {
        "name": "Unseen Company & Responsibilities Separation (CloudScale Inc. Intern)",
        "resume": (
            "CS Undergraduate Candidate\n"
            "Technical Skills: Python, JavaScript, React.js, MySQL, DBMS, Git\n"
            "Projects:\n"
            "- Built customer analytics portal in React.js and Python with MySQL database.\n"
            "Education: Pursuing B.Tech in Information Technology (2023 - 2027)"
        ),
        "jd": (
            "Software Engineering Intern\n"
            "Company: CloudScale Inc.\n"
            "About CloudScale Inc.:\n"
            "CloudScale builds developer infrastructure platforms.\n"
            "Responsibilities:\n"
            "- Design and implement solutions across web services\n"
            "- Maintain technical documentation\n"
            "Mandatory Requirements:\n"
            "- Currently pursuing B.Tech or B.E. in CS/IT\n"
            "- Proficiency in Python programming, JS, React, and Understanding of DBMS\n"
            "Preferred:\n"
            "- Familiarity with SDLC and debugging"
        ),
        "expected_suitability_in": ["Suitable", "Partially Suitable"],
        "min_score": 50,
        "must_contain_in_qual": "pursuing",
        "must_have_empty_missing": True,
    },
]


def run_unseen_suite(save_report: bool = True) -> List[Dict]:
    """Execute all unseen scenarios and assert logical consistency."""
    report_rows = []
    for case in UNSEEN_SCENARIOS:
        res = predict(case["resume"], case["jd"])
        passed = True
        reasons = []

        if res["suitability"] not in case["expected_suitability_in"]:
            passed = False
            reasons.append(f"Expected suitability in {case['expected_suitability_in']}, got {res['suitability']}")
        if "min_score" in case and res["matching_score"] < case["min_score"]:
            passed = False
            reasons.append(f"Expected score >= {case['min_score']}, got {res['matching_score']}")
        if "max_score" in case and res["matching_score"] > case["max_score"]:
            passed = False
            reasons.append(f"Expected score <= {case['max_score']}, got {res['matching_score']}")
        if "must_contain_in_exp" in case and case["must_contain_in_exp"] not in res["experience_assessment"].lower():
            passed = False
            reasons.append("Experience assessment missed unmentioned-info safeguard")
        if "must_contain_in_qual" in case and case["must_contain_in_qual"] not in res["qualification_assessment"].lower():
            passed = False
            reasons.append("Qualification assessment missed unmentioned/pursuing safeguard")
        if case.get("must_have_empty_missing") and res["missing_mandatory_requirements"]:
            passed = False
            reasons.append(f"Expected no missing mandatory items, got {res['missing_mandatory_requirements']}")

        report_rows.append({
            "scenario": case["name"],
            "passed": passed,
            "reasons": reasons,
            "matching_score": res["matching_score"],
            "suitability": res["suitability"],
            "matched_skills": res["matched_skills"],
            "missing_mandatory_requirements": res["missing_mandatory_requirements"],
            "experience_assessment": res["experience_assessment"],
            "qualification_assessment": res["qualification_assessment"],
        })

    if save_report:
        out_path = Path(__file__).resolve().parent.parent / "models" / "unseen_scenarios_report.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report_rows, f, indent=2)

    return report_rows


def test_all_unseen_scenarios_pass():
    rows = run_unseen_suite(save_report=False)
    for row in rows:
        assert row["passed"], f"Scenario '{row['scenario']}' failed: {row['reasons']} | output={row}"


if __name__ == "__main__":
    results = run_unseen_suite(save_report=True)
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {r['scenario']} -> {r['suitability']} ({r['matching_score']}/100) | matched={r['matched_skills']}")
    assert all(r["passed"] for r in results)

