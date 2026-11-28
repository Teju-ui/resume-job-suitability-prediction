"""Streamlit Web Application for the Intelligent Resume & Job Suitability System."""

from __future__ import annotations

import json

import streamlit as st

from src.prediction import predict
from src.resume_parser import extract_text_from_pdf

st.set_page_config(
    page_title="Intelligent Resume & Job Suitability Predictor",
    page_icon="🎯",
    layout="wide",
)

SAMPLE_CASES = {
    "— Select a sample preset (optional) —": ("", ""),
    "Strong Match: ML Engineer": (
        "Senior Machine Learning Engineer\n"
        "Summary: 5+ years of experience building scalable ML pipelines and production NLP models.\n"
        "Skills: Python, Machine Learning, Scikit-learn, PyTorch, SQL, Docker, MLflow, FastAPI, AWS, Git\n"
        "Experience:\n"
        "- Built real-time fraud detection system serving 50k requests/day using PyTorch and FastAPI.\n"
        "- Managed CI/CD model deployment and drift monitoring with MLflow and Docker.\n"
        "Education: M.S. in Computer Science",
        "Job Title: Senior Machine Learning Engineer\n"
        "Mandatory Requirements:\n"
        "- 4+ years of industry experience in machine learning\n"
        "- Proficiency in Python, Scikit-learn, PyTorch, SQL, and Docker\n"
        "- Bachelor's Degree in Computer Science or related field\n"
        "Preferred:\n"
        "- Experience with MLflow, FastAPI, and AWS",
    ),
    "Partial Match: Analyst applying to Data Scientist (Missing Exp/Degree)": (
        "Data Analyst\n"
        "Summary: Analytical professional building dashboards and SQL reporting workflows.\n"
        "Skills: Python, SQL, Pandas, Statistics, Tableau, Excel, Scikit-learn\n"
        "Experience:\n"
        "- Created regional KPI dashboards and ran exploratory statistical analysis on customer cohorts.",
        "Job Title: Mid-Level Data Scientist\n"
        "Mandatory Requirements:\n"
        "- 3+ years of experience in data science and machine learning\n"
        "- Strong Python, SQL, Machine Learning, Statistics, and A/B Testing\n"
        "- Master's Degree in Statistics, Data Science, or equivalent practical experience\n"
        "Preferred:\n"
        "- XGBoost, Deep Learning, Spark",
    ),
    "Unseen Role & Niche Skills: Robotics & Embedded AI": (
        "Autonomous Systems Engineer\n"
        "Summary: 4+ years developing perception and navigation software for warehouse robotics.\n"
        "Skills: C++20, ROS2, SLAM, LiDAR, CUDA, RTOS, Gazebo, Python, Embedded Linux\n"
        "Experience:\n"
        "- Implemented real-time LiDAR SLAM localization in C++20 and ROS2 with deterministic RTOS control.\n"
        "- Validated autonomous navigation stacks in Gazebo and CUDA-accelerated perception pipelines.\n"
        "Education: M.S. in Robotics",
        "Job Title: Robotics & Embedded AI Engineer\n"
        "Mandatory Requirements:\n"
        "- 3+ years of experience\n"
        "- Proficiency in C++20, ROS2, SLAM, LiDAR, and RTOS\n"
        "- Master's Degree in Robotics or Computer Science\n"
        "Preferred:\n"
        "- Experience with Gazebo and CUDA",
    ),
    "Mismatch: Junior Fresher vs Senior Role": (
        "Recent Computer Science Graduate\n"
        "Summary: Fresher seeking entry-level software role.\n"
        "Skills: HTML, CSS, JavaScript, React\n"
        "Education: B.Tech in Computer Science (2022 - 2026)",
        "Job Title: Senior DevOps / Cloud Architect\n"
        "Mandatory Requirements:\n"
        "- 6+ years of industry experience\n"
        "- Proficiency in AWS, Kubernetes, Terraform, Linux, CI/CD, Docker\n"
        "- Bachelor's Degree in Computer Science",
    ),
    "Software Developer Intern (Full-Stack + ML)": (
        "Software Developer Intern Candidate\n"
        "Summary: CS undergraduate experienced in full-stack web apps and ML tools.\n"
        "Technical Skills: Java, JavaScript, Python, React.js, Node.js, Express.js, Flask, "
        "HTML, CSS, MySQL, MongoDB, Git, GitHub, OOP, Data Structures and Algorithms, "
        "Pandas, NumPy, Scikit-learn, NLP\n"
        "Projects:\n"
        "- Built an e-commerce web application with React.js UI components, Node.js/Express.js "
        "server logic, and MySQL/MongoDB.\n"
        "- Built a Flask NLP analyzer in Python using Pandas, NumPy, and Scikit-learn.\n"
        "Education: B.Tech in Computer Science (2022 - 2026)",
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
        "- REST APIs, Debugging, MongoDB, Machine Learning",
    ),
}


def _suitability_badge(suitability: str) -> str:
    colors = {
        "Suitable": ("#1b5e20", "#e8f5e9"),
        "Partially Suitable": ("#e65100", "#fff3e0"),
        "Unsuitable": ("#b71c1c", "#ffebee"),
    }
    fg, bg = colors.get(suitability, ("#333333", "#eeeeee"))
    return (
        f"<div style='display:inline-block;padding:8px 18px;border-radius:8px;"
        f"background:{bg};color:{fg};font-weight:700;font-size:1.15rem;"
        f"border:1px solid {fg}33;'>{suitability}</div>"
    )


def _sync_preset() -> None:
    choice = st.session_state.get("preset_selector", "— Select a sample preset (optional) —")
    res_val, jd_val = SAMPLE_CASES[choice]
    st.session_state["resume_text_area"] = res_val
    st.session_state["jd_text_area"] = jd_val
    st.session_state.pop("last_result", None)


def _clear_inputs() -> None:
    st.session_state["preset_selector"] = "— Select a sample preset (optional) —"
    st.session_state["resume_text_area"] = ""
    st.session_state["jd_text_area"] = ""
    st.session_state.pop("last_result", None)


def main() -> None:
    if "resume_text_area" not in st.session_state:
        st.session_state["resume_text_area"] = ""
    if "jd_text_area" not in st.session_state:
        st.session_state["jd_text_area"] = ""

    st.title("Intelligent Resume & Job Suitability Prediction System")
    st.markdown(
        "Evaluate candidate–job suitability using a calibrated Scikit-learn NLP and "
        "structured-compatibility pipeline (TF-IDF, subword/LSA semantic similarity, "
        "mandatory vs. preferred skill alignment, and missingness-aware experience/qualification checks)."
    )

    with st.sidebar:
        st.header("Quick Test Presets")
        st.selectbox(
            "Load a sample pair:",
            list(SAMPLE_CASES.keys()),
            key="preset_selector",
            on_change=_sync_preset,
        )
        st.button("Clear Inputs", on_click=_clear_inputs, use_container_width=True)
        st.divider()
        st.caption(
            "All predictions run locally using open-source NLP and Scikit-learn models. "
            "No external or paid LLM APIs are used."
        )

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.subheader("1. Candidate Resume Input")
        input_mode = st.radio(
            "Choose resume input method:",
            options=["Paste Resume Text", "Upload PDF Resume"],
            horizontal=True,
        )

        resume_text = ""
        pdf_error = None
        if input_mode == "Upload PDF Resume":
            uploaded_pdf = st.file_uploader(
                "Upload candidate resume (.pdf)",
                type=["pdf"],
                help="Text-based PDF resumes are supported via pdfplumber / PyPDF2.",
            )
            if uploaded_pdf is not None:
                try:
                    resume_text = extract_text_from_pdf(uploaded_pdf)
                    st.success(f"Extracted {len(resume_text.split())} words from `{uploaded_pdf.name}`.")
                    with st.expander("Preview Extracted Resume Text"):
                        st.text_area(
                            "Extracted text",
                            value=resume_text,
                            height=200,
                            disabled=True,
                            label_visibility="collapsed",
                        )
                except Exception as exc:
                    pdf_error = str(exc)
                    st.error(f"Could not read PDF: {pdf_error}")
        else:
            resume_text = st.text_area(
                "Paste resume text:",
                key="resume_text_area",
                height=300,
                placeholder="Paste full resume text including summary, skills, experience, and education...",
            )

    with col_right:
        st.subheader("2. Job Description Input")
        jd_text = st.text_area(
            "Paste target job description:",
            key="jd_text_area",
            height=342,
            placeholder="Paste job title, mandatory requirements, preferred skills, experience, and qualifications...",
        )

    st.divider()
    analyze_clicked = st.button("Analyse and Predict", type="primary", use_container_width=True)

    if analyze_clicked:
        if pdf_error:
            st.error(f"Cannot run prediction because PDF extraction failed: {pdf_error}")
            return
        if not resume_text or len(resume_text.strip().split()) < 5:
            st.warning("Please provide a valid resume (at least 5 words via text input or readable PDF).")
            return
        if not jd_text or len(jd_text.strip().split()) < 5:
            st.warning("Please provide a valid job description (at least 5 words).")
            return

        try:
            with st.spinner("Running NLP parsing and calibrated ML suitability model..."):
                st.session_state["last_result"] = predict(resume_text, jd_text)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

    result = st.session_state.get("last_result")
    if result is not None:
        st.subheader("Prediction Results")
        m_col1, m_col2 = st.columns([1, 2])
        with m_col1:
            st.metric("Matching Score", f"{result['matching_score']} / 100")
            st.progress(result["matching_score"] / 100.0)
        with m_col2:
            st.markdown("**Suitability Classification**")
            st.markdown(_suitability_badge(result["suitability"]), unsafe_allow_html=True)
            if "Low confidence / borderline case" in result["explanation"]:
                st.caption("⚠️ Borderline / low-confidence prediction — manual recruiter review recommended.")

        st.markdown("---")
        s_col1, s_col2 = st.columns(2, gap="large")
        with s_col1:
            st.markdown("#### Matched Skills")
            if result["matched_skills"]:
                st.write(", ".join(f"`{s}`" for s in result["matched_skills"]))
            else:
                st.info("No overlapping explicit skills detected between the resume and JD.")

        with s_col2:
            st.markdown("#### Missing Mandatory Requirements")
            if result["missing_mandatory_requirements"]:
                for req in result["missing_mandatory_requirements"]:
                    st.markdown(f"- **{req}**")
            else:
                st.success("No confirmed missing mandatory requirements detected.")

        st.markdown("---")
        a_col1, a_col2 = st.columns(2, gap="large")
        with a_col1:
            st.markdown("#### Experience Assessment")
            st.write(result["experience_assessment"])
        with a_col2:
            st.markdown("#### Qualification Assessment")
            st.write(result["qualification_assessment"])

        st.markdown("#### Prediction Explanation")
        st.info(result["explanation"])

        st.download_button(
            label="Download Prediction Report (JSON)",
            data=json.dumps(result, indent=2),
            file_name="suitability_prediction.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
