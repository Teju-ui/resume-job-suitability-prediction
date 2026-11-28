"""Resume and Job Description structured parser & PDF text extraction.

Uses pdfplumber as the primary PDF extractor with PyPDF2 as fallback, and
parses skills, experience years, education qualification, job titles, and
mandatory vs. preferred requirements without treating missing info as mismatch.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pdfplumber
from PyPDF2 import PdfReader

from src.data_preprocessing import (
    KNOWN_SKILLS,
    SKILL_ALIASES,
    _strip_clause_wrappers,
    canonicalize_skill,
    clean_text,
    extract_all_skills,
    extract_known_skills,
    extract_open_vocab_skills,
    split_requirement_chunks,
)

# Education hierarchy (higher number = higher formal qualification)
EDUCATION_LEVELS: Dict[str, int] = {
    "none_mentioned": 0,
    "high_school": 1,
    "associate_diploma": 2,
    "bachelor": 3,
    "master": 4,
    "phd": 5,
}

EDUCATION_DISPLAY: Dict[int, str] = {
    0: "Not mentioned",
    1: "High School / GED",
    2: "Associate Degree / Diploma",
    3: "Bachelor's Degree",
    4: "Master's Degree / MBA",
    5: "PhD / Doctorate",
}

_CURRENT_YEAR = 2026


@dataclass
class ParsedResume:
    """Structured representation of an extracted resume."""

    raw_text: str
    skills: List[str] = field(default_factory=list)
    known_skills: List[str] = field(default_factory=list)
    experience_years: Optional[float] = None
    education_level: Optional[int] = None
    education_label: str = "Not mentioned"
    education_field: Optional[str] = None
    education_status: str = "unstated"  # "pursuing" | "completed" | "unstated"
    expected_graduation_year: Optional[int] = None
    headline: str = ""
    word_count: int = 0


@dataclass(frozen=True)
class RequirementItem:
    """Represents a single JD requirement (or an OR-alternative group like 'java or javascript')."""

    label: str
    alternatives: Tuple[str, ...]
    is_mandatory: bool = True


@dataclass
class ParsedJobDescription:
    """Structured representation of a job description."""

    raw_text: str
    title: str = ""
    mandatory_skills: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    all_skills: List[str] = field(default_factory=list)
    mandatory_requirements: List[RequirementItem] = field(default_factory=list)
    preferred_requirements: List[RequirementItem] = field(default_factory=list)
    responsibilities: List[str] = field(default_factory=list)
    required_experience_years: Optional[float] = None
    max_experience_years: Optional[float] = None
    required_education_level: Optional[int] = None
    required_education_label: str = "Not specified"
    required_education_status: str = "unstated"  # "pursuing_or_completed" | "completed" | "unstated"
    education_flexible: bool = False
    word_count: int = 0


def extract_text_from_pdf(pdf_input: Union[str, Path, bytes, io.BytesIO]) -> str:
    """Extract text from a PDF path, bytes, or BytesIO stream.

    Tries pdfplumber first (better layout/column preservation), then falls
    back to PyPDF2. Raises ValueError if no readable text can be extracted.
    """
    raw_bytes: Optional[bytes] = None
    if isinstance(pdf_input, (str, Path)):
        path = Path(pdf_input)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        raw_bytes = path.read_bytes()
    elif isinstance(pdf_input, bytes):
        raw_bytes = pdf_input
    elif isinstance(pdf_input, io.BytesIO):
        raw_bytes = pdf_input.getvalue()
    else:
        # Streamlit UploadedFile exposes .read() / .getvalue()
        if hasattr(pdf_input, "getvalue"):
            raw_bytes = pdf_input.getvalue()
        elif hasattr(pdf_input, "read"):
            raw_bytes = pdf_input.read()
        else:
            raise TypeError("Unsupported PDF input type.")

    if not raw_bytes:
        raise ValueError("Uploaded PDF file is empty.")

    # Validate PDF magic signature to reject renamed non-PDF files cleanly
    if not raw_bytes.lstrip().startswith(b"%PDF"):
        raise ValueError("Invalid PDF file: file does not have a valid %PDF header.")

    extracted_pages: List[str] = []
    plumber_error: Optional[Exception] = None

    # Primary: pdfplumber
    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for page in pdf.pages:
                txt = page.extract_text() or ""
                if txt.strip():
                    extracted_pages.append(txt)
    except Exception as exc:
        plumber_error = exc
        extracted_pages = []

    text = "\n".join(extracted_pages).strip()

    # Fallback: PyPDF2
    if not text:
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            fallback_pages = []
            for page in reader.pages:
                txt = page.extract_text() or ""
                if txt.strip():
                    fallback_pages.append(txt)
            text = "\n".join(fallback_pages).strip()
        except Exception as exc:
            raise ValueError(f"Corrupted or unreadable PDF file: {exc}") from exc

    if not text:
        if plumber_error is not None:
            raise ValueError(f"Corrupted or unreadable PDF file: {plumber_error}")
        raise ValueError(
            "No extractable text found in PDF. The file may be a scanned image without OCR."
        )

    return text


def _strip_education_lines(text: str) -> str:
    """Remove Education section lines before scanning work-history date spans.

    Prevents degree dates like 'B.Tech (2020 - 2024)' from being miscounted
    as 4 years of professional work experience.
    """
    kept_lines: List[str] = []
    in_edu_section = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        lower = line.lower()
        if re.match(r"^(?:education|academic|qualifications?|university|college)\b[:\s\-]*$", lower):
            in_edu_section = True
            continue
        if re.match(r"^(?:experience|work history|employment|projects?|skills?|summary|certifications?)\b", lower):
            in_edu_section = False
        if in_edu_section:
            continue
        if re.search(r"\b(b\.?tech|b\.?s\.?\b|b\.?sc|b\.?e\.?\b|m\.?tech|m\.?s\.?\b|m\.?sc|mba|ph\.?d|bachelor|master|university|college|high school|diploma)\b", lower):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines)


def extract_experience_narrative(text: str) -> str:
    """Extract experience/project bullets and work history text (excluding standalone skill lists)."""
    if not isinstance(text, str) or not text.strip():
        return ""
    narrative_lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"(?i)^\s*(?:technical\s+skills|skills|core\s+skills|tools|technologies|familiar\s+with|education)\s*:", line):
            continue
        narrative_lines.append(line)
    return "\n".join(narrative_lines)


def extract_experience_years(text: str, is_job_description: bool = False) -> Tuple[Optional[float], Optional[float]]:
    """Extract years of experience from resume or JD text.

    Returns (min_or_total_years, max_years). Returns (None, None) when
    experience is not explicitly mentioned rather than assuming 0 years.
    """
    if not isinstance(text, str) or not text.strip():
        return None, None

    # 1. Explicit range patterns e.g. "3-5 years", "3 to 5 yrs"
    range_matches = re.findall(
        r"(?i)\b(\d{1,2}(?:\.\d+)?)\s*(?:-|to|–)\s*(\d{1,2}(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b",
        text,
    )
    if range_matches:
        lows = [float(a) for a, b in range_matches if 0 <= float(a) <= 40 and float(b) <= 45]
        highs = [float(b) for a, b in range_matches if 0 <= float(a) <= 40 and float(b) <= 45]
        if lows and highs:
            if is_job_description:
                return min(lows), max(highs)
            return max(lows), max(highs)

    # 2. Single explicit mentions e.g. "4+ years of experience", "5 years experience"
    explicit_matches = re.findall(
        r"(?i)\b(\d{1,2}(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:relevant\s+|industry\s+|professional\s+|work\s+|hands-on\s+)?(?:experience|exp)?\b",
        text,
    )
    # Filter out false positives like graduation years or unrealistic numbers
    valid_explicit = [float(y) for y in explicit_matches if 0 < float(y) <= 40]

    # For resumes, check work-history date spans while excluding Education lines
    date_span_years: Optional[float] = None
    if not is_job_description:
        work_text = _strip_education_lines(text)
        _MONTH_MAP = {
            "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
            "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
        }
        intervals: List[Tuple[float, float]] = []

        # Month-year spans e.g. "Jan 2021 - Mar 2024" or "Jun 2022 - Present"
        m_spans = re.findall(
            r"(?i)\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+((?:19|20)\d{2})\s*(?:-|–|to)\s*(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+((?:19|20)\d{2})|(present|current|now))\b",
            work_text,
        )
        for m1, y1, m2, y2, pres in m_spans:
            s_val = int(y1) + (_MONTH_MAP[m1.lower()] - 1) / 12.0
            if pres:
                e_val = _CURRENT_YEAR + 10.0 / 12.0
            else:
                e_val = int(y2) + (_MONTH_MAP[m2.lower()] - 1) / 12.0
            if 1980 <= int(y1) <= _CURRENT_YEAR and s_val <= e_val <= _CURRENT_YEAR + 1.0:
                intervals.append((s_val, e_val))

        # Year-only spans e.g. "2019 - 2024" or "2021 - Present"
        if not intervals:
            spans = re.findall(
                r"(?i)\b((?:19|20)\d{2})\s*(?:-|–|to)\s*((?:19|20)\d{2}|present|current|now)\b",
                work_text,
            )
            for start_str, end_str in spans:
                start_yr = int(start_str)
                end_yr = _CURRENT_YEAR if end_str.lower() in {"present", "current", "now"} else int(end_str)
                if 1980 <= start_yr <= _CURRENT_YEAR and start_yr <= end_yr <= _CURRENT_YEAR + 1:
                    intervals.append((float(start_yr), float(end_yr)))

        if intervals:
            intervals.sort()
            merged: List[Tuple[float, float]] = [intervals[0]]
            for s, e in intervals[1:]:
                prev_s, prev_e = merged[-1]
                if s <= prev_e:
                    merged[-1] = (prev_s, max(prev_e, e))
                else:
                    merged.append((s, e))
            total_span = float(sum(max(0.5, e - s) for s, e in merged))
            if total_span > 0:
                date_span_years = round(min(total_span, 40.0), 1)

    if valid_explicit and date_span_years is not None:
        return max(max(valid_explicit), date_span_years), None
    if valid_explicit:
        return (min(valid_explicit) if is_job_description else max(valid_explicit)), None
    if date_span_years is not None:
        return date_span_years, None

    # Check entry-level / fresher / intern explicit phrases
    if re.search(r"(?i)\b(fresher|entry[\s-]level|new grad|recent graduate|0\s*\+?\s*years?)\b", text):
        return 0.5 if not is_job_description else 0.0, 1.0

    return None, None


def extract_education_details(text: str) -> Tuple[Optional[int], str, Optional[str], bool, str, Optional[int]]:
    """Extract education level, label, field, flexibility, status ('pursuing'/'completed'/'unstated'), and expected year."""
    if not isinstance(text, str) or not text.strip():
        return None, "Not mentioned", None, False, "unstated", None

    flexible = bool(
        re.search(
            r"(?i)\b(or equivalent(?: practical)? experience|degree preferred|equivalent experience)\b",
            text,
        )
    )

    level: Optional[int] = None
    if re.search(r"(?i)\b(ph\.?d|doctorate|doctoral)\b", text):
        level = EDUCATION_LEVELS["phd"]
    elif re.search(r"(?i)\b(master'?s|m\.?s\.?\b|m\.?sc|m\.?tech|m\.?e\.?\b|mba|m\.?eng|postgraduate)\b", text):
        level = EDUCATION_LEVELS["master"]
    elif re.search(r"(?i)\b(bachelor'?s|b\.?s\.?\b|b\.?sc|b\.?tech|b\.?e\.?\b|b\.?eng|undergraduate|b\.?a\.?\b|b\.?com)\b", text):
        level = EDUCATION_LEVELS["bachelor"]
    elif re.search(r"(?i)\b(associate'?s|diploma|polytechnic|bootcamp)\b", text):
        level = EDUCATION_LEVELS["associate_diploma"]
    elif re.search(r"(?i)\b(high school|ged|secondary school)\b", text):
        level = EDUCATION_LEVELS["high_school"]

    field_match = re.search(
        r"(?i)\b(?:in|of)\s+(computer science|software engineering|data science|machine learning|artificial intelligence|information technology|electrical engineering|mathematics|statistics|cybersecurity|business administration|bioinformatics|robotics|physics|economics)\b",
        text,
    )
    field_name = field_match.group(1).title() if field_match else None

    # Inspect education-specific lines for pursuing vs. completed status and future graduation year
    edu_lines = [
        ln.strip() for ln in text.splitlines()
        if re.search(
            r"(?i)\b(education|pursuing|enrolled|graduat|expected|b\.?e\.?\b|b\.?tech|b\.?s\.?\b|b\.?sc|m\.?s\.?\b|m\.?tech|bachelor|master|ph\.?d|degree|cgpa|university|college)\b",
            ln,
        )
    ]
    edu_context = "\n".join(edu_lines) if edu_lines else text

    expected_year: Optional[int] = None
    year_spans = re.findall(r"\b((?:19|20)\d{2})\s*(?:-|–|to)\s*((?:19|20)\d{2}|present|expected|ongoing)\b", edu_context, re.I)
    for _, end_str in year_spans:
        if end_str.isdigit():
            yr = int(end_str)
            if expected_year is None or yr > expected_year:
                expected_year = yr
    exp_yr_match = re.search(r"(?i)\b(?:expected|graduating|class of)\s*[:\-]?\s*((?:20)\d{2})\b", edu_context)
    if exp_yr_match:
        expected_year = int(exp_yr_match.group(1))

    has_pursuing_cue = bool(
        re.search(
            r"(?i)\b(pursuing|currently\s+pursuing|currently\s+enrolled|enrolled\s+in|ongoing|final[\s-]year|pre[\s-]final|undergraduate\s+student|expected\s+(?:20)\d{2}|present)\b",
            edu_context,
        )
    )
    has_completed_cue = bool(
        re.search(r"(?i)\b(completed|graduated|awarded|alumnus|obtained|earned)\b", edu_context)
    )

    status = "unstated"
    if has_pursuing_cue or (expected_year is not None and expected_year > _CURRENT_YEAR):
        status = "pursuing"
    elif has_completed_cue or (expected_year is not None and expected_year <= _CURRENT_YEAR):
        status = "completed"

    if level is None:
        return None, "Not mentioned", field_name, flexible, status, expected_year
    return level, EDUCATION_DISPLAY[level], field_name, flexible, status, expected_year


def extract_education(text: str) -> Tuple[Optional[int], str, Optional[str], bool]:
    """Extract highest education qualification level, display label, field, and flexibility."""
    level, label, field_name, flexible, _, _ = extract_education_details(text)
    return level, label, field_name, flexible


def _split_jd_sections(jd_text: str) -> Tuple[str, str, str]:
    """Separate mandatory requirements, preferred skills, and responsibilities, excluding company info."""
    mandatory_lines: List[str] = []
    preferred_lines: List[str] = []
    responsibility_lines: List[str] = []
    other_lines: List[str] = []
    current_bucket = "intro"

    for raw_line in jd_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        lower = line.lower()
        # Exclude Job Title & Company metadata lines completely from requirement extraction
        if re.match(r"(?i)^(?:job\s*title|role|position|company|organization|employer|location|duration|stipend|salary|compensation|website|apply)\s*[:\-]", line):
            if re.match(r"(?i)^(?:company|organization|employer)\s*[:\-]", line):
                current_bucket = "company"
            continue

        # Explicit Company / About Us section headers
        if re.match(r"(?i)^(?:about\s+(?:us|the\s+company|company|[a-z0-9][a-z0-9\s.&\-]{0,40})|who\s+we\s+are|company\s+overview|overview)\s*:?$", line):
            current_bucket = "company"
            continue

        # Responsibilities section headers
        if re.search(r"\b(responsibilities|what you(?:'| wi)?ll do|key duties|your role|day[\s-]to[\s-]day|duties)\b", lower) and (len(line.split()) <= 8 or ":" in line):
            current_bucket = "responsibilities"
            continue

        # Preferred / Nice-to-have section headers
        if re.search(r"\b(preferred|nice to have|nice-to-have|bonus|good to have|optional|plus|desirable)\b", lower) and (len(line.split()) <= 10 or ":" in line):
            current_bucket = "preferred"
            preferred_lines.append(line)
            continue

        # Mandatory / Technical Skills / Qualifications section headers
        is_bullet = line.startswith(("-", "*", "•", "·"))
        if (
            not is_bullet
            and (len(line.split()) <= 10 or ":" in line)
            and re.search(r"\b(required|requirements|mandatory|must have|must-have|qualifications|minimum|core skills|technical skills|skills required|what we(?:'| a)?re looking for|eligibility)\b", lower)
        ):
            current_bucket = "mandatory"
            mandatory_lines.append(line)
            continue

        # Inline preferred / familiarity cues inside requirements
        if current_bucket in {"mandatory", "intro"} and re.search(
            r"(?i)(?:^[-*•·\s]*(?:familiarity with|good to have|nice to have|bonus|exposure to)\b|\b(?:is a plus|would be a plus|preferred|optional)\b)",
            line,
        ):
            preferred_lines.append(line)
            continue

        if current_bucket == "company":
            continue
        if current_bucket == "responsibilities":
            responsibility_lines.append(line)
        elif current_bucket == "preferred":
            preferred_lines.append(line)
        elif current_bucket == "mandatory":
            mandatory_lines.append(line)
        else:
            # Intro prose before headers: skip obvious company descriptions, keep skill bullets if any
            if line.startswith(("-", "*", "•", "·")) or re.search(r"(?i)\b(skills|proficiency|experience|degree|pursuing)\b", line):
                other_lines.append(line)

    if not mandatory_lines:
        if other_lines:
            mandatory_lines = other_lines
        elif responsibility_lines:
            # Only if JD has NO requirements section at all, inspect explicit canonical skills in responsibilities
            mandatory_lines = responsibility_lines

    return "\n".join(mandatory_lines), "\n".join(preferred_lines), "\n".join(responsibility_lines)


def _extract_requirement_items(section_text: str, is_mandatory: bool) -> List[RequirementItem]:
    """Parse a JD section into deduplicated RequirementItems, preserving 'X or Y' groups."""
    if not section_text.strip():
        return []

    items: List[RequirementItem] = []
    seen_sigs: set = set()
    covered_by_or: set = set()

    # Pass 1: Detect explicit OR alternative groups (e.g. "Java or JavaScript", "Node.js or Flask")
    for raw_line in section_text.splitlines():
        line = raw_line.strip().lstrip("-*•· ").strip()
        if not line:
            continue
        if re.match(r"(?i)^(?:job\s*title|role|position|education|degree|bachelor|master|ph\.?d)\b", line):
            continue
        if re.search(r"(?i)\b(?:pursuing|bachelor|master|ph\.?d|b\.?tech|b\.?e\.?\b|m\.?tech|degree)\b", line) and ":" not in line:
            continue
        if re.search(r"(?i)\b\d{1,2}\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:relevant\s+|industry\s+)?experience\b", line):
            continue
        # Remove equivalent-experience clauses before looking for skill ORs
        line_clean = re.sub(r"(?i)\bor\s+equivalent(?:\s+practical)?\s+experience\b", "", line)

        for chunk in split_requirement_chunks(line_clean, split_or=False):
            if re.search(r"(?i)\s+\bor\b\s+", chunk):
                parts = re.split(r"(?i)\s+\bor\b\s+", chunk)
                alts: List[str] = []
                for pt in parts:
                    cleaned_pt = _strip_clause_wrappers(pt)
                    canon_pt = canonicalize_skill(cleaned_pt)
                    if canon_pt and (canon_pt in KNOWN_SKILLS or len(canon_pt.split()) <= 2):
                        if canon_pt not in alts:
                            alts.append(canon_pt)
                    else:
                        # Fallback to known skills inside that branch
                        for ks in extract_known_skills(pt):
                            if ks not in alts:
                                alts.append(ks)
                if len(alts) >= 2:
                    sig = tuple(sorted(alts))
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        covered_by_or.update(alts)
                        label = " or ".join(alts)
                        items.append(RequirementItem(label=label, alternatives=sig, is_mandatory=is_mandatory))

    # Pass 2: Extract individual canonical + open-vocab skills not already inside an OR group
    known = set(extract_known_skills(section_text))
    open_vocab = set(extract_open_vocab_skills(section_text))
    for sk in sorted(known | open_vocab):
        canon = canonicalize_skill(sk)
        if not canon or canon in covered_by_or:
            continue
        sig = (canon,)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            items.append(RequirementItem(label=canon, alternatives=sig, is_mandatory=is_mandatory))

    return items


def parse_job_description(jd_text: str) -> ParsedJobDescription:
    """Parse a job description into structured title, requirements, experience, and education."""
    if not isinstance(jd_text, str) or not jd_text.strip():
        return ParsedJobDescription(raw_text="")

    lines = [ln.strip() for ln in jd_text.splitlines() if ln.strip()]
    title = ""
    if lines:
        first_line = re.sub(r"(?i)^(?:job\s*title|role|position)\s*[:\-]\s*", "", lines[0]).strip()
        title = first_line[:100]

    mandatory_text, preferred_text, resp_text = _split_jd_sections(jd_text)
    responsibilities = [
        ln.strip().lstrip("-*•· ").strip()
        for ln in resp_text.splitlines()
        if ln.strip()
    ]

    mandatory_reqs = _extract_requirement_items(mandatory_text, is_mandatory=True)
    mand_alts_flat = {alt for req in mandatory_reqs for alt in req.alternatives}

    raw_pref_reqs = _extract_requirement_items(preferred_text, is_mandatory=False)
    preferred_reqs = [
        req for req in raw_pref_reqs
        if not set(req.alternatives).issubset(mand_alts_flat)
    ]

    mandatory_skills = sorted({alt for req in mandatory_reqs for alt in req.alternatives})
    preferred_skills = sorted({alt for req in preferred_reqs for alt in req.alternatives})
    all_skills = sorted(set(mandatory_skills) | set(preferred_skills))

    req_exp, max_exp = extract_experience_years(jd_text, is_job_description=True)
    edu_level, edu_label, _, edu_flex, req_edu_raw_status, _ = extract_education_details(jd_text)
    if edu_level is None:
        edu_label = "Not specified"

    req_edu_status = "unstated"
    if edu_level is not None:
        if req_edu_raw_status == "pursuing" or re.search(r"(?i)\b(pursuing|enrolled|student|intern)\b", jd_text):
            req_edu_status = "pursuing_or_completed"
        else:
            req_edu_status = "completed"

    return ParsedJobDescription(
        raw_text=jd_text,
        title=title,
        mandatory_skills=mandatory_skills,
        preferred_skills=preferred_skills,
        all_skills=all_skills,
        mandatory_requirements=mandatory_reqs,
        preferred_requirements=preferred_reqs,
        responsibilities=responsibilities,
        required_experience_years=req_exp,
        max_experience_years=max_exp,
        required_education_level=edu_level,
        required_education_label=edu_label,
        required_education_status=req_edu_status,
        education_flexible=edu_flex,
        word_count=len(clean_text(jd_text).split()),
    )


def parse_resume(resume_text: str, jd_extra_vocab: Optional[List[str]] = None) -> ParsedResume:
    """Parse a resume string into structured skills, experience, and education."""
    if not isinstance(resume_text, str) or not resume_text.strip():
        return ParsedResume(raw_text="")

    lines = [ln.strip() for ln in resume_text.splitlines() if ln.strip()]
    headline = " | ".join(lines[:2])[:140] if lines else ""

    known = extract_known_skills(resume_text)
    all_skills = extract_all_skills(resume_text, extra_vocab=jd_extra_vocab)
    exp_years, _ = extract_experience_years(resume_text, is_job_description=False)
    edu_level, edu_label, edu_field, _, edu_status, exp_grad_yr = extract_education_details(resume_text)

    return ParsedResume(
        raw_text=resume_text,
        skills=all_skills,
        known_skills=known,
        experience_years=exp_years,
        education_level=edu_level,
        education_label=edu_label,
        education_field=edu_field,
        education_status=edu_status,
        expected_graduation_year=exp_grad_yr,
        headline=headline,
        word_count=len(clean_text(resume_text).split()),
    )


def _single_skill_explicit_match(
    canon_req: str,
    resume_set: set,
    cleaned_resume: str,
    raw_resume: str,
) -> bool:
    """Check explicit presence of a canonical skill with strict negative guards."""
    # Strict negative guards: never assume REST API or Debugging without explicit text evidence
    if canon_req == "rest api":
        return bool(re.search(r"(?i)\b(?:rest(?:ful)?\s+apis?|rest\s+endpoints?|http\s+apis?|api\s+endpoints?)\b|\bREST\b", raw_resume))
    if canon_req == "debugging":
        return bool(re.search(r"(?i)\b(?:debug(?:ging|ged)?|troubleshoot(?:ing|ed)?|bug[\s\-]fix(?:ing|es)?|root\s+cause|pdb|gdb|devtools)\b", raw_resume))
    if canon_req == "data structures and algorithms":
        return (
            "data structures and algorithms" in resume_set
            or ("data structures" in resume_set and "algorithms" in resume_set)
            or bool(re.search(r"(?i)\bdata structures\s+(?:and|&)\s+algorithms\b|\bdsa\b", raw_resume))
        )

    if canon_req in resume_set:
        return True
    if len(canon_req) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(canon_req)}(?![a-z0-9])", cleaned_resume):
        return True
    return False


def _single_skill_contextual_evidence(
    canon_req: str,
    resume_set: set,
    raw_resume: str,
) -> Optional[str]:
    """Infer grounded contextual evidence when explicit keyword is absent.

    Preserves honest distinction between explicit skills and contextual/inferred
    evidence (e.g., MySQL -> SQL database familiarity, React/HTML/CSS -> frontend).
    Never infers REST API or Debugging without explicit evidence.
    """
    if canon_req in {"rest api", "debugging"}:
        return None

    sql_dbs = [db for db in ("mysql", "postgresql", "sqlite", "sql server", "mariadb", "oracle") if db in resume_set]
    if canon_req == "sql":
        if sql_dbs:
            return f"SQL database familiarity inferred from {', '.join(sql_dbs)} (explicit SQL querying/joins not separately stated)"
        return None

    if canon_req == "relational databases":
        if sql_dbs or "sql" in resume_set or "dbms" in resume_set:
            src = ", ".join(sql_dbs) if sql_dbs else ("dbms" if "dbms" in resume_set else "sql")
            return f"relational database familiarity inferred from {src}"
        return None

    if canon_req == "dbms":
        if sql_dbs or "mongodb" in resume_set or "sql" in resume_set:
            dbs = sql_dbs + (["mongodb"] if "mongodb" in resume_set else [])
            src = ", ".join(dbs) if dbs else "sql"
            return f"DBMS familiarity inferred from {src}"
        return None

    frontend_tools = [t for t in ("react", "next.js", "vue.js", "angular", "html", "css", "tailwind css", "javascript", "typescript") if t in resume_set]
    if canon_req == "frontend development":
        has_ui_context = bool(re.search(r"(?i)\b(ui|user interface|component|frontend|front-end|responsive|dashboard|webpage|web app)\b", raw_resume))
        if len(frontend_tools) >= 2 or (frontend_tools and has_ui_context):
            return f"frontend evidence inferred from {', '.join(frontend_tools[:4])}"
        return None

    backend_tools = [t for t in ("node.js", "express", "flask", "django", "fastapi", "spring boot", ".net") if t in resume_set]
    if canon_req == "backend development":
        has_server_context = bool(re.search(r"(?i)\b(server|route|endpoint|database|mysql|postgresql|mongodb|backend|back-end|service|web app)\b", raw_resume))
        if backend_tools and (has_server_context or len(backend_tools) >= 2):
            return f"backend evidence inferred from {', '.join(backend_tools[:4])}"
        return None

    if canon_req == "web development":
        web_tools = frontend_tools + [t for t in ("node.js", "express", "flask", "django", "fastapi") if t in resume_set]
        has_web_context = bool(re.search(r"(?i)\b(web\s+app(?:lication)?s?|web\s+dev|full[\s\-]?stack|website|http)\b", raw_resume))
        if len(set(web_tools)) >= 3 or (len(set(web_tools)) >= 2 and has_web_context):
            return f"web development inferred from {', '.join(sorted(set(web_tools))[:5])}"
        return None

    if canon_req == "git" and any(v in resume_set for v in ("github", "gitlab", "bitbucket")):
        return "version control inferred from GitHub/GitLab"

    return None


def assess_requirement_evidence(
    resume_text: str,
    resume_skills: List[str],
    req_items: List[RequirementItem],
) -> Dict:
    """Evaluate RequirementItems against resume, separating explicit, inferred, and missing."""
    resume_set = {canonicalize_skill(s) for s in resume_skills}
    cleaned_resume = clean_text(resume_text)

    matched_explicit: List[str] = []
    matched_inferred: List[Dict[str, str]] = []
    missing_items: List[str] = []
    matched_units = 0

    for item in req_items:
        explicit_hit: Optional[str] = None
        for alt in item.alternatives:
            canon_alt = canonicalize_skill(alt)
            if _single_skill_explicit_match(canon_alt, resume_set, cleaned_resume, resume_text):
                explicit_hit = canon_alt
                break

        if explicit_hit is not None:
            matched_units += 1
            if len(item.alternatives) > 1:
                matched_explicit.append(f"{item.label} (via {explicit_hit})")
            else:
                matched_explicit.append(item.label)
            continue

        inferred_hit: Optional[str] = None
        for alt in item.alternatives:
            canon_alt = canonicalize_skill(alt)
            ev = _single_skill_contextual_evidence(canon_alt, resume_set, resume_text)
            if ev:
                inferred_hit = ev
                break

        if inferred_hit is not None:
            matched_units += 1
            matched_inferred.append({"requirement": item.label, "evidence": inferred_hit})
        else:
            missing_items.append(item.label)

    return {
        "matched_explicit": sorted(set(matched_explicit)),
        "matched_inferred": matched_inferred,
        "missing_items": sorted(set(missing_items)),
        "matched_count": matched_units,
        "total_count": len(req_items),
    }


def find_skill_matches(
    resume_text: str,
    resume_skills: List[str],
    target_skills: List[str],
) -> Tuple[List[str], List[str]]:
    """Compare resume against target skills using canonical normalization + contextual evidence."""
    resume_set = {canonicalize_skill(s) for s in resume_skills}
    cleaned_resume = clean_text(resume_text)

    matched: List[str] = []
    missing: List[str] = []
    for req in target_skills:
        canon_req = canonicalize_skill(req)
        if _single_skill_explicit_match(canon_req, resume_set, cleaned_resume, resume_text):
            matched.append(req)
        elif _single_skill_contextual_evidence(canon_req, resume_set, resume_text) is not None:
            matched.append(req)
        else:
            missing.append(req)

    return sorted(set(matched)), sorted(set(missing))

