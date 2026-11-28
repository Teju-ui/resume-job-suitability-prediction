"""NLP preprocessing, skill normalization, and open-vocabulary term extraction.

This module handles text cleaning, NLTK tokenization, selective stopword
filtering (preserving requirement/negation cues), canonical skill mapping,
and open-vocabulary technical term extraction for unfamiliar skills.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Iterable, List, Set, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Check if NLTK resources are already installed locally; fall back gracefully
# without blocking on network downloads or repeated filesystem scans.
_NLTK_TOKENIZER_READY = False
_NLTK_STOPWORDS_READY = False
try:
    nltk.data.find("tokenizers/punkt_tab")
    _NLTK_TOKENIZER_READY = True
except LookupError:
    _NLTK_TOKENIZER_READY = False

try:
    nltk.data.find("corpora/stopwords")
    _NLTK_STOPWORDS_READY = True
except LookupError:
    _NLTK_STOPWORDS_READY = False

# Preserve negation and requirement polarity cues during stopword removal
_PRESERVED_WORDS = {
    "no",
    "not",
    "nor",
    "without",
    "must",
    "should",
    "required",
    "mandatory",
    "preferred",
    "plus",
    "bonus",
    "minimum",
    "at",
    "least",
}

_FALLBACK_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "of", "in", "on", "to",
    "for", "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "can", "may", "might", "this", "that", "these", "those", "i", "we", "you",
    "he", "she", "they", "it", "its", "their", "our", "your", "my", "such", "into",
    "about", "over", "after", "before", "between", "through", "during", "above",
    "below", "up", "down", "out", "off", "than", "too", "very", "just", "also",
    "more", "most", "other", "some", "any", "all", "each", "few", "both", "same",
}

if _NLTK_STOPWORDS_READY:
    try:
        _CACHED_STOPWORDS: Set[str] = set(stopwords.words("english")) - _PRESERVED_WORDS
    except LookupError:
        _CACHED_STOPWORDS = _FALLBACK_STOPWORDS - _PRESERVED_WORDS
else:
    _CACHED_STOPWORDS = _FALLBACK_STOPWORDS - _PRESERVED_WORDS


def get_stopwords() -> Set[str]:
    """Return English stopwords while preserving negation and requirement cues."""
    return _CACHED_STOPWORDS


# Canonical skill aliases -> standardized lowercase canonical skill name
SKILL_ALIASES = {
    "js": "javascript",
    "ecmascript": "javascript",
    "es6": "javascript",
    "javascript programming": "javascript",
    "ts": "typescript",
    "py": "python",
    "python3": "python",
    "python programming": "python",
    "python coding": "python",
    "core python": "python",
    "java programming": "java",
    "core java": "java",
    "golang": "go",
    "cplusplus": "c++",
    "cpp": "c++",
    "c++ programming": "c++",
    "csharp": "c#",
    "dotnet": ".net",
    "asp.net": ".net",
    "nodejs": "node.js",
    "node": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "nextjs": "next.js",
    "vuejs": "vue.js",
    "vue": "vue.js",
    "angularjs": "angular",
    "expressjs": "express",
    "express.js": "express",
    "k8s": "kubernetes",
    "tf": "tensorflow",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "mssql": "sql server",
    "tsql": "sql",
    "pl/sql": "sql",
    "sql fundamentals": "sql",
    "sql queries": "sql",
    "sql querying": "sql",
    "basic sql": "sql",
    "structured query language": "sql",
    "relational database": "relational databases",
    "relational databases": "relational databases",
    "rdbms": "relational databases",
    "dbms": "dbms",
    "database management system": "dbms",
    "database management systems": "dbms",
    "understanding of dbms": "dbms",
    "sdlc": "sdlc",
    "software development life cycle": "sdlc",
    "software development lifecycle": "sdlc",
    "mysql": "mysql",
    "git version control": "git",
    "version control": "git",
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "genai": "generative ai",
    "llm": "large language models",
    "llms": "large language models",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
    "continuous integration": "ci/cd",
    "continuous deployment": "ci/cd",
    "amazon web services": "aws",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "microsoft azure": "azure",
    "powerbi": "power bi",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "restful api": "rest api",
    "rest apis": "rest api",
    "restful apis": "rest api",
    "oop": "object-oriented programming",
    "oops": "object-oriented programming",
    "object oriented programming": "object-oriented programming",
    "object-oriented design": "object-oriented programming",
    "dsa": "data structures and algorithms",
    "data structures & algorithms": "data structures and algorithms",
    "data structures and algorithms": "data structures and algorithms",
    "frontend": "frontend development",
    "front-end": "frontend development",
    "front end": "frontend development",
    "frontend components": "frontend development",
    "front-end components": "frontend development",
    "frontend engineering": "frontend development",
    "backend": "backend development",
    "back-end": "backend development",
    "back end": "backend development",
    "building backend": "backend development",
    "backend services": "backend development",
    "backend engineering": "backend development",
    "web app development": "web development",
    "web applications": "web development",
    "full stack": "web development",
    "full-stack": "web development",
    "full-stack development": "web development",
    "troubleshooting": "debugging",
    "bug fixing": "debugging",
    "bug fix": "debugging",
    "tdd": "test-driven development",
    "bdd": "behavior-driven development",
    "iac": "infrastructure as code",
    "secops": "security operations",
    "siem": "siem",
    "soc": "security operations",
    "pm": "product management",
    "ui/ux": "ui/ux design",
    "ui design": "ui/ux design",
    "ux design": "ui/ux design",
    "pyspark": "spark",
    "apache spark": "spark",
    "apache kafka": "kafka",
    "apache airflow": "airflow",
    "hugging face": "huggingface",
    "transformers": "huggingface",
    "fast api": "fastapi",
    "bi": "business intelligence",
    "etl": "etl",
    "elt": "etl",
    "data visualization": "data visualization",
    "data viz": "data visualization",
}

# Curated multi-domain technical & non-technical skill taxonomy
KNOWN_SKILLS: Set[str] = {
    # Programming Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "sql", "r", "scala", "kotlin", "swift", "php", "ruby", "bash", "shell scripting",
    ".net",
    # Data Science, ML & AI
    "machine learning", "deep learning", "natural language processing",
    "computer vision", "scikit-learn", "tensorflow", "pytorch", "keras",
    "xgboost", "lightgbm", "pandas", "numpy", "scipy", "matplotlib", "seaborn",
    "plotly", "statistics", "a/b testing", "feature engineering", "mlops",
    "mlflow", "hugging face", "huggingface", "large language models", "generative ai",
    "data mining", "time series", "recommendation systems",
    # Data Engineering & Analytics
    "spark", "kafka", "airflow", "dbt", "snowflake", "bigquery", "redshift",
    "etl", "data warehousing", "data modeling", "tableau", "power bi", "looker",
    "excel", "data visualization", "business intelligence", "hadoop", "hive",
    # Web / Backend / Frontend
    "react", "next.js", "vue.js", "angular", "html", "css", "tailwind css",
    "node.js", "express", "django", "flask", "fastapi", "spring boot",
    "graphql", "rest api", "microservices", "grpc", "redis", "rabbitmq",
    "postgresql", "mysql", "mongodb", "elasticsearch", "dynamodb", "sqlite",
    "relational databases", "dbms", "sdlc", "cloud computing",
    "frontend development", "backend development", "web development", "debugging",
    # Cloud & DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible",
    "jenkins", "github actions", "gitlab ci", "ci/cd", "linux", "nginx",
    "prometheus", "grafana", "datadog", "infrastructure as code", "helm",
    # QA & Testing
    "selenium", "cypress", "playwright", "pytest", "junit", "postman",
    "jmeter", "test automation", "api testing", "performance testing",
    "test-driven development",
    # Security
    "penetration testing", "vulnerability assessment", "siem", "splunk",
    "owasp", "network security", "cloud security", "iam", "incident response",
    "threat modeling", "firewalls", "zero trust", "security operations",
    # Product & Soft / Non-Technical Skills
    "product management", "agile", "scrum", "kanban", "jira", "confluence",
    "roadmap planning", "user research", "stakeholder management",
    "project management", "communication", "leadership", "mentoring",
    "problem solving", "analytical thinking", "cross-functional collaboration",
    "teamwork", "time management", "critical thinking", "technical writing",
    "documentation", "attention to detail", "presentation skills",
    "git", "github", "gitlab", "bitbucket",
    "object-oriented programming", "system design",
    "data structures", "algorithms", "data structures and algorithms",
    "ui/ux design", "figma",
}

# Single-letter or short ambiguous tokens requiring strict matching rules
_STRICT_CASE_OR_CONTEXT_SKILLS = {"r", "go", "ai", "ml", "dl", "cv", "ui", "ux", "bi", "pm"}

# Generic HR/job-ad words to exclude from open-vocabulary unseen skill extraction
_BOILERPLATE_TERMS = {
    "experience", "years", "year", "work", "working", "team", "teams", "role",
    "job", "position", "candidate", "ability", "skills", "skill", "strong",
    "excellent", "good", "great", "proven", "hands-on", "knowledge",
    "understanding", "familiarity", "proficiency", "proficient", "required",
    "requirements", "mandatory", "preferred", "nice", "have", "bonus", "plus",
    "minimum", "bachelor", "bachelors", "master", "masters", "phd", "degree",
    "computer", "science", "engineering", "related", "field", "equivalent",
    "responsibilities", "qualifications", "company", "business", "solutions",
    "build", "building", "develop", "developing", "design", "designing",
    "maintain", "maintaining", "collaborate", "collaboration", "including",
    "using", "used", "across", "within", "multiple", "complex", "scalable",
    "production", "environment", "environments", "systems", "applications",
    "software", "data", "modern", "tools", "frameworks", "technologies",
    "best", "practices", "deliver", "delivery", "support", "looking", "seeking",
    "join", "fast-paced", "remote", "hybrid", "full-time", "salary", "benefits",
    "summary", "education", "projects", "certifications", "certification",
    "overview", "description", "about", "profile", "contact", "email", "phone",
    "senior", "junior", "mid", "mid-level", "staff", "principal", "lead",
    "engineer", "developer", "scientist", "analyst", "architect", "manager",
    "specialist", "consultant", "intern", "associate", "director", "resume",
    "curriculum", "vitae", "core", "technical", "professional", "history",
    "equivalent practical experience", "equivalent experience", "practical experience",
    "related field", "technical field", "organization", "employer", "location",
    "stipend", "duration", "responsibilities", "implement solutions",
    "technical documentation", "clean code", "solutions",
}

_ACTION_RESPONSIBILITY_VERBS = {
    "implement", "maintain", "assist", "collaborate", "support", "participate",
    "contribute", "prepare", "deliver", "create", "work", "learn", "follow",
    "understand", "demonstrate", "write", "review", "analyze", "manage",
    "coordinate", "ensure", "help", "build", "develop", "design", "test",
}


def clean_text(text: str) -> str:
    """Clean raw resume or job description text while preserving tech symbols.

    Preserves special technical tokens such as C++, C#, .NET, CI/CD, and Node.js
    before stripping extraneous punctuation.
    """
    if not isinstance(text, str):
        return ""

    text = text.replace("\x00", " ").replace("\u2022", " ").replace("•", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Protect special tech tokens before punctuation cleanup
    protected = text
    replacements = [
        (r"(?i)\bc\+\+", " __cplusplus__ "),
        (r"(?i)\bc#", " __csharp__ "),
        (r"(?i)(?<![a-z0-9])\.net\b", " __dotnet__ "),
        (r"(?i)\bci\s*/\s*cd\b", " __cicd__ "),
        (r"(?i)\bui\s*/\s*ux\b", " __uiux__ "),
        (r"(?i)\ba\s*/\s*b\s+testing\b", " __abtesting__ "),
        (r"(?i)\bnode\.js\b", " __nodejs__ "),
        (r"(?i)\bnext\.js\b", " __nextjs__ "),
        (r"(?i)\bvue\.js\b", " __vuejs__ "),
        (r"(?i)\bexpress\.js\b", " __expressjs__ "),
        (r"(?i)\breact\.js\b", " __reactjs__ "),
        (r"(?i)\bscikit-learn\b", " __scikitlearn__ "),
    ]
    for pattern, token in replacements:
        protected = re.sub(pattern, token, protected)

    protected = protected.lower()
    # Keep alphanumeric, spaces, hyphens, underscores, slashes, and dots inside words
    protected = re.sub(r"[^a-z0-9_\-\.\s/+]", " ", protected)
    protected = re.sub(r"\s+", " ", protected).strip()

    # Restore protected tokens to readable canonical forms
    restore_map = {
        "__cplusplus__": "c++",
        "__csharp__": "c#",
        "__dotnet__": ".net",
        "__cicd__": "ci/cd",
        "__uiux__": "ui/ux",
        "__abtesting__": "a/b testing",
        "__nodejs__": "node.js",
        "__nextjs__": "next.js",
        "__vuejs__": "vue.js",
        "__expressjs__": "express.js",
        "__reactjs__": "react.js",
        "__scikitlearn__": "scikit-learn",
    }
    for token, original in restore_map.items():
        protected = protected.replace(token, original)

    return protected


def tokenize_and_normalize(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize cleaned text using NLTK (or regex fallback) and filter stopwords."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    if _NLTK_TOKENIZER_READY:
        tokens = word_tokenize(cleaned)
    else:
        tokens = re.findall(r"[a-z0-9\+\#\.\-/]+", cleaned)

    sw = _CACHED_STOPWORDS if remove_stopwords else set()
    normalized: List[str] = []
    for tok in tokens:
        tok = tok.strip(".,;:!?()[]{}\"'")
        if not tok:
            continue
        if remove_stopwords and tok in sw:
            continue
        normalized.append(tok)
    return normalized


def preprocess_for_tfidf(text: str) -> str:
    """Produce normalized space-joined text suitable for TF-IDF vectorization."""
    tokens = tokenize_and_normalize(text, remove_stopwords=True)
    return " ".join(tokens)


def canonicalize_skill(skill: str) -> str:
    """Map a skill string or alias to its canonical lowercase representation."""
    s = re.sub(r"\s+", " ", str(skill).strip().lower())
    s = s.strip(".,;:()[]{}")
    return SKILL_ALIASES.get(s, s)


def _compile_term_pattern(term: str) -> Tuple[bool, re.Pattern]:
    """Compile boundary-aware regex once per term; returns (use_raw_text, pattern)."""
    if term == "r":
        return True, re.compile(r"(?<![A-Za-z0-9])R(?![A-Za-z0-9])|\br\s+(?:programming|language|studio)\b")
    if term == "go":
        return True, re.compile(r"(?<![A-Za-z0-9])(?:Go|Golang)(?![A-Za-z0-9])|\bgo\s+(?:programming|language|services|backend)\b")
    if term in {"c++", "c#", ".net", "ci/cd", "node.js", "next.js", "vue.js", "express.js", "react.js"}:
        return False, re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])")
    if term in _STRICT_CASE_OR_CONTEXT_SKILLS:
        return True, re.compile(rf"(?<![A-Za-z0-9]){re.escape(term.upper())}(?![A-Za-z0-9])")
    return False, re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])")


_COMPILED_ALIAS_PATTERNS = [
    (canonical, *_compile_term_pattern(alias))
    for alias, canonical in SKILL_ALIASES.items()
]
_COMPILED_KNOWN_PATTERNS = [
    (skill, *_compile_term_pattern(skill))
    for skill in KNOWN_SKILLS
]


def _match_term_in_text(raw_text: str, cleaned_text: str, term: str) -> bool:
    """Boundary-aware matching that handles ambiguous short tokens like 'R' and 'Go'."""
    use_raw, pattern = _compile_term_pattern(term)
    return bool(pattern.search(raw_text if use_raw else cleaned_text))


def extract_known_skills(text: str) -> List[str]:
    """Extract canonical skills from text using taxonomy + alias matching."""
    if not isinstance(text, str) or not text.strip():
        return []

    cleaned = clean_text(text)
    found: Set[str] = set()

    for canonical, use_raw, pat in _COMPILED_ALIAS_PATTERNS:
        if pat.search(text if use_raw else cleaned):
            found.add(canonical)

    for skill, use_raw, pat in _COMPILED_KNOWN_PATTERNS:
        if pat.search(text if use_raw else cleaned):
            found.add(skill)

    # Collapse redundant sub-phrases when composite skill is present
    if "data structures" in found and "algorithms" in found:
        found.add("data structures and algorithms")
    if "data structures and algorithms" in found:
        found.discard("data structures")
        found.discard("algorithms")

    return sorted(found)


def _strip_clause_wrappers(phrase: str) -> str:
    """Strip common HR prose wrappers from a requirement chunk without altering skill names."""
    p = re.sub(r"\s+", " ", phrase.strip().lower())
    wrapper_pattern = (
        r"^(?:and|or|with|using|in|on|for|including|strong|solid|good|sound|basic|"
        r"working|demonstrated|proven|hands-on|practical|understanding|knowledge|"
        r"expertise|familiarity|proficiency|proficient|experience|ability|building|"
        r"developing|creating|writing|designing|implementing|fundamentals|"
        r"concepts|skills|of|to)\s+"
    )
    for _ in range(5):
        new_p = re.sub(wrapper_pattern, "", p)
        if new_p == p:
            break
        p = new_p
    p = re.sub(r"\s+(?:skills|fundamentals|concepts|experience|tools)$", "", p)
    return p.strip(".-()[]{}: ")


def split_requirement_chunks(segment: str, split_or: bool = True) -> List[str]:
    """Split a requirement clause into clean skill/phrase chunks without breaking slash-skills."""
    seg_prot = re.sub(r"(?i)\ba/b\b", "a__slash__b", segment)
    seg_prot = re.sub(r"(?i)\bci/cd\b", "ci__slash__cd", seg_prot)
    seg_prot = re.sub(r"(?i)\bui/ux\b", "ui__slash__ux", seg_prot)
    seg_prot = re.sub(r"(?i)\bpl/sql\b", "pl__slash__sql", seg_prot)
    seg_prot = re.sub(r"(?i)\bdata structures\s+(?:and|&)\s+algorithms\b", "data structures __and__ algorithms", seg_prot)
    seg_prot = re.sub(r"(?i)\bidentity\s+and\s+access\s+management\b", "identity __and__ access management", seg_prot)

    raw_chunks = [c.replace("__slash__", "/") for c in re.split(r"[,;/|•·]", seg_prot)]
    expanded: List[str] = []
    split_pat = r"(?i)\s+(?:and|or|&|using|with)\s+" if split_or else r"(?i)\s+(?:and|&|using|with)\s+"
    for ch in raw_chunks:
        parts = re.split(split_pat, ch)
        for p in parts:
            restored = p.replace("__and__", "and").strip()
            if restored:
                expanded.append(restored)
    return expanded


def extract_open_vocab_skills(text: str) -> List[str]:
    """Extract candidate domain/technical terms beyond the fixed taxonomy.

    Captures unfamiliar or emerging tools/frameworks (e.g., ROS2, Biopython,
    OpenTofu, eBPF, LangGraph, Polars, C++20) while avoiding treating entire
    prose sentences or generic modifiers (e.g., 'ML tools') as skills.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    candidates: Set[str] = set()
    known_already = set(extract_known_skills(text))

    # 1. Alphanumeric versioned/tech tokens (e.g., ros2, c++20, k3s, web3, oauth2, s3)
    for m in re.findall(r"\b[a-zA-Z]{2,12}[0-9]{1,3}[a-zA-Z0-9]*\b", text):
        tok = canonicalize_skill(m)
        if tok not in _BOILERPLATE_TERMS and len(tok) >= 3:
            candidates.add(tok)

    # 2. CamelCase or mixed-case tech terms (skip company/intro/metadata lines)
    for ln in text.splitlines():
        ln_lower = ln.lower()
        if re.search(r"\b(company|organization|employer|about\s+us|who\s+we\s+are|location|stipend|duration|welcome\s+to|looking\s+for|seeking|join)\b", ln_lower):
            continue
        if re.match(r"^\s*(?:about|company)\b", ln_lower):
            continue
        for m in re.findall(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b", ln):
            # Skip CamelCase words preceded by "at " or "for " (e.g. "Intern at TechNova")
            if re.search(rf"(?i)\b(?:at|for|with|from|@)\s+{re.escape(m)}\b", ln):
                continue
            tok = canonicalize_skill(m)
            if tok not in _BOILERPLATE_TERMS and len(tok) >= 3:
                candidates.add(tok)

    # 3. Uppercase acronyms 2-8 chars (skip ALL-CAPS headers, company lines, and degree lines)
    non_header_text = "\n".join(
        ln for ln in text.splitlines()
        if not (len(ln.strip().split()) >= 2 and ln.strip().isupper())
        and not re.search(r"(?i)\b(company|organization|employer|about\s+us|location|pursuing|b\.?tech|b\.?e\.?\b|bachelor|master|degree)\b", ln)
    )
    skip_acronyms = {"us", "uk", "eu", "hr", "it", "id", "jd", "ci", "cd", "ui", "ux", "cs"}
    if "rest api" in known_already:
        skip_acronyms.add("rest")
    for m in re.findall(r"\b[A-Z]{2,8}\b", non_header_text):
        tok = canonicalize_skill(m)
        if tok not in _BOILERPLATE_TERMS and tok not in skip_acronyms:
            candidates.add(tok)

    # 4. Items inside explicit Skills / Requirements / Tools sections or comma-separated lists
    in_list_section = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            in_list_section = False
            continue
        if re.match(r"(?i)^(?:job\s*title|role|position|company|organization|employer|about(?:\s+us|\s+the\s+company)?|location|stipend|salary|duration)\s*[:\-]", stripped):
            in_list_section = False
            continue
        stripped_no_bullet = stripped.lstrip("-*•· ").strip()
        if re.search(r"(?i)\b\d{1,2}\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:relevant\s+|industry\s+)?experience\b", stripped_no_bullet):
            continue
        if re.search(r"(?i)\b(?:education|qualifications?|bachelor|master|ph\.?d|pursuing|b\.?tech|b\.?e\.?\b|m\.?tech|degree)\b", stripped_no_bullet):
            continue

        m_trig = re.search(
            r"(?i)\b(?:skills|core stack|stack|technologies|tools|requirements|mandatory requirements|preferred|nice to have|must have|proficient in|proficiency in|proficiency with|experience with|experience in|expertise in|knowledge of|familiarity with)\b\s*[:]?\s*(.*)$",
            stripped,
        )
        segment = ""
        if m_trig:
            in_list_section = True
            segment = stripped.split(":", 1)[1] if ":" in stripped else m_trig.group(1)
        elif in_list_section and (stripped.startswith(("-", "*", "•", "·")) or "|" in stripped or "," in stripped):
            segment = stripped_no_bullet
        else:
            in_list_section = False

        if segment.strip():
            for chunk in split_requirement_chunks(segment, split_or=True):
                phrase = _strip_clause_wrappers(chunk)
                if not phrase:
                    continue
                canon = canonicalize_skill(phrase)
                words = canon.split()
                is_known = canon in KNOWN_SKILLS or canon in SKILL_ALIASES.values()
                # Reject responsibility/action-verb phrases unless they map to a canonical skill
                if not is_known and words and words[0] in _ACTION_RESPONSIBILITY_VERBS:
                    continue
                if is_known or (1 <= len(words) <= 3 and 2 <= len(canon) <= 32):
                    if not all(w in _BOILERPLATE_TERMS or w in _FALLBACK_STOPWORDS for w in words):
                        if not re.search(r"\d+\s*\+?\s*years?", canon) and not re.search(r"\b(bachelor|master|phd|degree|physics|computer science|pursuing)\b", canon):
                            if not (words[-1] == "tools" and words[0] in {"ml", "ai", "data", "dev"}):
                                candidates.add(canon)

    cleaned_candidates = {
        c for c in candidates
        if c and not c.isdigit() and c not in _BOILERPLATE_TERMS and len(c) >= 2
    }
    return sorted(cleaned_candidates)


def _damerau_levenshtein_le1(a: str, b: str) -> bool:
    """Return True if strings a and b differ by at most 1 edit or adjacent transposition."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            return a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]
        return False
    # Length differs by 1 -> single insertion/deletion
    short, long_ = (a, b) if la < lb else (b, a)
    i = j = 0
    edits = 0
    while i < len(short) and j < len(long_):
        if short[i] == long_[j]:
            i += 1
            j += 1
        else:
            edits += 1
            if edits > 1:
                return False
            j += 1
    return True


def _fuzzy_token_match(target_norm: str, text_tokens: Set[str]) -> bool:
    """Match minor spelling variations (e.g., 'pytohn' -> 'python', 'javscript' -> 'javascript')."""
    if " " in target_norm or len(target_norm) < 6:
        return False
    first_char = target_norm[0]
    for tok in text_tokens:
        if len(tok) < 5 or tok[0] != first_char:
            continue
        if abs(len(tok) - len(target_norm)) > 2:
            continue
        if _damerau_levenshtein_le1(target_norm, tok) or SequenceMatcher(None, target_norm, tok).ratio() >= 0.85:
            return True
    return False


def extract_all_skills(text: str, extra_vocab: Iterable[str] | None = None) -> List[str]:
    """Combine known taxonomy skills, open-vocabulary terms, and optional extra vocab."""
    known = set(extract_known_skills(text))
    open_vocab = set(extract_open_vocab_skills(text))
    combined = known | open_vocab

    cleaned = clean_text(text)
    text_tokens = set(re.findall(r"[a-z0-9\+\#\.\-/]+", cleaned))

    # Fuzzy match canonical known skills >= 6 chars to handle spelling variations
    for skill in KNOWN_SKILLS:
        if skill not in combined and _fuzzy_token_match(skill, text_tokens):
            combined.add(skill)

    if extra_vocab:
        for term in extra_vocab:
            norm = canonicalize_skill(term)
            if not norm:
                continue
            if _match_term_in_text(text, cleaned, norm) or _fuzzy_token_match(norm, text_tokens):
                combined.add(norm)

    return sorted(combined)
