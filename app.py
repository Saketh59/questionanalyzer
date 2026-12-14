from flask import Flask, render_template, request, jsonify, Response, redirect, url_for, session
from werkzeug.utils import secure_filename
import json
from collections import Counter
import re
import os
import secrets
from datetime import datetime

# Load env variables from .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


# Persistence (SQLAlchemy)
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, text as sql_text
from sqlalchemy.orm import declarative_base, sessionmaker
import pandas as pd


def _fallback_sanitize_secret(text_val: str) -> str:
    return re.sub(r"AIza[0-9A-Za-z\-_]{20,}", "[REDACTED]", str(text_val or ""))


# LangChain Settings
USE_LANGCHAIN = os.environ.get("USE_LANGCHAIN", "true").lower() in ("1", "true", "yes")
if USE_LANGCHAIN:
    try:
        import langchain_analyzer
        from llm_provider import (
            ConfigurationError,
            LLMConfig,
            LLMProviderError,
            MissingAPIKeyError,
            ProviderAuthenticationError,
            ProviderRateLimitError,
            ProviderTimeoutError,
            get_provider_status,
            sanitize_secret_text,
        )
        print("LangChain module loaded successfully and enabled.")
    except Exception as e:
        print(f"Failed to import langchain_analyzer: {e}")
        USE_LANGCHAIN = False
        sanitize_secret_text = _fallback_sanitize_secret
else:
    sanitize_secret_text = _fallback_sanitize_secret


def _provider_error_status_code(exc: Exception) -> int:
    if isinstance(exc, (MissingAPIKeyError, ProviderAuthenticationError)):
        return 401
    if isinstance(exc, ConfigurationError):
        return 400
    if isinstance(exc, ProviderRateLimitError):
        return 429
    if isinstance(exc, ProviderTimeoutError):
        return 504
    return 502


def _maybe_hosted_provider_error_response(exc: Exception):
    """Returns an explicit HTTP error response when a hosted provider fails without fallback."""
    if not USE_LANGCHAIN or not isinstance(exc, LLMProviderError):
        return None
    try:
        cfg = LLMConfig.from_env()
        is_hosted = cfg.provider == "gemini"
    except Exception:
        is_hosted = os.environ.get("LLM_PROVIDER", "ollama").strip().lower() == "gemini"
    if not is_hosted:
        return None
    return (
        jsonify(
            {
                "error": sanitize_secret_text(str(exc)),
                "error_type": getattr(exc, "error_type", "provider_error"),
                "provider": getattr(exc, "provider", None) or "gemini",
            }
        ),
        _provider_error_status_code(exc),
    )


def init_pipelines():
    """Placeholder for ML pipeline initialization."""
    pass


IS_RENDER = os.environ.get("RENDER", "").strip().lower() in ("1", "true", "yes")
FLASK_DEBUG = os.environ.get("FLASK_DEBUG", "false").strip().lower() in ("1", "true", "yes")
MAX_UPLOAD_MB = max(1, int(os.environ.get("MAX_UPLOAD_MB", "10")))

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
ALLOWED_COMPARE_EXTENSIONS = {".pdf"}
ALLOWED_ANALYZE_FILE_EXTENSIONS = {".pdf"} | ALLOWED_IMAGE_EXTENSIONS
ALLOWED_RAG_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"} | ALLOWED_IMAGE_EXTENSIONS


def _sanitize_and_validate_upload(
    file_storage,
    allowed_extensions: set[str],
    default_name: str = "upload",
) -> tuple[str, str]:
    """Prevents path traversal and validates uploaded file extensions."""
    raw_name = (file_storage.filename or "").replace("\\", "/")
    base_name = os.path.basename(raw_name)
    safe_name = secure_filename(base_name)
    if not safe_name:
        raise ValueError(f"Invalid filename for {default_name}.")
    _, ext = os.path.splitext(safe_name.lower())
    if ext not in allowed_extensions:
        allowed_str = ", ".join(sorted(allowed_extensions))
        raise ValueError(f"Unsupported file type '{ext or 'none'}'. Allowed types: {allowed_str}.")
    return safe_name, ext


def _resolve_db_url() -> str:
    configured = os.environ.get("QA_DB_URL", "").strip()
    if configured:
        if configured.startswith("sqlite:///") and not configured.startswith("sqlite:///:memory:"):
            db_file = configured[len("sqlite:///"):]
            parent = os.path.dirname(db_file)
            if parent:
                os.makedirs(parent, exist_ok=True)
        return configured
    if IS_RENDER:
        os.makedirs("/tmp/qp_analyzer", exist_ok=True)
        return "sqlite:////tmp/qp_analyzer/qa.db"
    return "sqlite:///qa.db"


app = Flask(__name__, template_folder="templates", static_folder="static")
# Secret key for sessions (use environment variable in production)
_configured_secret = os.environ.get("SECRET_KEY", "").strip()
if _configured_secret:
    app.secret_key = _configured_secret
elif IS_RENDER:
    app.secret_key = secrets.token_hex(32)
else:
    app.secret_key = "dev-secret-key"

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

DB_URL = _resolve_db_url()
engine_kwargs = {"future": True}
if DB_URL.startswith("sqlite"):
    engine_kwargs["connect_args"] = {"check_same_thread": False}
engine = create_engine(DB_URL, **engine_kwargs)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
Base = declarative_base()


@app.errorhandler(413)
def handle_file_too_large(_err):
    return jsonify({"error": f"Uploaded file exceeds the maximum allowed size of {MAX_UPLOAD_MB} MB."}), 413


@app.errorhandler(500)
def handle_internal_server_error(_err):
    return jsonify({"error": "An internal server error occurred. Please try again."}), 500


@app.route("/health", methods=["GET"])
def health_check():
    """Lightweight health check endpoint for cloud orchestrators (Render)."""
    db_ok = True
    db = SessionLocal()
    try:
        db.execute(sql_text("SELECT 1"))
    except Exception:
        db_ok = False
    finally:
        db.close()

    payload = {
        "status": "ok" if db_ok else "degraded",
        "service": "qp-analyzer",
        "database": "ok" if db_ok else "error",
        "use_langchain": USE_LANGCHAIN,
        "persistence_mode": "ephemeral" if IS_RENDER else "local",
    }
    if USE_LANGCHAIN:
        status = get_provider_status()
        payload.update(
            {
                "llm_provider": status.get("configured_provider"),
                "embedding_provider": status.get("embedding_provider"),
                "config_valid": status.get("config_valid"),
            }
        )
    return jsonify(payload), (200 if db_ok else 503)


# ------------------------------ Subject Topic Config ------------------------------
_TOPIC_CONFIG = {}
_TOPIC_REGEX_CACHE = {}
def _load_topic_config():
    global _TOPIC_CONFIG, _TOPIC_REGEX_CACHE
    if _TOPIC_CONFIG:
        return
    try:
        base = os.path.join(app.static_folder, 'data')
        path = os.path.join(base, 'topics.json')
        with open(path, 'r', encoding='utf-8') as f:
            _TOPIC_CONFIG = json.load(f)
    except Exception:
        _TOPIC_CONFIG = {}
    _TOPIC_REGEX_CACHE = {}

def _topic_for_subject(q: str, subject: str) -> str:
    _load_topic_config()
    low = (q or '').lower()
    conf = _TOPIC_CONFIG.get(subject) or {}
    # compile and cache regex
    if subject not in _TOPIC_REGEX_CACHE:
        import re as _re
        _TOPIC_REGEX_CACHE[subject] = { name: _re.compile(pattern) for name, pattern in conf.items() }
    for name, rgx in _TOPIC_REGEX_CACHE.get(subject, {}).items():
        try:
            if rgx.search(low):
                return name
        except Exception:
            continue
    return 'Other'

class AnalysisRecord(Base):
    __tablename__ = "analysis_records"
    id = Column(Integer, primary_key=True)
    text = Column(Text, nullable=False)
    difficulty = Column(String(16), nullable=False)
    bloom = Column(String(16), nullable=False)
    readability = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class GenerationRecord(Base):
    __tablename__ = "generation_records"
    id = Column(Integer, primary_key=True)
    paragraph = Column(Text, nullable=False)
    text = Column(Text, nullable=False)
    difficulty = Column(String(16), nullable=False)
    bloom = Column(String(16), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class TeacherPreference(Base):
    __tablename__ = "teacher_preferences"
    id = Column(Integer, primary_key=True)
    user_email = Column(String(128), unique=True, nullable=False)
    difficulty = Column(String(32), default="any")
    bloom = Column(String(32), default="any")
    pattern = Column(Text, nullable=True)
    marks_distribution = Column(Text, nullable=True)
    question_types = Column(Text, nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class AgentStateRecord(Base):
    __tablename__ = "agent_state_records"
    id = Column(String(64), primary_key=True)
    state_data = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    id = Column(Integer, primary_key=True)
    user_email = Column(String(128), nullable=False)
    role = Column(String(16), nullable=False)  # "user" or "assistant"
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


Base.metadata.create_all(engine)


# -------------------- Heuristics (fallbacks if ML not available) --------------------

def classify_bloom_heuristic(text: str) -> str:
    low = text.lower()
    recall = [
        'define', 'list', 'name', 'recall', 'identify', 'state', 'what is', 'who is', 'when did'
    ]
    apply = [
        'apply', 'use', 'calculate', 'demonstrate', 'solve', 'show how', 'compute', 'implement'
    ]
    analyze = [
        'analyze', 'compare', 'contrast', 'differentiate', 'derive', 'prove', 'evaluate', 'assess', 'justify', 'why', 'how'
    ]
    if any(w in low for w in analyze):
        return 'Analyze'
    if any(w in low for w in apply):
        return 'Apply'
    if any(w in low for w in recall):
        return 'Recall'
    if len(low) > 120:
        return 'Apply'
    return 'Recall'


def predict_difficulty_heuristic(text: str) -> str:
    t = text.lower()
    score = 0
    if len(text) > 160:
        score += 2
    elif len(text) > 90:
        score += 1
    if re.search(r"prove|derive|theorem|optimize|analyze|complexity|integral|differential|regression", t):
        score += 2
    if re.search(r"calculate|apply|design|implement|constraint|approximate|justify", t):
        score += 1
    if re.search(r"list|define|name|identify|choose|select", t):
        score -= 1
    if score >= 3:
        return 'Hard'
    if score >= 1:
        return 'Medium'
    return 'Easy'


def _estimate_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    vowels = "aeiouy"
    count = 0
    prev_is_vowel = False
    for ch in w:
        is_vowel = ch in vowels
        if is_vowel and not prev_is_vowel:
            count += 1
        prev_is_vowel = is_vowel
    if w.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def readability_score(text: str) -> int:
    # Flesch Reading Ease score
    sentences = max(1, len([s for s in re.split(r"[.!?]+", text) if s.strip()]))
    words_list = [w for w in re.findall(r"[A-Za-z']+", text)]
    words = max(1, len(words_list))
    syllables = sum(_estimate_syllables(w) for w in words_list) or 1
    asl = words / sentences  # average sentence length
    asw = syllables / words  # average syllables per word
    score = 206.835 - 1.015 * asl - 84.6 * asw
    # Normalize to 0-100 for UI consistency
    score = max(0, min(100, round(score)))
    return score


def simple_sentence_split(paragraph: str):
    parts = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    return [p.strip() for p in parts if p.strip()]


def make_question_from_sentence_heuristic(sent: str, preferred_bloom: str | None = None) -> str:
    topic = sent
    verbs = {
        'Recall': ['Define', 'List', 'Identify', 'State', 'Name', 'Describe'],
        'Apply': ['Apply', 'Use', 'Calculate', 'Demonstrate', 'Solve', 'Compute'],
        'Analyze': ['Analyze', 'Compare', 'Contrast', 'Evaluate', 'Justify', 'Assess', 'Derive']
    }
    if preferred_bloom and preferred_bloom in verbs:
        pool = verbs[preferred_bloom]
    else:
        pool = verbs['Recall'] + verbs['Apply'] + verbs['Analyze']
    verb = pool[len(sent) % len(pool)] if pool else 'Describe'
    topic_words = ' '.join(topic.split()[:8])
    return f"{verb} a concept related to {topic_words}."


# ------------------------------ Feedback Suggestions ------------------------------
def _feedback_heuristic(q: str, difficulty: str, bloom: str, readability: int) -> list[str]:
    suggestions: list[str] = []
    low = q.lower()
    # 1) Push towards analysis vs fact recall
    if bloom == 'Recall' or re.search(r"\b(define|list|name|what is|who|when)\b", low):
        suggestions.append(
            "Reframe the prompt to require reasoning or comparison. For example: 'Analyze', 'Compare', 'Evaluate', or 'Justify' instead of purely recalling facts."
        )
    # 2) Reduce ambiguity
    if re.search(r"\b(it|they|this|that|those|these)\b", low) and not re.search(r"\b(\w+)\s+(it|they|this|that|those|these)\b", low):
        suggestions.append(
            "Replace vague pronouns like 'it/they/this' with specific nouns to reduce ambiguity."
        )
    if len(q) > 180:
        suggestions.append("Split long sentences into shorter, clearer parts to avoid confusion.")
    # 3) Improve clarity/readability
    if readability < 50:
        suggestions.append("Simplify complex wording; aim for shorter sentences and common vocabulary.")
    if not q.strip().endswith('?') and len(q.split()) > 3:
        suggestions.append("End the prompt as a clear question and specify what is expected in the answer.")
    # 4) Align with outcomes / higher-order skills
    if bloom != 'Analyze':
        suggestions.append(
            "Align with higher-order outcomes: ask learners to interpret data, compare alternatives, justify choices, or critique assumptions."
        )
    if difficulty == 'Easy':
        suggestions.append("Increase challenge: add realistic constraints, multiple steps, or require explanation of reasoning.")
    return suggestions[:4] or ["Good question. Consider minor refinements for clarity and alignment with outcomes."]


def generate_feedback_suggestions(q: str, difficulty: str, bloom: str, readability: int) -> list[str]:
    return _feedback_heuristic(q, difficulty, bloom, readability)



# ------------------------------ Optional file OCR/Parsing ------------------------------
_easyocr_reader = None  # lazy cache




# ----------------------------------- Routes -----------------------------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/home")
def home():
    return render_template("home.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        # For now, accept any credentials and redirect to /home
        session["user"] = request.form.get("email", "user")
        return redirect(url_for("home"))
    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    # Redirect base dashboard to Agent section
    return redirect(url_for("dashboard_agent"))

@app.route("/dashboard/analyze")
def dashboard_analyze():
    # Redirect consolidated page to Agent section
    return redirect(url_for("dashboard_agent"))

@app.route("/dashboard/generate")
def dashboard_generate():
    # Redirect consolidated page to Agent section
    return redirect(url_for("dashboard_agent"))

@app.route("/dashboard/compare")
def dashboard_compare():
    return render_template("dashboard_compare.html")

@app.route("/dashboard/rag")
def dashboard_rag():
    # Redirect consolidated page to Agent section
    return redirect(url_for("dashboard_agent"))

@app.route("/dashboard/agent")
def dashboard_agent():
    return render_template("dashboard_agent.html")


@app.route("/logout")
def logout():
    try:
        session.clear()
    except Exception:
        pass
    return redirect(url_for("login"))
# ------------------------------------ APIs ------------------------------------

def analyze_text_shared(q: str, use_ml: bool = False) -> dict:
    """Shared analyzer for a single question text."""
    difficulty = predict_difficulty_heuristic(q)
    bloom = classify_bloom_heuristic(q)
    feedback = generate_feedback_suggestions(q, difficulty, bloom, readability_score(q))
    return {
        "text": q,
        "difficulty": difficulty,
        "bloom": bloom,
        "readability": readability_score(q),
        "feedback": feedback,
    }



def _extract_questions_from_text(text: str) -> list[str]:
    lines = [ln.strip() for ln in re.split(r"\r?\n+", text) if ln.strip()]
    candidates: list[str] = []
    for ln in lines:
        if ln.endswith("?"):
            candidates.append(ln)
        elif len(ln) > 40:
            candidates.append(ln)
    return candidates


def _topic_bucket(q: str) -> str:
    low = q.lower()
    buckets = [
        ("algebra", r"algebra|equation|polynomial|matrix|vector"),
        ("geometry", r"geometry|triangle|circle|angle|area|perimeter|coordinate"),
        ("calculus", r"derivative|integral|limit|differential|gradient|series|calculus"),
        ("probability", r"probability|random|distribution|bayes|likelihood|event|odds"),
        ("statistics", r"mean|median|variance|regression|correlation|anova|statistic"),
        ("algorithms", r"algorithm|complexity|sort|search|graph|tree|dynamic programming|greedy"),
        ("programming", r"code|program|python|java|loop|function|class|object"),
        ("database", r"database|sql|query|table|schema|transaction|index|normalization"),
        ("networking", r"network|protocol|tcp|udp|ip|latency|throughput|packet"),
        ("physics", r"force|energy|velocity|acceleration|electric|magnetic|wave|optics"),
        ("chemistry", r"atom|molecule|reaction|bond|acid|base|organic|inorganic"),
        ("biology", r"cell|dna|genetic|enzyme|ecosystem|organism|physiology"),
    ]
    for name, pat in buckets:
        if re.search(pat, low):
            return name.title()
    return "Other"


def _similarity_counts(questions_by_paper: list[list[str]]) -> dict:
    # Flatten all questions with (paper_index, text)
    all_q = []
    for i, qs in enumerate(questions_by_paper):
        for q in qs:
            all_q.append((i, q))

    # Identical
    normalized = [re.sub(r"\s+", " ", q.strip().lower()) for _, q in all_q]
    seen = {}
    identical = 0
    for n in normalized:
        seen[n] = seen.get(n, 0) + 1
    for c in seen.values():
        if c > 1:
            identical += c - 1

    # Similar (TF-IDF cosine if available, else Jaccard)
    similar = 0
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
        from sklearn.metrics.pairwise import cosine_similarity  # type: ignore
        vec = TfidfVectorizer(stop_words='english')
        X = vec.fit_transform(normalized)
        sim = cosine_similarity(X)
        # Count cross-paper pairs above threshold
        threshold = 0.75
        n = len(all_q)
        for i in range(n):
            for j in range(i+1, n):
                if all_q[i][0] != all_q[j][0] and sim[i, j] >= threshold and normalized[i] != normalized[j]:
                    similar += 1
    except Exception:
        # Fallback Jaccard on tokens
        def jacc(a: str, b: str) -> float:
            sa = set(re.findall(r"[a-z0-9]+", a))
            sb = set(re.findall(r"[a-z0-9]+", b))
            if not sa or not sb:
                return 0.0
            return len(sa & sb) / max(1, len(sa | sb))
        n = len(all_q)
        for i in range(n):
            for j in range(i+1, n):
                if all_q[i][0] != all_q[j][0] and jacc(normalized[i], normalized[j]) >= 0.5 and normalized[i] != normalized[j]:
                    similar += 1
    return {"identical": int(identical), "similar": int(similar)}


@app.route("/api/compare_papers", methods=["POST"])
def api_compare_papers():
    files = request.files.getlist('files')
    subject = request.form.get('subject') or ''
    if not files or len(files) < 2:
        return jsonify({"error": "Upload at least two PDF files using form field 'files'."}), 400

    papers = []
    questions_by_paper: list[list[str]] = []
    paper_names: list[str] = []
    for f in files:
        try:
            name, _ = _sanitize_and_validate_upload(f, ALLOWED_COMPARE_EXTENSIONS, default_name="paper.pdf")
            text = _extract_text_from_pdf(f.stream)
        except Exception as e:
            return jsonify({"error": sanitize_secret_text(f"Failed to read uploaded PDF: {e}")}), 400
        qs = _extract_questions_from_text(text)
        questions_by_paper.append(qs)
        paper_names.append(name)

        # Difficulty counts per paper
        diffs = {"Easy": 0, "Medium": 0, "Hard": 0}
        topics: dict[str, int] = {}
        for q in qs:
            d = predict_difficulty_heuristic(q)
            diffs[d] = diffs.get(d, 0) + 1
            # Subject-specific topic classification if configured
            if subject and subject in (_TOPIC_CONFIG or {}):
                t = _topic_for_subject(q, subject)
            else:
                t = _topic_bucket(q)
            topics[t] = topics.get(t, 0) + 1
        # compute top topics for this paper (top 5)
        _top_topics_list = sorted(topics.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        papers.append({
            "name": name,
            "count": len(qs),
            "difficulty": diffs,
            "topics": topics,
            "top_topics": [{"topic": k, "count": int(v)} for k, v in _top_topics_list],
        })

    # Overall verdict: which paper is harder (based on Hard weight 2, Medium 1, Easy 0)
    def hard_score(dmap: dict) -> float:
        return 2*dmap.get("Hard", 0) + 1*dmap.get("Medium", 0)
    hardest_idx = None
    best = -1
    for i, p in enumerate(papers):
        score = hard_score(p["difficulty"]) / max(1, p["count"])
        if score > best:
            best = score
            hardest_idx = i
    verdict = ""
    if hardest_idx is not None:
        names = [p["name"] for p in papers]
        verdict = f"{names[hardest_idx]} appears harder overall based on difficulty distribution."

    overlap = _similarity_counts(questions_by_paper)

    # Most repeated (identical) questions across papers
    norm_to_info: dict[str, dict] = {}
    for pi, qs in enumerate(questions_by_paper):
        for q in qs:
            norm = re.sub(r"\s+", " ", q.strip().lower())
            if norm not in norm_to_info:
                norm_to_info[norm] = {"text": q, "count": 0, "papers": set()}
            norm_to_info[norm]["count"] += 1
            norm_to_info[norm]["papers"].add(paper_names[pi])
    repeated = [
        {"text": v["text"], "count": v["count"], "papers": sorted(list(v["papers"]))}
        for v in norm_to_info.values() if v["count"] > 1
    ]
    repeated.sort(key=lambda x: (-x["count"], x["text"]))
    repeated = repeated[:10]

    # Overall important topics (top by frequency across all papers)
    all_topics: dict[str, int] = {}
    for p in papers:
        for k, v in p["topics"].items():
            all_topics[k] = all_topics.get(k, 0) + int(v)
    top_topics = sorted([{ "topic": k, "count": int(v) } for k, v in all_topics.items()], key=lambda x: (-x["count"], x["topic"]))[:10]

    # Build a short recommendation text
    rec_names = ", ".join([t["topic"] for t in top_topics[:5]]) if top_topics else ""
    if rec_names:
        if subject:
            recommendation_text = f"Key {subject} topics across papers: {rec_names}."
        else:
            recommendation_text = f"Key topics across papers: {rec_names}."
    else:
        recommendation_text = ""

    return jsonify({
        "papers": papers,
        "verdict": verdict,
        "overlap": overlap,
        "repeated_questions": repeated,
        "top_topics": top_topics,
        "subject": subject,
        "recommendation_text": recommendation_text,
    })

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(silent=True) or {}
    question = data.get("question")
    questions = data.get("questions")

    if USE_LANGCHAIN:
        try:
            if question:
                result = langchain_analyzer.analyze_question_langchain(question)
                return jsonify(result)
            elif questions and isinstance(questions, list):
                valid_qs = [q for q in questions if isinstance(q, str) and q.strip()]
                results = langchain_analyzer.analyze_questions_batch_langchain(valid_qs)
                diff_counts = Counter(r["difficulty"] for r in results)
                bloom_counts = Counter(r["bloom"] for r in results)
                return jsonify({
                    "results": results,
                    "summary": {
                        "difficulty": diff_counts,
                        "bloom": bloom_counts,
                    }
                })
        except Exception as e:
            hosted_err = _maybe_hosted_provider_error_response(e)
            if hosted_err is not None:
                return hosted_err
            print(f"LangChain analysis failed, falling back to heuristic: {e}")
            pass

    use_ml = os.environ.get("USE_ML", "false").lower() in ("1", "true", "yes")
    if use_ml:
        init_pipelines()

    if question:
        result = analyze_text_shared(question, use_ml)
        return jsonify(result)
    elif questions and isinstance(questions, list):
        results = [analyze_text_shared(q, use_ml) for q in questions if isinstance(q, str) and q.strip()]
        diff_counts = Counter(r["difficulty"] for r in results)
        bloom_counts = Counter(r["bloom"] for r in results)
        return jsonify({
            "results": results,
            "summary": {
                "difficulty": diff_counts,
                "bloom": bloom_counts,
            }
        })
    else:
        return jsonify({"error": "Provide 'question' or 'questions' in JSON"}), 400



def _extract_text_from_pdf(file_storage) -> str:
    try:
        import PyPDF2
    except Exception:
        raise RuntimeError("PyPDF2 not installed; cannot parse PDFs. Add PyPDF2 to requirements and reinstall.")
    reader = PyPDF2.PdfReader(file_storage)
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join([t.strip() for t in texts if t and t.strip()])


def _extract_text_from_docx(file_storage) -> str:
    """Extracts text from a .docx file without external dependencies by parsing xml."""
    try:
        import zipfile
        import xml.etree.ElementTree as ET
        with zipfile.ZipFile(file_storage) as docx:
            xml_content = docx.read('word/document.xml')
            root = ET.fromstring(xml_content)
            # Find all text elements (tag usually ends with }t)
            texts = []
            for child in root.iter():
                if child.tag.endswith('}t'):
                    texts.append(child.text or "")
            return "\n".join(texts)
    except Exception as e:
        raise RuntimeError(f"Failed to read Word document: {e}")


def _extract_text_from_image(file_storage) -> str:
    """Extract text from an uploaded image using Tesseract or EasyOCR fallback.

    Priority:
    - If USE_EASYOCR=true or Tesseract not available, try EasyOCR.
    - Else use Tesseract (pytesseract).
    """
    global _easyocr_reader
    use_easy = os.environ.get("USE_EASYOCR", "false").lower() in ("1", "true", "yes")
    
    try:
        from PIL import Image
        _PIL_AVAILABLE = True
    except Exception:
        _PIL_AVAILABLE = False
        
    if not _PIL_AVAILABLE:
        raise RuntimeError("Pillow is required to read images. Install Pillow and retry.")

    try:
        import pytesseract
        _TESSERACT_AVAILABLE = True
    except Exception:
        _TESSERACT_AVAILABLE = False

    try:
        import easyocr
        _EASYOCR_AVAILABLE = True
    except Exception:
        _EASYOCR_AVAILABLE = False

    # Always load via PIL to standardize input, then route to engine
    img = Image.open(file_storage).convert("RGB")

    # Check if Tesseract binary is actually available when not explicitly using EasyOCR
    if not use_easy and _TESSERACT_AVAILABLE:
        try:
            # This will raise if tesseract binary is not on PATH
            _ = pytesseract.get_tesseract_version()  # type: ignore
        except Exception:
            use_easy = True

    # Prefer EasyOCR if requested or if Tesseract is missing/not runnable
    if use_easy or not _TESSERACT_AVAILABLE:
        if not _EASYOCR_AVAILABLE:
            raise RuntimeError("EasyOCR not installed. Run 'pip install easyocr opencv-python-headless'.")
        if _easyocr_reader is None:
            langs = os.environ.get("EASYOCR_LANGS", "en").split(",")
            try:
                _easyocr_reader = easyocr.Reader(langs, gpu=False)  # type: ignore
            except Exception as e:
                raise RuntimeError(f"Failed to initialize EasyOCR: {e}")
        try:
            import numpy as np  # local import to avoid hard dep if unused
        except Exception:
            raise RuntimeError("NumPy missing. Install numpy to use EasyOCR.")
        arr = np.array(img)
        try:
            # detail=0 returns only strings; paragraph groups lines
            result = _easyocr_reader.readtext(arr, detail=0, paragraph=True)  # type: ignore
        except Exception as e:
            raise RuntimeError(f"EasyOCR failed: {e}")
        text = "\n".join([s.strip() for s in (result or []) if str(s).strip()])
        return text

    # Default: Tesseract path
    if not _TESSERACT_AVAILABLE:
        raise RuntimeError("pytesseract not installed. Either install Tesseract+pytesseract or set USE_EASYOCR=true and install EasyOCR.")
    tcmd = os.environ.get("TESSERACT_CMD")
    if tcmd:
        try:
            pytesseract.pytesseract.tesseract_cmd = tcmd  # type: ignore
        except Exception:
            pass
    # Try Tesseract; if it fails at runtime, fall back to EasyOCR if possible
    try:
        text = pytesseract.image_to_string(img)
        return text or ""
    except Exception as e:
        if _EASYOCR_AVAILABLE:
            # Fallback path
            try:
                import numpy as np
            except Exception:
                raise RuntimeError(f"Tesseract failed ({e}) and NumPy missing for EasyOCR fallback. Install numpy.")
            if _easyocr_reader is None:
                langs = os.environ.get("EASYOCR_LANGS", "en").split(",")
                try:
                    _easyocr_reader = easyocr.Reader(langs, gpu=False)  # type: ignore
                except Exception as ie:
                    raise RuntimeError(f"Tesseract failed ({e}) and EasyOCR init failed: {ie}")
            try:
                arr = np.array(img)
                result = _easyocr_reader.readtext(arr, detail=0, paragraph=True)  # type: ignore
                return "\n".join([s.strip() for s in (result or []) if str(s).strip()])
            except Exception as re2:
                raise RuntimeError(f"Both Tesseract and EasyOCR failed: {re2}")
        raise RuntimeError(f"Tesseract OCR failed: {e}")


@app.route("/api/analyze_file", methods=["POST"])
def api_analyze_file():
    """Accepts an uploaded PDF or image, extracts text, and analyzes questions.

    Returns a structure similar to /api/analyze with multiple results and summary.
    """
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file provided. Use form field 'file'."}), 400

    try:
        safe_name, ext = _sanitize_and_validate_upload(
            f, ALLOWED_ANALYZE_FILE_EXTENSIONS, default_name="document"
        )
        if ext == ".pdf":
            text = _extract_text_from_pdf(f.stream)
        else:
            text = _extract_text_from_image(f.stream)
    except Exception as e:
        return jsonify({"error": sanitize_secret_text(f"Failed to extract text: {e}")}), 400

    # Split extracted text into candidate questions (simple heuristic)
    # Split by newlines and ask-lines that end with '?' or are reasonably long statements.
    lines = [ln.strip() for ln in re.split(r"\r?\n+", text) if ln.strip()]
    candidates: list[str] = []
    for ln in lines:
        if ln.endswith("?"):
            candidates.append(ln)
        elif len(ln) > 40:  # likely a prompt sentence
            candidates.append(ln)

    if not candidates:
        return jsonify({"results": [], "summary": {"difficulty": {}, "bloom": {}}, "note": "No candidate questions detected in file."})

    if USE_LANGCHAIN:
        try:
            results = langchain_analyzer.analyze_questions_batch_langchain(candidates)
            diff_counts = Counter(r["difficulty"] for r in results)
            bloom_counts = Counter(r["bloom"] for r in results)
            return jsonify({
                "results": results,
                "summary": {
                    "difficulty": diff_counts,
                    "bloom": bloom_counts,
                }
            })
        except Exception as e:
            hosted_err = _maybe_hosted_provider_error_response(e)
            if hosted_err is not None:
                return hosted_err
            print(f"LangChain file analysis failed, falling back to heuristic: {e}")
            pass

    use_ml = os.environ.get("USE_ML", "false").lower() in ("1", "true", "yes")
    if use_ml:
        init_pipelines()

    results = [analyze_text_shared(q, use_ml) for q in candidates]
    diff_counts = Counter(r["difficulty"] for r in results)
    bloom_counts = Counter(r["bloom"] for r in results)
    return jsonify({
        "results": results,
        "summary": {
            "difficulty": diff_counts,
            "bloom": bloom_counts,
        }
    })



@app.route("/api/generate", methods=["POST"])
def api_generate():
    data = request.get_json(silent=True) or {}
    paragraph = data.get("paragraph", "").strip()
    count = int(data.get("count", 5))
    preferred_difficulty = data.get("difficulty", "any")
    preferred_bloom = data.get("bloom", "any")

    if not paragraph:
        return jsonify({"error": "Provide 'paragraph' in JSON"}), 400

    if USE_LANGCHAIN:
        try:
            result = langchain_analyzer.generate_questions_langchain(
                paragraph, count, preferred_difficulty, preferred_bloom
            )
            return jsonify(result)
        except Exception as e:
            hosted_err = _maybe_hosted_provider_error_response(e)
            if hosted_err is not None:
                return hosted_err
            print(f"LangChain generate failed, falling back to heuristic: {e}")
            pass

    sentences = simple_sentence_split(paragraph) or [paragraph]
    questions = []
    for i in range(max(count, 1)):
        s = sentences[i % len(sentences)]
        qbloom = None if preferred_bloom == 'any' else preferred_bloom
        q = make_question_from_sentence_heuristic(s, qbloom)

        qdiff = predict_difficulty_heuristic(q) if preferred_difficulty == 'any' else preferred_difficulty
        qb = classify_bloom_heuristic(q) if preferred_bloom == 'any' else preferred_bloom
        questions.append({
            "text": q,
            "difficulty": qdiff,
            "bloom": qb,
        })

    diff_counts = Counter(q["difficulty"] for q in questions)
    bloom_counts = Counter(q["bloom"] for q in questions)

    return jsonify({
        "questions": questions,
        "summary": {
            "difficulty": diff_counts,
            "bloom": bloom_counts,
        }
    })



def _make_mcq_from_sentence(sent: str) -> dict:
    stem = make_question_from_sentence_heuristic(sent)
    # Very simple distractor creation by slicing words
    words = [w for w in re.findall(r"[A-Za-z]+", sent)][:4] or ["concept", "topic", "subject", "idea"]
    options = list({
        f"About {words[0] if words else 'concept'}",
        f"On {words[1] if len(words)>1 else 'topic'}",
        f"Regarding {words[2] if len(words)>2 else 'subject'}",
        f"Concerning {words[3] if len(words)>3 else 'idea'}",
    })
    correct_index = 0
    return {"question": stem.rstrip('.').rstrip('?') + '?', "options": options, "answer": options[correct_index]}


def _make_fill_blank_from_sentence(sent: str) -> dict:
    tokens = sent.split()
    if len(tokens) > 6:
        blank_index = len(tokens)//2
        answer = tokens[blank_index].strip(',.;:')
        tokens[blank_index] = '____'
        text = ' '.join(tokens)
    else:
        answer = tokens[-1].strip(',.;:') if tokens else '____'
        text = (sent + ' ____') if tokens else '____'
    return {"text": text, "answer": answer}


def _make_true_false_from_sentence(sent: str) -> dict:
    # Naive: flag as True, and make a negated variant for False elsewhere if needed
    statement = sent.rstrip('.').rstrip('?') + '.'
    return {"statement": statement, "answer": True}


def _make_short_answer_from_sentence(sent: str) -> dict:
    q = make_question_from_sentence_heuristic(sent)
    return {"question": q, "answer_hint": "One or two sentences."}


def _make_case_study_from_sentence(sent: str) -> dict:
    case_text = f"Case: {sent}"
    questions = [
        make_question_from_sentence_heuristic(sent, "Analyze"),
        make_question_from_sentence_heuristic(sent, "Apply"),
    ]
    return {"case": case_text, "questions": questions}


@app.route("/api/generate_formats", methods=["POST"])
def api_generate_formats():
    data = request.get_json(silent=True) or {}
    paragraph = data.get("paragraph", "").strip()
    count = int(data.get("count", 5))
    formats = data.get("formats")  # optional list of strings
    if not paragraph:
        return jsonify({"error": "Provide 'paragraph' in JSON"}), 400

    selected = [f for f in (formats or ["MCQs","FillInTheBlanks","TrueFalse","ShortAnswer","CaseStudy"]) if isinstance(f, str)]

    if USE_LANGCHAIN:
        try:
            result = langchain_analyzer.generate_formats_langchain(paragraph, count, selected)
            return jsonify(result)
        except Exception as e:
            hosted_err = _maybe_hosted_provider_error_response(e)
            if hosted_err is not None:
                return hosted_err
            print(f"LangChain generate formats failed, falling back to heuristic: {e}")
            pass

    sentences = simple_sentence_split(paragraph) or [paragraph]


    all_out = {
        "MCQs": [],
        "FillInTheBlanks": [],
        "TrueFalse": [],
        "ShortAnswer": [],
        "CaseStudy": [],
    }
    selected = set([f for f in (formats or ["MCQs","FillInTheBlanks","TrueFalse","ShortAnswer","CaseStudy"]) if isinstance(f, str)])
    for i in range(max(1, count)):
        s = sentences[i % len(sentences)]
        if "MCQs" in selected:
            all_out["MCQs"].append(_make_mcq_from_sentence(s))
        if "FillInTheBlanks" in selected:
            all_out["FillInTheBlanks"].append(_make_fill_blank_from_sentence(s))
        if "TrueFalse" in selected:
            all_out["TrueFalse"].append(_make_true_false_from_sentence(s))
        if "ShortAnswer" in selected:
            all_out["ShortAnswer"].append(_make_short_answer_from_sentence(s))
        if "CaseStudy" in selected and i < 2:  # a couple case studies
            all_out["CaseStudy"].append(_make_case_study_from_sentence(s))

    # Only include selected keys in response
    resp = {k: v for k, v in all_out.items() if k in selected}
    return jsonify(resp)


# ----------------------------- Persistence APIs -----------------------------

@app.route("/api/save_analyzed", methods=["POST"])
def api_save_analyzed():
    data = request.get_json(silent=True) or {}
    items = data.get("items")  # list of {text,difficulty,bloom,readability}
    if not items or not isinstance(items, list):
        return jsonify({"error": "Provide 'items' as a list"}), 400
    db = SessionLocal()
    try:
        for it in items:
            rec = AnalysisRecord(
                text=str(it.get("text", ""))[:10000],
                difficulty=str(it.get("difficulty", "Unknown"))[:16],
                bloom=str(it.get("bloom", "Unknown"))[:16],
                readability=int(it.get("readability", 0)),
            )
            db.add(rec)
        db.commit()
        return jsonify({"status": "ok", "saved": len(items)})
    finally:
        db.close()


@app.route("/api/save_generated", methods=["POST"])
def api_save_generated():
    data = request.get_json(silent=True) or {}
    paragraph = data.get("paragraph", "")
    items = data.get("items")  # list of {text,difficulty,bloom}
    if not items or not isinstance(items, list):
        return jsonify({"error": "Provide 'items' as a list"}), 400
    db = SessionLocal()
    try:
        for it in items:
            rec = GenerationRecord(
                paragraph=str(paragraph)[:20000],
                text=str(it.get("text", ""))[:10000],
                difficulty=str(it.get("difficulty", "Unknown"))[:16],
                bloom=str(it.get("bloom", "Unknown"))[:16],
            )
            db.add(rec)
        db.commit()
        return jsonify({"status": "ok", "saved": len(items)})
    finally:
        db.close()


@app.route("/api/export", methods=["GET"])
def api_export():
    kind = request.args.get("type", "analyzed")
    db = SessionLocal()
    try:
        if kind == "generated":
            rows = db.query(GenerationRecord).all()
            data = [{
                "id": r.id,
                "paragraph": r.paragraph,
                "text": r.text,
                "difficulty": r.difficulty,
                "bloom": r.bloom,
                "created_at": r.created_at.isoformat(),
            } for r in rows]
        else:
            rows = db.query(AnalysisRecord).all()
            data = [{
                "id": r.id,
                "text": r.text,
                "difficulty": r.difficulty,
                "bloom": r.bloom,
                "readability": r.readability,
                "created_at": r.created_at.isoformat(),
            } for r in rows]
        df = pd.DataFrame(data)
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        return Response(
            csv_bytes,
            headers={
                "Content-Disposition": f"attachment; filename={kind}_export.csv",
                "Content-Type": "text/csv; charset=utf-8",
            },
        )
    finally:
        db.close()


# --- RAG & Agent APIs ---

@app.route("/api/llm/status", methods=["GET"])
def api_llm_status():
    """Returns safe multi-provider LLM configuration and fallback runtime status."""
    if not USE_LANGCHAIN:
        return jsonify({"use_langchain": False, "configured_provider": "heuristic"})
    status = get_provider_status()
    status["use_langchain"] = True
    return jsonify(status)


@app.route("/api/analyze/structured", methods=["POST"])
def api_analyze_structured():
    """Analyzes a single question and returns a Pydantic-validated structured JSON payload."""
    if not USE_LANGCHAIN:
        return jsonify({"error": "LangChain is disabled. Set USE_LANGCHAIN=true to use structured analysis."}), 400
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    provider = data.get("provider")
    if not question:
        return jsonify({"error": "Provide 'question' in JSON"}), 400
    try:
        result = langchain_analyzer.analyze_question_structured(question, provider=provider)
        return jsonify(result)
    except LLMProviderError as exc:
        return (
            jsonify(
                {
                    "error": sanitize_secret_text(str(exc)),
                    "error_type": getattr(exc, "error_type", "provider_error"),
                    "provider": getattr(exc, "provider", None),
                }
            ),
            _provider_error_status_code(exc),
        )
    except Exception as exc:
        return jsonify({"error": sanitize_secret_text(f"Structured analysis failed: {exc}")}), 500


@app.route("/api/rag/upload", methods=["POST"])
def api_rag_upload():
    """Endpoint to upload a file (PDF/Image/Text) and index it into the vector store."""
    if not USE_LANGCHAIN:
        return jsonify({"error": "LangChain is disabled. Set USE_LANGCHAIN=true to use RAG."}), 400
        
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file provided. Use form field 'file'."}), 400

    try:
        filename, ext = _sanitize_and_validate_upload(
            f, ALLOWED_RAG_EXTENSIONS, default_name="uploaded_document"
        )
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400

    try:
        if ext == ".pdf":
            text = _extract_text_from_pdf(f.stream)
        elif ext == ".docx":
            text = _extract_text_from_docx(f.stream)
        elif ext in ALLOWED_IMAGE_EXTENSIONS:
            text = _extract_text_from_image(f.stream)
        else:
            text = f.read().decode("utf-8", errors="ignore")

        res = langchain_analyzer.index_document_text(text, filename)
        return jsonify(res)
    except LLMProviderError as e:
        return (
            jsonify(
                {
                    "error": sanitize_secret_text(str(e)),
                    "error_type": getattr(e, "error_type", "provider_error"),
                    "provider": getattr(e, "provider", None),
                }
            ),
            _provider_error_status_code(e),
        )
    except Exception as e:
        return jsonify({"error": sanitize_secret_text(f"Failed to index file: {e}")}), 400


@app.route("/api/rag/generate", methods=["POST"])
def api_rag_generate():
    """Endpoint to generate questions strictly from the indexed vector store chunks."""
    if not USE_LANGCHAIN:
        return jsonify({"error": "LangChain is disabled. Set USE_LANGCHAIN=true to use RAG."}), 400
        
    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    count = int(data.get("count", 5))
    
    if not query:
        return jsonify({"error": "Provide 'query' in JSON"}), 400
        
    try:
        res = langchain_analyzer.generate_questions_rag(query, count)
        return jsonify(res)
    except LLMProviderError as e:
        return (
            jsonify(
                {
                    "error": sanitize_secret_text(str(e)),
                    "error_type": getattr(e, "error_type", "provider_error"),
                    "provider": getattr(e, "provider", None),
                }
            ),
            _provider_error_status_code(e),
        )
    except Exception as e:
        return jsonify({"error": sanitize_secret_text(f"RAG generation failed: {e}")}), 500


@app.route("/api/preferences/save", methods=["POST"])
def api_save_preferences():
    """Endpoint to save teacher preferences profile."""
    data = request.get_json(silent=True) or {}
    user_email = session.get("user", "default")
    
    db = SessionLocal()
    try:
        pref = db.query(TeacherPreference).filter(TeacherPreference.user_email == user_email).first()
        if not pref:
            pref = TeacherPreference(user_email=user_email)
            db.add(pref)
            
        pref.difficulty = data.get("difficulty", "any")
        pref.bloom = data.get("bloom", "any")
        pref.marks_distribution = data.get("marks_distribution", "")
        pref.question_types = ",".join(data.get("question_types", []))
        
        db.commit()
        return jsonify({"status": "success", "message": "Teacher preferences saved to memory!"})
    except Exception as e:
        return jsonify({"error": f"Failed to save preferences: {e}"}), 500
    finally:
        db.close()


@app.route("/api/preferences/load", methods=["GET"])
def api_load_preferences():
    """Endpoint to load teacher preferences profile."""
    user_email = session.get("user", "default")
    db = SessionLocal()
    try:
        pref = db.query(TeacherPreference).filter(TeacherPreference.user_email == user_email).first()
        if pref:
            return jsonify({
                "difficulty": pref.difficulty,
                "bloom": pref.bloom,
                "marks_distribution": pref.marks_distribution or "",
                "question_types": pref.question_types.split(",") if pref.question_types else []
            })
        return jsonify({
            "difficulty": "any",
            "bloom": "any",
            "marks_distribution": "",
            "question_types": []
        })
    finally:
        db.close()


@app.route("/api/agent/chat", methods=["POST"])
def api_agent_chat():
    """Agent chat endpoint that allows tool execution."""
    if not USE_LANGCHAIN:
        return jsonify({"error": "LangChain is disabled. Set USE_LANGCHAIN=true to use Agents."}), 400
        
    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    
    if not query:
        return jsonify({"error": "Provide 'query' in JSON"}), 400
        
    db = SessionLocal()
    try:
        user_email = session.get("user", "default")
        
        # 1. Save user message to database
        user_msg = ChatMessage(user_email=user_email, role="user", content=query)
        db.add(user_msg)
        db.commit()
        
        # 2. Call agent (which reads history from the DB internally)
        response_text = langchain_analyzer.agent_chat(query, user_email=user_email)
        
        # 3. Save assistant message to database
        assistant_msg = ChatMessage(user_email=user_email, role="assistant", content=response_text)
        db.add(assistant_msg)
        db.commit()
        
        return jsonify({"response": response_text, "provider_status": get_provider_status()})
    except LLMProviderError as e:
        return (
            jsonify(
                {
                    "error": sanitize_secret_text(str(e)),
                    "error_type": getattr(e, "error_type", "provider_error"),
                    "provider": getattr(e, "provider", None),
                }
            ),
            _provider_error_status_code(e),
        )
    except Exception as e:
        return jsonify({"error": sanitize_secret_text(f"Agent execution failed: {e}")}), 500
    finally:
        db.close()


@app.route("/api/agent/history", methods=["GET"])
def api_agent_history():
    """Returns chat message history for the current user."""
    user_email = session.get("user", "default")
    db = SessionLocal()
    try:
        msgs = db.query(ChatMessage).filter(ChatMessage.user_email == user_email).order_by(ChatMessage.id.asc()).all()
        return jsonify({
            "history": [
                {"role": m.role, "content": m.content, "created_at": m.created_at.isoformat()}
                for m in msgs
            ]
        })
    except Exception as e:
        return jsonify({"error": f"Failed to load history: {e}"}), 500
    finally:
        db.close()


@app.route("/api/export/pdf", methods=["GET"])
def api_export_pdf():
    """Generates a printable HTML assessment question paper view."""
    draft_id = request.args.get("draft_id")
    db = SessionLocal()
    questions = []
    subject = "General Assessment"
    topic = "Structured Test"
    
    try:
        if draft_id:
            rec = db.query(AgentStateRecord).filter(AgentStateRecord.id == draft_id).first()
            if rec:
                state = json.loads(rec.state_data)
                questions = state.get("questions", [])
                subject = state.get("subject", "General Assessment")
                topic = state.get("topic", "Structured Test")
        
        if not questions:
            # Fall back to latest approved generated records
            recent_rows = db.query(GenerationRecord).order_by(GenerationRecord.created_at.desc()).limit(15).all()
            if recent_rows:
                # Find the group of questions generated together (created within seconds of each other)
                ref_time = recent_rows[0].created_at
                questions = [
                    {
                        "text": r.text,
                        "difficulty": r.difficulty,
                        "bloom": r.bloom,
                        "marks": 5, # default
                        "estimated_time": 5
                    }
                    for r in recent_rows
                    if abs((r.created_at - ref_time).total_seconds()) < 20
                ]
                # Reverse to keep original order
                questions.reverse()
                subject = "Generated Assessment"
                topic = "Questions Paper"

        if not questions:
            return "<html><body><h1>No generated questions found to export.</h1></body></html>", 404

        # Render clean, professional printable HTML
        q_html = ""
        for i, q in enumerate(questions):
            q_html += f"""
            <div class="question">
                <div class="question-text"><strong>Q{i+1}.</strong> {q.get('text')}</div>
                <div class="question-meta">
                    [Marks: {q.get('marks', 5)} | Difficulty: {q.get('difficulty', 'Medium')} | Cognitive Level: {q.get('bloom', 'Recall')} | CO/PO: {q.get('co_mapping', 'CO1')}/{q.get('po_mapping', 'PO1')} | Readability: {q.get('readability_score', 'N/A')}]
                </div>
                {f'<div class="hint"><strong>Solution/Explanation Hint:</strong> <div class="hint-content" style="white-space: pre-wrap;">{q.get("explanation")}</div></div>' if q.get("explanation") else ''}
            </div>
            """

        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Question Paper - {subject}</title>
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <style>
        body {{
            font-family: 'Georgia', 'Times New Roman', Times, serif;
            padding: 50px;
            max-width: 900px;
            margin: 0 auto;
            color: #111;
            line-height: 1.6;
        }}
        .no-print {{
            background: #f3f4f6;
            border: 1px solid #e5e7eb;
            padding: 12px 20px;
            margin-bottom: 30px;
            border-radius: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-family: sans-serif;
            font-size: 14px;
        }}
        .print-btn {{
            background: #4f46e5;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 6px;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.2s;
        }}
        .print-btn:hover {{
            background: #4338ca;
        }}
        .header {{
            text-align: center;
            border-bottom: 2px solid #000;
            padding-bottom: 12px;
            margin-bottom: 25px;
        }}
        .header h1 {{
            margin: 0 0 5px 0;
            font-size: 24px;
            font-weight: bold;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .header p {{
            margin: 3px 0;
            font-size: 13px;
            font-style: italic;
            color: #333;
        }}
        .meta-table {{
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 25px;
            font-size: 14px;
            border-bottom: 1px solid #000;
        }}
        .meta-table td {{
            padding: 8px 0;
        }}
        .instructions {{
            font-size: 13px;
            font-style: italic;
            margin-bottom: 30px;
            border-bottom: 1px solid #ccc;
            padding-bottom: 10px;
        }}
        .question {{
            margin-bottom: 30px;
            page-break-inside: avoid;
        }}
        .question-text {{
            font-size: 15px;
            font-weight: 600;
            margin-bottom: 4px;
            text-align: justify;
        }}
        .question-meta {{
            font-size: 11px;
            color: #555;
            margin-left: 24px;
            margin-bottom: 8px;
            font-family: sans-serif;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .hint {{
            font-size: 13px;
            color: #222;
            margin-left: 24px;
            background: #fdfdfd;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #6366f1;
            padding: 12px 18px;
            border-radius: 4px;
            margin-top: 6px;
        }}
        .hint pre {{
            background: #f1f5f9;
            padding: 10px;
            border-radius: 4px;
            overflow-x: auto;
            font-family: ui-monospace, Consolas, monospace;
            font-size: 12px;
            margin-top: 6px;
        }}
        .hint code {{
            font-family: ui-monospace, Consolas, monospace;
            font-size: 12px;
            background: #f1f5f9;
            padding: 2px 4px;
            border-radius: 3px;
        }}
        @media print {{
            .no-print {{
                display: none;
            }}
            body {{
                padding: 0;
                max-width: 100%;
            }}
        }}
    </style>
</head>
<body>
    <div class="no-print">
        <span>📄 Professional Print Layout: Use <strong>Save as PDF</strong> in print options.</span>
        <button onclick="window.print()" class="print-btn">Print / Save as PDF</button>
    </div>
    
    <div class="header">
        <h1>{subject.upper()} ASSESSMENT</h1>
        <p>Topic: {topic} | Generated via AI Agentic QA System</p>
    </div>
    
    <table class="meta-table">
        <tr>
            <td style="width: 50%;"><strong>Course:</strong> Assessment Suite</td>
            <td style="text-align: right; width: 50%;"><strong>Max Marks:</strong> {sum(q.get('marks', 5) for q in questions)}</td>
        </tr>
        <tr>
            <td><strong>Time Allowed:</strong> {sum(q.get('estimated_time', 10) for q in questions)} mins</td>
            <td style="text-align: right;"><strong>Date:</strong> {datetime.now().strftime('%d-%m-%Y')}</td>
        </tr>
    </table>

    <div class="instructions">
        <strong>Instructions:</strong> Answer all questions. Write your answers clearly. Under each question, solutions and outcome mappings are provided for reference.
    </div>
    
    <div class="questions-list">
        {q_html}
    </div>

    <script>
    document.querySelectorAll('.hint-content').forEach(el => {{
    const raw = el.textContent || el.innerText;
    if (window.marked && window.marked.parse) {{
        el.innerHTML = window.marked.parse(raw);
    }}
}});
</script>
</body>
</html>
"""
        return html_content
    except Exception:
        return "<html><body><h1>Export failed</h1><p>Could not generate printable export.</p></body></html>", 500
    finally:
        db.close()


@app.route("/api/agent/approve", methods=["POST"])
def api_agent_approve():
    """Approve a draft question paper generated by the agents."""
    if not USE_LANGCHAIN:
        return jsonify({"error": "LangChain is disabled."}), 400
        
    data = request.get_json(silent=True) or {}
    draft_id = data.get("draft_id")
    if not draft_id:
        return jsonify({"error": "Provide 'draft_id'."}), 400
        
    db = SessionLocal()
    try:
        rec = db.query(AgentStateRecord).filter(AgentStateRecord.id == draft_id).first()
        if not rec:
            return jsonify({"error": "Draft not found."}), 404
            
        state = json.loads(rec.state_data)
        state["approved"] = "approved"
        
        # Resume LangGraph run (which will route to export)
        from langchain_analyzer import app_graph
        res = app_graph.invoke(state)
        
        # Save generated questions to history database
        for q in res.get("questions", []):
            gen_rec = GenerationRecord(
                paragraph=res.get("raw_text", "Chat generation"),
                text=q.get("text"),
                difficulty=q.get("difficulty", "Medium"),
                bloom=q.get("bloom", "Recall")
            )
            db.add(gen_rec)
        db.commit()
        
        # Save finalized state back
        rec.state_data = json.dumps(res)
        db.commit()
        
        return jsonify({
            "status": "success",
            "message": "Question paper approved and saved to database!",
            "summary": res.get("export_results", {}).get("summary_markdown", "")
        })
    except Exception as e:
        return jsonify({"error": sanitize_secret_text(f"Failed to approve: {e}")}), 500
    finally:
        db.close()


@app.route("/api/agent/reject", methods=["POST"])
def api_agent_reject():
    """Reject a draft question paper with feedback and trigger regeneration."""
    if not USE_LANGCHAIN:
        return jsonify({"error": "LangChain is disabled."}), 400
        
    data = request.get_json(silent=True) or {}
    draft_id = data.get("draft_id")
    feedback = data.get("feedback", "Regenerate questions with more variety.")
    if not draft_id:
        return jsonify({"error": "Provide 'draft_id'."}), 400
        
    db = SessionLocal()
    try:
        rec = db.query(AgentStateRecord).filter(AgentStateRecord.id == draft_id).first()
        if not rec:
            return jsonify({"error": "Draft not found."}), 404
            
        state = json.loads(rec.state_data)
        # Update state for rejection & regeneration
        state["approved"] = "rejected"
        state["user_feedback"] = feedback
        state["questions"] = [] # Clear for regeneration
        
        # Run graph again
        from langchain_analyzer import app_graph
        res = app_graph.invoke(state)
        
        # Generate new draft state ID
        import uuid
        new_draft_id = f"draft_{uuid.uuid4().hex[:8]}"
        new_rec = AgentStateRecord(
            id=new_draft_id,
            state_data=json.dumps(res)
        )
        db.add(new_rec)
        db.commit()
        
        # Format list for chat response display
        questions = res.get("questions", [])
        q_list = []
        for i, q in enumerate(questions):
            q_list.append(f"{i+1}. {q['text']} [{q.get('difficulty')} • {q.get('bloom')} • Marks: {q.get('marks', 5)}]")
            
        val_feedback = res.get("validation_result", {}).get("feedback", "")
        
        response_text = f"### Regenerated Draft Question Paper\nFeedback applied: *{feedback}*\n\n" + "\n".join(q_list) + f"\n\n**Validation feedback**: {val_feedback}\n\n[DRAFT_STATE:{new_draft_id}]"
        
        return jsonify({
            "status": "success",
            "response": response_text
        })
    except Exception as e:
        return jsonify({"error": sanitize_secret_text(f"Failed to regenerate: {e}")}), 500
    finally:
        db.close()


if __name__ == "__main__":
    # Start the Flask app (debug disabled by default; set FLASK_DEBUG=true locally if needed)
    port = int(os.environ.get("PORT", "5000"))
    app.run(debug=FLASK_DEBUG, host="0.0.0.0", port=port)


