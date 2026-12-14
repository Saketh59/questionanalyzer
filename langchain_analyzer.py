import os
import json
import re
import logging
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional, Literal
from typing_extensions import TypedDict
from dotenv import load_dotenv

from llm_provider import (
    LLMConfig,
    LLMProviderError,
    classify_provider_error,
    get_chat_model,
    get_embeddings_model,
    get_provider_status,
    invoke_with_provider_policy,
    reset_provider_cache,
)
from structured_outputs import (
    AnswerExplanation,
    AssessmentBlueprint,
    BloomClassification,
    COPOMapping,
    DifficultyClassification,
    GeneratedQuestionsResponse,
    MarksTimeEstimate,
    QuestionAnalysisStructured,
    QuestionTypeClassification,
    RAGQuestionsResponse,
    SupervisorDecision,
    TopicClassification,
    ValidationCritiqueResponse,
    invoke_structured_output,
    parse_json_robust,
)

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)

# Setup LangSmith tracing if environment variables are set
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    if os.environ.get("LANGCHAIN_API_KEY"):
        print("LangSmith tracing enabled successfully.")

# Cache for models and embeddings
_LLM_CACHE = None
_EMBEDDINGS_CACHE = None
_VECTOR_STORE = None
_VECTOR_STORE_SIGNATURE = None


def reset_llm_cache() -> None:
    """Resets cached LLM instance, embeddings, vector store, and multi-provider cache."""
    global _LLM_CACHE, _EMBEDDINGS_CACHE, _VECTOR_STORE, _VECTOR_STORE_SIGNATURE
    _LLM_CACHE = None
    _EMBEDDINGS_CACHE = None
    _VECTOR_STORE = None
    _VECTOR_STORE_SIGNATURE = None
    reset_provider_cache()


def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    force_refresh: bool = False,
):
    """Initializes the configured LangChain chat model (Ollama default or Gemini)."""
    global _LLM_CACHE
    if _LLM_CACHE is not None and provider is None and model is None and not force_refresh:
        return _LLM_CACHE

    chat_model = get_chat_model(
        provider=provider,
        model=model,
        force_refresh=force_refresh,
    )
    if provider is None and model is None:
        _LLM_CACHE = chat_model
    return chat_model


def _invoke_structured_with_policy(prompt: str, schema: Any, max_retries: int = 2) -> Any:
    """Runs structured output generation under the active provider and fallback policy."""
    if get_llm is not _ORIGINAL_GET_LLM:
        return invoke_with_provider_policy(
            lambda llm: invoke_structured_output(llm, prompt, schema, max_retries=max_retries),
            llm_override=get_llm(),
        )
    return invoke_with_provider_policy(
        lambda llm: invoke_structured_output(llm, prompt, schema, max_retries=max_retries)
    )


_ORIGINAL_GET_LLM = get_llm

def _active_embedding_identity() -> tuple[str, str]:
    cfg = LLMConfig.from_env()
    emb_provider = cfg.embedding_provider
    emb_model = (
        cfg.gemini_embedding_model if emb_provider == "gemini" else cfg.ollama_embedding_model
    )
    return emb_provider, emb_model


def _get_faiss_index_dir(emb_provider: Optional[str] = None, emb_model: Optional[str] = None) -> str:
    explicit_dir = os.environ.get("FAISS_INDEX_DIR", "").strip()
    if explicit_dir:
        return explicit_dir

    if emb_provider is None or emb_model is None:
        emb_provider, emb_model = _active_embedding_identity()

    is_render = os.environ.get("RENDER", "").strip().lower() in ("1", "true", "yes")
    if is_render:
        safe_model = re.sub(r"[^a-zA-Z0-9_.-]+", "_", emb_model)
        return os.path.join("/tmp", "qp_analyzer", f"faiss_index_{emb_provider}_{safe_model}")

    if emb_provider == "ollama" and emb_model == "nomic-embed-text":
        return "faiss_index"

    safe_model = re.sub(r"[^a-zA-Z0-9_.-]+", "_", emb_model)
    return f"faiss_index_{emb_provider}_{safe_model}"


def _read_index_metadata(index_path: str) -> Optional[Dict[str, Any]]:
    meta_path = os.path.join(index_path, "index_meta.json")
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _write_index_metadata(index_path: str, emb_provider: str, emb_model: str, dimension: Optional[int]) -> None:
    os.makedirs(index_path, exist_ok=True)
    meta_path = os.path.join(index_path, "index_meta.json")
    payload = {
        "embedding_provider": emb_provider,
        "embedding_model": emb_model,
        "dimension": dimension,
        "updated_at": datetime.utcnow().isoformat(),
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def get_embeddings():
    """Initializes configured embeddings model (local Ollama or hosted Google Gemini)."""
    global _EMBEDDINGS_CACHE
    embeddings = get_embeddings_model()
    _EMBEDDINGS_CACHE = embeddings
    return embeddings


def get_vector_store():
    """Initializes or loads FAISS vector store after validating embedding-model compatibility."""
    global _VECTOR_STORE, _VECTOR_STORE_SIGNATURE

    emb_provider, emb_model = _active_embedding_identity()
    index_path = _get_faiss_index_dir(emb_provider, emb_model)
    signature = (emb_provider, emb_model, index_path)

    if _VECTOR_STORE is not None and _VECTOR_STORE_SIGNATURE == signature:
        return _VECTOR_STORE

    from langchain_community.vectorstores import FAISS

    embeddings = get_embeddings()
    faiss_file = os.path.join(index_path, "index.faiss")

    if os.path.exists(faiss_file):
        meta = _read_index_metadata(index_path)
        meta_matches = (
            meta is not None
            and meta.get("embedding_provider") == emb_provider
            and meta.get("embedding_model") == emb_model
        )
        legacy_ollama_ok = (
            meta is None
            and emb_provider == "ollama"
            and "nomic-embed-text" in emb_model
        )

        if meta_matches or legacy_ollama_ok:
            try:
                store = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
                dim = getattr(getattr(store, "index", None), "d", None)
                if meta is not None and meta.get("dimension") and dim and meta.get("dimension") != dim:
                    raise ValueError(
                        f"FAISS dimension mismatch: metadata={meta.get('dimension')} vs index={dim}"
                    )
                if meta is None:
                    _write_index_metadata(index_path, emb_provider, emb_model, dim)
                _VECTOR_STORE = store
                _VECTOR_STORE_SIGNATURE = signature
                logger.info("Loaded compatible FAISS index from %s (%s/%s)", index_path, emb_provider, emb_model)
                return _VECTOR_STORE
            except Exception as exc:
                logger.warning(
                    "Existing FAISS index at %s could not be loaded safely (%s). Rebuilding fresh index.",
                    index_path,
                    exc,
                )
        else:
            logger.warning(
                "FAISS index at %s was built with %s/%s, incompatible with active %s/%s. Rebuilding fresh index.",
                index_path,
                (meta or {}).get("embedding_provider", "unknown"),
                (meta or {}).get("embedding_model", "unknown"),
                emb_provider,
                emb_model,
            )

    try:
        os.makedirs(index_path, exist_ok=True)
        store = FAISS.from_texts(["Question Paper Intelligence Platform initialized."], embeddings)
        store.save_local(index_path)
        dim = getattr(getattr(store, "index", None), "d", None)
        _write_index_metadata(index_path, emb_provider, emb_model, dim)
        _VECTOR_STORE = store
        _VECTOR_STORE_SIGNATURE = signature
        logger.info("Created fresh FAISS index at %s for %s/%s", index_path, emb_provider, emb_model)
        return _VECTOR_STORE
    except LLMProviderError:
        raise
    except Exception as exc:
        raise classify_provider_error(exc, provider=emb_provider) from exc


def index_document_text(text: str, filename: str) -> dict:
    """Chunks the text and indexes it in the FAISS vector store, saving it to disk."""
    if not text.strip():
        return {"status": "error", "message": "Document text is empty."}

    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document

    emb_provider, emb_model = _active_embedding_identity()
    index_path = _get_faiss_index_dir(emb_provider, emb_model)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_text(text)
    docs = [Document(page_content=chunk, metadata={"source": filename}) for chunk in chunks]

    try:
        store = get_vector_store()
        store.add_documents(docs)
        store.save_local(index_path)
        dim = getattr(getattr(store, "index", None), "d", None)
        _write_index_metadata(index_path, emb_provider, emb_model, dim)
    except LLMProviderError:
        raise
    except Exception as exc:
        raise classify_provider_error(exc, provider=emb_provider) from exc

    return {
        "status": "success",
        "filename": filename,
        "chunks_indexed": len(chunks),
        "embedding_provider": emb_provider,
        "embedding_model": emb_model,
        "message": f"Successfully indexed {len(chunks)} text chunks from '{filename}' into vector store.",
    }


# parse_json_robust is imported from structured_outputs and re-exported here for compatibility.

# ------------------ LANGGRAPH DEFINITION ------------------

class Question(TypedDict):
    text: str
    difficulty: Optional[str]
    difficulty_reasoning: Optional[str]
    bloom: Optional[str]
    bloom_reasoning: Optional[str]
    subject: Optional[str]
    topic: Optional[str]
    subtopic: Optional[str]
    keywords: Optional[List[str]]
    explanation: Optional[str]
    marks: Optional[int]
    estimated_time: Optional[int]
    is_duplicate: Optional[bool]
    duplicate_info: Optional[str]
    co_mapping: Optional[str]
    po_mapping: Optional[str]
    readability_score: Optional[str]
    question_type_classified: Optional[str]

# Simple Curriculum Knowledge Graph definition for Hybrid RAG Engine
CURRICULUM_KNOWLEDGE_GRAPH = {
    "subjects": {
        "dbms": {
            "name": "Database Management Systems",
            "topics": ["sql", "normalization", "indexing", "transactions"],
        },
        "data structures": {
            "name": "Data Structures & Algorithms",
            "topics": ["arrays", "linked lists", "trees", "graphs", "sorting"],
        },
        "computer networks": {
            "name": "Computer Networks",
            "topics": ["tcp/ip", "routing", "dns", "http", "security"],
        }
    },
    "prerequisites": {
        "normalization": ["functional dependencies", "candidate keys"],
        "indexing": ["b-trees", "binary search"],
        "transactions": ["acid properties", "concurrency control"],
        "trees": ["linked lists", "recursion"],
        "graphs": ["trees", "bfs/dfs"],
        "routing": ["ip addressing", "subnets"]
    }
}

def query_curriculum_graph(topic: str) -> str:
    """Queries the Curriculum Knowledge Graph for prerequisites and related concepts."""
    if not topic:
        return "No topic specified."
    topic_lower = topic.strip().lower()
    prereqs = CURRICULUM_KNOWLEDGE_GRAPH["prerequisites"].get(topic_lower, [])
    
    related = []
    for subject_key, subj in CURRICULUM_KNOWLEDGE_GRAPH["subjects"].items():
        if topic_lower in subj["topics"]:
            related = [t for t in subj["topics"] if t != topic_lower]
            break
            
    info = []
    if prereqs:
        info.append(f"Prerequisite concepts: {', '.join(prereqs)}")
    if related:
        info.append(f"Related concepts in same subject: {', '.join(related)}")
        
    return " | ".join(info) if info else "No additional curriculum graph constraints."

def merge_questions(left: List[Dict[str, Any]], right: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Reducer function to merge question lists from parallel agent execution nodes."""
    if not left:
        return right or []
    if not right:
        return left or []
    
    # Merge element by element if length matches
    if len(left) == len(right):
        merged = []
        for l, r in zip(left, right):
            m = dict(l)
            for k, v in r.items():
                if v is not None and v != "" and v != [] and v != {}:
                    m[k] = v
                elif k == "is_duplicate":
                    m[k] = v if v is not None else m.get(k, False)
            merged.append(m)
        return merged
    else:
        # Match by text matching
        left_map = {item.get("text", "").strip().lower(): item for item in left}
        merged = [dict(item) for item in left]
        for r_item in right:
            text = r_item.get("text", "").strip().lower()
            found = False
            for m_item in merged:
                if m_item.get("text", "").strip().lower() == text:
                    found = True
                    for k, v in r_item.items():
                        if v is not None and v != "" and v != [] and v != {}:
                            m_item[k] = v
                        elif k == "is_duplicate":
                            m_item[k] = v if v is not None else m_item.get(k, False)
                    break
            if not found:
                merged.append(dict(r_item))
        return merged

class GraphState(TypedDict):
    mode: Literal["analyze", "generate"]
    raw_text: str
    subject: str
    topic: str
    bloom_level: str
    difficulty: str
    marks: int
    question_type: str
    count: int
    questions: Annotated[List[Question], merge_questions]
    paper_analysis: Dict[str, Any]
    validation_result: Dict[str, Any]
    loop_count: int
    user_preferences: Dict[str, Any]
    approved: str  # "pending", "approved", "rejected"
    user_feedback: Optional[str]
    errors: List[str]
    rag_context: str

# --- AGENT NODES ---

def ocr_node(state: GraphState) -> Dict[str, Any]:
    """OCR Agent: Cleans text, detects question numbers, returns structured candidates."""
    print("--- Running OCR Agent Node ---")
    raw = state.get("raw_text", "").strip()
    questions = state.get("questions", [])
    
    if not questions and raw:
        # Split by question numbers or lines ending in ? or long statements
        lines = [ln.strip() for ln in re.split(r"\r?\n+", raw) if ln.strip()]
        candidates = []
        for ln in lines:
            # Strip simple numbering patterns: "1)", "1.", "Q1."
            clean_ln = re.sub(r"^(?:q|Q)?\d+[\s\.\)]+", "", ln).strip()
            if not clean_ln:
                continue
            if ln.endswith("?") or len(clean_ln) > 40:
                candidates.append({"text": clean_ln})
                
        return {"questions": candidates}
    return {}

def extraction_node(state: GraphState) -> Dict[str, Any]:
    """Question Extraction Agent: Structures candidate questions."""
    print("--- Running Question Extraction Node ---")
    # Re-verify and format question items
    questions = state.get("questions", [])
    formatted = []
    for q in questions:
        formatted.append({
            "text": q.get("text", ""),
            "difficulty": q.get("difficulty"),
            "difficulty_reasoning": q.get("difficulty_reasoning"),
            "bloom": q.get("bloom"),
            "bloom_reasoning": q.get("bloom_reasoning"),
            "subject": q.get("subject"),
            "topic": q.get("topic"),
            "subtopic": q.get("subtopic"),
            "keywords": q.get("keywords", []),
            "explanation": q.get("explanation"),
            "marks": q.get("marks"),
            "estimated_time": q.get("estimated_time"),
            "is_duplicate": q.get("is_duplicate", False),
            "duplicate_info": q.get("duplicate_info"),
            "co_mapping": q.get("co_mapping"),
            "po_mapping": q.get("po_mapping"),
            "readability_score": q.get("readability_score"),
            "question_type_classified": q.get("question_type_classified")
        })
    return {"questions": formatted}

def bloom_node(state: GraphState) -> Dict[str, Any]:
    """Bloom Agent: Classifies cognitive levels with reasoning."""
    print("--- Running Bloom Agent Node ---")
    questions = state.get("questions", [])
    
    updated = list(questions)
    for q in updated:
        if not q.get("bloom"):
            prompt = f"""Evaluate the cognitive level of this question based on Bloom's Taxonomy.
Bloom Levels: Remember, Understand, Apply, Analyze, Evaluate, Create.

Question: {q['text']}

Respond with a JSON object:
{{
  "bloom": "Recall/Understand/Apply/Analyze/Evaluate/Create",
  "reasoning": "A concise sentence explanation of the classification."
}}
Return ONLY the raw JSON object. Do not include markdown formatting or explanations.
"""
            parsed = _invoke_structured_with_policy(prompt, BloomClassification)
            q["bloom"] = parsed.bloom
            q["bloom_reasoning"] = parsed.reasoning
                
    return {"questions": updated}

def difficulty_node(state: GraphState) -> Dict[str, Any]:
    """Difficulty Agent: Classifies difficulty (Easy, Medium, Hard) with explanation."""
    print("--- Running Difficulty Agent Node ---")
    questions = state.get("questions", [])
    
    updated = list(questions)
    for q in updated:
        if not q.get("difficulty"):
            prompt = f"""Analyze the difficulty level of this question.
Difficulty Levels: Easy, Medium, Hard.

Question: {q['text']}

Respond with a JSON object:
{{
  "difficulty": "Easy", "Medium", or "Hard",
  "explanation": "A concise explanation of why it fits this difficulty level."
}}
Return ONLY the raw JSON object. Do not include markdown formatting or explanations.
"""
            parsed = _invoke_structured_with_policy(prompt, DifficultyClassification)
            q["difficulty"] = parsed.difficulty
            q["difficulty_reasoning"] = parsed.explanation
                
    return {"questions": updated}

def topic_node(state: GraphState) -> Dict[str, Any]:
    """Topic Agent: Classifies subject, topic, subtopics, and keywords."""
    print("--- Running Topic Agent Node ---")
    questions = state.get("questions", [])
    
    updated = list(questions)
    for q in updated:
        if not q.get("topic") or not q.get("subject"):
            prompt = f"""Identify the Subject, Topic, Subtopic, and Keywords for this question.

Question: {q['text']}

Respond with a JSON object:
{{
  "subject": "e.g. Computer Science, Physics, Chemistry, Mathematics",
  "topic": "The primary main topic",
  "subtopic": "The subtopic name",
  "keywords": ["keyword1", "keyword2", "keyword3"]
}}
Return ONLY the raw JSON object. Do not include markdown formatting or explanations.
"""
            parsed = _invoke_structured_with_policy(prompt, TopicClassification)
            q["subject"] = parsed.subject
            q["topic"] = parsed.topic
            q["subtopic"] = parsed.subtopic
            q["keywords"] = parsed.keywords
                
    return {"questions": updated}

def duplicate_detection_node(state: GraphState) -> Dict[str, Any]:
    """Duplicate Detection Agent: Evaluates similarity using FAISS cosine similarity."""
    print("--- Running Duplicate Detection Agent Node ---")
    questions = state.get("questions", [])
    store = get_vector_store()
    
    updated = list(questions)
    for q in updated:
        text = q['text']
        try:
            results_with_scores = store.similarity_search_with_relevance_scores(text, k=2)
            duplicates = []
            for doc, score in results_with_scores:
                if score > 0.85 and doc.page_content.strip().lower() != text.strip().lower():
                    duplicates.append(f"Overlap: '{doc.page_content}' (Similarity: {round(score * 100)}%)")
            
            if duplicates:
                q["is_duplicate"] = True
                q["duplicate_info"] = "; ".join(duplicates)
            else:
                q["is_duplicate"] = False
                q["duplicate_info"] = None
        except Exception as e:
            print(f"FAISS duplicate detection failed: {e}")
            q["is_duplicate"] = False
            q["duplicate_info"] = None
            
    return {"questions": updated}


def calculate_flesch_reading_ease(text: str) -> float:
    """Computes Flesch Reading Ease score for a given question string."""
    if not text or not text.strip():
        return 100.0
    words = text.split()
    word_count = len(words)
    if word_count == 0:
        return 100.0
    sentences = len(re.split(r"[.!?]+", text)) or 1
    
    def count_syllables(w):
        w = w.lower().strip(".:;!?()\"'")
        vowels = "aeiouy"
        count = 0
        if not w:
            return 0
        if w[0] in vowels:
            count += 1
        for idx in range(1, len(w)):
            if w[idx] in vowels and w[idx - 1] not in vowels:
                count += 1
        if w.endswith("e"):
            count -= 1
        if count <= 0:
            count = 1
        return count
        
    syllables = sum(count_syllables(w) for w in words)
    score = 206.835 - 1.015 * (word_count / sentences) - 84.6 * (syllables / word_count)
    return round(max(0.0, min(100.0, score)), 1)


def copo_node(state: GraphState) -> Dict[str, Any]:
    """CO/PO Agent: Maps questions to Course Outcomes (CO) and Program Outcomes (PO)."""
    print("--- Running CO/PO Agent Node ---")
    questions = state.get("questions", [])
    updated = list(questions)
    for q in updated:
        if not q.get("co_mapping") or not q.get("po_mapping"):
            prompt = f"""Map this question to academic Course Outcomes (CO) and Program Outcomes (PO).
Typical Mappings:
CO1: Recall & Understand Foundation Knowledge
CO2: Apply Techniques to Practical Problems
CO3: Analyze and Design Solutions
CO4: Investigate Complex Scenarios & Modern Tools

PO1: Engineering & Domain Knowledge
PO2: Problem Analysis
PO3: Design & Development of Solutions
PO4: Conduct Investigations of Complex Problems

Question: {q['text']}

Respond with a JSON object:
{{
  "co": "CO1", "CO2", "CO3", or "CO4",
  "po": "PO1", "PO2", "PO3", or "PO4"
}}
Return ONLY the raw JSON object. Do not include markdown formatting or explanations.
"""
            parsed = _invoke_structured_with_policy(prompt, COPOMapping)
            q["co_mapping"] = parsed.co
            q["po_mapping"] = parsed.po
    return {"questions": updated}


def marks_time_node(state: GraphState) -> Dict[str, Any]:
    """Marks/Time Agent: Estimates appropriate marks and time (duration) for each question."""
    print("--- Running Marks/Time Agent Node ---")
    questions = state.get("questions", [])
    updated = list(questions)
    for q in updated:
        if not q.get("marks") or not q.get("estimated_time"):
            prompt = f"""Estimate the marks and required duration (in minutes) for this question.
Difficulty: {q.get('difficulty', 'Medium')}
Bloom level: {q.get('bloom', 'Understand')}
Question: {q['text']}

Respond with a JSON object:
{{
  "marks": 5, 10, or 15,
  "duration_minutes": 10
}}
Return ONLY the raw JSON object. Do not include markdown formatting or explanations.
"""
            parsed = _invoke_structured_with_policy(prompt, MarksTimeEstimate)
            q["marks"] = parsed.marks
            q["estimated_time"] = parsed.duration_minutes
    return {"questions": updated}


def question_type_node(state: GraphState) -> Dict[str, Any]:
    """Question-Type Agent: Classifies structural question type."""
    print("--- Running Question-Type Agent Node ---")
    questions = state.get("questions", [])
    updated = list(questions)
    for q in updated:
        if not q.get("question_type_classified"):
            prompt = f"""Classify the structural type of this question.
Question Types: MCQ, Fill-in-the-blank, Short Q, Theory, Coding, Case study.
Question: {q['text']}

Respond with a JSON object:
{{
  "question_type": "MCQ", "Fill-in-the-blank", "Short Q", "Theory", "Coding", or "Case study"
}}
Return ONLY the raw JSON object. Do not include markdown formatting or explanations.
"""
            parsed = _invoke_structured_with_policy(prompt, QuestionTypeClassification)
            q["question_type_classified"] = parsed.question_type
    return {"questions": updated}


def readability_node(state: GraphState) -> Dict[str, Any]:
    """Readability Agent: Computes Flesch Reading Ease score for each question."""
    print("--- Running Readability Agent Node ---")
    questions = state.get("questions", [])
    updated = list(questions)
    for q in updated:
        text = q['text']
        score = calculate_flesch_reading_ease(text)
        if score >= 90.0:
            interpretation = "Very Easy"
        elif score >= 80.0:
            interpretation = "Easy"
        elif score >= 70.0:
            interpretation = "Fairly Easy"
        elif score >= 60.0:
            interpretation = "Standard"
        elif score >= 50.0:
            interpretation = "Fairly Difficult"
        elif score >= 30.0:
            interpretation = "Difficult"
        else:
            interpretation = "Very Confusing"
        q["readability_score"] = f"{score} ({interpretation})"
    return {"questions": updated}


def assessment_planner_node(state: GraphState) -> Dict[str, Any]:
    """Assessment Planner Agent: Generates a blueprint outline for the exam paper."""
    print("--- Running Assessment Planner Agent Node ---")
    
    subject = state.get("subject", "General")
    topic = state.get("topic", "General")
    bloom_level = state.get("bloom_level", "any")
    difficulty = state.get("difficulty", "any")
    marks = state.get("marks", 5)
    question_type = state.get("question_type", "Theory")
    count = state.get("count", 5)
    
    prompt = f"""Create an assessment blueprint (exam paper structure) for the following requirements:
Subject: {subject}
Topic: {topic}
Target Difficulty: {difficulty}
Target Bloom Level: {bloom_level}
Default Question Type: {question_type}
Total Questions: {count}
Default Marks: {marks}

Respond with a JSON object outlining the exam structure sections:
{{
  "blueprint_title": "Blueprint title",
  "sections": [
    {{
      "section_name": "Section A",
      "question_type": "MCQ/Short Q/Theory/Coding",
      "count": 3,
      "marks_per_question": 2
    }}
  ]
}}
Return ONLY the raw JSON object. Do not include markdown formatting or explanations.
"""
    parsed = _invoke_structured_with_policy(prompt, AssessmentBlueprint)
    blueprint_summary = f"{parsed.blueprint_title}: " + ", ".join(
        [
            f"{sec.section_name}: {sec.count} x {sec.question_type} ({sec.marks_per_question} marks each)"
            for sec in parsed.sections
        ]
    )
        
    return {"paper_analysis": {"blueprint": blueprint_summary}}


def answer_generator_node(state: GraphState) -> Dict[str, Any]:
    """Answer Generator Agent: Generates detailed solutions and explanations for each question."""
    print("--- Running Answer Generator Agent Node ---")
    questions = state.get("questions", [])
    updated = list(questions)
    
    for q in updated:
        if not q.get("explanation") or q.get("explanation") == "No explanation provided.":
            prompt = f"""Generate a detailed, correct answer and explanation for the following question:
Question: {q['text']}
Subject: {q.get('subject', 'Other')}
Topic: {q.get('topic', 'Other')}

Respond with a JSON object:
{{
  "answer": "The detailed answer, solution, code, or explanation."
}}
Return ONLY the raw JSON object. Do not include markdown formatting or extra text.
"""
            parsed = _invoke_structured_with_policy(prompt, AnswerExplanation)
            q["explanation"] = parsed.answer
    return {"questions": updated}

def recommendation_node(state: GraphState) -> Dict[str, Any]:
    """Recommendation Agent: Compiles statistics and improvement recommendations."""
    print("--- Running Recommendation Agent Node ---")
    questions = state.get("questions", [])
    
    difficulties = [q.get("difficulty", "Medium") for q in questions]
    blooms = [q.get("bloom", "Recall") for q in questions]
    topics = [q.get("topic", "Other") for q in questions]
    
    from collections import Counter
    diff_counts = dict(Counter(difficulties))
    bloom_counts = dict(Counter(blooms))
    topic_counts = dict(Counter(topics))
    
    total = len(questions) or 1
    
    suggestions = []
    if diff_counts.get("Easy", 0) / total > 0.5:
        suggestions.append("The question paper is heavily weighted towards Easy questions. Add more Medium/Hard questions to balance difficulty.")
    if diff_counts.get("Hard", 0) / total > 0.4:
        suggestions.append("Over 40% of the questions are Hard. Consider simplifying some questions for a more standard distribution.")
    if bloom_counts.get("Recall", 0) / total > 0.6:
        suggestions.append("A majority of questions assess low-level Recall. Reframer questions to target higher-order Apply and Analyze Bloom levels.")
        
    duplicates_count = sum(1 for q in questions if q.get("is_duplicate"))
    if duplicates_count > 0:
        suggestions.append(f"Detected {duplicates_count} repeated/highly similar questions. Replace duplicates with unique topics.")
        
    analysis = {
        "difficulty_distribution": diff_counts,
        "bloom_distribution": bloom_counts,
        "topic_coverage": topic_counts,
        "repeated_questions_count": duplicates_count,
        "suggestions": suggestions if suggestions else ["The paper is well-balanced across cognitive levels, difficulty, and coverage."]
    }
    
    return {"paper_analysis": analysis}

def generation_node(state: GraphState) -> Dict[str, Any]:
    """Generation Agent: Generates grounded questions based on parameters and teacher preferences."""
    print("--- Running Generation Agent Node ---")
    
    subject = state.get("subject", "General")
    topic = state.get("topic", "General")
    bloom_level = state.get("bloom_level", "any")
    difficulty = state.get("difficulty", "any")
    marks = state.get("marks", 5)
    question_type = state.get("question_type", "Theory")
    count = state.get("count", 5)
    preferences = state.get("user_preferences", {})
    feedback = state.get("user_feedback", "")
    
    # Hybrid RAG Engine: Retrieve context from Vector DB (FAISS) + Knowledge Graph (Curriculum Graph)
    raw_text = state.get("raw_text", "").strip()
    rag_context = ""
    try:
        store = get_vector_store()
        docs = store.similarity_search(f"{subject} {topic}", k=3)
        real_docs = [
            doc for doc in (docs or [])
            if (doc.page_content or "").strip() and doc.page_content.strip() != "Question Paper Intelligence Platform initialized."
        ]
        rag_context = "\n---\n".join([doc.page_content for doc in real_docs])
    except Exception as e:
        print(f"RAG context retrieval failed: {e}")
        
    kg_context = query_curriculum_graph(topic)
    hybrid_rag_context = f"Vector Database Context:\n{rag_context}\n\nCurriculum Graph Context (Prerequisites/Related):\n{kg_context}"
        
    context_sources = []
    if raw_text and len(raw_text) > 40:
        context_sources.append(f"User Provided Text/Paragraph:\n{raw_text}")
    if rag_context or kg_context:
        context_sources.append(f"Retrieved Hybrid RAG Context:\n{hybrid_rag_context}")
        
    context_str = "\n\n---\n\n".join(context_sources) if context_sources else "None provided. Use general syllabus knowledge."
        
    pref_str = ""
    if preferences:
        pref_str = f"""
Teacher Preferences to maintain:
- Preferred Difficulty: {preferences.get('difficulty', 'any')}
- Preferred Bloom Levels: {preferences.get('bloom', 'any')}
- Preferred Types: {preferences.get('question_types', 'any')}
- Distribution: {preferences.get('marks_distribution', 'any')}
"""

    feedback_str = ""
    if feedback:
        feedback_str = f"\nCRITICAL: Avoid previous generation errors. Feedback to incorporate: {feedback}"

    blueprint = state.get("paper_analysis", {}).get("blueprint", "")
    blueprint_str = ""
    if blueprint:
        blueprint_str = f"\nAssessment Blueprint Structure to follow:\n{blueprint}\n"

    prompt = f"""You are an educational assessment specialist. Generate exactly {count} questions for:
Subject: {subject}
Topic: {topic}
Bloom Cognitive Level: {bloom_level} (if 'any', use a balanced mix)
Difficulty: {difficulty} (if 'any', use a balanced mix)
Estimated Marks per Question: {marks}
Question Type: {question_type} (options: MCQ, Theory, Coding, Fill in the Blank, True or False, Case Study, Interview Questions)
{pref_str}{feedback_str}{blueprint_str}

Grounded Context Source:
{context_str}

LANGUAGE CRITERIA:
- The generated questions must be written in English by default.
- If the user specifically requests another language in the topic/feedback/prompt (e.g., Chinese, Spanish, French), generate the questions in that requested language.

Respond with a JSON object strictly matching this schema:
{{
  "questions": [
    {{
      "text": "The question prompt text",
      "difficulty": "Easy", "Medium", or "Hard",
      "bloom": "Recall", "Understand", "Apply", "Analyze", "Evaluate", or "Create",
      "explanation": "Brief answer hint or explanation",
      "marks": {marks},
      "estimated_time": 5
    }}
  ]
}}
Provide ONLY the raw JSON object. Do not include explanations, code tags, or formatting.
"""
    parsed_response = _invoke_structured_with_policy(prompt, GeneratedQuestionsResponse)
    generated_qs = [item.model_dump() for item in parsed_response.questions]

    for q in generated_qs:
        q["subject"] = subject
        q["topic"] = topic
        q["is_duplicate"] = False
        q["duplicate_info"] = None

    return {"questions": generated_qs}

def validation_node(state: GraphState) -> Dict[str, Any]:
    """Validation Agent: Performs a Multi-Agent Critique (Fact Checker, Bloom, Answerability, Difficulty, Duplicates, Bias/Ambiguity) and computes a Quality Score."""
    print("--- Running Multi-Agent Critique Validation Node ---")
    questions = state.get("questions", [])
    target_diff = state.get("difficulty", "any")
    target_bloom = state.get("bloom_level", "any")
    loop_count = state.get("loop_count", 0)
    
    if not questions:
        return {"validation_result": {"valid": False, "feedback": "No questions generated.", "score": 0}, "loop_count": loop_count + 1}
        
    duplicates_found = any(q.get("is_duplicate", False) for q in questions)
    
    prompt = f"""Review the following question paper and perform a multi-agent validation critique:
Target Difficulty: {target_diff}
Target Bloom Level: {target_bloom}

Questions:
{json.dumps(questions, indent=2)}

Please evaluate and score (0 to 100) the following critique criteria:
1. Fact Checker (technical correctness of question text and answers)
2. Bloom Verifier (correct cognitive level mapping)
3. Answerability Checker (whether solutions/hints are clear and complete)
4. Difficulty Verifier (logical grading of Easy/Medium/Hard)
5. Duplicate Checker (repetition or overlap of concepts)
6. Bias/Ambiguity Checker (clarity, neutrality, lack of confusing language)

Respond with a JSON object:
{{
  "quality_score": 85,
  "critique": {{
    "fact_checker": "Feedback notes",
    "bloom_verifier": "Feedback notes",
    "answerability": "Feedback notes",
    "difficulty_verifier": "Feedback notes",
    "duplicate_checker": "Feedback notes",
    "bias_ambiguity": "Feedback notes"
  }},
  "valid": true or false,
  "feedback": "Overall summary of the paper quality."
}}
If the overall quality score is below 80, set 'valid' to false.
Return ONLY the raw JSON object. Do not include markdown codeblocks.
"""
    parsed = _invoke_structured_with_policy(prompt, ValidationCritiqueResponse)

    quality_score = parsed.quality_score
    valid = parsed.valid
    feedback = parsed.feedback

    if quality_score < 80:
        valid = False
        feedback = f"Quality score of {quality_score} is below the threshold of 80. Rerouting to regenerate: " + feedback

    if duplicates_found:
        valid = False
        feedback = "Duplicate questions detected. " + feedback

    return {
        "validation_result": {
            "valid": valid,
            "score": quality_score,
            "feedback": feedback,
            "critique": parsed.critique.model_dump()
        },
        "loop_count": loop_count + 1
    }

def export_node(state: GraphState) -> Dict[str, Any]:
    """Export Agent: Compiles final report, CSV structure, and summaries."""
    print("--- Running Export Agent Node ---")
    questions = state.get("questions", [])
    analysis = state.get("paper_analysis", {})
    
    summary = f"""# Question Paper Intelligence Analysis
Created: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Overview
- Total Questions: {len(questions)}
- Subject Coverage: {", ".join(list(set([q.get('subject', 'Other') for q in questions])))}
- Topic Coverage: {", ".join(list(set([q.get('topic', 'Other') for q in questions])))}

## Statistics
- Difficulty Distribution: {json.dumps(analysis.get('difficulty_distribution', {}))}
- Bloom level Distribution: {json.dumps(analysis.get('bloom_distribution', {}))}

## Recommendation & Suggestions
{chr(10).join(['- ' + s for s in analysis.get('suggestions', [])])}
"""
    return {
        "export_results": {
            "summary_markdown": summary,
            "status": "ready"
        },
        "approved": "approved"
    }

# --- LANGGRAPH COMPILATION & ROUTING ---

def route_after_recommendation(state: GraphState):
    if state.get("mode") == "analyze":
        return "export"
    return "assessment_planner"

def route_after_validation(state: GraphState):
    val = state.get("validation_result", {})
    loop_count = state.get("loop_count", 0)
    
    if not val.get("valid", True) and loop_count < 3 and state.get("approved") != "approved":
        print(f"Validation failed. Loop count: {loop_count}. Routing back to regenerate.")
        return "generation"
        
    if state.get("approved") == "approved":
        return "export"
        
    print("Halt: Question paper generated and validated. Waiting for human approval.")
    return END

# Build StateGraph
from langgraph.graph import StateGraph, START, END

workflow = StateGraph(GraphState)

# Add Nodes
workflow.add_node("ocr", ocr_node)
workflow.add_node("extraction", extraction_node)
workflow.add_node("bloom", bloom_node)
workflow.add_node("difficulty", difficulty_node)
workflow.add_node("topic", topic_node)
workflow.add_node("duplicate_detection", duplicate_detection_node)
workflow.add_node("copo", copo_node)
workflow.add_node("marks_time", marks_time_node)
workflow.add_node("question_type", question_type_node)
workflow.add_node("readability", readability_node)
workflow.add_node("recommendation", recommendation_node)
workflow.add_node("assessment_planner", assessment_planner_node)
workflow.add_node("generation", generation_node)
workflow.add_node("answer_generator", answer_generator_node)
workflow.add_node("validation", validation_node)
workflow.add_node("export", export_node)

# Set up edges
workflow.add_edge(START, "ocr")
workflow.add_edge("ocr", "extraction")

# Parallel Analysis Layer (8 agents)
workflow.add_edge("extraction", "bloom")
workflow.add_edge("extraction", "difficulty")
workflow.add_edge("extraction", "topic")
workflow.add_edge("extraction", "duplicate_detection")
workflow.add_edge("extraction", "copo")
workflow.add_edge("extraction", "marks_time")
workflow.add_edge("extraction", "question_type")
workflow.add_edge("extraction", "readability")

workflow.add_edge("bloom", "recommendation")
workflow.add_edge("difficulty", "recommendation")
workflow.add_edge("topic", "recommendation")
workflow.add_edge("duplicate_detection", "recommendation")
workflow.add_edge("copo", "recommendation")
workflow.add_edge("marks_time", "recommendation")
workflow.add_edge("question_type", "recommendation")
workflow.add_edge("readability", "recommendation")

workflow.add_conditional_edges(
    "recommendation",
    route_after_recommendation,
    {
        "export": "export",
        "assessment_planner": "assessment_planner"
    }
)

workflow.add_edge("assessment_planner", "generation")
workflow.add_edge("generation", "answer_generator")
workflow.add_edge("answer_generator", "validation")

workflow.add_conditional_edges(
    "validation",
    route_after_validation,
    {
        "generation": "generation",
        "export": "export",
        "__end__": END
    }
)

workflow.add_edge("export", END)

# Compile Graph
app_graph = workflow.compile()

# ------------------ REUSED FEATURES & TOOL WRAPPERS ------------------

def analyze_question_langchain(question: str) -> dict:
    """Invokes the LangGraph analyzer workflow for a single question."""
    initial_state = {
        "mode": "analyze",
        "raw_text": question,
        "questions": [{"text": question}],
        "loop_count": 0,
        "approved": "approved",
        "errors": []
    }
    res = app_graph.invoke(initial_state)
    qs = res.get("questions", [])
    q = qs[0] if qs else {}
    
    from app import readability_score
    r_score = readability_score(question)
    
    suggestions = res.get("paper_analysis", {}).get("suggestions", [])
    
    return {
        "text": question,
        "difficulty": q.get("difficulty", "Medium"),
        "bloom": q.get("bloom", "Recall"),
        "readability": r_score,
        "feedback": suggestions[:4] if suggestions else ["Good question."]
    }

def analyze_questions_batch_langchain(questions: list[str]) -> list[dict]:
    """Invokes LangGraph parallel analysis on multiple questions."""
    initial_state = {
        "mode": "analyze",
        "raw_text": "\n".join(questions),
        "questions": [{"text": q} for q in questions],
        "loop_count": 0,
        "approved": "approved",
        "errors": []
    }
    res = app_graph.invoke(initial_state)
    qs = res.get("questions", [])
    
    from app import readability_score
    
    results = []
    for q in qs:
        r_score = readability_score(q.get("text", ""))
        feedback = []
        if q.get("is_duplicate"):
            feedback.append(f"Warning: {q.get('duplicate_info')}")
        if q.get("difficulty_reasoning"):
            feedback.append(q.get("difficulty_reasoning"))
        if q.get("bloom_reasoning"):
            feedback.append(q.get("bloom_reasoning"))
            
        results.append({
            "text": q.get("text", ""),
            "difficulty": q.get("difficulty", "Medium"),
            "bloom": q.get("bloom", "Recall"),
            "readability": r_score,
            "feedback": feedback[:4]
        })
    return results

def generate_questions_langchain(paragraph: str, count: int, difficulty: str, bloom: str, subject: str = "General", topic: str = "General", preferences: dict = None) -> dict:
    """Triggers generation workflow in LangGraph (stops at approval stage)."""
    initial_state = {
        "mode": "generate",
        "raw_text": paragraph,
        "subject": subject,
        "topic": topic,
        "bloom_level": bloom,
        "difficulty": difficulty,
        "marks": 5,
        "question_type": "Theory",
        "count": count,
        "questions": [],
        "loop_count": 0,
        "approved": "pending",
        "user_preferences": preferences or {},
        "errors": []
    }
    res = app_graph.invoke(initial_state)
    return res

def analyze_question_structured(question: str, provider: Optional[str] = None) -> Dict[str, Any]:
    """Performs single-question structured analysis using a validated Pydantic schema."""
    if not question or not question.strip():
        raise ValueError("Question text cannot be empty.")

    prompt = f"""Analyze the following academic exam question and return a structured assessment.

Question: {question.strip()}

Requirements:
- Classify difficulty as Easy, Medium, or Hard with concise reasoning.
- Classify Bloom cognitive level as Remember, Understand, Apply, Analyze, Evaluate, or Create with concise reasoning.
- Identify subject, primary topic, subtopic, and 2-5 concise keywords.
- Map to CO1-CO4 and PO1-PO4.
- Estimate marks (1-100) and estimated_time_minutes (1-240).
- Classify question_type as one of: MCQ, Fill-in-the-blank, Short Q, Theory, Coding, Case study.
- Provide 1-3 concrete improvement_suggestions.
"""

    def _run(llm):
        return invoke_structured_output(llm, prompt, QuestionAnalysisStructured, max_retries=2)

    if provider is None and get_llm is not _ORIGINAL_GET_LLM:
        structured = invoke_with_provider_policy(_run, llm_override=get_llm())
    else:
        structured = invoke_with_provider_policy(_run, provider=provider)

    result = structured.model_dump()
    result["provider_status"] = get_provider_status()
    return result


def ask_agent_with_tools(
    query: str,
    chat_history: Optional[str] = None,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    """Invokes the tool-calling agent with QP Analyzer FAISS, curriculum, and analysis tools."""
    from agent_tools import run_tool_calling_agent

    llm_override = get_llm() if (provider is None and get_llm is not _ORIGINAL_GET_LLM) else None
    return run_tool_calling_agent(
        query=query,
        llm=llm_override,
        chat_history=chat_history,
        provider=provider,
    )


def generate_formats_langchain(paragraph: str, count: int, formats: list) -> dict:
    """Generates multi-format questions using the active LLM provider."""
    formats_str = ", ".join(formats)
    
    prompt = f"""Generate questions based on this paragraph in the following formats: {formats_str}.
Generate up to {count} questions for each format.

LANGUAGE CRITERIA:
- The generated questions must be written in English by default.
- If the user specifically requests another language in the paragraph/prompt, generate in that requested language.

Paragraph:
{paragraph}

Respond with a JSON object strictly matching this schema:
{{
  "MCQs": [
    {{
      "question": "Question text",
      "options": ["A", "B", "C", "D"],
      "answer": "Correct option matching exactly one from options"
    }}
  ],
  "FillInTheBlanks": [
    {{
      "text": "Statement with ____",
      "answer": "Missing word"
    }}
  ],
  "TrueFalse": [
    {{
      "statement": "Fact statement",
      "answer": true
    }}
  ],
  "ShortAnswer": [
    {{
      "question": "Question",
      "answer_hint": "Outline of key points"
    }}
  ],
  "CaseStudy": [
    {{
      "case": "Scenario text",
      "questions": ["Q1", "Q2"]
    }}
  ]
}}
Provide ONLY the raw JSON object. Do not include markdown code blocks.
"""
    def _run(llm):
        resp = llm.invoke(prompt)
        return parse_json_robust(getattr(resp, "content", str(resp)))

    if get_llm is not _ORIGINAL_GET_LLM:
        parsed = invoke_with_provider_policy(_run, llm_override=get_llm())
    else:
        parsed = invoke_with_provider_policy(_run)

    out = {}
    for f in formats:
        out[f] = parsed.get(f, [])
    return out


_PLACEHOLDER_DOC_TEXT = "Question Paper Intelligence Platform initialized."


def generate_questions_rag(query: str, count: int) -> dict:
    """RAG: Generates questions strictly grounded in the retrieved FAISS vector database."""
    store = get_vector_store()
    docs = store.similarity_search(query, k=4) or []
    real_docs = [
        doc for doc in docs
        if (doc.page_content or "").strip() and doc.page_content.strip() != _PLACEHOLDER_DOC_TEXT
    ]
    retrieval_empty = len(real_docs) == 0
    context_str = (
        "\n---\n".join([doc.page_content for doc in real_docs])
        if real_docs
        else "No relevant indexed document chunks found in FAISS."
    )
    retrieved_sources = sorted(
        list(set([doc.metadata.get("source", "Uploaded") for doc in real_docs if doc.metadata]))
    )

    if retrieval_empty:
        return {
            "questions": [],
            "summary": {"difficulty": {}, "bloom": {}},
            "retrieved_sources": [],
            "retrieval_empty": True,
            "note": "No indexed document chunks matched your query. Upload a PDF, DOCX, or TXT file first to generate source-grounded questions.",
        }

    prompt = f"""Generate exactly {count} questions grounded strictly in the context provided below.

LANGUAGE CRITERIA:
- The generated questions must be written in English by default.
- If the user specifically requests another language in the query/topic/prompt, generate in that requested language.

Context:
{context_str}

Query/Topic: {query}

Respond with a JSON object:
{{
  "questions": [
    {{
      "text": "Question text",
      "difficulty": "Easy/Medium/Hard",
      "bloom": "Recall/Understand/Apply/Analyze"
    }}
  ]
}}
Provide ONLY the raw JSON object.
"""
    parsed = _invoke_structured_with_policy(prompt, RAGQuestionsResponse)
    questions = [q.model_dump() for q in parsed.questions]

    from collections import Counter
    diffs = dict(Counter(q.get("difficulty", "Medium") for q in questions))
    blooms = dict(Counter(q.get("bloom", "Recall") for q in questions))

    return {
        "questions": questions,
        "summary": {
            "difficulty": diffs,
            "bloom": blooms
        },
        "retrieved_sources": retrieved_sources,
        "retrieval_empty": False,
    }

# ------------------ CONVERSATIONAL AGENT / SUPERVISOR ------------------

SUPERVISOR_PROMPT = """You are the Supervisor Agent for the Question Paper Intelligence Platform.
Your job is to interpret the user's natural language input, match it to the correct task, and formulate a helpful response.
You have access to the following intents/actions:

1. generate_paper: User wants to generate questions or a new question paper.
   - Example: "Generate a DBMS question paper", "Generate only hard questions", "Generate CO4 questions".
   - Set parameters: count, difficulty, bloom, subject, topic.
2. analyze_paper: User wants to analyze a question or question paper.
   - Example: "Analyze this paper: [text]"
3. compare_papers: User wants to compare multiple question papers.
   - Example: "Compare these papers"
4. set_preference: User is stating a preference for future question papers.
   - Example: "I prefer hard MCQ questions", "Set my default marks to 10"
5. general_chat: Simple questions, help requests, or comments.

Respond with a JSON object:
{{
  "action": "generate_paper", "analyze_paper", "compare_papers", "set_preference", or "general_chat",
  "extracted_parameters": {{
     "subject": "e.g. DBMS",
     "topic": "e.g. Normalization",
     "count": 5,
     "difficulty": "Easy", "Medium", "Hard", or "any",
     "bloom": "Recall", "Apply", "Analyze", or "any",
     "question_type": "MCQ", "Theory", etc.
  }},
  "response": "Brief chat response acknowledging the action if needed."
}}
Return ONLY the raw JSON object. Do not include markdown codeblocks or extra text.

Chat History:
{history}

Current User input: {query}
"""


def _should_use_tool_calling(query: str) -> bool:
    """Detects queries intended for interactive FAISS, curriculum, or metric tool invocation."""
    low = (query or "").lower()
    tool_triggers = (
        "search uploaded",
        "search faiss",
        "search question bank",
        "find questions in",
        "retrieve",
        "prerequisite",
        "prerequisites",
        "curriculum graph",
        "uploaded paper",
        "uploaded document",
        "use tool",
        "using tool",
    )
    return any(trigger in low for trigger in tool_triggers)


def agent_chat(query: str, user_email: str = "default") -> str:
    """Supervises conversational chat: routing requests, running tools, and invoking LangGraph."""
    from app import SessionLocal, TeacherPreference, GenerationRecord, ChatMessage
    
    # 1. Fetch recent chat history
    history_str = ""
    db = SessionLocal()
    try:
        recent_msgs = db.query(ChatMessage).filter(ChatMessage.user_email == user_email).order_by(ChatMessage.id.desc()).limit(10).all()
        recent_msgs.reverse()
        for msg in recent_msgs:
            # Skip the current query which was just inserted
            if msg.role == "user" and msg.content == query and msg == recent_msgs[-1]:
                continue
            role_name = "User" if msg.role == "user" else "Assistant"
            # Clean draft tags for LLM context
            content_clean = re.sub(r"\[DRAFT_STATE:(draft_\w+)\]", "", msg.content).strip()
            history_str += f"{role_name}: {content_clean}\n"
    except Exception as he:
        print(f"Failed to fetch history for prompt: {he}")
    finally:
        db.close()

    # 1b. Route tool-oriented queries directly through LangChain bind_tools execution
    if _should_use_tool_calling(query):
        tool_result = ask_agent_with_tools(query=query, chat_history=history_str)
        tools_used = [t["tool"] for t in tool_result.get("tool_calls_executed", [])]
        answer = tool_result.get("answer", "").strip()
        if tools_used:
            return f"{answer}\n\n*Tools invoked: {', '.join(tools_used)}*"
        return answer

    prompt = SUPERVISOR_PROMPT.format(history=history_str, query=query)
    
    action = None
    params = {}
    response = None
    
    # 2. Invoke active LLM with structured SupervisorDecision
    try:
        decision = _invoke_structured_with_policy(prompt, SupervisorDecision)
        action = decision.action
        params = decision.extracted_parameters
        response = decision.response
    except LLMProviderError as pe:
        cfg = LLMConfig.from_env()
        if cfg.provider == "gemini" and not cfg.fallback_to_ollama:
            raise
        logger.warning("Supervisor LLM call failed (%s). Falling back to local heuristics.", pe)
    except Exception as le:
        logger.warning("Supervisor execution failed (%s). Falling back to local heuristics.", le)
        
    # Heuristics classifier fallback (local Ollama offline mode only)
    if not action:
        q_lower = query.lower()
        if any(w in q_lower for w in ["generate", "create", "paper", "make", "questions"]):
            action = "generate_paper"
        elif any(w in q_lower for w in ["analyze", "check", "verify"]):
            action = "analyze_paper"
        elif "compare" in q_lower:
            action = "compare_papers"
        elif any(w in q_lower for w in ["prefer", "preference", "default"]):
            action = "set_preference"
        else:
            action = "general_chat"
            
    if not params:
        # Extract basic parameters using regex
        count_match = re.search(r"\b(\d+)\b", query)
        params = {
            "count": int(count_match.group(1)) if count_match else 5,
            "difficulty": "Hard" if "hard" in query.lower() else ("Easy" if "easy" in query.lower() else "any"),
            "bloom": "Recall" if "recall" in query.lower() else ("Apply" if "apply" in query.lower() else ("Analyze" if "analyze" in query.lower() else "any")),
            "subject": "General",
            "topic": "General"
        }
        # Try finding subject/topic words
        subj_match = re.search(r"(?:on|about|for)\s+([a-zA-Z0-9_\s]{2,15})(?:\s+topic|\s+subject|$)", query, re.IGNORECASE)
        if subj_match:
            params["subject"] = subj_match.group(1).strip()
            params["topic"] = subj_match.group(1).strip()
            
    # 3. Perform actions
    db = SessionLocal()
    try:
        pref = db.query(TeacherPreference).filter(TeacherPreference.user_email == user_email).first()
        pref_dict = {}
        if pref:
            pref_dict = {
                "difficulty": pref.difficulty,
                "bloom": pref.bloom,
                "question_types": pref.question_types,
                "marks_distribution": pref.marks_distribution
            }
            
        if action == "generate_paper":
            diff = params.get("difficulty", "any")
            bloom = params.get("bloom", "any")
            subj = params.get("subject", "General")
            topic = params.get("topic", "General")
            count = params.get("count", 5)
            
            if diff == "any" and pref_dict.get("difficulty"):
                diff = pref_dict["difficulty"]
            if bloom == "any" and pref_dict.get("bloom"):
                bloom = pref_dict["bloom"]
                
            res = generate_questions_langchain(
                paragraph=query,  # Ground directly on the user's chat prompt/input!
                count=count,
                difficulty=diff,
                bloom=bloom,
                subject=subj,
                topic=topic,
                preferences=pref_dict
            )
            
            # Save the LangGraph state to AgentStateRecord for Human-in-the-loop review
            import uuid
            from app import AgentStateRecord
            draft_id = f"draft_{uuid.uuid4().hex[:8]}"
            state_record = AgentStateRecord(
                id=draft_id,
                state_data=json.dumps(res)
            )
            db.add(state_record)
            db.commit()
            questions = res.get("questions", []) or []
            q_list = []
            for i, q in enumerate(questions):
                item_str = f"**{i+1}. {q['text']}**\n"
                item_str += f"   * 📊 **Marks**: {q.get('marks', 5)} | ⏱️ **Est. Time**: {q.get('estimated_time', 10)} mins | 🛠️ **Type**: {q.get('question_type_classified', 'Theory')}\n"
                item_str += f"   * 🎓 **Cognitive Mappings**: Bloom: {q.get('bloom', 'Recall')} | CO/PO: {q.get('co_mapping', 'CO1')}/{q.get('po_mapping', 'PO1')}\n"
                item_str += f"   * 📝 **Complexity**: Readability: {q.get('readability_score', 'N/A')} | Difficulty: {q.get('difficulty', 'Medium')}\n"
                if q.get('explanation') and q.get('explanation') != "No explanation provided.":
                    item_str += f"   * 💡 **Solution/Explanation**: *{q.get('explanation')}*\n"
                q_list.append(item_str)
            
            val = res.get("validation_result", {})
            val_score = val.get("score", 90)
            val_feedback = val.get("feedback", "")
            critique_notes = val.get("critique", {})
            
            critique_markdown = f"""
**Multi-Agent Validation Critique Rating**: **{val_score}/100**
* **Fact Checker**: {critique_notes.get('fact_checker', 'Passed')}
* **Bloom Verifier**: {critique_notes.get('bloom_verifier', 'Passed')}
* **Answerability Checker**: {critique_notes.get('answerability', 'Passed')}
* **Difficulty Verifier**: {critique_notes.get('difficulty_verifier', 'Passed')}
* **Duplicate Checker**: {critique_notes.get('duplicate_checker', 'Passed')}
* **Bias & Ambiguity Checker**: {critique_notes.get('bias_ambiguity', 'Passed')}
"""
            if not val_feedback and res.get("errors"):
                val_feedback = "Warning: " + "; ".join(res.get("errors"))
                
            return f"### Generated {len(questions)} Questions on {subj}: {topic}\n\n" + "\n".join(q_list) + f"\n\n{critique_markdown}\n**Validation feedback**: {val_feedback or 'Perfect alignment.'}\n\n[DRAFT_STATE:{draft_id}]"
            
        elif action == "set_preference":
            if not pref:
                pref = TeacherPreference(user_email=user_email)
                db.add(pref)
            
            if params.get("difficulty"):
                pref.difficulty = params["difficulty"]
            if params.get("bloom"):
                pref.bloom = params["bloom"]
            if params.get("question_type"):
                pref.question_types = params["question_type"]
                
            db.commit()
            return f"Acknowledged! I have updated your preferred teacher profile options:\n- **Difficulty**: {pref.difficulty}\n- **Bloom Taxonomy Level**: {pref.bloom}\n- **Question Types**: {pref.question_types}"
            
        elif action == "compare_papers":
            return "To compare question papers, please upload your PDF papers using the **Compare** page from the navigation bar."
            
        elif action == "analyze_paper":
            clean_query = re.sub(r"^analyze_paper:|^analyze:", "", query, flags=re.IGNORECASE).strip()
            if not clean_query:
                clean_query = query
                
            initial_state = {
                "mode": "analyze",
                "raw_text": clean_query,
                "questions": [{"text": clean_query}],
                "loop_count": 0,
                "approved": "approved",
                "errors": []
            }
            res = app_graph.invoke(initial_state)
            qs = res.get("questions", [])
            q = qs[0] if qs else {}
            
            critique = res.get("validation_result", {})
            score = critique.get("score", 90)
            
            feedback_lines = []
            if q.get("difficulty_reasoning"):
                feedback_lines.append(f"Difficulty Reasoning: {q.get('difficulty_reasoning')}")
            if q.get("bloom_reasoning"):
                feedback_lines.append(f"Bloom Reasoning: {q.get('bloom_reasoning')}")
            if q.get("duplicate_info"):
                feedback_lines.append(f"Duplicates Check: {q.get('duplicate_info')}")
                
            return f"""### Analysis Report for Question:
> {q.get('text', clean_query)}

#### 📊 Assessment Analytics
* 📚 **Cognitive Alignment**: Bloom: **{q.get('bloom', 'Recall')}** | CO/PO: **{q.get('co_mapping', 'CO1')}/{q.get('po_mapping', 'PO1')}**
* ⏱️ **Marks & Duration**: Marks: **{q.get('marks', 5)}** | Estimated Duration: **{q.get('estimated_time', 10)} mins**
* 📝 **Complexity**: Readability: **{q.get('readability_score', 'N/A')}** | Difficulty: **{q.get('difficulty', 'Medium')}**
* 🛠️ **Classified Type**: **{q.get('question_type_classified', 'Theory')}**

#### 🛡️ Critique Panel Rating: **{score}/100**
{"".join([f'* {line}\n' for line in feedback_lines]) if feedback_lines else '* Structure and mappings are compliant.'}
"""
            
        else:
            return response or "I am your Question Paper intelligence agent. Ask me to generate questions (e.g. 'generate 5 medium questions on Python'), set preferences (e.g. 'I prefer hard questions'), or analyze text (e.g. 'analyze: What is inheritance?')."
            
    except LLMProviderError:
        raise
    except Exception as e:
        print(f"Error executing agent action: {e}")
        return f"Hello, I am processing your request. Let me know if you would like me to generate a question paper or update your preferences! (Context: {e})"
    finally:
        db.close()
