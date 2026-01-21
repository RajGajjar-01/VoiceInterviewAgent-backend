import os
import re
from functools import lru_cache
from typing import Any, Optional

from langchain_google_genai import ChatGoogleGenerativeAI

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def truncate_text(text: str, max_length: int = 500, suffix: str = "...") -> str:
    if not text or len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix

def word_count(text: str) -> int:
    if not text:
        return 0
    return len(text.split())

def extract_keywords(text: str, min_length: int = 3) -> list[str]:
    if not text:
        return []
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    stopwords = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
        'for', 'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were',
        'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
        'will', 'would', 'could', 'should', 'may', 'might', 'must', 'shall',
        'this', 'that', 'these', 'those', 'it', 'its', 'they', 'them',
        'their', 'we', 'us', 'our', 'you', 'your', 'i', 'me', 'my',
    }
    keywords = [w for w in words if len(w) >= min_length and w not in stopwords]
    seen = set()
    return [k for k in keywords if not (k in seen or seen.add(k))]

def normalize_score(score: float, min_val: float = 0, max_val: float = 10) -> float:
    if max_val == min_val:
        return 0
    normalized = ((score - min_val) / (max_val - min_val)) * 100
    return max(0, min(100, normalized))

def calculate_average_score(scores: list[Optional[float]]) -> Optional[float]:
    valid_scores = [s for s in scores if s is not None]
    if not valid_scores:
        return None
    return sum(valid_scores) / len(valid_scores)

def format_duration(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "N/A"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs or not parts:
        parts.append(f"{secs}s")
    return " ".join(parts)

def safe_json_parse(text: str, default: Any = None) -> Any:
    import json
    if not text:
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass
    json_match = re.search(r'(\{[\s\S]*\}|\[[\s\S]*\])', text)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass
    return default

def build_qa_summary(qa_pairs) -> str:
    parts = []
    for qa in qa_pairs:
        answer_preview = truncate_text(qa.answer_transcript, 300) if qa.answer_transcript else "[No answer]"
        parts.append(
            f"**Q{qa.question_number}** ({qa.question_type}):\n"
            f"{qa.question_text}\n\n"
            f"**Answer:** {answer_preview}"
        )
    return "\n\n---\n\n".join(parts)

def validate_level(level: str) -> bool:
    valid_levels = {'entry', 'mid', 'senior', 'staff'}
    return level.lower() in valid_levels

def validate_question_type(question_type: str) -> bool:
    valid_types = {'technical', 'behavioral', 'situational', 'followup'}
    return question_type.lower() in valid_types

def get_llm(use_fallback: bool = False):
    """
    Get the primary LLM (Google Gemini) or fallback (Hugging Face Llama 70B).
    
    Args:
        use_fallback: If True, directly use the fallback model instead of primary
        
    Returns:
        LLM instance ready for use
    """
    if not use_fallback:
        try:
            api_key = os.getenv("GOOGLE_API_KEY")
            
            if api_key:
                return ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    temperature=0.2,
                    max_output_tokens=2000,
                    timeout=30,
                    google_api_key=api_key,
                )
        except Exception:
            pass
    
    return _get_fallback_llm()


def _get_fallback_llm():
    """
    Get the Hugging Face Llama 70B fallback model.
    Uses Hugging Face Inference API for Llama 3.3 70B.
    """
    from langchain_huggingface import HuggingFaceEndpoint
    
    hf_api_key = os.getenv("HUGGINGFACE_API_KEY")
    
    if not hf_api_key:
        raise ValueError(
            "No LLM available. Set GOOGLE_API_KEY or HUGGINGFACE_API_KEY in your environment."
        )
    
    return HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.3-70B-Instruct",
        huggingfacehub_api_token=hf_api_key,
        temperature=0.2,
        max_new_tokens=2000,
        timeout=60,
    )


def get_llm_with_fallback():
    """
    Get LLM with automatic fallback on failure.
    Tries primary (Gemini) first, falls back to Hugging Face Llama on error.
    
    Returns:
        LLM instance ready for use
    """
    try:
        return get_llm(use_fallback=False)
    except Exception:
        return get_llm(use_fallback=True)
