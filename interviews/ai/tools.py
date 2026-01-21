from typing import Any, Optional

from langchain_core.tools import StructuredTool

from .chains import create_answer_evaluation_chain, create_question_generation_chain, create_summary_generation_chain
from .helpers import get_llm
from .schemas import AnswerEvaluationSchema, QuestionGenerationSchema, SummaryGenerationSchema


def generate_question(
    role: str,
    level: str,
    question_type: str = "technical",
    question_number: int = 1,
    total_questions: int = 5,
) -> str:
    """
    Generate an interview question for a specific role and experience level.
    Call this when you need to create a new interview question for the candidate.
    Returns the question text.
    """
    chain = create_question_generation_chain(get_llm())
    return chain.invoke({
        "role": role,
        "level": level,
        "question_type": question_type,
        "question_number": question_number,
        "total_questions": total_questions,
        "previous_questions": "",
    })


def evaluate_answer(
    question_text: str,
    question_type: str,
    answer_transcript: str,
    role: str,
    level: str,
    answer_duration: Optional[float] = None,
) -> dict[str, Any]:
    """
    Evaluate a candidate's answer to an interview question.
    Call this after the candidate provides their answer to get score and feedback.
    Returns a dict with score, feedback, strengths, and improvements.
    """
    chain = create_answer_evaluation_chain(get_llm())
    return chain.invoke({
        "question_text": question_text,
        "question_type": question_type,
        "answer_transcript": answer_transcript,
        "role": role,
        "level": level,
        "answer_duration": answer_duration or 0,
        "word_count": len(answer_transcript.split()) if answer_transcript else 0,
    })


def generate_session_summary(session_id: str) -> dict[str, Any]:
    """
    Generate a comprehensive summary for a completed interview session.
    Call this when the interview is complete to get overall assessment.
    Returns a dict with overall_score, overall_feedback, strengths, weaknesses, and recommendations.
    """
    from django.shortcuts import get_object_or_404

    from interviews.models import InterviewSession

    session = get_object_or_404(InterviewSession, id=session_id)
    qa_pairs = session.qa_pairs.all()

    qa_summary_parts = []
    score_parts = []

    for qa in qa_pairs:
        qa_summary_parts.append(
            f"Q{qa.question_number} ({qa.question_type}): {qa.question_text}\n"
            f"A: {qa.answer_transcript[:500] if qa.answer_transcript else '[No answer]'}"
        )
        if qa.score:
            score_parts.append(f"Q{qa.question_number}: {qa.score}/10")

    chain = create_summary_generation_chain(get_llm())
    return chain.invoke({
        "role": session.role,
        "level": session.level,
        "total_questions": session.total_questions,
        "total_duration": str(session.duration) if session.duration else "N/A",
        "qa_summary": "\n\n".join(qa_summary_parts),
        "score_summary": ", ".join(score_parts) if score_parts else "No scores",
    })


def get_interview_tools() -> list[StructuredTool]:
    """
    Create and return a list of interview tools using StructuredTool.from_function().
    Follows the autolead pattern for tool registration.
    """
    return [
        StructuredTool.from_function(
            func=generate_question,
            name="generate_question",
            description=generate_question.__doc__,
            args_schema=QuestionGenerationSchema,
        ),
        StructuredTool.from_function(
            func=evaluate_answer,
            name="evaluate_answer",
            description=evaluate_answer.__doc__,
            args_schema=AnswerEvaluationSchema,
        ),
        StructuredTool.from_function(
            func=generate_session_summary,
            name="generate_session_summary",
            description=generate_session_summary.__doc__,
            args_schema=SummaryGenerationSchema,
        ),
    ]
