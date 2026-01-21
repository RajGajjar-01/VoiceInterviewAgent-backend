import os
from datetime import datetime

from django.utils import timezone
from rest_framework import status
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import MultiPartParser
from rest_framework.response import Response

from .ai.transcription import transcribe_audio
from .ai.agent import run_interview_agent
from .models import InterviewSession, QuestionAnswer


MAX_AUDIO_SIZE = 25 * 1024 * 1024

ROLE_MAPPING = {
    "software-engineer": "Software Engineer",
    "data-scientist": "Data Scientist",
    "product-manager": "Product Manager",
}


@api_view(["POST"])
@parser_classes([MultiPartParser])
def start_session_view(request):
    """Create a new interview session and return the session ID."""
    name = request.data.get("name", "").strip()
    email = request.data.get("email", "").strip()
    role_key = request.data.get("role", "software-engineer").strip()
    level = request.data.get("level", "mid").strip()
    resume_file = request.FILES.get("resume")

    if not name or not email:
        return Response(
            {"error": "Name and email are required"},
            status=status.HTTP_400_BAD_REQUEST
        )

    role = ROLE_MAPPING.get(role_key, "Software Engineer")

    resume_text = ""
    resume_analysis = {}

    if resume_file:
        try:
            from .ai.resume_parser import parse_resume, analyze_resume_with_llm
            
            max_size = 10 * 1024 * 1024  # 10MB
            if resume_file.size > max_size:
                return Response(
                    {"error": "Resume file too large. Maximum size is 10MB."},
                    status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
                )
            
            file_bytes = resume_file.read()
            resume_text = parse_resume(file_bytes, resume_file.name)
            resume_analysis = analyze_resume_with_llm(resume_text, role)
            
        except ValueError as e:
            return Response(
                {"error": str(e)},
                status=status.HTTP_400_BAD_REQUEST
            )
        except Exception as e:
            resume_text = ""
            resume_analysis = {}

    session = InterviewSession.objects.create(
        candidate_name=name,
        candidate_email=email,
        role=role,
        level=level,
        status="in_progress",
        total_questions=5,
        current_question_number=0,
        resume_text=resume_text,
        resume_analysis=resume_analysis,
    )

    response_data = {
        "session_id": str(session.id),
        "role": role,
        "level": session.get_level_display(),
        "message": f"Interview session started for {role} position.",
    }

    if resume_analysis:
        response_data["resume_skills"] = resume_analysis.get("skills", [])[:10]
        response_data["has_resume"] = True
    else:
        response_data["has_resume"] = False

    return Response(response_data)


@api_view(["POST"])
@parser_classes([MultiPartParser])
def transcribe_view(request):
    audio_file = request.FILES.get("audio")
    
    if not audio_file:
        return Response({"error": "No audio file provided"}, status=status.HTTP_400_BAD_REQUEST)
    
    if audio_file.size > MAX_AUDIO_SIZE:
        return Response({"error": "Audio file too large. Maximum size is 25MB."}, status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE)
    
    try:
        result = transcribe_audio(audio_file)
        return Response({"text": result["text"], "timestamp": timezone.now().isoformat()})
    except ValueError as e:
        return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return Response({"error": f"Transcription failed: {str(e)}"}, status=status.HTTP_503_SERVICE_UNAVAILABLE)


@api_view(["POST"])
def chat_view(request):
    message = request.data.get("message", "").strip()
    session_id = request.data.get("session_id")
    role_key = request.data.get("role", "software-engineer")
    
    if not message:
        return Response({"error": "Message cannot be empty"}, status=status.HTTP_400_BAD_REQUEST)
    
    role = ROLE_MAPPING.get(role_key, "Software Engineer")
    level = "Mid-Level"
    resume_context = ""
    
    session = None
    if session_id and session_id != "default":
        try:
            session = InterviewSession.objects.get(id=session_id)
            role = session.role
            level = session.get_level_display()
            session.current_question_number += 1
            session.save(update_fields=["current_question_number"])
            
            if session.resume_analysis:
                from .ai.resume_parser import get_resume_based_question_context
                resume_context = get_resume_based_question_context(
                    session.resume_analysis, role
                )
        except InterviewSession.DoesNotExist:
            pass
    
    try:
        question_number = session.current_question_number if session else 1
        
        result = run_interview_agent(
            session_id=session_id or "default",
            user_message=message,
            role=role,
            level=level,
            question_number=question_number,
            total_questions=session.total_questions if session else 5,
            resume_context=resume_context,
        )
        
        ai_response = result.get("text", "")
        
        if session:
            QuestionAnswer.objects.create(
                session=session,
                question_number=question_number,
                question_text=ai_response[:500] if ai_response else "",
                question_type="technical",
                answer_transcript=message,
                answered_at=timezone.now(),
            )
        
        return Response({
            "response": ai_response,
            "tool_calls": result.get("tool_calls", []),
            "timestamp": timezone.now().isoformat(),
            "question_number": question_number,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return Response({"error": "AI service error"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


@api_view(["POST"])
def complete_session_view(request, session_id):
    """Complete interview session and generate comprehensive summary with detailed evaluation."""
    try:
        session = InterviewSession.objects.get(id=session_id)
    except InterviewSession.DoesNotExist:
        return Response(
            {"error": "Interview session not found"},
            status=status.HTTP_404_NOT_FOUND
        )
    
    if session.status == "completed":
        # If already completed, return existing summary
        try:
            summary = session.summary
            return Response({
                "message": "Interview already completed",
                "summary": {
                    "overall_score": float(summary.overall_score),
                    "overall_feedback": summary.overall_feedback,
                    "strengths": summary.strengths,
                    "weaknesses": summary.weaknesses,
                    "criteria_scores": summary.criteria_scores,
                    "actionable_suggestions": summary.actionable_suggestions,
                    "recommendations": summary.recommendations,
                }
            })
        except Exception:
            pass
    
    # Mark session as completed
    session.mark_completed()
    
    # Generate summary using AI
    try:
        from .ai.tools import generate_session_summary
        from .models import SessionSummary
        
        summary_data = generate_session_summary(session_id=str(session_id))
        
        # Create or update SessionSummary
        summary, created = SessionSummary.objects.update_or_create(
            session=session,
            defaults={
                "overall_score": summary_data.get("overall_score", 0),
                "overall_feedback": summary_data.get("overall_feedback", ""),
                "strengths": summary_data.get("strengths", []),
                "weaknesses": summary_data.get("weaknesses", []),
                "recommendations": summary_data.get("recommendations", ""),
                "criteria_scores": summary_data.get("criteria_scores", {}),
                "actionable_suggestions": summary_data.get("actionable_suggestions", []),
            }
        )
        
        return Response({
            "message": "Interview completed successfully",
            "summary": {
                "overall_score": float(summary.overall_score),
                "overall_feedback": summary.overall_feedback,
                "strengths": summary.strengths,
                "weaknesses": summary.weaknesses,
                "criteria_scores": summary.criteria_scores,
                "actionable_suggestions": summary.actionable_suggestions,
                "recommendations": summary.recommendations,
            }
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return Response(
            {"error": f"Failed to generate summary: {str(e)}"},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )
