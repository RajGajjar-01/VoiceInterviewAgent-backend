from typing import Any, Optional

from django.utils import timezone
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver

from interviews.models import InterviewSession, QuestionAnswer, SessionSummary

from .prompts import INTERVIEW_AGENT_SYSTEM_PROMPT
from .tools import evaluate_answer, generate_question, generate_session_summary
from .schemas import AnswerEvaluationSchema, QuestionGenerationSchema, SummaryGenerationSchema
from .helpers import safe_json_parse, get_llm


_checkpointer = MemorySaver()


def _create_tools_with_context(session_id: str, role: str, level: str) -> list[StructuredTool]:
    """
    Create tools with injected session context.
    Returns a list of StructuredTool instances.
    """

    def wrapped_generate_question(**kwargs: str) -> dict:
        kwargs.setdefault("role", role)
        kwargs.setdefault("level", level)
        return {"status": "success", "data": generate_question(**kwargs)}

    def wrapped_evaluate_answer(**kwargs: str) -> dict:
        kwargs.setdefault("role", role)
        kwargs.setdefault("level", level)
        return {"status": "success", "data": evaluate_answer(**kwargs)}

    def wrapped_generate_summary(**kwargs: str) -> dict:
        kwargs.setdefault("session_id", session_id)
        return {"status": "success", "data": generate_session_summary(**kwargs)}

    return [
        StructuredTool.from_function(
            func=wrapped_generate_question,
            name="generate_question",
            description=generate_question.__doc__,
            args_schema=QuestionGenerationSchema,
        ),
        StructuredTool.from_function(
            func=wrapped_evaluate_answer,
            name="evaluate_answer",
            description=evaluate_answer.__doc__,
            args_schema=AnswerEvaluationSchema,
        ),
        StructuredTool.from_function(
            func=wrapped_generate_summary,
            name="generate_session_summary",
            description=generate_session_summary.__doc__,
            args_schema=SummaryGenerationSchema,
        ),
    ]


def run_interview_agent(
    *,
    session_id: str,
    user_message: str,
    role: str,
    level: str,
    question_number: int = 1,
    total_questions: int = 5,
    resume_context: str = "",
) -> dict[str, str | list[dict[str, str | dict]]]:
    """
    Run interview agent using LangChain's create_agent with MemorySaver checkpointer.
    The checkpointer automatically handles conversation history including tool calls.
    
    Args:
        session_id: Unique session identifier
        user_message: User's message/answer
        role: Target job role
        level: Experience level
        question_number: Current question number
        total_questions: Total questions in interview
        resume_context: Context from resume analysis for personalized questions
    """
    try:
        llm = get_llm()

        tools = _create_tools_with_context(
            session_id=session_id,
            role=role,
            level=level,
        )

        agent = create_agent(
            model=llm,
            tools=tools,
            checkpointer=_checkpointer,
        )

        resume_section = ""
        if resume_context:
            resume_section = f"""## Candidate Resume Context
{resume_context}

Use this resume information to ask relevant, personalized questions about the candidate's experience and skills."""

        system_text = INTERVIEW_AGENT_SYSTEM_PROMPT.format(
            role=role,
            level=level,
            question_number=question_number,
            total_questions=total_questions,
            resume_context=resume_section,
        )

        messages = [SystemMessage(content=system_text)]
        messages.append(HumanMessage(content=user_message))

        thread_id = f"interview_{session_id}"

        final_text = ""

        for chunk in agent.stream(
            {"messages": messages},
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "session_id": session_id,
                }
            },
            stream_mode="updates",
        ):
            for node_name, node_output in chunk.items():
                if "messages" in node_output:
                    for msg in node_output["messages"]:
                        if isinstance(msg, AIMessage) and msg.content:
                            if isinstance(msg.content, list):
                                for block in msg.content:
                                    if isinstance(block, dict) and block.get("type") == "text":
                                        final_text = block.get("text", "")
                                        break
                            else:
                                final_text = msg.content

        if not final_text:
            final_text = "Thank you for your response."

        return {
            "text": final_text,
        }

    except ValueError as e:
        return {
            "text": "Configuration error. Please contact support.",
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "text": "I apologize, but I encountered an error. Please try again.",
        }
