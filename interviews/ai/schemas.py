from typing import Optional

from pydantic import BaseModel, Field


class QuestionGenerationSchema(BaseModel):
    role: str = Field(description="The job role being interviewed for")
    level: str = Field(description="Experience level: entry, mid, senior, or staff")
    question_type: str = Field(default="technical", description="Type of question: technical, behavioral, situational, or followup")
    question_number: int = Field(default=1, description="Current question number")
    total_questions: int = Field(default=5, description="Total questions in the interview")


class AnswerEvaluationSchema(BaseModel):
    question_text: str = Field(description="The interview question that was asked")
    question_type: str = Field(description="Type of question: technical, behavioral, situational, or followup")
    answer_transcript: str = Field(description="The candidate's answer transcript")
    role: str = Field(description="The job role being interviewed for")
    level: str = Field(description="Experience level: entry, mid, senior, or staff")
    answer_duration: Optional[float] = Field(default=None, description="Answer duration in seconds")


class SummaryGenerationSchema(BaseModel):
    session_id: str = Field(description="UUID of the interview session to summarize")
