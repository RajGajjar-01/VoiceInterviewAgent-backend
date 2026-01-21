"""
Interview System Models.

This module contains the core models for tracking interview sessions,
question-answer pairs, and session summaries. Designed for AI-powered
interview platforms with speech-to-text integration.
"""

import uuid

from django.contrib.auth import get_user_model
from django.db import models
from django.utils import timezone

from .validators import validate_positive_duration, validate_score_range

User = get_user_model()


# =============================================================================
# Choice Constants
# =============================================================================

LEVEL_CHOICES = [
    ('entry', 'Entry Level'),
    ('mid', 'Mid Level'),
    ('senior', 'Senior Level'),
    ('staff', 'Staff Level'),
]

STATUS_CHOICES = [
    ('not_started', 'Not Started'),
    ('in_progress', 'In Progress'),
    ('completed', 'Completed'),
    ('abandoned', 'Abandoned'),
]

QUESTION_TYPE_CHOICES = [
    ('technical', 'Technical'),
    ('behavioral', 'Behavioral'),
    ('situational', 'Situational'),
    ('followup', 'Follow-up'),
]


# =============================================================================
# Models
# =============================================================================

class InterviewSession(models.Model):
    """
    Tracks each interview session from start to completion.
    
    An interview session represents a complete interview for a specific
    job role and level. It can be associated with a user or anonymous.
    """
    
    id = models.UUIDField(
        primary_key=True,
        default=uuid.uuid4,
        editable=False,
        help_text="Unique identifier for the interview session"
    )
    user = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='interview_sessions',
        help_text="User taking the interview (null for anonymous sessions)"
    )
    candidate_name = models.CharField(
        max_length=200,
        blank=True,
        help_text="Name of the candidate (for anonymous sessions)"
    )
    candidate_email = models.EmailField(
        blank=True,
        help_text="Email of the candidate (for anonymous sessions)"
    )
    role = models.CharField(
        max_length=200,
        help_text="Job role being interviewed for"
    )
    level = models.CharField(
        max_length=20,
        choices=LEVEL_CHOICES,
        help_text="Experience level for the interview"
    )
    status = models.CharField(
        max_length=20,
        choices=STATUS_CHOICES,
        default='not_started',
        help_text="Current status of the interview session"
    )
    started_at = models.DateTimeField(
        auto_now_add=True,
        help_text="When the interview session was created"
    )
    completed_at = models.DateTimeField(
        null=True,
        blank=True,
        help_text="When the interview was completed"
    )
    total_questions = models.PositiveIntegerField(
        default=0,
        help_text="Total number of questions in this interview"
    )
    current_question_number = models.PositiveIntegerField(
        default=0,
        help_text="Current question number the user is on"
    )
    resume_text = models.TextField(
        blank=True,
        help_text="Extracted text content from candidate's resume"
    )
    resume_analysis = models.JSONField(
        default=dict,
        blank=True,
        help_text="LLM-analyzed resume data including skills, experience, and areas to probe"
    )
    
    class Meta:
        ordering = ['-started_at']
        verbose_name = 'Interview Session'
        verbose_name_plural = 'Interview Sessions'
        indexes = [
            models.Index(fields=['status', 'started_at']),
        ]
    
    def __str__(self):
        return f"Interview: {self.role} ({self.level}) - {self.status}"
    
    @property
    def duration(self):
        """
        Calculate the duration of the interview.
        
        Returns:
            timedelta: Duration if completed, None otherwise.
        """
        if self.completed_at:
            return self.completed_at - self.started_at
        return None
    
    @property
    def is_active(self):
        """
        Check if the interview is currently in progress.
        
        Returns:
            bool: True if status is 'in_progress'.
        """
        return self.status == 'in_progress'
    
    def mark_completed(self):
        """
        Mark the interview session as completed.
        
        Sets status to 'completed' and records the completion time.
        """
        self.status = 'completed'
        self.completed_at = timezone.now()
        self.save(update_fields=['status', 'completed_at'])


class QuestionAnswer(models.Model):
    """
    Stores question-answer pairs together for optimized access.
    
    Questions and answers are stored together since they're always
    accessed as a pair. This model tracks the question, user's answer
    (via speech-to-text), and AI-generated feedback/scoring.
    """
    
    id = models.UUIDField(
        primary_key=True,
        default=uuid.uuid4,
        editable=False,
        help_text="Unique identifier for the Q&A pair"
    )
    session = models.ForeignKey(
        InterviewSession,
        on_delete=models.CASCADE,
        related_name='qa_pairs',
        help_text="The interview session this Q&A belongs to"
    )
    question_number = models.PositiveIntegerField(
        help_text="Order of this question in the interview"
    )
    question_text = models.TextField(
        help_text="The interview question text"
    )
    question_type = models.CharField(
        max_length=20,
        choices=QUESTION_TYPE_CHOICES,
        default='technical',
        help_text="Category of the question"
    )
    answer_transcript = models.TextField(
        blank=True,
        help_text="Speech-to-text transcript of user's answer"
    )
    answer_duration_seconds = models.FloatField(
        null=True,
        blank=True,
        validators=[validate_positive_duration],
        help_text="Duration of user's spoken answer in seconds"
    )
    score = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        null=True,
        blank=True,
        validators=[validate_score_range],
        help_text="AI-generated score for the answer (0-10)"
    )
    feedback_text = models.TextField(
        blank=True,
        help_text="AI-generated feedback on the answer"
    )
    asked_at = models.DateTimeField(
        auto_now_add=True,
        help_text="When the question was presented to the user"
    )
    answered_at = models.DateTimeField(
        null=True,
        blank=True,
        help_text="When the user completed their answer"
    )
    
    class Meta:
        ordering = ['question_number']
        verbose_name = 'Question & Answer'
        verbose_name_plural = 'Questions & Answers'
        unique_together = [['session', 'question_number']]
    
    def __str__(self):
        truncated = self.question_text[:50]
        return f"Q{self.question_number}: {truncated}..."
    
    @property
    def is_answered(self):
        """
        Check if the question has been answered.
        
        Returns:
            bool: True if answer_transcript is not empty.
        """
        return bool(self.answer_transcript)
    
    @property
    def word_count(self):
        """
        Count words in the answer transcript.
        
        Returns:
            int: Number of words in the answer, 0 if not answered.
        """
        if self.answer_transcript:
            return len(self.answer_transcript.split())
        return 0


class SessionSummary(models.Model):
    """
    Final comprehensive report after interview completion.
    
    Contains overall scoring, feedback, strengths/weaknesses analysis,
    and recommendations generated by AI after the interview concludes.
    """
    
    id = models.UUIDField(
        primary_key=True,
        default=uuid.uuid4,
        editable=False,
        help_text="Unique identifier for the summary"
    )
    session = models.OneToOneField(
        InterviewSession,
        on_delete=models.CASCADE,
        related_name='summary',
        help_text="The interview session this summary belongs to"
    )
    overall_score = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        help_text="Overall interview score (0-100)"
    )
    overall_feedback = models.TextField(
        help_text="Comprehensive feedback on the interview performance"
    )
    strengths = models.JSONField(
        default=list,
        help_text="List of identified strengths"
    )
    weaknesses = models.JSONField(
        default=list,
        help_text="List of areas for improvement"
    )
    recommendations = models.TextField(
        blank=True,
        help_text="Specific recommendations for improvement"
    )
    criteria_scores = models.JSONField(
        default=dict,
        blank=True,
        help_text="Breakdown of scores by criteria (Relevance, Completeness, Clarity, Technical Depth, Communication)"
    )
    actionable_suggestions = models.JSONField(
        default=list,
        blank=True,
        help_text="List of 2-3 specific actionable suggestions for improvement"
    )
    generated_at = models.DateTimeField(
        auto_now_add=True,
        help_text="When the summary was generated"
    )
    
    class Meta:
        ordering = ['-generated_at']
        verbose_name = 'Interview Summary'
        verbose_name_plural = 'Interview Summaries'
    
    def __str__(self):
        return f"Summary for {self.session.role} interview"
    
    @property
    def percentage(self):
        """
        Convert overall_score to percentage format.
        
        Returns:
            float: The score as a percentage (assuming max is 100).
        """
        if self.overall_score is not None:
            return float(self.overall_score)
        return 0.0
