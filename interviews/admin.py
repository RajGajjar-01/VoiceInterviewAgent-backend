"""
Django Admin configuration for Interview System models.

Provides a comprehensive admin interface for managing interview sessions,
question-answer pairs, and session summaries with inline editing support.
"""

from django.contrib import admin

from .models import InterviewSession, QuestionAnswer, SessionSummary


class QuestionAnswerInline(admin.TabularInline):
    """Inline display of Q&A pairs within InterviewSession."""
    
    model = QuestionAnswer
    extra = 0
    fields = ['question_number', 'question_text', 'question_type', 'is_answered', 'score']
    readonly_fields = ['is_answered']
    can_delete = False
    ordering = ['question_number']
    
    def is_answered(self, obj):
        """Display answered status as checkmark or cross."""
        return obj.is_answered
    is_answered.boolean = True
    is_answered.short_description = 'Answered'


@admin.register(InterviewSession)
class InterviewSessionAdmin(admin.ModelAdmin):
    """Admin configuration for InterviewSession model."""
    
    list_display = [
        'id', 
        'role', 
        'level', 
        'status', 
        'started_at', 
        'total_questions',
        'current_question_number',
    ]
    list_filter = ['status', 'level', 'started_at']
    search_fields = ['role', 'id', 'user__username', 'user__email']
    readonly_fields = ['id', 'started_at', 'completed_at', 'duration', 'is_active']
    date_hierarchy = 'started_at'
    
    fieldsets = [
        ('Basic Info', {
            'fields': ['id', 'user', 'role', 'level']
        }),
        ('Status', {
            'fields': ['status', 'total_questions', 'current_question_number']
        }),
        ('Timestamps', {
            'fields': ['started_at', 'completed_at', 'duration', 'is_active'],
            'classes': ['collapse'],
        }),
    ]
    
    inlines = [QuestionAnswerInline]
    
    def duration(self, obj):
        """Format duration for display."""
        if obj.duration:
            total_seconds = int(obj.duration.total_seconds())
            hours, remainder = divmod(total_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)
            return f"{hours}h {minutes}m {seconds}s"
        return "-"
    duration.short_description = 'Duration'
    
    def is_active(self, obj):
        """Display active status."""
        return obj.is_active
    is_active.boolean = True
    is_active.short_description = 'Active'


@admin.register(QuestionAnswer)
class QuestionAnswerAdmin(admin.ModelAdmin):
    """Admin configuration for QuestionAnswer model."""
    
    list_display = [
        'session',
        'question_number',
        'question_type',
        'is_answered',
        'score',
        'asked_at',
    ]
    list_filter = ['question_type', 'asked_at', 'session__status']
    search_fields = ['question_text', 'session__role', 'answer_transcript']
    readonly_fields = ['id', 'asked_at', 'answered_at', 'is_answered', 'word_count']
    raw_id_fields = ['session']
    date_hierarchy = 'asked_at'
    
    fieldsets = [
        ('Question', {
            'fields': [
                'id',
                'session',
                'question_number',
                'question_type',
                'question_text',
                'asked_at',
            ]
        }),
        ('Answer', {
            'fields': [
                'answer_transcript',
                'answer_duration_seconds',
                'answered_at',
                'is_answered',
                'word_count',
            ]
        }),
        ('Evaluation', {
            'fields': ['score', 'feedback_text']
        }),
    ]
    
    def is_answered(self, obj):
        """Display answered status."""
        return obj.is_answered
    is_answered.boolean = True
    is_answered.short_description = 'Answered'
    
    def word_count(self, obj):
        """Display word count."""
        return obj.word_count
    word_count.short_description = 'Word Count'


@admin.register(SessionSummary)
class SessionSummaryAdmin(admin.ModelAdmin):
    """Admin configuration for SessionSummary model."""
    
    list_display = [
        'session',
        'overall_score',
        'percentage_display',
        'generated_at',
    ]
    list_filter = ['generated_at']
    search_fields = ['session__role', 'overall_feedback', 'recommendations']
    readonly_fields = ['id', 'generated_at', 'percentage']
    raw_id_fields = ['session']
    date_hierarchy = 'generated_at'
    
    fieldsets = [
        ('Session', {
            'fields': ['id', 'session']
        }),
        ('Overall Performance', {
            'fields': ['overall_score', 'percentage', 'overall_feedback']
        }),
        ('Details', {
            'fields': ['strengths', 'weaknesses', 'recommendations']
        }),
        ('Metadata', {
            'fields': ['generated_at'],
            'classes': ['collapse'],
        }),
    ]
    
    def percentage_display(self, obj):
        """Format percentage for list display."""
        return f"{obj.percentage:.1f}%"
    percentage_display.short_description = 'Percentage'
    
    def percentage(self, obj):
        """Format percentage for detail view."""
        return f"{obj.percentage:.2f}%"
    percentage.short_description = 'Score Percentage'
