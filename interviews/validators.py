"""
Custom validators for interview-related model fields.

These validators ensure data integrity for scores and durations
across the interview system.
"""

from django.core.exceptions import ValidationError


def validate_score_range(value):
    """
    Ensure score is between 0 and 10.
    
    Args:
        value: The score value to validate.
        
    Raises:
        ValidationError: If score is outside the 0-10 range.
    """
    if value is not None and (value < 0 or value > 10):
        raise ValidationError(
            f'Score must be between 0 and 10, got {value}'
        )


def validate_positive_duration(value):
    """
    Ensure duration is positive (non-negative).
    
    Args:
        value: The duration value in seconds to validate.
        
    Raises:
        ValidationError: If duration is negative.
    """
    if value is not None and value < 0:
        raise ValidationError('Duration cannot be negative')
