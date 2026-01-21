import os
import tempfile
import time
import assemblyai as aai


def transcribe_audio(audio_file, language: str = "en", max_retries: int = 3) -> dict:
    """
    Transcribe audio file using AssemblyAI API with retry logic.
    
    Args:
        audio_file: Audio file to transcribe
        language: Language code (default: "en")
        max_retries: Maximum number of retry attempts (default: 3)
    
    Returns:
        Dictionary with transcription text and duration
    """
    api_key = os.getenv("ASSEMBLYAI_API_KEY")
    if not api_key:
        raise ValueError("ASSEMBLYAI_API_KEY is not set in environment variables")
    
    aai.settings.api_key = api_key
    transcriber = aai.Transcriber()
    
    tmp_path = None
    
    try:
        # Save uploaded file to a temporary file for AssemblyAI
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
            tmp.write(audio_file.read())
            tmp_path = tmp.name
        
        # Retry logic with exponential backoff
        for attempt in range(max_retries):
            try:
                config = aai.TranscriptionConfig(language_code=language)
                transcript = transcriber.transcribe(tmp_path, config=config)
                
                if transcript.status == aai.TranscriptStatus.error:
                    raise Exception(f"Transcription failed: {transcript.error}")
                
                # Success - return the result
                return {
                    "text": transcript.text or "",
                    "duration": transcript.audio_duration,
                }
                
            except Exception as e:
                error_msg = str(e).lower()
                
                # Check if it's a rate limit or transient error
                is_retryable = any(keyword in error_msg for keyword in [
                    'rate limit', 'too many requests', 'service unavailable',
                    'timeout', 'connection', 'temporary',
                    'internal server error', 'bad gateway', 'gateway timeout', '500', '502', '503', '504'
                ])
                
                if attempt < max_retries - 1 and is_retryable:
                    # Exponential backoff: 1s, 2s, 4s
                    wait_time = 2 ** attempt
                    print(f"Transcription attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    # Last attempt or non-retryable error
                    print(f"Final Transcription Error after {attempt + 1} attempts: {str(e)}")
                    raise Exception(f"AssemblyAI transcription failed after {attempt + 1} attempts: {str(e)}")
        
    finally:
        # Clean up temp file
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
