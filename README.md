# AI Interviewer Backend

A robust Django-based backend for the AI Interview application, featuring advanced AI capabilities for conducting automated technical interviews.

## Features

- **RESTful API**: Built with Django Rest Framework (DRF) to serve the frontend.
- **AI Agent**: Powered by LangChain and LangGraph for managing interview flow and state.
- **Resume Parsing**: Extracts skills, experience, and keywords from PDF, DOCX, and TXT files.
- **Audio Transcription**: High-accuracy speech-to-text using AssemblyAI.
- **Dual LLM Strategy**: 
  - Primary: Google Gemini (via `langchain-google-genai`)
  - Fallback: HuggingFace Llama 3.3 70B (via `langchain-huggingface`)
- **Session Management**: Tracks interview progress, Q&A history, and provides detailed summaries.

## Tech Stack

- **Framework**: Django 6.0+, Django Rest Framework
- **AI/ML**: LangChain, LangGraph, Google Gemini, HuggingFace
- **Transcription**: AssemblyAI
- **Database**: SQLite (default), extensible to PostgreSQL
- **Package Manager**: UV (recommended) / Pip

## Prerequisites

- Python 3.13+
- [UV](https://github.com/astral-sh/uv) (optional, but recommended for dependency management)

## Setup

1. **Navigate to the backend directory:**
   ```bash
   cd backend
   ```

2. **Install dependencies:**
   If using `uv` (recommended):
   ```bash
   uv sync
   ```
   Or using standard `pip`:
   ```bash
   pip install .
   ```

3. **Configure Environment Variables:**
   Copy the example environment file:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and populate the following keys:
   - `DJANGO_SECRET_KEY`: A random string for security.
   - `GOOGLE_API_KEY`: API key for Google Gemini.
   - `HUGGINGFACE_API_KEY`: API key for HuggingFace Inference.
   - `ASSEMBLYAI_API_KEY`: API key for AssemblyAI transcription.

4. **Run Migrations:**
   Initialize the database:
   ```bash
   python manage.py migrate
   ```

5. **Start the Development Server:**
   ```bash
   python manage.py runserver
   ```
   The API will be available at `http://localhost:8000/api`.

## Project Structure

- `config/`: Main Django project configuration.
- `interviews/`: Core application logic.
  - `ai/`: specialized AI modules.
    - `agent.py`: LangGraph agent definition.
    - `chains.py`: LangChain runnable chains.
    - `resume_parser.py`: Resume parsing logic.
    - `transcription.py`: AssemblyAI integration.
  - `views.py`: API endpoints.
  - `models.py`: Database models.
