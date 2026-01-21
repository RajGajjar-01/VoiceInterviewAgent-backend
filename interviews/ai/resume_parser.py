"""
Resume Parser Module.

Parses resume files (PDF, DOCX, TXT) and extracts structured information
including skills, experience, and education for interview question generation.
"""

import io
import re
from typing import Any

from PyPDF2 import PdfReader
from docx import Document

from .helpers import get_llm


SKILL_CATEGORIES = {
    "Software Engineer": [
        "python", "javascript", "java", "c++", "golang", "rust", "typescript",
        "react", "angular", "vue", "node", "django", "flask", "fastapi",
        "sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
        "docker", "kubernetes", "aws", "gcp", "azure", "terraform",
        "git", "ci/cd", "jenkins", "github actions", "gitlab",
        "algorithms", "data structures", "system design", "microservices",
        "rest api", "graphql", "grpc", "websockets",
        "testing", "unit testing", "integration testing", "tdd",
        "agile", "scrum", "kanban",
    ],
    "Data Scientist": [
        "python", "r", "sql", "pandas", "numpy", "scipy", "matplotlib",
        "machine learning", "deep learning", "neural networks", "tensorflow",
        "pytorch", "keras", "scikit-learn", "xgboost", "lightgbm",
        "statistics", "probability", "hypothesis testing", "regression",
        "classification", "clustering", "nlp", "computer vision",
        "feature engineering", "data preprocessing", "data visualization",
        "tableau", "power bi", "jupyter", "spark", "hadoop",
        "a/b testing", "experiment design", "causal inference",
        "time series", "forecasting", "recommendation systems",
    ],
    "Product Manager": [
        "product strategy", "roadmap", "user research", "market research",
        "agile", "scrum", "kanban", "jira", "confluence", "asana", "trello",
        "user stories", "requirements", "prd", "specifications",    
        "analytics", "metrics", "kpis", "okrs", "data-driven",
        "a/b testing", "experimentation", "user interviews", "surveys",
        "stakeholder management", "cross-functional", "leadership",
        "prioritization", "backlog management", "sprint planning",
        "wireframing", "prototyping", "figma", "sketch", "miro",
        "sql", "data analysis", "tableau", "mixpanel", "amplitude", "google analytics",
    ],
}


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text content from a PDF file."""
    pdf_file = io.BytesIO(file_bytes)
    reader = PdfReader(pdf_file)
    text_parts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            text_parts.append(text)
    return "\n".join(text_parts)


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text content from a DOCX file."""
    docx_file = io.BytesIO(file_bytes)
    doc = Document(docx_file)
    text_parts = []
    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            text_parts.append(paragraph.text)
    return "\n".join(text_parts)


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Extract text content from a plain text file."""
    return file_bytes.decode("utf-8", errors="ignore")


def parse_resume(file_bytes: bytes, filename: str) -> str:
    """
    Parse resume file and extract text content.
    
    Args:
        file_bytes: Raw bytes of the resume file
        filename: Original filename with extension
        
    Returns:
        Extracted text content from the resume
    """
    filename_lower = filename.lower()
    
    if filename_lower.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    elif filename_lower.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    elif filename_lower.endswith(".txt"):
        return extract_text_from_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file format: {filename}. Please upload PDF, DOCX, or TXT.")


def extract_skills_for_role(resume_text: str, target_role: str) -> list[str]:
    """
    Extract skills from resume text that are relevant to the target role.
    
    Args:
        resume_text: Text content extracted from resume
        target_role: The target job role (e.g., "Software Engineer")
        
    Returns:
        List of relevant skills found in the resume
    """
    resume_lower = resume_text.lower()
    role_skills = SKILL_CATEGORIES.get(target_role, SKILL_CATEGORIES["Software Engineer"])
    
    found_skills = []
    for skill in role_skills:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, resume_lower, re.IGNORECASE):
            found_skills.append(skill)
    
    return found_skills


def analyze_resume_with_llm(resume_text: str, target_role: str) -> dict[str, Any]:
    """
    Use LLM to analyze resume and extract structured information.
    
    Args:
        resume_text: Text content extracted from resume
        target_role: The target job role
        
    Returns:
        Dictionary with extracted information including skills, experience, etc.
    """
    from .helpers import safe_json_parse
    
    llm = get_llm()
    
    prompt = f"""Analyze the following resume for a {target_role} position and extract key information.

Resume Content:
{resume_text[:4000]}

Provide your analysis in the following JSON format:
{{
    "skills": ["skill1", "skill2", ...],
    "experience_years": <estimated years of experience>,
    "experience_summary": "<brief summary of work experience>",
    "education": ["degree1", "degree2", ...],
    "key_projects": ["project1", "project2", ...],
    "strengths": ["strength1", "strength2", ...],
    "areas_to_probe": ["area1", "area2", ...]
}}

Focus on skills and experience relevant to the {target_role} role.
Return ONLY the JSON, no additional text."""

    response = llm.invoke(prompt)
    content = response.content if hasattr(response, "content") else str(response)
    
    result = safe_json_parse(content, {
        "skills": [],
        "experience_years": 0,
        "experience_summary": "",
        "education": [],
        "key_projects": [],
        "strengths": [],
        "areas_to_probe": [],
    })
    
    return result


def get_resume_based_question_context(resume_analysis: dict[str, Any], target_role: str) -> str:
    """
    Generate comprehensive context string for question generation based on resume analysis.
    
    This context is provided to the LLM to help generate personalized interview questions
    based on the candidate's background.
    
    Args:
        resume_analysis: Dictionary with analyzed resume data
        target_role: The target job role
        
    Returns:
        Context string to be used in question generation prompts
    """
    skills = resume_analysis.get("skills", [])
    experience = resume_analysis.get("experience_summary", "")
    experience_years = resume_analysis.get("experience_years", 0)
    education = resume_analysis.get("education", [])
    projects = resume_analysis.get("key_projects", [])
    strengths = resume_analysis.get("strengths", [])
    areas_to_probe = resume_analysis.get("areas_to_probe", [])
    
    context_parts = [
        "## CANDIDATE RESUME CONTEXT",
        f"**Target Role**: {target_role}",
        f"**Experience Level**: Approximately {experience_years} years" if experience_years else "",
    ]
    
    if skills:
        context_parts.append(f"**Technical Skills**: {', '.join(skills[:15])}")
    
    if experience:
        context_parts.append(f"**Experience Summary**: {experience[:300]}")
    
    if education:
        context_parts.append(f"**Education**: {', '.join(education[:3])}")
    
    if projects:
        project_text = "; ".join(projects[:4])
        context_parts.append(f"**Key Projects (ASK ABOUT THESE)**: {project_text}")
    
    if strengths:
        context_parts.append(f"**Candidate Strengths**: {', '.join(strengths[:5])}")
    
    if areas_to_probe:
        context_parts.append(f"**Areas to Probe Deeper**: {', '.join(areas_to_probe[:5])}")
    
    context_parts.append("")
    context_parts.append("**INSTRUCTIONS**: Use this resume context to ask 1-2 personalized questions about the candidate's specific projects or skills. Make questions relevant to their experience.")
    
    # Filter out empty strings
    return "\n".join(part for part in context_parts if part)
