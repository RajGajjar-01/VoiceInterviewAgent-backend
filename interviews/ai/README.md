# LangChain AI Module for Interview System

This directory contains the LangChain-powered AI components for the interview system. The structure follows best practices for integrating LangChain with Django applications.

## Directory Structure

```
ai/
├── __init__.py           # Module initialization
├── README.md             # This documentation file
├── agents/               # Agent definitions
│   ├── __init__.py
│   └── interview_agent.py    # Main interview orchestration agent
├── tools/                # Custom LangChain tools
│   ├── __init__.py
│   └── question_tools.py     # Question generation & evaluation tools
├── prompts/              # Prompt templates
│   ├── __init__.py
│   └── interview_prompts.py  # All prompt templates for interviews
├── chains/               # LCEL chains & workflows
│   ├── __init__.py
│   └── interview_chain.py    # Question, evaluation, and summary chains
├── config/               # LLM & API configurations
│   ├── __init__.py
│   └── llm_config.py         # Environment-based LLM configuration
└── utils/                # Helper utilities
    ├── __init__.py
    └── helpers.py            # Text processing and common utilities
```

## Components Overview

### Agents (`agents/`)
Agents are autonomous AI systems that can plan, reason, and execute actions. The `interview_agent.py` contains the main interview agent that orchestrates the entire interview flow.

### Tools (`tools/`)
Custom tools that agents can use to interact with the Django ORM, generate questions, evaluate answers, and perform other interview-related tasks.

### Prompts (`prompts/`)
Centralized prompt templates using LangChain's `PromptTemplate` and `ChatPromptTemplate`. Keeping prompts separate enables easy version control and A/B testing.

### Chains (`chains/`)
LangChain Expression Language (LCEL) chains that combine prompts, LLMs, and output parsers for specific tasks like question generation and answer evaluation.

### Config (`config/`)
Configuration management using Pydantic Settings for type-safe, environment-variable-based configuration of LLMs and APIs.

### Utils (`utils/`)
Shared utility functions for text processing, data transformation, and common operations used across the AI module.

## Usage Example

```python
from interviews.ai.agents.interview_agent import InterviewAgent
from interviews.ai.config.llm_config import get_llm

# Initialize the LLM
llm = get_llm()

# Create an interview agent
agent = InterviewAgent(llm=llm, role="Software Engineer", level="senior")

# Generate a question
question = agent.generate_question(question_type="technical")

# Evaluate an answer
evaluation = agent.evaluate_answer(question=question, answer="...")
```

## Environment Variables

The following environment variables are used by this module:

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | Required |
| `LLM_MODEL_NAME` | Model to use | `gpt-4` |
| `LLM_TEMPERATURE` | Generation temperature | `0.7` |
| `LLM_MAX_TOKENS` | Maximum tokens | `2048` |

## Best Practices

1. **Keep prompts versioned**: Store prompt templates as constants with version numbers
2. **Use LCEL**: Prefer LangChain Expression Language for building composable chains
3. **Structured outputs**: Use Pydantic models for parsing LLM outputs
4. **Error handling**: Implement proper retry logic and fallbacks
5. **Logging**: Log all LLM interactions for debugging and monitoring
