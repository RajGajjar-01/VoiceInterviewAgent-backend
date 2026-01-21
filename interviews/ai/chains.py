from typing import Any
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from .prompts import (
    ANSWER_EVALUATION_TEMPLATE,
    QUESTION_GENERATION_TEMPLATE,
    FOLLOWUP_QUESTION_TEMPLATE,
    SESSION_SUMMARY_TEMPLATE,
)

def create_question_generation_chain(llm):
    return QUESTION_GENERATION_TEMPLATE | llm | StrOutputParser()

def create_followup_question_chain(llm):
    return FOLLOWUP_QUESTION_TEMPLATE | llm | StrOutputParser()

def create_answer_evaluation_chain(llm):
    return ANSWER_EVALUATION_TEMPLATE | llm | JsonOutputParser()

def create_summary_generation_chain(llm):
    return SESSION_SUMMARY_TEMPLATE | llm | JsonOutputParser()

def create_full_evaluation_chain(llm):
    evaluation_chain = create_answer_evaluation_chain(llm)
    followup_chain = create_followup_question_chain(llm)
    
    def combine_results(inputs: dict[str, Any]) -> dict[str, Any]:
        return {
            **inputs.get("evaluation", {}),
            "suggested_followup": inputs.get("followup", ""),
        }
    
    return (
        RunnablePassthrough.assign(
            evaluation=lambda x: evaluation_chain.invoke(x),
            followup=lambda x: followup_chain.invoke({
                "original_question": x.get("question_text", ""),
                "previous_answer": x.get("answer_transcript", ""),
                "role": x.get("role", ""),
                "level": x.get("level", ""),
            })
        )
        | combine_results
    )

CHAIN_REGISTRY = {
    "question_generation": create_question_generation_chain,
    "followup_question": create_followup_question_chain,
    "answer_evaluation": create_answer_evaluation_chain,
    "summary_generation": create_summary_generation_chain,
    "full_evaluation": create_full_evaluation_chain,
}

def get_chain(chain_name: str, llm=None):
    if chain_name not in CHAIN_REGISTRY:
        raise KeyError(f"Unknown chain: {chain_name}")
    
    if llm is None:
        from .helpers import get_llm
        llm = get_llm()
    
    return CHAIN_REGISTRY[chain_name](llm)
