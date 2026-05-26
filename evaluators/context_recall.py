import json
import time
from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL, GROQ_SLEEP_SECONDS

client = Groq(api_key=GROQ_API_KEY)


def _call_groq(prompt: str) -> str:
    time.sleep(GROQ_SLEEP_SECONDS)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def _extract_statements(ground_truth: str) -> list[str]:
    prompt = f"""Break the following ground truth answer into individual factual statements.
Return ONLY a JSON array of strings. No explanation, no markdown, no preamble.

Ground truth: {ground_truth}

Example output format:
["statement one", "statement two", "statement three"]
"""
    raw = _call_groq(prompt)

    try:
        clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        return [ground_truth]


def _is_statement_supported(statement: str, context: list[str]) -> bool:
    context_text = "\n\n".join(context)
    prompt = f"""You are a strict fact-checker.

Context:
{context_text}

Statement: {statement}

Is this statement supported by the context above?
Reply with ONLY "yes" or "no". Nothing else."""

    result = _call_groq(prompt)
    return result.strip().lower() == "yes"


def evaluate_context_recall(sample: dict) -> dict:
    """
    Input:  sample with keys: question, context, answer, ground_truth
    Output: dict with score and breakdown
    """
    ground_truth = sample["ground_truth"]
    context = sample["context"]

    statements = _extract_statements(ground_truth)
    supported = 0
    breakdown = []

    for statement in statements:
        is_supported = _is_statement_supported(statement, context)
        if is_supported:
            supported += 1
        breakdown.append({
            "statement": statement,
            "supported": is_supported
        })

    score = supported / len(statements) if statements else 0.0

    return {
        "metric": "context_recall",
        "score": round(score, 3),
        "supported_statements": supported,
        "total_statements": len(statements),
        "breakdown": breakdown
    }