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


def _extract_claims(answer: str) -> list[str]:
    prompt = f"""Break the following answer into individual factual claims.
Return ONLY a JSON array of strings. No explanation, no markdown, no preamble.

Answer: {answer}

Example output format:
["claim one", "claim two", "claim three"]
"""
    raw = _call_groq(prompt)

    try:
        # Strip markdown fences if model adds them
        clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        # Fallback: treat whole answer as one claim
        return [answer] 


def _is_supported(claim: str, context: list[str]) -> bool:
    context_text = "\n\n".join(context)
    prompt = f"""You are a strict fact-checker.

Context:
{context_text}

Claim: {claim}

Is this claim fully supported by the context above?
Reply with ONLY "yes" or "no". Nothing else."""

    result = _call_groq(prompt)
    return result.strip().lower() == "yes"



def evaluate_faithfulness(test_entry :dict) -> dict:
    claims= _extract_claims(test_entry['answer'])
    claims_length=len(claims)
    context=test_entry["context"]
    supported=0
    breakdown=[]
    for claim in claims:
        is_supported=_is_supported(claim,context)
        if is_supported:
            supported=supported+1
            breakdown.append({
            "claim": claim,
            "supported": is_supported
        })
            
    score=supported/claims_length

    return {
        "metric": "faithfulness",
        "score": round(score, 3),
        "supported_claims": supported,
        "total_claims": len(claims),
        "breakdown": breakdown
    }

    


