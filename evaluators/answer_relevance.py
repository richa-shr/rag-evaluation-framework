import json
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL, GROQ_SLEEP_SECONDS, EMBEDDING_MODEL

client = Groq(api_key=GROQ_API_KEY)
embedder = SentenceTransformer(EMBEDDING_MODEL)

def _call_groq(prompt: str) -> str:
    time.sleep(GROQ_SLEEP_SECONDS)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content.strip()

def _generate_questions(answer: str) -> list[str]:
    prompt = f"""Given the following answer, generate 3 different questions that this answer could be responding to.
Return ONLY a JSON array of strings. No explanation, no markdown, no preamble.

Answer: {answer}

Example output format:
["question one?", "question two?", "question three?"]
"""
    raw = _call_groq(prompt)

    try:
        clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        return [answer]
    
def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))


def evaluate_answer_relevance(sample:dict)->dict:
    generated_qs=_generate_questions(sample["answer"])
    similarities=[]
    question=sample["question"]
    question_embeddings=embedder.encode(sample["question"])
    for qs in generated_qs:
        embedded_qs=embedder.encode(qs)
        sim=_cosine_similarity(question_embeddings,embedded_qs)
        similarities.append({
            "generated_question": qs,
            "similarity": round(sim, 3)
        })

    score=np.mean([sim["similarity"] for sim in similarities]) if similarities else 0.0
    return {
        "metric": "answer_relevance",
        "score": round(float(score), 3),
        "original_question": question,
        "breakdown": similarities
    }



