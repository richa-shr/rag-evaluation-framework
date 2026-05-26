import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY=os.getenv("GROQ_API_KEY")
EMBEDDING_MODEL="all-MiniLM-L6-v2"
GROQ_MODEL= "llama-3.3-70b-versatile"

THRESHOLDS={
    "faithfulness" : 0.5,
    "answer_relevance": 0.5,
    "context_recall" :0.5

}

# Rate limiting — Groq free tier safety
GROQ_SLEEP_SECONDS = 2

# Cache path — avoid re-calling API on reruns
CACHE_PATH = "data/eval_cache.json"

# Dataset path
DATASET_PATH = "data/test_dataset.json"