# RAG Eval Framework

A lightweight framework to evaluate RAG pipeline outputs across 3 metrics, built as a minimal alternative to RAGAS.

## Metrics

- **Faithfulness** — is the answer supported by the retrieved context, or is the LLM hallucinating?
- **Answer Relevance** — is the answer actually addressing the question asked?
- **Context Recall** — does the retrieved context contain enough information to answer the question?

## Stack

- Python
- Groq API (Llama 3.3 70b) — LLM-as-judge for faithfulness and context recall
- sentence-transformers (all-MiniLM-L6-v2) — embedding-based scoring for answer relevance
- Streamlit — evaluation dashboard

## Project Structure

```
rag-eval-framework/
├── data/
│   └── test_dataset.json
├── evaluators/
│   ├── faithfulness.py
│   ├── answer_relevance.py
│   └── context_recall.py
├── core/
│   ├── runner.py
│   └── aggregator.py
├── dashboard/
│   └── app.py
├── config.py
├── main.py
└── README.md
```

## Setup

1. Clone the repo
2. Create a virtual environment and install dependencies:

```bash
pip install groq sentence-transformers python-dotenv streamlit
```

3. Create a `.env` file in the root:

```
GROQ_API_KEY=your_groq_key_here
```

4. Run the evaluator:

```bash
python main.py
```

## How It Works

Each sample in the dataset contains a `question`, `context` (retrieved chunks), `answer` (LLM generated), and `ground_truth`. The framework runs all 3 metrics on every sample and produces a score between 0 and 1 for each, along with a per-claim breakdown and an overall aggregate score.