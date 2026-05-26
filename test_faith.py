from evaluators.faithfulness import evaluate_faithfulness

# ID 3 — bad context, hallucinated answer — should score LOW
sample_bad = {
    "question": "How does unsupervised learning differ from supervised learning?",
    "context": [
        "Reinforcement learning involves an agent learning by interacting with an environment.",
        "Deep learning uses neural networks with many layers."
    ],
    "answer": "Unsupervised learning uses neural networks while supervised learning uses traditional algorithms.",
    "ground_truth": "Unsupervised learning involves training on unlabeled data."
}

# ID 1 — good context, good answer — should score HIGH
sample_good = {
    "question": "What is supervised learning?",
    "context": [
        "Supervised learning is a machine learning paradigm where models are trained using labeled datasets.",
        "The goal is to learn a mapping function from inputs to outputs."
    ],
    "answer": "Supervised learning is when a model is trained on labeled data to learn a mapping from inputs to outputs.",
    "ground_truth": "Supervised learning is a type of machine learning where the model is trained on labeled data."
}

print("=== BAD SAMPLE ===")
print(evaluate_faithfulness(sample_bad))

print("\n=== GOOD SAMPLE ===")
print(evaluate_faithfulness(sample_good))