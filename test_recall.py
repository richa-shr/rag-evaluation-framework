from evaluators.context_recall import evaluate_context_recall

# Good — context contains everything needed to answer
sample_good = {
    "question": "What is overfitting?",
    "context": [
        "Overfitting occurs when a model performs well on training data but poorly on unseen test data.",
        "A model that memorizes training examples including noise rather than learning general patterns is said to overfit."
    ],
    "answer": "",
    "ground_truth": "Overfitting occurs when a model learns the training data too well including its noise and fails to generalize to new data."
}

# Bad — context is completely irrelevant to the ground truth
sample_bad = {
    "question": "How does unsupervised learning differ from supervised learning?",
    "context": [
        "Reinforcement learning involves an agent learning by interacting with an environment.",
        "Deep learning uses neural networks with many layers."
    ],
    "answer": "",
    "ground_truth": "Unsupervised learning involves training on unlabeled data where the model must find structure on its own, unlike supervised learning which uses labeled data."
}

print("=== GOOD SAMPLE (relevant context, should score HIGH) ===")
print(evaluate_context_recall(sample_good))

print("\n=== BAD SAMPLE (irrelevant context, should score LOW) ===")
print(evaluate_context_recall(sample_bad))