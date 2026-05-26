from evaluators.answer_relevance import evaluate_answer_relevance

# Good — answer is directly on-topic
sample_good = {
    "question": "What is overfitting?",
    "context": [],
    "answer": "Overfitting is when a model memorizes training data including noise and fails to generalize to new data.",
    "ground_truth": ""
}

# Bad — answer is completely off-topic (talks about something else entirely)
sample_bad = {
    "question": "What is overfitting?",
    "context": [],
    "answer": "Regularization techniques like L1 and L2 add penalty terms to the loss function to discourage complex models.",
    "ground_truth": ""
}

print("=== GOOD SAMPLE (on-topic, should score HIGH) ===")
print(evaluate_answer_relevance(sample_good))

print("\n=== BAD SAMPLE (off-topic, should score LOW) ===")
print(evaluate_answer_relevance(sample_bad))