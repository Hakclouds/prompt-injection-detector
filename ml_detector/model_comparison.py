import pandas as pd

results = {
    "Logistic Regression": {
        "alpha": 0.001,
        "threshold": 0.6,
        "accuracy": 98.50,
        "precision": 98.57,
        "recall": 97.12,
        "f1_score": 97.84,
        "false_positives": 40,
        "false_negatives": 82
    },

    "Naive Bayes": {
        "alpha": 0.01,
        "threshold": 0.9,
        "accuracy": 96.65,
        "precision": 94.56,
        "recall": 95.96,
        "f1_score": 95.25,
        "false_positives": 157,
        "false_negatives": 115
    },

    "Linear SVM": {
        "C": 10,
        "threshold": -0.1,
        "accuracy": 98.67,
        "precision": 98.48,
        "recall": 97.72,
        "f1_score": 98.09,
        "false_positives": 43,
        "false_negatives": 65
    }
}

df = pd.DataFrame(results).T

print("\nMODEL COMPARISON")
print("================")
print(df.to_string(float_format=lambda x: f"{x:.2f}"))