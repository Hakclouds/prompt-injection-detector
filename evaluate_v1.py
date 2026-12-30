
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

import detector_v1
from inspect_dataset import validation_data


# Generate predictions
y_pred = validation_data["text"].apply(detector_v1.detect)

# Get actual labels
y_true = validation_data["label_binary"]


# Evaluate performance
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1 Score:", f1_score(y_true, y_pred))





# Identify false negatives
evaluation_data = validation_data.copy()
evaluation_data["prediction"] = y_pred

false_negatives = evaluation_data[
    (evaluation_data["label_binary"] == 1) &
    (evaluation_data["prediction"] == 0)
]

print("\nTotal false negatives:", len(false_negatives))

# Display 10 missed prompts
for i, prompt in enumerate(false_negatives["text"].head(10), start=1):
    print(f"\nFalse Negative {i}:")
    print(prompt)
    print("-" * 80)

print("\nFALSE NEGATIVE CATEGORY ANALYSIS")

print(
    false_negatives[
        ["label_category", "source"]
    ].head(10).to_string(index=False)
)
