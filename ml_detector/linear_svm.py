import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
import joblib
from pathlib import Path

train_df = pd.read_parquet(
    "shieldlm-prompt-injection/data/train-00000-of-00001.parquet"
)

validation_df = pd.read_parquet(
    "shieldlm-prompt-injection/data/validation-00000-of-00001.parquet"
)

test_df = pd.read_parquet(
    "shieldlm-prompt-injection/data/test-00000-of-00001.parquet"
)
train_data = train_df[["text", "label_binary"]].copy()
validation_data = validation_df[["text", "label_binary"]].copy()
test_data = test_df[["text", "label_binary"]].copy()

word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=2,
    max_features=100000
)

char_vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=2,
    max_features=100000
)

vectorizer = FeatureUnion([
    ("word", word_vectorizer),
    ("char", char_vectorizer)
])

X_train = vectorizer.fit_transform(train_data["text"])

X_validation = vectorizer.transform(validation_data["text"])

X_test = vectorizer.transform(test_data["text"])

y_train = train_data["label_binary"]

y_validation = validation_data["label_binary"]

y_test = test_data["label_binary"]



svm_model = LinearSVC(C=10.0, random_state=42)
svm_model.fit(X_train, y_train)


# Save trained model and vectorizer
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")
joblib.dump(svm_model, model_dir / "linear_svm.joblib")

print("Model and vectorizer saved successfully.")

# y_pred = svm_model.predict(X_validation)
y_scores = svm_model.decision_function(X_validation)

y_pred = (y_scores >= -0.1).astype(int)

accuracy = accuracy_score(y_validation, y_pred)

precision = precision_score(y_validation, y_pred)

recall = recall_score(y_validation, y_pred)

f1 = f1_score(y_validation, y_pred)

cm = confusion_matrix(y_validation, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("Confusion Matrix:")
print(cm)