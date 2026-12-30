import pandas as pd

from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load datasets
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

# Create the Naive Bayes model
nb_model = MultinomialNB(alpha=0.001)
# Train the model
nb_model.fit(X_train, y_train)

# Make predictions on validation data
# y_pred = nb_model.predict(X_validation)
y_prob = nb_model.predict_proba(X_validation)[:, 1]

y_pred = (y_prob >= 0.9).astype(int)

accuracy = accuracy_score(y_validation, y_pred)
precision = precision_score(y_validation, y_pred)
recall = recall_score(y_validation, y_pred)
f1 = f1_score(y_validation, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

cm = confusion_matrix(y_validation, y_pred)

print("Confusion Matrix:")
print(cm)



