
import pandas as pd

from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load datasets
train_df = pd.read_parquet(
    "shieldlm-prompt-injection/data/train-00000-of-00001.parquet"
)

test_df = pd.read_parquet(
    "shieldlm-prompt-injection/data/test-00000-of-00001.parquet"
)

# 2. Select text and labels
train_data = train_df[["text", "label_binary"]].copy()
test_data = test_df[["text", "label_binary"]].copy()

# 3. Create TF-IDF vectorizers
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

# 4. Transform the datasets
X_train = vectorizer.fit_transform(train_data["text"])
X_test = vectorizer.transform(test_data["text"])

y_train = train_data["label_binary"]
y_test = test_data["label_binary"]

print("Training shape:", X_train.shape)
print("Test shape:", X_test.shape)


# 5. Create and train the three selected models
models = {
    "Logistic Regression": LogisticRegression(
        alpha=0.001,
        max_iter=1000
    ),

    "Naive Bayes": MultinomialNB(
        alpha=0.01
    ),

    "Linear SVM": LinearSVC(
        C=10,
        random_state=42
    )
}

thresholds = {
    "Logistic Regression": 0.6,
    "Naive Bayes": 0.9,
    "Linear SVM": -0.1
}


# 6. Train and evaluate each model
for name, model in models.items():

    model.fit(X_train, y_train)

    if name == "Linear SVM":
        scores = model.decision_function(X_test)
    else:
        scores = model.predict_proba(X_test)[:, 1]

    y_pred = (scores >= thresholds[name]).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)

    print("\n", "=" * 45)
    print(name)
    print("=" * 45)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)

    print("Confusion Matrix:")
    print(cm)


