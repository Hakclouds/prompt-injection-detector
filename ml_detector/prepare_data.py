import pandas as pd
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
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

# Select relevant columns
train_data = train_df[["text", "label_binary"]].copy()
validation_data = validation_df[["text", "label_binary"]].copy()
test_data = test_df[["text", "label_binary"]].copy()

# vectorizer = TfidfVectorizer()
# vectorizer = TfidfVectorizer(ngram_range=(1, 2))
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
# print("Training matrix shape:", X_train.shape)

# print("Vocabulary size:", len(vectorizer.get_feature_names_out()))

# print("First prompt TF-IDF values:", X_train[0].toarray())


# print("First prompt:", train_data["text"].iloc[0])

# print("Non-zero TF-IDF values:", X_train[0].nnz)


# feature_names = vectorizer.get_feature_names_out()

# first_prompt_vector = X_train[0].toarray()[0]

# for index, score in enumerate(first_prompt_vector):
#     if score > 0:
#         print(feature_names[index], score)

X_validation = vectorizer.transform(validation_data["text"])
X_test = vectorizer.transform(test_data["text"])
print("Training:", X_train.shape)
print("Validation:", X_validation.shape)
print("Test:", X_test.shape)


y_train = train_data["label_binary"] #Our Logistic Regression model needs examples of prompts (X_train) and their corresponding correct labels (y_train) to learn how to distinguish benign prompts from malicious ones.
y_validation = validation_data["label_binary"]
y_test = test_data["label_binary"]


# print("Training labels:", y_train.shape)
# print("Validation labels:", y_validation.shape)
# print("Test labels:", y_test.shape)



model = LogisticRegression(
    alpha=0.001,
    max_iter=1000
)
model.fit(X_train, y_train)


feature_names = vectorizer.get_feature_names_out()

# y_pred = model.predict(X_validation)
y_prob = model.predict_proba(X_validation)[:, 1]
y_pred = (y_prob >= 0.6).astype(int)
accuracy = accuracy_score(y_validation, y_pred)

print("Accuracy:", accuracy)

precision = precision_score(y_validation, y_pred)

print("Precision:", precision)

recall = recall_score(y_validation, y_pred)

print("Recall:", recall)

f1 = f1_score(y_validation, y_pred)

print("F1-score:", f1)

cm = confusion_matrix(y_validation, y_pred)

print("Confusion Matrix:")
print(cm)






# Error analysis aftre the confusion matrix
# error_analysis = validation_df.copy()

# error_analysis["predicted"] = y_pred

# print(error_analysis.head())

# false_positives = error_analysis[
#     (error_analysis["label_binary"] == 0) &
#     (error_analysis["predicted"] == 1)
# ]

# false_negatives = error_analysis[
#     (error_analysis["label_binary"] == 1) &
#     (error_analysis["predicted"] == 0)
# ]

# print("False positives:", len(false_positives))
# print("False negatives:", len(false_negatives))

# print(
#     false_negatives[
#         ["text", "label_category", "label_intent", "source"]
#     ].head(5).to_string(index=False)
# )


# print(false_negatives["label_category"].value_counts())


# malicious_data = validation_df[validation_df["label_binary"] == 1]

# print(malicious_data["label_category"].value_counts())


# total_benign = (validation_df["label_binary"] == 0).sum()

# false_positive_rate = len(false_positives) / total_benign * 100

# print("Total benign:", total_benign)
# print("False positive rate:", false_positive_rate)

y_train_pred = model.predict(X_train)
y_validation_pred = model.predict(X_validation)

print("Training accuracy:", accuracy_score(y_train, y_train_pred))
print("Validation accuracy:", accuracy_score(y_validation, y_validation_pred))