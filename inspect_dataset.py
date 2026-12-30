import pandas as pd
df = pd.read_parquet("shieldlm-prompt-injection/data/train-00000-of-00001.parquet")
# print(df.head())
# print(df.shape)
# print(df.columns)
# print(df.info())


# print(df["label_binary"].value_counts())
# print(df["label_category"].value_counts())

# print(df[["text", "label_binary", "label_category"]].sample(10))

# print(df["source"].value_counts())

# print(df["language"].value_counts())
# print(df["label_intent"].value_counts(dropna=False))

# print(df.isnull().sum())

# print("Duplicate records:", df["text"].duplicated().sum())

# print(pd.crosstab(df["label_binary"], df["label_category"]))

validation_df = pd.read_parquet(
    "shieldlm-prompt-injection/data/validation-00000-of-00001.parquet"
)

test_df = pd.read_parquet(
    "shieldlm-prompt-injection/data/test-00000-of-00001.parquet"
)

# train_texts = set(df["text"])
# validation_texts = set(validation_df["text"])
# test_texts = set(test_df["text"])

# print("TRAINING SOURCES")
# print(df["source"].value_counts())

# print("\nVALIDATION SOURCES")
# print(validation_df["source"].value_counts())

# print("\nTEST SOURCES")
# print(test_df["source"].value_counts())


train_data = df[["text", "label_binary", "label_category", "source"]].copy()

validation_data = validation_df[["text", "label_binary", "label_category", "source"]].copy()

test_data = test_df[["text", "label_binary", "label_category", "source"]].copy()


print("TRAINING")
print(train_data["label_binary"].value_counts(normalize=True) * 100)

print("\nVALIDATION")
print(validation_data["label_binary"].value_counts(normalize=True) * 100)

print("\nTEST")
print(test_data["label_binary"].value_counts(normalize=True) * 100)