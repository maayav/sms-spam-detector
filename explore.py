import csv
import pandas as pd
from sklearn.model_selection import train_test_split

# Raw file has no header row and uses tabs; disable quoting so stray quotes in SMS text don't break rows
df = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    names=["label", "text"],
    quoting=csv.QUOTE_NONE,
)

# Sanity check row/column count (expecting 5574 rows, 2 cols)
print(df.shape)

# Check class distribution ("ham" vs "spam")
print(df["label"].value_counts())

# Measure message length in chars to see if spam runs longer/shorter than ham
df["length"] = df["text"].str.len()
print(df.groupby("label")["length"].describe())

# Pull random samples from each class to eyeball spam signals (links, numbers, promos, etc.)
print(df[df.label == "spam"].sample(10)["text"].to_string())
print(df[df.label == "ham"].sample(10)["text"].to_string())

# 80/20 split with fixed seed for reproducibility; stratify to preserve ham/spam ratio
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"],
)

# Verify split sizes and class balance across train and test
print(len(X_train), len(X_test))
print(y_train.value_counts(normalize=True))
print(y_test.value_counts(normalize=True))