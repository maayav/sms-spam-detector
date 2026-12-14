import csv
import pandas as pd
from sklearn.model_selection import train_test_split

def load_split():
    df = pd.read_csv("data/SMSSpamCollection", sep="\t" , names = ["label","text"], quoting=csv.QUOTE_NONE)

    y = (df["label"] == "spam").astype(int) #spam = 1 , ham = 0
    return train_test_split(df["text"] , y , test_size = 0.2 , random_state=42 , stratify = y)

# Accuracy = (TP + TN) / (TP + TN + FP + FN)
# Overall share of predictions (both ham and spam) that were right.

# Precision = TP / (TP + FP)
# Out of everything predicted as spam (1), what fraction actually was spam?

# Recall = TP / (TP + FN)
# Out of all actual spam (1) messages, what fraction did the model catch?

# F1 = 2 * (Precision * Recall) / (Precision + Recall)
# Harmonic mean of Precision and Recall (balances false alarms vs. missed spam).

