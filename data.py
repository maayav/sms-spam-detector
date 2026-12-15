import csv
import pandas as pd
from sklearn.model_selection import train_test_split

def load_split():
    df = pd.read_csv("data/SMSSpamCollection", sep="\t" , names = ["label","text"], quoting=csv.QUOTE_NONE)

    y = (df["label"] == "spam").astype(int) #spam = 1 , ham = 0
    return train_test_split(df["text"] , y , test_size = 0.2 , random_state=42 , stratify = y)

