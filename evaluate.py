import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from data import load_split

# Load stratified split; X_test and y_test are evaluated once here as the final held-out check
X_train, X_test, y_train, y_test = load_split()

# Fit chosen CV winner on full training data, then run a single held-out test prediction
model = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(X_train, y_train)
pred = model.predict(X_test)

# Confusion matrix layout: rows = true [ham (0), spam (1)], cols = predicted [ham (0), spam (1)]
cm = confusion_matrix(y_test, pred)
print(cm)
print(classification_report(y_test, pred, target_names=["ham", "spam"], digits=4))

# Save confusion matrix chart for error analysis and README
ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot()
plt.savefig("images/confusion_matrix.png", dpi=200, bbox_inches="tight")

# Filter down to only misclassified messages (true != pred)
errors = pd.DataFrame({"text": X_test.values, "true": y_test.values, "pred": pred})
errors = errors[errors["true"] != errors["pred"]].copy()
errors["type"] = errors["pred"].map(
    {
        1: "false positive (ham flagged as spam)",
        0: "false negative (spam missed)",
    }
)

# Save mistakes to CSV, print counts (note the () on value_counts()), and display all error rows
errors.to_csv("errors.csv", index=False)
print(errors["type"].value_counts())
print(errors.to_string())