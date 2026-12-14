import pandas as pd
from sklearn.model_selection import cross_validate , StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from data import load_split

# Evaluation metric formulas (y = 1 is spam, y = 0 is ham):
# Accuracy = (TP + TN) / (TP + TN + FP + FN)
# Overall share of predictions (both ham and spam) that were right.

# Precision = TP / (TP + FP)
# Out of everything predicted as spam (1), what fraction actually was spam?

# Recall = TP / (TP + FN)
# Out of all actual spam (1) messages, what fraction did the model catch?

# F1 = 2 * (Precision * Recall) / (Precision + Recall)
# Harmonic mean of Precision and Recall (balances false alarms vs. missed spam).


# Load stratified train/test split; keep X_test and y_test untouched until final test evaluation
X_train , X_test , y_train , y_test = load_split()

# Candidate classifiers: starts with a trivial "always ham" baseline, followed by real ML models
classifiers = {
    "Dummy (Baseline)" :DummyClassifier(strategy = "most_frequent"),
    "MultinomialNB":MultinomialNB(),
    "LogisticRegression":LogisticRegression(max_iter=1000),  # Higher max_iter helps convergence on sparse text
    "LinearSVC":LinearSVC(),
    "RandomForest":RandomForestClassifier(n_estimators=100,n_jobs=1,random_state=42),
}

# Vectorizer classes (instantiated fresh inside each fold so vocabulary fits only on training folds)
vectorizers = {"Count":CountVectorizer ,"Tfidf":TfidfVectorizer}

# 5-fold stratified splitter preserves class proportions (~spam/ham ratio) across every fold
cv = StratifiedKFold(n_splits=5 , shuffle = True , random_state=42)
rows = []

# Evaluate all 10 (classifier, vectorizer) combinations using leak-free cross-validation
for cname , clf in classifiers.items():
    for vname , vec in vectorizers.items():
        # Pipeline chains vectorizer + classifier so text transformation stays inside each fold
        pipe = make_pipeline(vec(),clf)
        res = cross_validate(pipe , X_train , y_train , cv = cv , scoring=["accuracy","precision", "recall","f1"])

        # Store mean scores across the 5 folds plus F1 standard deviation (fold-to-fold stability)
        rows.append({
            "classifier":cname , "vectorizer":vname,
            "accuracy":res['test_accuracy'].mean(),
            "precision":res['test_precision'].mean(),
            "recall": res['test_recall'].mean(),
            "f1":res["test_f1"].mean(),
            "f1_std":res["test_f1"].std(),
        })

# Sort models from highest to lowest mean F1, print rounded summary, and save CSV for reference
results = pd.DataFrame(rows).sort_values("f1",ascending=False)
print(results.round(4).to_string(index=False))
results.to_csv("cv_results.csv",index=False)