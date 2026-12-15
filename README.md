# SMS Spam Detector

Detects spam in SMS messages with scikit-learn. I compared text vectorizers and classifiers with cross-validation, tested the best one once on a held-out test set, and analysed the messages it got wrong.

## Results

The best model is **MultinomialNB with CountVectorizer**, chosen by cross-validation on the training set only. It was then evaluated once on the test set (1,115 messages the model had never seen).

| Metric (spam class) | Test set |
|---|---|
| Accuracy | 98.48% |
| Precision | 97.83% |
| Recall | 90.60% |
| **F1** | **94.08%** |

![Confusion matrix](images/confusion_matrix.png)

|  | Predicted ham | Predicted spam |
|---|---|---|
| **Actually ham** | 963 | 3 |
| **Actually spam** | 14 | 135 |

- The model flagged 138 messages as spam, and 135 really were (precision).
- It caught 135 of the 149 real spam messages (recall).
- Only 3 of 966 real messages (0.3%) were wrongly flagged.
- A model that always says "ham" would score 86.6% accuracy and catch no spam, so accuracy alone is misleading here. I used F1 for the spam class to compare models.
- The test F1 (0.941) is close to the cross-validation F1 (0.944 ± 0.015), so the model selection did not overfit.

## Data

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) from the UCI Machine Learning Repository: 5,574 English messages, of which 4,827 are ham (legitimate) and 747 are spam (about 13%). See the dataset's own `readme` for its source and terms.

What I noticed when exploring it:
- Spam is longer: about 139 characters on average, against about 71 for ham, and spam lengths are very consistent.
- Spam typically contains prizes and money, urgency, phone numbers, short codes, and calls to action such as "TXT" or "Call".
- Ham is short and casual, with slang and abbreviations.
- The raw text is messy: some messages contain `&lt;#&gt;` and some currency signs appear as `?`.

**Split:** 80/20, stratified (so spam is about 13% of both sets), random seed 42, giving 4,459 training and 1,115 test messages.

## Method

1. **Explore** the data (`explore.py`).
2. **Compare** 5 classifiers x 2 vectorizers using 5-fold stratified cross-validation on the training set only (`compare.py`). Each vectorizer sits inside a pipeline, so it is refitted on each training fold and nothing leaks from the validation fold.
3. **Evaluate** the winner once on the test set, with a confusion matrix, a classification report, and a list of every wrong prediction (`evaluate.py`).

### Cross-validation results (training set)

| Classifier | Vectorizer | Accuracy | Precision | Recall | F1 | F1 std |
|---|---|---|---|---|---|---|
| MultinomialNB | Count | 0.9854 | 0.9753 | 0.9147 | **0.9438** | 0.0150 |
| LinearSVC | Tfidf | 0.9850 | 0.9819 | 0.9047 | 0.9417 | 0.0105 |
| LinearSVC | Count | 0.9836 | 0.9926 | 0.8847 | 0.9354 | 0.0088 |
| LogisticRegression | Count | 0.9812 | 0.9832 | 0.8746 | 0.9256 | 0.0122 |
| RandomForest | Tfidf | 0.9756 | 1.0000 | 0.8178 | 0.8996 | 0.0153 |
| RandomForest | Count | 0.9753 | 1.0000 | 0.8161 | 0.8983 | 0.0224 |
| LogisticRegression | Tfidf | 0.9668 | 0.9896 | 0.7610 | 0.8600 | 0.0126 |
| MultinomialNB | Tfidf | 0.9538 | 1.0000 | 0.6556 | 0.7915 | 0.0248 |
| Dummy (always ham) | Count / Tfidf | 0.8659 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Observations:
- The top two models (MultinomialNB + Count, LinearSVC + Tfidf) differ by less than one standard deviation, so I cannot say one is truly better. I picked the highest mean F1.
- All real models have 95 to 98.5% accuracy, but F1 ranges from 0.79 to 0.94. Accuracy hides the weak ones.
- Random forest never flagged a real message in these folds (precision 1.0) but missed about 1 spam message in 5.
- MultinomialNB does best with raw counts and worst with Tfidf. I did not investigate why.

## Error analysis

On the test set the model made **14 false negatives** (spam it missed) and **3 false positives** (real messages it flagged). This is my reading of the 17 errors in `errors.csv`:

| Group | Count | What they look like |
|---|---|---|
| Casual or flirty text with a commercial hook | 4 | Messages like "Hi babe its Chloe..." that mention costs (150p, £1.50), "text stop" or a website, or a casual note with a phone number |
| Dating and adult service ads | 4 | "text VIP to 83110", "Call 09090204448...", "txt back NAME and AGE" |
| Spam that looks like normal text | 4 | A horoscope-style message, a joke, a short thank-you and a for-sale ad. I cannot tell from the text why they are labelled spam |
| Messages that talk about spam or scams | 2 | Messages about premium-rate scams and SMS billing |
| Real messages flagged as spam | 3 | "Can u get pic msgs to your phone?", "Nokia phone is lovly..", and a job message. All use phone or mobile-service vocabulary |

Many of the missed spam messages contain real clues (prices, short codes, phone numbers). My guess is that each of these tokens is rare in the training data, so counting words gives them little weight. I did not test this.

## Limitations

- One dataset, one split, and one test set of 1,115 messages. With only 17 errors, the groups above are suggestive, not conclusive.
- The data is English SMS from a specific period, so the model may not work as well on today's messages or on other languages.
- I did not tune hyperparameters.

## Future work

- Add features for phone numbers, prices and short codes.
- Try character n-grams, which can capture tokens like "150p" and "£1.50".
- Tune the decision threshold or class weights to trade precision for recall, validated with cross-validation and not on the test set.

## How to run

```bash
git clone https://github.com/maayav/sms-spam-detector.git
cd sms-spam-detector
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas scikit-learn matplotlib
python explore.py     # explore the data and make the split
python compare.py     # cross-validated comparison (writes cv_results.csv)
python evaluate.py    # test-set evaluation (writes errors.csv and the confusion matrix)
```

## Credits

The approach of comparing many classifiers and vectorizers follows Vladislav Kopylov's tutorial ["Write SMS-spam detector with Scikit-learn"](https://kopilov-vlad.medium.com/detect-sms-spam-in-kaggle-with-scikit-learn-5f6afa7a3ca2) (listed in build-your-own-x). The stratified split, pipeline-based cross-validation, precision/recall/F1 evaluation, test-set protocol and error analysis are my own additions.