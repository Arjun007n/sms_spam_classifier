# SMS Spam Classifier

Trained on your `spam.csv` (5,572 SMS messages: 4,825 ham / 747 spam).

## Approach
- **Cleaning**: lowercase, mask URLs / long numbers / currency symbols, strip punctuation.
- **Features**: TF-IDF, unigrams + bigrams, `sublinear_tf=True`, English stop words removed.
- **Models compared**: Multinomial Naive Bayes, Logistic Regression, Linear SVM (all with an 80/20 stratified train/test split).

## Results (test set, 1,115 messages)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | 98.7% | 98.6% | 91.3% | 94.8% |
| Logistic Regression | 99.0% | 97.9% | 94.6% | 96.3% |
| **Linear SVM (best)** | **99.3%** | **99.3%** | **95.3%** | **97.3%** |

Linear SVM wins on F1-score and only misses 1 false positive (a ham message wrongly flagged) and 7 false negatives (spam that slipped through) out of 1,115 test messages. See `model_evaluation.png` for the metric comparison, ROC curves, and confusion matrix.

Top words pushing a message toward **spam**: `txt`, `reply`, `won`, `mobile`, `claim`, `text`, `stop`, `ringtone`, `sexy`.
Top words pushing toward **ham**: `ok`, `home`, `got`, `later`, `hey`, `lor`, `morning`.

## Files
- `train_spam_classifier.py` — full training/evaluation pipeline (run with `python3 train_spam_classifier.py`, needs `spam.csv` in the same folder)
- `predict.py` — load the saved model and classify new messages
- `best_spam_model.joblib` / `tfidf_vectorizer.joblib` — saved trained model + vectorizer
- `results.json` — full metrics for all three models
- `model_evaluation.png` — comparison chart, ROC curves, confusion matrix

## Using the model on new messages
```bash
python3 predict.py "Congratulations! You've WON a free prize, call now!"
```
or in Python:
```python
from predict import predict_messages
predict_messages(["Free entry! Text WIN to 80086", "hey can you call me back"])
```
Each prediction includes a confidence score.

## Notes / next steps
- The dataset is imbalanced (~13% spam), so F1-score (not just accuracy) was used to pick the winner.
- To improve further: try `SGDClassifier` with more granular threshold tuning, character n-grams (helps catch obfuscated spam like "fr33"), or a small transformer embedding model (e.g. sentence-transformers) instead of TF-IDF if you have GPU access.
