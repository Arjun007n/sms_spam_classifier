"""
SMS Spam Classifier
--------------------
Loads the SMS Spam Collection dataset, cleans it, builds TF-IDF features,
trains three classifiers (Multinomial Naive Bayes, Logistic Regression,
Linear SVM), evaluates them, and saves the best model + vectorizer to disk
for reuse.
"""

import re
import string
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.calibration import CalibratedClassifierCV

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load & clean data
# ---------------------------------------------------------------------------
def load_data(path="spam.csv"):
    df = pd.read_csv(path, encoding="latin-1")
    # The classic dataset has extra empty columns (Unnamed: 2/3/4)
    df = df.iloc[:, :2]
    df.columns = ["label", "text"]
    df = df.dropna(subset=["text"])
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])].reset_index(drop=True)
    df["label_num"] = (df["label"] == "spam").astype(int)
    return df


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " URL ", text)          # urls
    text = re.sub(r"\b\d{5,}\b", " LONGNUM ", text)             # long digit strings
    text = re.sub(r"[£$€]", " CURRENCY ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    df = load_data()
    print(f"Loaded {len(df)} messages "
          f"({(df.label=='spam').sum()} spam / {(df.label=='ham').sum()} ham)")

    df["clean_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label_num"],
        test_size=0.2, random_state=RANDOM_STATE, stratify=df["label_num"]
    )

    # -----------------------------------------------------------------
    # 2. TF-IDF vectorization
    # -----------------------------------------------------------------
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        stop_words="english",
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # -----------------------------------------------------------------
    # 3. Train models
    # -----------------------------------------------------------------
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.3),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", C=10, random_state=RANDOM_STATE
        ),
        "Linear SVM": LinearSVC(
            class_weight="balanced", C=1.0, random_state=RANDOM_STATE
        ),
    }

    results = {}
    roc_data = {}
    fitted_models = {}

    for name, clf in models.items():
        clf.fit(X_train_tfidf, y_train)
        fitted_models[name] = clf
        y_pred = clf.predict(X_test_tfidf)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "confusion_matrix": cm.tolist(),
        }

        # get scores for ROC curve
        if hasattr(clf, "predict_proba"):
            scores = clf.predict_proba(X_test_tfidf)[:, 1]
        else:
            scores = clf.decision_function(X_test_tfidf)
        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_data[name] = (fpr, tpr, auc(fpr, tpr))

        print(f"\n=== {name} ===")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-score : {f1:.4f}")
        print("Confusion matrix [ [TN FP] [FN TP] ]:")
        print(cm)
        print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    # -----------------------------------------------------------------
    # 4. Pick the best model (by F1, since classes are imbalanced)
    # -----------------------------------------------------------------
    best_name = max(results, key=lambda k: results[k]["f1"])
    best_model = fitted_models[best_name]
    print(f"\nBest model by F1-score: {best_name}")

    # Wrap SVM with calibration if it's the winner, so we can output probabilities too
    if best_name == "Linear SVM":
        calibrated = CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=1.0,
                                                        random_state=RANDOM_STATE), cv=3)
        calibrated.fit(X_train_tfidf, y_train)
        best_model = calibrated

    # -----------------------------------------------------------------
    # 5. Save artifacts
    # -----------------------------------------------------------------
    joblib.dump(vectorizer, "tfidf_vectorizer.joblib")
    joblib.dump(best_model, "best_spam_model.joblib")
    joblib.dump(fitted_models, "all_models.joblib")

    with open("results.json", "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)

    # -----------------------------------------------------------------
    # 6. Plots: model comparison + ROC curves + confusion matrix (best model)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # (a) Bar chart comparing metrics
    metrics = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(metrics))
    width = 0.25
    for i, (name, _) in enumerate(models.items()):
        vals = [results[name][m] for m in metrics]
        axes[0].bar(x + i * width, vals, width, label=name)
    axes[0].set_xticks(x + width)
    axes[0].set_xticklabels([m.capitalize() for m in metrics])
    axes[0].set_ylim(0.8, 1.0)
    axes[0].set_title("Model comparison")
    axes[0].legend(fontsize=8)

    # (b) ROC curves
    for name, (fpr, tpr, auc_val) in roc_data.items():
        axes[1].plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC curves")
    axes[1].legend(fontsize=8)

    # (c) Confusion matrix heatmap for best model
    cm = np.array(results[best_name]["confusion_matrix"])
    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_title(f"Confusion Matrix — {best_name}")
    axes[2].set_xticks([0, 1]); axes[2].set_xticklabels(["ham", "spam"])
    axes[2].set_yticks([0, 1]); axes[2].set_yticklabels(["ham", "spam"])
    axes[2].set_xlabel("Predicted"); axes[2].set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, cm[i, j], ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.tight_layout()
    plt.savefig("model_evaluation.png", dpi=150)
    print("\nSaved plot to model_evaluation.png")

    # -----------------------------------------------------------------
    # 7. Show top spam-indicative words (Logistic Regression coefficients)
    # -----------------------------------------------------------------
    lr = fitted_models["Logistic Regression"]
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = lr.coef_[0]
    top_spam_idx = np.argsort(coefs)[-20:][::-1]
    top_ham_idx = np.argsort(coefs)[:20]
    print("\nTop 20 words/phrases indicating SPAM:")
    print(", ".join(feature_names[top_spam_idx]))
    print("\nTop 20 words/phrases indicating HAM:")
    print(", ".join(feature_names[top_ham_idx]))

    return results, best_name


if __name__ == "__main__":
    main()
