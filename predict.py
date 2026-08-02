"""
Classify new SMS messages using the trained model.
"""

import sys
import joblib
from train_spam_classifier import clean_text

VECTORIZER_PATH = "tfidf_vectorizer.joblib"
MODEL_PATH = "best_spam_model.joblib"


# Load model only once
vectorizer = joblib.load(VECTORIZER_PATH)
model = joblib.load(MODEL_PATH)


def predict_messages(messages):
    cleaned = [clean_text(m) for m in messages]
    X = vectorizer.transform(cleaned)

    preds = model.predict(X)

    probs = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]

    results = []

    for i, msg in enumerate(messages):
        label = "SPAM" if preds[i] == 1 else "NOT SPAM"

        if probs is not None:
            confidence = probs[i] if label == "SPAM" else 1 - probs[i]
            print("\n--------------------------------")
            print("SMS:", msg)
            print("Prediction:", label)
            print(f"Confidence: {confidence:.2%}")
            print("--------------------------------\n")
            results.append((msg, label, confidence))
        else:
            print("\n--------------------------------")
            print("SMS:", msg)
            print("Prediction:", label)
            print("--------------------------------\n")
            results.append((msg, label))

    return results


if __name__ == "__main__":

    # Prediction from command line
    if len(sys.argv) > 1:
        predict_messages([" ".join(sys.argv[1:])])

    else:
        print("=" * 50)
        print("        SMS SPAM DETECTION SYSTEM")
        print("=" * 50)
        print("Type an SMS and press Enter.")
        print("Type 'exit' to quit.\n")

        while True:
            sms = input("Enter SMS: ")

            if sms.lower() == "exit":
                print("\nThank you for using the Spam Detector.")
                break

            if sms.strip() == "":
                print("Please enter a valid SMS.\n")
                continue

            predict_messages([sms])