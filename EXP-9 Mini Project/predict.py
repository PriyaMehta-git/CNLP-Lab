"""Demo: python predict.py "your comment here"  (or run with no text for a prompt)."""
import sys

import joblib

from common import clean

model = joblib.load("results/best_model.joblib")


def show(text):
    cleaned = clean(text)
    if not cleaned:
        print("Please enter some text.")
        return
    print("Predicted class:", model.predict([cleaned])[0])


if len(sys.argv) > 1:
    show(" ".join(sys.argv[1:]))
else:
    while line := input("Comment (blank to quit): ").strip():
        show(line)
