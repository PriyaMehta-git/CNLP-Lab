"""Shared data loading, preprocessing and evaluation."""
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import train_test_split

SEED = 42
NEAR_DUP = 0.8  # character n-gram cosine similarity


def clean(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\d{10,}", " ", text)           # phone numbers
    text = re.sub(r"([a-z])\1{2,}", r"\1\1", text)  # yaaaar -> yaar
    text = re.sub(r"[^\w\s]", " ", text)
    # Stopwords and swear words are kept: they carry meaning in this task.
    return re.sub(r"\s+", " ", text).strip()


def read(path):
    df = pd.read_csv(path).rename(columns={"tweets": "text", "cyberbullying_type": "label"})
    df = df.dropna(subset=["text", "label"]).copy()
    df["clean"] = df.text.map(clean)
    return df[df.clean != ""].reset_index(drop=True)


def load_splits(train_path="data/train.csv", test_path="data/test.csv", verbose=True):
    train, test = read(train_path), read(test_path)
    log = [("usable training rows", len(train))]
    # 1) same text with different labels
    n_labels = train.groupby("clean").label.transform("nunique")
    train = train[n_labels == 1]
    log.append(("after removing conflicting labels", len(train)))
    # 2) repeated text
    train = train.drop_duplicates("clean")
    log.append(("after removing duplicates", len(train)))
    # 3) text that also appears in test
    train = train[~train.clean.isin(set(test.clean))].reset_index(drop=True)
    log.append(("after removing exact train-test overlap", len(train)))

    # Flag test rows that still closely resemble a training row. The test set is not changed.
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    a = vec.fit_transform(train.clean)
    test["near_dup"] = linear_kernel(vec.transform(test.clean), a).max(axis=1) >= NEAR_DUP

    tr, val = train_test_split(train, test_size=0.15, stratify=train.label, random_state=SEED)
    if verbose:
        for step, n in log:
            print(f"{step}: {n}")
        print(f"train={len(tr)} val={len(val)} test={len(test)} "
              f"(test near-duplicates: {test.near_dup.sum()})")
    return tr.reset_index(drop=True), val.reset_index(drop=True), test


def score(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p,
            "macro_recall": r, "macro_f1": f1}


def result_row(name, val, val_pred, test, test_pred):
    strict = ~test.near_dup.to_numpy()
    return {"model": name,
            "val_macro_f1": score(val.label, val_pred)["macro_f1"],
            **score(test.label, test_pred),
            "strict_accuracy": score(test.label[strict], test_pred[strict])["accuracy"],
            "strict_macro_f1": score(test.label[strict], test_pred[strict])["macro_f1"]}
