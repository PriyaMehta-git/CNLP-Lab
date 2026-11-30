"""Exp 9: train and compare classical ML models and a BiLSTM."""
import random
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_union
from sklearn.svm import LinearSVC

from common import SEED, load_splits, result_row, score

MAX_LEN = 50
OUT = Path("results")


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def pipeline(model):
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        # character n-grams cope with Hinglish spelling variation
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
    )
    return Pipeline([("features", features), ("model", model)])


def classic_models():
    return {
        "Naive Bayes": MultinomialNB(alpha=0.3),
        "Logistic Regression": LogisticRegression(C=5, max_iter=2000),
        "Linear SVM": LinearSVC(C=0.5),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
    }


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, n_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 100, padding_idx=0)
        self.lstm = nn.LSTM(100, 96, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(192, n_classes)

    def forward(self, x):
        lengths = (x != 0).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.fc(self.drop(torch.cat([h[-2], h[-1]], dim=1)))


def encode(texts, vocab):
    out = torch.zeros(len(texts), MAX_LEN, dtype=torch.long)  # 0 = padding
    for i, text in enumerate(texts):
        ids = [vocab.get(w, 1) for w in text.split()][:MAX_LEN]  # 1 = unknown
        out[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


def predict_lstm(model, x, labels):
    model.eval()
    with torch.no_grad():
        ids = torch.cat([model(b).argmax(1) for b in x.split(256)])
    return np.array([labels[i] for i in ids.tolist()])


def train_lstm(tr, val, labels, epochs=15, patience=3):
    set_seed()
    counts = pd.Series(" ".join(tr.clean).split()).value_counts()  # training text only
    vocab = {w: i + 2 for i, w in enumerate(counts[counts >= 2].index)}
    x, xv = encode(tr.clean, vocab), encode(val.clean, vocab)
    y = torch.tensor([labels.index(c) for c in tr.label])
    model = BiLSTM(len(vocab) + 2, len(labels))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x)).split(64):
            opt.zero_grad()
            # randomly hide words so the model learns to handle unknown tokens
            batch = x[idx].clone()
            batch[(torch.rand(batch.shape) < 0.05) & (batch != 0)] = 1
            loss = loss_fn(model(batch), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        f1 = score(val.label, predict_lstm(model, xv, labels))["macro_f1"]
        history.append({"epoch": epoch + 1, "train_loss": total / len(x), "val_macro_f1": f1})
        print(f"  epoch {epoch + 1}: loss={total / len(x):.4f} val_macro_f1={f1:.4f}")
        if f1 > best:
            best, wait = f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(OUT / "bilstm_history.csv", index=False)
    return model, vocab


def main():
    set_seed()
    OUT.mkdir(exist_ok=True)
    tr, val, test = load_splits()
    labels = sorted(tr.label.unique())

    counts = pd.DataFrame({"train": tr.label.value_counts(), "val": val.label.value_counts(),
                           "test": test.label.value_counts()}).loc[labels]
    counts.plot(kind="bar", figsize=(9, 5), title="Class distribution after cleaning")
    plt.tight_layout()
    plt.savefig(OUT / "class_distribution.png", dpi=150)
    plt.close()

    rows, preds, fitted = [], {}, {}
    for name, model in classic_models().items():
        print(f"Training {name}")
        fitted[name] = pipeline(model).fit(tr.clean, tr.label)
        preds[name] = fitted[name].predict(test.clean)
        rows.append(result_row(name, val, fitted[name].predict(val.clean), test, preds[name]))

    print("Training BiLSTM")
    lstm, vocab = train_lstm(tr, val, labels)
    preds["BiLSTM"] = predict_lstm(lstm, encode(test.clean, vocab), labels)
    val_pred = predict_lstm(lstm, encode(val.clean, vocab), labels)
    rows.append(result_row("BiLSTM", val, val_pred, test, preds["BiLSTM"]))

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metrics.csv", index=False)
    print("\n" + table.round(4).to_string(index=False))

    fig, axes = plt.subplots(2, 3, figsize=(19, 12))
    for ax, (name, pred) in zip(axes.flat, preds.items()):
        ConfusionMatrixDisplay.from_predictions(
            test.label, pred, labels=labels, ax=ax, xticks_rotation=90, colorbar=False)
        ax.set_title(name)
        report = classification_report(test.label, pred, labels=labels, digits=4, zero_division=0)
        (OUT / f"report_{name.lower().replace(' ', '_')}.txt").write_text(report)
    axes.flat[-1].axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrices.png", dpi=120)
    plt.close()

    ax = table.set_index("model")[["macro_f1", "strict_macro_f1"]].plot(
        kind="bar", figsize=(10, 5), ylim=(0, 1), title="Test macro-F1")
    ax.legend(["full test set", "without near-duplicates"], loc="lower right")
    ax.set_xlabel("")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUT / "model_comparison.png", dpi=150)
    plt.close()

    # Choose the demo model on validation data, never on test data.
    classic = table[table.model.isin(fitted)]
    best = classic.loc[classic.val_macro_f1.idxmax(), "model"]
    joblib.dump(fitted[best], OUT / "best_model.joblib")
    pd.DataFrame({"text": test.text, "true": test.label, "predicted": preds[best],
                  "near_duplicate": test.near_dup}).query("true != predicted").to_csv(
        OUT / "errors.csv", index=False)
    print(f"Saved demo model: {best} (best validation macro-F1 among classical models)")


if __name__ == "__main__":
    main()
