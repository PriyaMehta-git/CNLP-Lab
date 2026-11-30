"""Exp 9: fine-tune a pretrained Transformer. Use a GPU (e.g. Google Colab).

    python transformer.py --model google/muril-base-cased
    python transformer.py --model xlm-roberta-base
"""
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import SEED, load_splits, result_row, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/muril-base-cased")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-len", type=int, default=96)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    out = Path("results")
    out.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    tr, val, test = load_splits()
    labels = sorted(tr.label.unique())
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels)).to(device)

    def collate(rows):
        texts, ys = zip(*rows)
        enc = tok(list(texts), padding=True, truncation=True,
                  max_length=args.max_len, return_tensors="pt")
        enc["labels"] = torch.tensor(ys)
        return enc

    def loader(df, shuffle=False):
        data = [(t, labels.index(c)) for t, c in zip(df.clean, df.label)]
        return DataLoader(data, batch_size=args.batch, shuffle=shuffle, collate_fn=collate)

    def predict(dl):
        model.eval()
        ids = []
        with torch.no_grad():
            for batch in dl:
                batch.pop("labels")
                ids += model(**batch.to(device)).logits.argmax(1).tolist()
        return np.array([labels[i] for i in ids])

    train_dl = loader(tr, shuffle=True)
    steps = len(train_dl) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    best, best_state = -1.0, None
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for batch in train_dl:
            opt.zero_grad()
            loss = model(**batch.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        f1 = score(val.label, predict(loader(val)))["macro_f1"]
        print(f"epoch {epoch + 1}: loss={total / len(train_dl):.4f} val_macro_f1={f1:.4f}")
        if f1 > best:
            best = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    name = args.model.rstrip("/").split("/")[-1]
    val_pred, test_pred = predict(loader(val)), predict(loader(test))
    table = pd.DataFrame([result_row(name, val, val_pred, test, test_pred)])
    table.to_csv(out / f"metrics_{name}.csv", index=False)
    (out / f"report_{name}.txt").write_text(
        classification_report(test.label, test_pred, labels=labels, digits=4, zero_division=0))
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
