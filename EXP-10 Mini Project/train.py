"""Train and evaluate one model.

    python train.py --model gru
    python train.py --model transformer
    python train.py --model transformer --smoke     (quick code check only)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from data import PAD, batches, encode, load_data, train_tokenizer
from decoding import metrics, translate
from models import build_model

SEED = 42
MAX_LEN = 100  # tokens


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["gru", "transformer"], required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--vocab", type=int, default=8000)
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--data", default="data")
    p.add_argument("--smoke", action="store_true", help="tiny run to check the code")
    args = p.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    if device == "cpu" and not args.smoke:
        print("Warning: full training on a CPU will be very slow. A GPU is recommended.")

    train, valid, test, log = load_data(args.data)
    out = Path("results_smoke" if args.smoke else "results") / args.model
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        train, valid, test = train[:2000], valid[:100], test[:100]
        args.epochs, args.vocab, args.beam = 1, 1000, 2

    src_tok = train_tokenizer([e for e, _ in train], out / "spm_en", args.vocab)
    tgt_tok = train_tokenizer([a for _, a in train], out / "spm_as", args.vocab)

    def numericalize(pairs):
        return [(encode(src_tok, e, MAX_LEN), encode(tgt_tok, a, MAX_LEN)) for e, a in pairs]

    train_ids, valid_ids = numericalize(train), numericalize(valid)
    model = build_model(args.model, src_tok.get_piece_size(), tgt_tok.get_piece_size()).to(device)
    n_params = sum(x.numel() for x in model.parameters())
    print(f"Parameters: {n_params:,}")

    base_lr = 1e-3 if args.model == "gru" else 7e-4
    warmup = 200 if args.model == "gru" else 2000
    if args.smoke:
        warmup = 10
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.98), weight_decay=0.01)
    # linear warm-up, then inverse square-root decay for the Transformer only
    decay = (lambda s: (warmup / s) ** 0.5) if args.model == "transformer" else (lambda s: 1.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else decay(s + 1))
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    generator = torch.Generator().manual_seed(SEED)

    def run_epoch(data, training):
        model.train(training)
        total, count = 0.0, 0
        with torch.set_grad_enabled(training):
            for src, tgt in batches(data, args.batch, training, generator):
                src, tgt = src.to(device), tgt.to(device)
                with torch.autocast(device_type=device, enabled=use_amp):
                    logits = model.decode(tgt[:, :-1], model.encode(src), src)
                    loss = loss_fn(logits.flatten(0, 1), tgt[:, 1:].flatten())
                if training:
                    opt.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                tokens = (tgt[:, 1:] != PAD).sum().item()
                total += loss.item() * tokens
                count += tokens
        return total / count

    best, wait, history, start = -1.0, 0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(train_ids, True)
        valid_loss = run_epoch(valid_ids, False)
        hyp = translate(model, [e for e, _ in valid], src_tok, tgt_tok, device, beam=1)
        scores = metrics(hyp, [a for _, a in valid])
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss, **scores})
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"epoch {epoch}: train_loss={train_loss:.3f} valid_loss={valid_loss:.3f} "
              f"BLEU={scores['BLEU']:.2f} chrF={scores['chrF']:.2f} "
              f"({(time.time() - start) / 60:.1f} min)", flush=True)
        # chrF is used for selection; it still gives a signal when BLEU is near zero.
        if scores["chrF"] > best:
            best, wait = scores["chrF"], 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            wait += 1
            if wait >= args.patience:
                print("Early stopping")
                break
    train_minutes = (time.time() - start) / 60

    model.load_state_dict(torch.load(out / "model.pt", map_location=device, weights_only=True))
    print("Translating the test set with beam search...")
    hyp = translate(model, [e for e, _ in test], src_tok, tgt_tok, device, beam=args.beam)
    result = {"model": args.model, **metrics(hyp, [a for _, a in test]),
              "best_valid_chrF": best, "parameters": n_params,
              "epochs_run": len(history), "train_minutes": round(train_minutes, 1)}
    (out / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame({"english": [e for e, _ in test], "reference": [a for _, a in test],
                  "translation": hyp}).to_csv(out / "test_translations.csv",
                                              index=False, encoding="utf-8-sig")
    pd.DataFrame(log, columns=["stage", "pairs"]).to_csv(out / "cleaning.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
