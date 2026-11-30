"""Beam search and corpus metrics."""
import torch
from sacrebleu.metrics import BLEU, CHRF, TER

from data import BOS, EOS, PAD, encode, pad


@torch.no_grad()
def greedy(model, src_ids, device, max_len=100):
    src = pad(src_ids).to(device)
    memory = model.encode(src)
    out = torch.full((len(src_ids), 1), BOS, dtype=torch.long, device=device)
    done = torch.zeros(len(src_ids), dtype=torch.bool, device=device)
    for _ in range(max_len):
        nxt = model.decode(out, memory, src)[:, -1].argmax(-1).masked_fill(done, PAD)
        out = torch.cat([out, nxt.unsqueeze(1)], dim=1)
        done |= nxt == EOS
        if done.all():
            break
    return [row[1: row.index(EOS) if EOS in row else len(row)] for row in out.tolist()]


@torch.no_grad()
def beam_search(model, ids, device, beam=4, max_len=100, alpha=0.6):
    src = torch.tensor([ids], device=device)
    memory = model.encode(src)
    seqs = torch.tensor([[BOS]], device=device)
    scores = torch.zeros(1, device=device)
    finished = []
    for step in range(max_len):
        k = seqs.size(0)
        mem = tuple(m.expand(k, *m.shape[1:]) for m in memory)
        logp = model.decode(seqs, mem, src.expand(k, -1))[:, -1].log_softmax(-1)
        logp[:, [PAD, BOS]] = -1e9
        total = (scores.unsqueeze(1) + logp).flatten()
        top, idx = total.topk(beam * 2)
        keep_seqs, keep_scores = [], []
        for rank, (value, i) in enumerate(zip(top.tolist(), idx.tolist())):
            row, token = divmod(i, logp.size(1))
            if token == EOS:
                # only endings ranked within the beam count as finished
                if rank < beam:
                    finished.append((value / ((step + 1) ** alpha), seqs[row, 1:].tolist()))
            else:
                keep_seqs.append(torch.cat([seqs[row], torch.tensor([token], device=device)]))
                keep_scores.append(value)
            if len(keep_seqs) == beam:
                break
        if not keep_seqs:
            break
        # Log-probabilities only fall, so stop once no open beam can beat the best ending.
        if finished and max(finished)[0] >= max(keep_scores) / (max_len ** alpha):
            break
        seqs, scores = torch.stack(keep_seqs), torch.tensor(keep_scores, device=device)
    if not finished:
        finished = [(float(s) / (seqs.size(1) ** alpha), q[1:].tolist())
                    for s, q in zip(scores, seqs)]
    return max(finished)[1]


def translate(model, texts, src_tok, tgt_tok, device, beam=4, max_len=100, batch=64):
    model.eval()
    ids = [encode(src_tok, t, max_len) for t in texts]
    if beam > 1:
        out = [beam_search(model, x, device, beam, max_len) for x in ids]
    else:
        out = [y for k in range(0, len(ids), batch)
               for y in greedy(model, ids[k:k + batch], device, max_len)]
    return [tgt_tok.decode(y) for y in out]


def metrics(hypotheses, references):
    """BLEU and chrF: higher is better. TER: lower is better."""
    return {"BLEU": BLEU().corpus_score(hypotheses, [references]).score,
            "chrF": CHRF().corpus_score(hypotheses, [references]).score,
            "TER": TER().corpus_score(hypotheses, [references]).score}
