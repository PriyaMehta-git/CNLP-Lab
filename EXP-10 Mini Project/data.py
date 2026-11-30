"""Loading, cleaning and SentencePiece tokenization for English-Assamese."""
import re
import unicodedata
from pathlib import Path

import sentencepiece as spm
import torch

PAD, UNK, BOS, EOS = 0, 1, 2, 3
MAX_WORDS = 80
MAX_RATIO = 3.0


def clean(text):
    # NFC makes identical-looking Assamese characters use one encoding.
    # Joiner characters are kept because they can matter in Indic scripts.
    text = unicodedata.normalize("NFC", text).replace(chr(0xFEFF), "")
    return re.sub(r"\s+", " ", text).strip()


def read_pairs(folder, split):
    sides = []
    for lang in ("en", "as"):
        path = Path(folder) / f"en-as-{split}-{lang}.txt"
        lines = path.read_text(encoding="utf-8").split("\n")
        if lines[-1] == "":
            lines.pop()
        sides.append([clean(x) for x in lines])
    assert len(sides[0]) == len(sides[1]), f"{split}: the two files are not aligned"
    return list(zip(*sides))


def load_data(folder="data", verbose=True):
    train, valid, test = (read_pairs(folder, s) for s in ("train", "valid", "test"))
    log = [("original training pairs", len(train))]
    train = [(e, a) for e, a in train if e and a]
    log.append(("after removing empty pairs", len(train)))
    train = list(dict.fromkeys(train))
    log.append(("after removing duplicate pairs", len(train)))
    # Remove any sentence that also occurs in validation or test (either side).
    held_en = {e.lower() for e, _ in valid + test}
    held_as = {a for _, a in valid + test}
    train = [(e, a) for e, a in train if e.lower() not in held_en and a not in held_as]
    log.append(("after removing overlap with validation/test", len(train)))

    def good(e, a):
        x, y = len(e.split()), len(a.split())
        return max(x, y) <= MAX_WORDS and max(x, y) / min(x, y) <= MAX_RATIO

    train = [(e, a) for e, a in train if good(e, a)]
    log.append(("after length and ratio filtering", len(train)))
    if verbose:
        for step, n in log:
            print(f"{step}: {n}")
        print(f"validation pairs: {len(valid)}  test pairs: {len(test)}")
    return train, valid, test, log


def train_tokenizer(sentences, prefix, vocab_size):
    """SentencePiece is trained on training sentences only."""
    text_file = Path(f"{prefix}.txt")
    text_file.write_text("\n".join(sentences), encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(text_file), model_prefix=str(prefix), vocab_size=vocab_size,
        model_type="unigram", character_coverage=1.0, hard_vocab_limit=False,
        normalization_rule_name="identity",  # keep Assamese characters unchanged
        pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS, minloglevel=2)
    text_file.unlink()
    return load_tokenizer(prefix)


def load_tokenizer(prefix):
    return spm.SentencePieceProcessor(model_file=f"{prefix}.model")


def encode(tokenizer, text, max_len):
    return [BOS] + tokenizer.encode(text)[: max_len - 2] + [EOS]


def pad(seqs):
    out = torch.full((len(seqs), max(map(len, seqs))), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s)
    return out


def batches(pairs, batch_size, shuffle, generator=None):
    """Group similar lengths together to reduce padding."""
    if shuffle:
        order = torch.randperm(len(pairs), generator=generator).tolist()
        pool = batch_size * 50
        order = [i for k in range(0, len(order), pool)
                 for i in sorted(order[k:k + pool], key=lambda j: len(pairs[j][0]))]
    else:
        order = list(range(len(pairs)))
    groups = [order[k:k + batch_size] for k in range(0, len(order), batch_size)]
    if shuffle:
        groups = [groups[i] for i in torch.randperm(len(groups), generator=generator).tolist()]
    for g in groups:
        yield pad([pairs[i][0] for i in g]), pad([pairs[i][1] for i in g])
