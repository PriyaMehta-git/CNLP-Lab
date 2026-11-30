"""Demo: python translate.py "I am going home ." """
import sys
from pathlib import Path

import torch

from data import clean, load_tokenizer
from decoding import translate
from models import build_model

sys.stdout.reconfigure(encoding="utf-8")
name = "transformer"
folder = Path(sys.argv[2] if len(sys.argv) > 2 else "results") / name
device = "cuda" if torch.cuda.is_available() else "cpu"
src_tok, tgt_tok = load_tokenizer(folder / "spm_en"), load_tokenizer(folder / "spm_as")
model = build_model(name, src_tok.get_piece_size(), tgt_tok.get_piece_size()).to(device)
model.load_state_dict(torch.load(folder / "model.pt", map_location=device, weights_only=True))


def show(text):
    result = translate(model, [clean(text)], src_tok, tgt_tok, device)[0]
    print(result)
    # also saved to a file, in case the terminal cannot display Assamese
    Path("translation.txt").write_text(f"{text}\n{result}\n", encoding="utf-8-sig")


if len(sys.argv) > 1:
    show(sys.argv[1])
else:
    while line := input("English (blank to quit): ").strip():
        show(line)
