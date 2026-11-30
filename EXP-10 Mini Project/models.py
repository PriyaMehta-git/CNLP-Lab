"""GRU encoder-decoder with attention, and a small Transformer.

Both expose the same interface:
    encode(src)                   -> memory (tuple of tensors, batch first)
    decode(tgt_in, memory, src)   -> logits for every target position
"""
import math

import torch
from torch import nn

from data import PAD


class GRUAttention(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, emb=256, hidden=384, dropout=0.3):
        super().__init__()
        self.src_emb = nn.Embedding(src_vocab, emb, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, emb, padding_idx=PAD)
        self.encoder = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(hidden * 2, hidden)
        self.decoder = nn.GRU(emb, hidden, batch_first=True)
        # Luong-style "general" attention over the encoder states
        self.attn = nn.Linear(hidden * 2, hidden, bias=False)
        self.combine = nn.Linear(hidden * 3, emb)
        self.out = nn.Linear(emb, tgt_vocab)
        self.drop = nn.Dropout(dropout)

    def encode(self, src):
        lengths = (src != PAD).sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.drop(self.src_emb(src)), lengths, batch_first=True, enforce_sorted=False)
        states, h = self.encoder(packed)
        states, _ = nn.utils.rnn.pad_packed_sequence(
            states, batch_first=True, total_length=src.size(1))
        start = torch.tanh(self.bridge(torch.cat([h[0], h[1]], dim=1)))
        return states, start

    def decode(self, tgt_in, memory, src):
        states, start = memory
        dec, _ = self.decoder(self.drop(self.tgt_emb(tgt_in)), start.unsqueeze(0).contiguous())
        scores = dec @ self.attn(states).transpose(1, 2)
        scores = scores.masked_fill((src == PAD).unsqueeze(1), -1e4)
        context = scores.softmax(-1) @ states
        features = torch.tanh(self.combine(torch.cat([dec, context], dim=-1)))
        return self.out(self.drop(features))


class SmallTransformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d=256, heads=4, layers=3, ff=1024,
                 dropout=0.2, max_len=256):
        super().__init__()
        self.d = d
        self.src_emb = nn.Embedding(src_vocab, d, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, d, padding_idx=PAD)
        for emb in (self.src_emb, self.tgt_emb):
            nn.init.normal_(emb.weight, std=d ** -0.5)
            with torch.no_grad():
                emb.weight[PAD].zero_()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        table = torch.zeros(max_len, d)
        table[:, 0::2], table[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("positions", table)
        enc = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        dec = nn.TransformerDecoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, norm=nn.LayerNorm(d),
                                             enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(dec, layers, norm=nn.LayerNorm(d))
        self.out = nn.Linear(d, tgt_vocab, bias=False)
        self.out.weight = self.tgt_emb.weight  # tie output and target embeddings
        self.drop = nn.Dropout(dropout)

    def embed(self, table, ids):
        return self.drop(table(ids) * math.sqrt(self.d) + self.positions[: ids.size(1)])

    def encode(self, src):
        return (self.encoder(self.embed(self.src_emb, src), src_key_padding_mask=src == PAD),)

    def decode(self, tgt_in, memory, src):
        n = tgt_in.size(1)
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=src.device), diagonal=1)
        hidden = self.decoder(self.embed(self.tgt_emb, tgt_in), memory[0], tgt_mask=causal,
                              tgt_key_padding_mask=tgt_in == PAD,
                              memory_key_padding_mask=src == PAD)
        return self.out(hidden)


def build_model(name, src_vocab, tgt_vocab):
    return {"gru": GRUAttention, "transformer": SmallTransformer}[name](src_vocab, tgt_vocab)
