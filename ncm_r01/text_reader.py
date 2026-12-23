# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""The compact text reader (32M) that turns an instruction into features."""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
WINDOW, VOCAB, OUT = (16, 32000, 1152)

class Block(nn.Module):

    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2, self.heads = (nn.LayerNorm(d), nn.LayerNorm(d), heads)
        self.qkv, self.out = (nn.Linear(d, 3 * d), nn.Linear(d, d))
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x))

class Student(nn.Module):

    def __init__(self, e, d, layers, heads):
        super().__init__()
        self.config = dict(e=e, d=d, layers=layers, heads=heads)
        self.emb, self.emb_in = (nn.Embedding(VOCAB, e), nn.Linear(e, d))
        self.pos = nn.Parameter(torch.randn(1, WINDOW, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.head = (nn.LayerNorm(d), nn.Linear(d, OUT))
        for n, p in (('mu', torch.zeros(WINDOW, OUT)), ('sd', torch.ones(OUT)), ('pad_out', torch.zeros(WINDOW, OUT))):
            self.register_buffer(n, p)

    def z(self, ids):
        x = self.emb_in(self.emb(ids)) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))

    def forward(self, ids, pad=None):
        h = self.z(ids).float() * self.sd + self.mu
        if pad is not None:
            empty = (ids == pad).all(1)
            h = torch.where(empty[:, None, None], self.pad_out, h)
        return h

    def size(self):
        return sum((p.numel() for p in self.parameters())) + sum((b.numel() for b in self.buffers()))

class StudentSiglip:

    def __init__(self, folder, device='cuda'):
        from transformers import AutoTokenizer
        ck = torch.load(os.path.join(folder, 'student.pt'), map_location='cpu', weights_only=True)
        self.net = Student(**ck['config'])
        self.net.load_state_dict(ck['state'])
        self.net = self.net.to(device).float().eval()
        self.device, self.text_len = (device, WINDOW)
        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(folder, 'tokenizer'))

    @torch.no_grad()
    def encode_long(self, texts, length):
        w, pad = (WINDOW, self.tokenizer.pad_token_id)
        ids = [self.tokenizer(t)['input_ids'] for t in texts]
        out = []
        for k in range(length // w):
            part = [(i[k * w:(k + 1) * w] + [pad] * w)[:w] for i in ids]
            out.append(self.net(torch.as_tensor(part, device=self.device), pad).half())
        return (torch.cat(out, 1), np.array([len(i) for i in ids]))

    def encode_texts(self, texts):
        f, n = self.encode_long(list(texts), WINDOW)
        return (f, None, None, n)
