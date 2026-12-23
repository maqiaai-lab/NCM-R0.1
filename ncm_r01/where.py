# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""The helper network: one more input for the core, computed from the same image, text and state features."""
from __future__ import annotations
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
RANGES = ((-0.6, 0.4, 100), (-0.6, 0.6, 120), (-0.05, 1.45, 150))
GRID = 16

class Block(nn.Module):

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.ln_s, self.ln_q, self.ln_m = (nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d))
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.cross = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

    def forward(self, q, kv):
        s = self.ln_s(q)
        q = q + self.self_attn(s, s, s, need_weights=False)[0]
        q = q + self.cross(self.ln_q(q), kv, kv, need_weights=False)[0]
        return q + self.mlp(self.ln_m(q))

class WhereHead(nn.Module):

    def __init__(self, img_dim: int, text_dim: int=1152, state_dim: int=8, d: int=384, layers: int=3, heads: int=6, dropout: float=0.1, n_query: int=4):
        super().__init__()
        self.config = dict(img_dim=img_dim, text_dim=text_dim, state_dim=state_dim, d=d, layers=layers, heads=heads, dropout=dropout, n_query=n_query)
        self.n_query = n_query
        self.img_in = nn.Sequential(nn.LayerNorm(img_dim), nn.Linear(img_dim, d))
        self.text_in = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, d))
        self.state_in = nn.Linear(state_dim, d)
        self.img_pos = nn.Parameter(torch.randn(1, 2, GRID * GRID, d) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, n_query, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.key = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.point = nn.Linear(d, d)
        self.val = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.mlp = nn.Sequential(nn.Linear(2 * d + 2, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d), nn.GELU())
        self.axes = nn.ModuleList([nn.Linear(2 * d, n) for _, _, n in RANGES])
        c = (torch.arange(GRID) + 0.5) / GRID * 2 - 1
        self.register_buffer('patch_xy', torch.stack([c.repeat(GRID), c.repeat_interleave(GRID)], 1), persistent=False)
        for i, (lo, hi, n) in enumerate(RANGES):
            self.register_buffer('centre%d' % i, lo + (torch.arange(n) + 0.5) * (hi - lo) / n, persistent=False)

    def forward(self, patches: torch.Tensor, text: torch.Tensor, state: torch.Tensor, mask: torch.Tensor=None) -> dict:
        B = patches.shape[0]
        dt = self.img_pos.dtype
        kv = self.img_in(patches.to(dt)) + self.img_pos
        q = torch.cat([self.queries.expand(B, -1, -1).to(kv.dtype), self.text_in(text.to(dt)), self.state_in(state.to(dt))[:, None]], 1)
        flat = kv.flatten(1, 2)
        for b in self.blocks:
            q = b(q, flat)
        q = self.ln(q)
        w0 = (self.key(kv[:, 0]) * self.point(q[:, 0])[:, None]).sum(-1) / math.sqrt(kv.shape[-1])
        if mask is not None:
            mask = mask.bool() & ~mask.bool().all(1, keepdim=True)
            w0 = w0.masked_fill(mask, float('-inf'))
        a = w0.float().softmax(-1).to(kv.dtype)
        seen = (a[..., None] * self.val(kv[:, 0])).sum(1)
        xy = (a.float() @ self.patch_xy).to(kv.dtype)
        h = self.mlp(torch.cat([seen, q[:, 1], xy], 1))
        return {'w0': w0.float(), 'w1': [ax(h).float() for ax in self.axes]}

    def place(self, out: dict) -> torch.Tensor:
        return torch.stack([getattr(self, 'centre%d' % i)[lg.argmax(-1)] for i, lg in enumerate(out['w1'])], 1)
