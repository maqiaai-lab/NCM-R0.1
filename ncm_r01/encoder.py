# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""Image encoder (DINOv2-small, fine-tuned) with a learned resampler to 64 tokens per camera."""
from __future__ import annotations
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from ncm_r01.vision import DINO, IMAGENET_MEAN, IMAGENET_STD

class ResamplerBlock(nn.Module):

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.ln_q, self.ln_kv, self.ln_mlp = (nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim))
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        kv = self.ln_kv(kv)
        q = q + self.attn(self.ln_q(q), kv, kv, need_weights=False)[0]
        return q + self.mlp(self.ln_mlp(q))

class TrainedVision(nn.Module):

    def __init__(self, name: str='dinov2-small', n_tokens: int=64, layers: int=2, heads: int=6, dino_config: dict | None=None, film_dim: int | None=None, fuse: bool=False):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model
        if dino_config is not None:
            self.enc = Dinov2Model(Dinov2Config.from_dict(dict(dino_config)))
        else:
            model_id, rev = DINO[name]
            self.enc = Dinov2Model.from_pretrained(model_id, revision=rev, torch_dtype=torch.float32)
        self.dim = self.enc.config.hidden_size
        self.config = {'name': name, 'n_tokens': n_tokens, 'layers': layers, 'heads': heads, 'dino_config': json.loads(self.enc.config.to_json_string())}
        self.queries = nn.Parameter(torch.randn(1, n_tokens, self.dim) * 0.02)
        self.film = None
        if film_dim:
            self.config['film_dim'] = int(film_dim)
            self.film = nn.Sequential(nn.LayerNorm(int(film_dim)), nn.Linear(int(film_dim), 2 * self.dim))
            nn.init.zeros_(self.film[1].weight)
            nn.init.zeros_(self.film[1].bias)
        self.fuse = None
        if fuse:
            self.config['fuse'] = True
            self.fuse = nn.Linear(4 * self.dim, self.dim)
            nn.init.zeros_(self.fuse.weight)
            nn.init.zeros_(self.fuse.bias)
            self.fuse_ln = nn.ModuleList([nn.LayerNorm(self.dim) for _ in range(4)])
        self.blocks = nn.ModuleList([ResamplerBlock(self.dim, heads) for _ in range(layers)])
        self.ln_out = nn.LayerNorm(self.dim)
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images: torch.Tensor, text: torch.Tensor | None=None, patches_too: bool=False) -> tuple:
        B, C = images.shape[:2]
        x = (images.flatten(0, 1) - self.mean) / self.std
        e = self.enc(pixel_values=x, output_hidden_states=self.fuse is not None)
        h = e.last_hidden_state
        cls, patches = (h[:, 0], h[:, 1:])
        if self.fuse is not None:
            n = len(e.hidden_states) - 1
            mid = [ln(e.hidden_states[round(n * (i + 1) / 4)][:, 1:]) for i, ln in enumerate(self.fuse_ln)]
            patches = patches + self.fuse(torch.cat(mid, -1))
        raw = patches
        q = self.queries.expand(x.shape[0], -1, -1).to(patches.dtype)
        if self.film is not None:
            if text is None:
                raise ValueError("this resampler's queries are conditioned on the instruction: pass text")
            gb = self.film(text.float().mean(1)).to(patches.dtype)
            gamma, beta = gb.repeat_interleave(C, 0)[:, None].chunk(2, -1)
            q = q * (1 + gamma) + beta
        for blk in self.blocks:
            q = blk(q, patches)
        out = (self.ln_out(q).view(B, C, q.shape[1], -1), cls.view(B, C, -1))
        return out + (raw.view(B, C, *raw.shape[1:]),) if patches_too else out
