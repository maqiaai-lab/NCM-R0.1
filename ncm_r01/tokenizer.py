# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""The action tokenizer: 10 future actions as codes on four levels (1, 2, 5, 10), and back."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from ncm_r01.msvq import MultiScaleRVQ

def _stack(width: int, depth: int, heads: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout, batch_first=True, norm_first=True, activation='gelu')
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)

def dct2_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    t = torch.arange(n, dtype=torch.float64)
    f = torch.arange(n, dtype=torch.float64)[:, None]
    return torch.cos(torch.pi / n * (t + 0.5) * f).to(device=device, dtype=dtype)

class TrajectoryTokenizer(nn.Module):

    def __init__(self, action_dim: int, horizon: int, latent_dim: int=64, levels=(1, 2, 4, 8, 16), codebook_size: int=256, width: int=128, depth: int=2, heads: int=4, dropout: float=0.0, blend: float=0.5, beta: float=0.25, latent_len: int | None=None, shared: bool=False):
        super().__init__()
        L = horizon if latent_len is None else int(latent_len)
        assert horizon % L == 0, 'the chunk must split evenly into the latent positions'
        assert levels[-1] == L, 'the finest level must have one position per latent position'
        self.config = dict(action_dim=action_dim, horizon=horizon, latent_dim=latent_dim, levels=list(levels), codebook_size=codebook_size, width=width, depth=depth, heads=heads, dropout=dropout, blend=blend, beta=beta)
        if latent_len is not None or shared:
            self.config.update(latent_len=L, shared=bool(shared))
        self.action_dim, self.horizon, self.latent_dim, self.L = (action_dim, horizon, latent_dim, L)
        self.group = horizon // L
        self.width = width
        self.enc_in = nn.Linear(action_dim, width)
        self.enc_pos = nn.Parameter(torch.zeros(1, horizon, width))
        self.enc = _stack(width, depth, heads, dropout)
        self.enc_out = nn.Linear(width * self.group, latent_dim)
        self.quant = MultiScaleRVQ(latent_dim, levels, codebook_size, beta=beta, blend=blend, shared=shared)
        self.dec_in = nn.Linear(latent_dim, width * self.group)
        self.dec_pos = nn.Parameter(torch.zeros(1, horizon, width))
        self.dec = _stack(width, depth, heads, dropout)
        self.dec_out = nn.Linear(width, action_dim)
        nn.init.normal_(self.enc_pos, std=0.02)
        nn.init.normal_(self.dec_pos, std=0.02)

    @property
    def levels(self) -> list:
        return self.quant.levels

    @property
    def K(self) -> int:
        return self.quant.K

    def decode_z(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_in(z)
        if self.group > 1:
            h = h.reshape(h.shape[0], self.horizon, self.width)
        return self.dec_out(self.dec(h + self.dec_pos))

    @torch.no_grad()
    def decode(self, codes: list, upto: int | None=None) -> torch.Tensor:
        return self.decode_z(self.quant.z_from_codes(codes, upto))

    @classmethod
    def load(cls, path: str, device='cpu') -> 'TrajectoryTokenizer':
        ck = torch.load(path, map_location=device, weights_only=True)
        tok = cls(**ck['config'])
        tok.load_state_dict(ck['state'])
        return tok.to(device).eval()
