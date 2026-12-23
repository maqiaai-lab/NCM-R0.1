# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""Multi-scale residual quantiser of the action tokenizer: code books and the decode side."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleRVQ(nn.Module):

    def __init__(self, dim: int, levels, codebook_size: int=256, decay: float=0.99, beta: float=0.25, blend: float=0.5, restart_below: float=0.5, eps: float=1e-05, shared: bool=False):
        super().__init__()
        self.dim, self.levels, self.K = (dim, list(levels), len(levels))
        self.shared = bool(shared)
        assert self.levels == sorted(self.levels) and len(set(self.levels)) == self.K, 'levels must grow strictly'
        self.L, self.V = (self.levels[-1], codebook_size)
        self.decay, self.beta, self.blend, self.restart_below, self.eps = (decay, beta, blend, restart_below, eps)
        self.register_buffer('codebooks', torch.randn(self.K, codebook_size, dim) * 0.1)
        self.register_buffer('ema_count', torch.zeros(self.K, codebook_size))
        self.register_buffer('ema_sum', self.codebooks.clone())
        self.register_buffer('initialised', torch.zeros(self.K, dtype=torch.bool))
        self.phi = nn.ModuleList([nn.Conv1d(dim, dim, 3, padding=1) for _ in self.levels]) if blend > 0 else None

    def down(self, z: torch.Tensor, l: int) -> torch.Tensor:
        if l == z.shape[1]:
            return z
        return F.interpolate(z.transpose(1, 2), size=l, mode='area').transpose(1, 2)

    def up(self, q: torch.Tensor) -> torch.Tensor:
        if q.shape[1] == self.L:
            return q
        return F.interpolate(q.transpose(1, 2), size=self.L, mode='linear', align_corners=False).transpose(1, 2)

    def contribution(self, k: int, q: torch.Tensor) -> torch.Tensor:
        h = self.up(q)
        if self.phi is None:
            return h
        return (1 - self.blend) * h + self.blend * self.phi[k](h.transpose(1, 2)).transpose(1, 2)

    def recon_level(self, k: int, codes_k: torch.Tensor) -> torch.Tensor:
        return self.contribution(k, F.embedding(codes_k, self.codebooks[k]))

    def soft_recon_level(self, k: int, probs: torch.Tensor) -> torch.Tensor:
        return self.contribution(k, probs.to(self.codebooks.dtype) @ self.codebooks[k])

    def z_from_codes(self, codes: list, upto: int | None=None) -> torch.Tensor:
        upto = self.K if upto is None else upto
        z = None
        for k in range(upto):
            c = self.recon_level(k, codes[k])
            z = c if z is None else z + c
        return z

    @torch.no_grad()
    def _nearest(self, k: int, x: torch.Tensor) -> torch.Tensor:
        cb = self.codebooks[k]
        flat = x.reshape(-1, self.dim)
        d = flat.pow(2).sum(1, keepdim=True) + cb.pow(2).sum(1)[None] - 2 * flat @ cb.t()
        return d.argmin(1).view(x.shape[0], x.shape[1])
