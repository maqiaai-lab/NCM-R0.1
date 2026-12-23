# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""Output head of a level: logits over its code book."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class CodebookHead(nn.Module):

    def __init__(self, d_model: int, codebook: torch.Tensor):
        super().__init__()
        cb = codebook.detach().clone().float()
        self.register_buffer('codebook', cb)
        self.proj = nn.Linear(d_model, cb.shape[1], bias=False)
        self.bias = nn.Parameter(torch.zeros(cb.shape[0]))
        self.log_scale = nn.Parameter(torch.tensor(-math.log(float(cb.norm(dim=1).mean()) + 1e-06)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.proj(h)
        return self.log_scale.exp().to(z.dtype) * (z @ self.codebook.to(z.dtype).t()) + self.bias.to(z.dtype)
