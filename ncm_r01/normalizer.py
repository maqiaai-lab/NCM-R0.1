# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""Min-max normalisation of state and actions."""
from __future__ import annotations
import json
import numpy as np
import torch

class Normalizer:

    def __init__(self, lo: np.ndarray, hi: np.ndarray):
        self.lo = np.asarray(lo, dtype=np.float32)
        self.hi = np.asarray(hi, dtype=np.float32)
        self.span = np.maximum(self.hi - self.lo, 1e-06)

    def norm(self, x):
        if torch.is_tensor(x):
            lo, span = (torch.as_tensor(self.lo, device=x.device), torch.as_tensor(self.span, device=x.device))
            return (x - lo) / span * 2 - 1
        return (x - self.lo) / self.span * 2 - 1

    def unnorm(self, x):
        if torch.is_tensor(x):
            lo, span = (torch.as_tensor(self.lo, device=x.device), torch.as_tensor(self.span, device=x.device))
            return (x + 1) / 2 * span + lo
        return (x + 1) / 2 * self.span + self.lo

    def to_json(self) -> dict:
        return {'lo': self.lo.tolist(), 'hi': self.hi.tolist()}

    @classmethod
    def from_json(cls, d: dict) -> 'Normalizer':
        return cls(np.array(d['lo']), np.array(d['hi']))
