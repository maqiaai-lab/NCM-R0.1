# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""Plain acting, as in all our LIBERO, LIBERO-Plus and LIBERO-MAX results: a plan of 10 actions every `replan` steps;
each executed step is the plain average of the stored plans that cover it (position and rotation), and the gripper
follows the sign of the covering plans' mean command (kept as before when they cancel out, |mean| < 0.1).

    acting = PlainActing(replan=2)
    actions = acting.take(plan)    # the `replan` actions to execute now, (replan, 7)
"""
from __future__ import annotations

import numpy as np


class PlainActing:
    def __init__(self, replan: int = 2):
        self.replan = int(replan)
        self.chunks = []    # (start step, plan)
        self.t = 0          # the step the next executed action belongs to
        self.g_prev = None

    def take(self, plan) -> np.ndarray:
        plan = np.asarray(plan, dtype=np.float32)
        if len(plan) < self.replan:
            raise ValueError("a plan needs at least `replan` actions")
        t = self.t
        self.chunks = [c for c in self.chunks if c[0] + len(c[1]) > t]
        self.chunks.append((t, plan))
        out = []
        for s in range(t, t + self.replan):
            cover = [c for c in self.chunks if c[0] <= s < c[0] + len(c[1])]
            w = np.ones(len(cover)) / len(cover)
            rows = np.stack([c[1][s - c[0]] for c in cover])
            a = rows[-1].copy()
            a[:6] = (w[:, None] * rows[:, :6]).sum(0)
            m = float(rows[:, 6].mean())
            if abs(m) >= 0.1:
                a[6] = 1.0 if m > 0 else -1.0
            elif self.g_prev is not None:
                a[6] = self.g_prev
            self.g_prev = float(a[6])
            out.append(a)
        self.t += self.replan
        return np.stack(out)
