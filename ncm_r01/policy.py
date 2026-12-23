# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""The NCM core: given the prompt, generates the action codes level by level, coarse to fine; every code of a level in one parallel pass."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from ncm_r01.tokenizer import TrajectoryTokenizer

class NCMPolicy(nn.Module):

    def __init__(self, tokenizer: TrajectoryTokenizer, obs_dim: int, n_obs: int, d_model: int=256, n_layer: int=6, n_head: int=8, dropout: float=0.1, input_noise: float=0.0, head: str='linear', fine: str='codes', gripper: str='codes'):
        super().__init__()
        self.config = dict(obs_dim=obs_dim, n_obs=n_obs, d_model=d_model, n_layer=n_layer, n_head=n_head, dropout=dropout, input_noise=input_noise)
        if head != 'linear':
            self.config['head'] = head
        if gripper not in ('codes', 'token'):
            raise ValueError('unknown gripper ' + str(gripper))
        self.gripper = gripper
        if gripper == 'token':
            self.config['gripper'] = gripper
        if fine not in ('codes', 'continuous'):
            raise ValueError('unknown fine ' + str(fine))
        self.fine = fine
        if fine != 'codes':
            self.config['fine'] = fine
        self._tok = (tokenizer,)
        q = tokenizer.quant
        self.levels, self.K, self.n_obs, self.input_noise = (list(q.levels), q.K, n_obs, input_noise)
        self.offsets = [sum(self.levels[:k]) for k in range(self.K)]
        self.T = sum(self.levels)
        self.obs_in = nn.Linear(obs_dim, d_model)
        self.obs_pos = nn.Parameter(torch.zeros(1, n_obs, d_model))
        self.lat_in = nn.Linear(q.dim, d_model)
        self.l0_query = nn.Parameter(torch.zeros(1, self.levels[0], q.dim))
        self.level_emb = nn.Embedding(self.K, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.T, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, dropout, batch_first=True, norm_first=True, activation='gelu')
        self.blocks = nn.TransformerEncoder(layer, n_layer, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        if head == 'linear':
            self.heads = nn.ModuleList([nn.Linear(d_model, q.V) for _ in self.levels])
        elif head == 'codebook':
            from ncm_r01.codehead import CodebookHead
            self.heads = nn.ModuleList([CodebookHead(d_model, q.codebooks[k]) for k in range(self.K)])
        else:
            raise ValueError('unknown head ' + str(head))
        if fine == 'continuous':
            self.heads[self.K - 1] = nn.Linear(d_model, q.dim)
            nn.init.zeros_(self.heads[self.K - 1].weight)
            nn.init.zeros_(self.heads[self.K - 1].bias)
        for p in (self.obs_pos, self.pos_emb, self.l0_query):
            nn.init.normal_(p, std=0.02)
        lvl = torch.cat([torch.full((l,), k) for k, l in enumerate(self.levels)])
        self.H = tokenizer.horizon
        if gripper == 'token':
            if tokenizer.action_dim != 6:
                raise ValueError('gripper token needs a tokenizer of the 6 arm numbers (action_dim 6)')
            self.grip_query = nn.Parameter(torch.randn(1, self.H, d_model) * 0.02)
            self.grip_head = nn.Linear(d_model, 2)
            lvl = torch.cat([lvl, torch.full((self.H,), self.K)])
        self.register_buffer('lvl_ids', lvl, persistent=False)
        self.register_buffer('train_mask', self._mask(lvl), persistent=False)

    @property
    def tok(self) -> TrajectoryTokenizer:
        return self._tok[0]

    def _mask(self, lvl: torch.Tensor) -> torch.Tensor:
        P, T = (self.n_obs, len(lvl))
        m = torch.ones(P + T, P + T, dtype=torch.bool)
        m[:P, :P] = False
        m[P:, :P] = False
        m[P:, P:] = lvl[:, None] != lvl[None, :]
        return m

    def prompt(self, obs: torch.Tensor) -> torch.Tensor:
        return self.obs_in(obs) + self.obs_pos

    def level_input(self, k: int, z_hat: torch.Tensor | None, B: int) -> torch.Tensor:
        if k == 0:
            x = self.l0_query.expand(B, -1, -1)
        else:
            x = self.tok.quant.down(z_hat, self.levels[k])
        a = self.offsets[k]
        return self.lat_in(x) + self.level_emb.weight[k] + self.pos_emb[:, a:a + self.levels[k]]

    def level_hidden(self, k: int, prompt: torch.Tensor, z_hat: torch.Tensor | None) -> torch.Tensor:
        B, P, l = (prompt.shape[0], self.n_obs, self.levels[k])
        h = torch.cat([prompt, self.level_input(k, z_hat, B)], 1)
        m = torch.zeros(P + l, P + l, dtype=torch.bool, device=h.device)
        m[:P, P:] = True
        return self.ln(self.blocks(h, mask=m))[:, P:]

    def level_logits(self, k: int, prompt: torch.Tensor, z_hat: torch.Tensor | None) -> torch.Tensor:
        return self.heads[k](self.level_hidden(k, prompt, z_hat))

    def grip_logits(self, prompt: torch.Tensor) -> torch.Tensor:
        B, P = (prompt.shape[0], self.n_obs)
        h = torch.cat([prompt, self.grip_query.expand(B, -1, -1).to(prompt.dtype)], 1)
        m = torch.zeros(P + self.H, P + self.H, dtype=torch.bool, device=h.device)
        m[:P, P:] = True
        return self.grip_head(self.ln(self.blocks(h, mask=m))[:, P:])

    @torch.no_grad()
    def generate(self, obs, temperature=0.0, soft: dict | None=None, start: int=0, codes: list | None=None, generator: torch.Generator | None=None) -> dict:
        q = self.tok.quant
        temps = temperature if isinstance(temperature, (list, tuple)) else [temperature] * self.K
        prompt = self.prompt(obs)
        B = prompt.shape[0]
        z_hat, out, conf, hid = (None, [], [], [])
        for k in range(self.K):
            if k < start:
                c = codes[k]
                contrib = q.recon_level(k, c)
                conf.append(torch.ones(B, device=prompt.device))
                hid.append(torch.zeros(B, prompt.shape[-1], device=prompt.device))
            elif self.fine == 'continuous' and k == self.K - 1:
                h = self.level_hidden(k, prompt, z_hat)
                hid.append(h.float().mean(1))
                e = self.heads[k](h).float()
                c = q._nearest(k, e)
                conf.append(torch.ones(B, device=prompt.device))
                contrib = q.contribution(k, e.to(q.codebooks.dtype))
            else:
                h = self.level_hidden(k, prompt, z_hat)
                hid.append(h.float().mean(1))
                lg = self.heads[k](h).float()
                if temps[k] and temps[k] > 0:
                    p = (lg / temps[k]).softmax(-1)
                    c = torch.multinomial(p.reshape(-1, p.shape[-1]), 1, generator=generator).view(p.shape[:-1])
                else:
                    c = lg.argmax(-1)
                conf.append(lg.softmax(-1).gather(-1, c[..., None]).squeeze(-1).mean(1))
                if soft is not None and k in soft:
                    contrib = q.soft_recon_level(k, (lg / soft[k]).softmax(-1))
                else:
                    contrib = q.recon_level(k, c)
            out.append(c)
            z_hat = contrib if z_hat is None else z_hat + contrib
        actions = self.tok.decode_z(z_hat)
        res = {'codes': out, 'z': z_hat, 'conf': torch.stack(conf, 1), 'hidden': torch.stack(hid, 1)}
        if self.gripper == 'token':
            gc = self.grip_logits(prompt).float().argmax(-1)
            res['grip'] = gc
            actions = torch.cat([actions, (gc.to(actions.dtype) * 2 - 1)[..., None]], -1)
        res['actions'] = actions
        return res

    def n_params(self) -> int:
        return sum((p.numel() for p in self.parameters()))
