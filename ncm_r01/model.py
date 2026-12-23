# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""NCM R0.1 for LIBERO: image encoder, helper network and NCM core."""
from __future__ import annotations
import torch
import torch.nn as nn
from ncm_r01.policy import NCMPolicy
from ncm_r01.tokenizer import TrajectoryTokenizer

def build_vision(vision: dict | None):
    if vision is None:
        return None
    from ncm_r01.encoder import TrainedVision
    return TrainedVision(**vision)

class WhereToken(nn.Module):

    def __init__(self, d_model: int):
        super().__init__()
        self.register_buffer('freq', 2 * torch.pi / torch.tensor([1.6, 0.8, 0.4, 0.2, 0.1, 0.05]), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(40, d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def forward(self, offset: torch.Tensor) -> torch.Tensor:
        a = (offset[..., None] * self.freq).flatten(1)
        x = torch.cat([offset / 0.25, offset.norm(dim=1, keepdim=True) / 0.25, a.sin(), a.cos()], 1)
        return self.mlp(x.to(self.mlp[0].weight.dtype))[:, None]

def where_inputs(m, obs: dict, dt) -> tuple:
    tokens, pooled, patches = m.vis(obs['images'], text=obs.get('text_tokens'), patches_too=True)
    img = torch.cat([tokens.flatten(1, 2), pooled], 1).to(dt)
    m.where_out = m.where(patches, obs['text_tokens'], obs['state'])
    place = m.where.place(m.where_out).detach()
    return (img, [m.where_token(place - obs['eef'])])

def image_inputs(pol, obs: dict) -> torch.Tensor:
    if pol.vis is not None:
        tokens, pooled = pol.vis(obs['images'], text=obs.get('text_tokens'))
    else:
        tokens, pooled = (obs['img_tokens'], obs['img_pooled'])
    return torch.cat([tokens.flatten(1, 2), pooled], 1)

class LiberoNCMPolicy(NCMPolicy):

    def __init__(self, tokenizer: TrajectoryTokenizer, img_tokens: int=64, img_dim: int=1152, text_len: int=16, text_dim: int=1152, state_dim: int=8, d_model: int=512, n_layer: int=8, n_head: int=8, dropout: float=0.1, input_noise: float=0.0, vision: dict | None=None, head: str='linear', fine: str='codes', gripper: str='codes', where: dict | None=None, future: int | None=None):
        prompt_len = 2 * img_tokens + 2 + text_len + 1 + (1 if where is not None else 0)
        super().__init__(tokenizer, obs_dim=state_dim, n_obs=prompt_len, d_model=d_model, n_layer=n_layer, n_head=n_head, dropout=dropout, input_noise=input_noise, head=head, fine=fine, gripper=gripper)
        self.vis = build_vision(vision)
        if self.vis is not None:
            img_dim, vision = (self.vis.dim, self.vis.config)
        self.config = dict(img_tokens=img_tokens, img_dim=img_dim, text_len=text_len, text_dim=text_dim, state_dim=state_dim, d_model=d_model, n_layer=n_layer, n_head=n_head, dropout=dropout, input_noise=input_noise, vision=vision)
        if head != 'linear':
            self.config['head'] = head
        if fine != 'codes':
            self.config['fine'] = fine
        if gripper != 'codes':
            self.config['gripper'] = gripper
        self.img_in = nn.Sequential(nn.LayerNorm(img_dim), nn.Linear(img_dim, d_model))
        self.text_in = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, d_model))
        self.future = None
        self.where, self.where_out = (None, None)
        if where is not None:
            if self.vis is None:
                raise ValueError('the where level needs an image encoder trained with the policy')
            from ncm_r01.where import WhereHead
            kw = {k: v for k, v in where.items() if k not in ('img_dim', 'text_dim', 'state_dim')}
            self.where = WhereHead(img_dim=self.vis.dim, text_dim=text_dim, state_dim=state_dim, **kw)
            self.where_token = WhereToken(d_model)
            self.config['where'] = self.where.config

    def prompt(self, obs: dict) -> torch.Tensor:
        dt = self.obs_pos.dtype
        if self.where is None:
            img = image_inputs(self, obs).to(dt)
            w = []
        else:
            img, w = where_inputs(self, obs, dt)
        h = torch.cat([self.img_in(img), self.text_in(obs['text_tokens'].to(dt)), self.obs_in(obs['state'].to(dt))[:, None]] + w, 1)
        return h + self.obs_pos

    @classmethod
    def load(cls, path: str, tokenizer: TrajectoryTokenizer, device='cpu') -> 'LiberoNCMPolicy':
        ck = torch.load(path, map_location=device, weights_only=True)
        pol = cls(tokenizer, **ck['config'])
        pol.load_state_dict(ck['state'])
        return pol.to(device).eval()
