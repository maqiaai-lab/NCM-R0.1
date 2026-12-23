# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""Load NCM R0.1 and turn observations into plans of 10 actions.

An observation is a dict with
  image        uint8 (H, W, 3), the scene camera, rotated 180 degrees as in LIBERO's demonstrations (see libero_obs.py)
  wrist_image  uint8 (H, W, 3), the wrist camera, rotated the same way
  state        float (8,): end-effector position (3), orientation as axis-angle (3), gripper joint positions (2)
and the instruction is a sentence. plan() returns, per observation, 10 actions of 7 numbers in LIBERO's action space
(position and rotation deltas, gripper -1 open / +1 closed).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from ncm_r01.model import LiberoNCMPolicy
from ncm_r01.normalizer import Normalizer
from ncm_r01.tokenizer import TrajectoryTokenizer
from ncm_r01.vision import images_224


def instruction_key(text: str) -> str:
    """Lower case, no trailing full stop, single spaces."""
    return " ".join(str(text).lower().strip().rstrip(".").split())


class NCMR01:
    def __init__(self, weights: str, device: str | None = None, pad_batch: int = 8, new_instructions: bool = True):
        """weights: the folder with policy/, action_tokenizer/, text_reader/ and text_features/.
        pad_batch: every call is computed as a batch of this size (filled with copies of the first observation), so an
        observation always gives the same plan whatever else is in the batch; our benchmark runs used 8.
        new_instructions: encode instructions that are not among LIBERO's 40 with the text reader (else refuse them)."""
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pad_batch, self.new_instructions = int(pad_batch or 0), bool(new_instructions)
        self.folder = weights
        self.tok = TrajectoryTokenizer.load(os.path.join(weights, "action_tokenizer", "tokenizer.pt"), self.dev).eval()
        ck = torch.load(os.path.join(weights, "policy", "ncm_r01.pt"), map_location="cpu", weights_only=True)
        self.pol = LiberoNCMPolicy(self.tok, **ck["config"])
        self.pol.load_state_dict(ck["state"])
        self.pol = self.pol.to(self.dev).eval()
        self.state_norm = Normalizer.from_json(ck["state_norm"])
        self.act_norm = Normalizer.from_json(ck["action_norm"])
        t = np.load(os.path.join(weights, "text_features", "libero_instructions.npz"))
        self.text = {instruction_key(s): torch.as_tensor(t["tokens"][i]).to(self.dev) for i, s in enumerate(t["text"])}
        self.text_len = next(iter(self.text.values())).shape[0]
        self._reader = None
        self.horizon, self.levels = self.tok.horizon, self.pol.K

    def features(self, instruction: str) -> torch.Tensor:
        """The instruction's features (text_len, 1152): LIBERO's own sentences are looked up, others encoded once."""
        key = instruction_key(instruction)
        if key in self.text:
            return self.text[key]
        if not self.new_instructions:
            raise KeyError("instruction not among LIBERO's: " + key)
        if self._reader is None:
            from ncm_r01.text_reader import StudentSiglip
            self._reader = StudentSiglip(os.path.join(self.folder, "text_reader"), self.dev)
        if self.text_len > self._reader.text_len:
            tt, _ = self._reader.encode_long([key], self.text_len)
        else:
            tt = self._reader.encode_texts([key])[0]
        self.text[key] = tt[0]
        return tt[0]

    @torch.no_grad()
    def plan(self, observations: list, instructions: list) -> np.ndarray:
        """(N, 10, 7) actions, greedy decoding."""
        n_real = len(observations)
        keys = [instruction_key(s) for s in instructions]
        for k in keys:
            self.features(k)
        obs_list = list(observations)
        if self.pad_batch:
            if n_real > self.pad_batch:
                raise ValueError("more observations than pad_batch")
            obs_list += [obs_list[0]] * (self.pad_batch - n_real)
            keys += [keys[0]] * (self.pad_batch - n_real)
        B = len(obs_list)
        imgs = np.stack([im for o in obs_list for im in (o["image"], o["wrist_image"])])
        state = np.stack([np.asarray(o["state"], np.float32) for o in obs_list])
        obs = {"text_tokens": torch.stack([self.text[k] for k in keys]),
               "state": torch.as_tensor(self.state_norm.norm(state), dtype=torch.float32, device=self.dev),
               "eef": torch.as_tensor(state[:, :3], dtype=torch.float32, device=self.dev)}
        x = images_224(imgs, self.dev).permute(0, 3, 1, 2).float().div_(255.0)
        obs["images"] = x.view(B, 2, *x.shape[1:])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev == "cuda"):
            g = self.pol.generate(obs, temperature=[0.0] * self.pol.K, soft=None)
        actions = self.act_norm.unnorm(g["actions"].float().cpu().numpy())
        actions[..., 6] = np.clip(actions[..., 6], -1.0, 1.0)
        return actions[:n_real].astype(np.float32)
