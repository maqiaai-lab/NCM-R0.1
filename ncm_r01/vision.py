# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
# Part of NCM R0.1 (inference only). See LICENSE and NOTICE.
"""Pinned model identifiers and the image resize the policy expects."""
import numpy as np
import torch
import torch.nn.functional as F
MODEL_ID = 'google/siglip-so400m-patch14-224'
MODEL_REVISION = 'd04cf29fca7b6374f74d8bea1969314492266b5e'
IMAGE_SIZE = 224
DINO = {'dinov2-small': ('facebook/dinov2-small', 'ed25f3a31f01632728cabb09d1542f84ab7b0056'), 'dinov2-base': ('facebook/dinov2-base', 'f9e44c814b77203eaa57a6bdbbd535f21ede1415')}
IMAGENET_MEAN, IMAGENET_STD = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

def resize_unit(images, device, size=IMAGE_SIZE):
    x = torch.as_tensor(np.asarray(images) if not torch.is_tensor(images) else images, device=device)
    x = x.permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(size, size), mode='bicubic', antialias=True, align_corners=False)
    return x.clamp(0, 1)

def images_224(images, device):
    return (resize_unit(images, device) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
