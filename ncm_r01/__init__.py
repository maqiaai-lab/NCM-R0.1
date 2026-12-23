# Copyright 2026 maqia
# SPDX-License-Identifier: Apache-2.0
"""NCM R0.1: a robot manipulation policy built on Next-Concept Modeling (inference only).

    from ncm_r01 import NCMR01, PlainActing
    model = NCMR01("path/to/NCM-R0.1-weights")
    plans = model.plan([{"image": img, "wrist_image": wrist, "state": state}], ["put the bowl on the plate"])
"""
from ncm_r01.acting import PlainActing
from ncm_r01.runtime import NCMR01

__version__ = "0.1.0"
__all__ = ["NCMR01", "PlainActing", "__version__"]
