"""Load NCM R0.1 and plan once on a dummy observation.

    python examples/quickstart.py path/to/NCM-R0.1-weights
"""
import sys

import numpy as np

from ncm_r01 import NCMR01, PlainActing

model = NCMR01(sys.argv[1])
obs = {"image": np.zeros((256, 256, 3), np.uint8), "wrist_image": np.zeros((256, 256, 3), np.uint8),
       "state": np.zeros(8, np.float32)}
plan = model.plan([obs], ["put the black bowl on the plate"])[0]
print("plan:", plan.shape)                     # (10, 7)
print("execute now:", PlainActing(2).take(plan).shape)   # (2, 7)
