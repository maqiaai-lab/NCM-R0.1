# NCM R0.1

NCM R0.1 is a robot manipulation policy by maqia. It is built on Next-Concept Modeling (NCM; Kumbong et al., Hazy
Research, Stanford University): each stretch of 10 future actions is written as discrete codes on four levels of
detail (1, 2, 5 and 10 codes), from coarse to fine, and all codes of a level come out in one parallel pass. It reads
the scene and wrist camera pictures, the arm's state and one written instruction.

This repository contains the code to **run** NCM R0.1. The weights are on Hugging Face. Training code and training data
are not released.

- Model page: https://maqia.ai/research/ncm-r0-1/
- Weights: `maqia/NCM-R0.1` on Hugging Face (folder `NCM-R0.1-weights` below)
- Licence: Apache 2.0, for the code and the weights (see LICENSE and NOTICE)

## Results

Our own runs of these exact weights. None is an official leaderboard entry.

| Benchmark | Result | Acting |
|---|---|---|
| LIBERO-MAX, all 8,000 pairs | **68.9%** after the change, 83.0% unchanged: the highest of the 17 trained policies on the public leaderboard of 23 Dec 2026 (two LLM coding agents rank above, at 4 to 8 minutes per episode) | plain |
| LIBERO, four suites, 2,000 episodes | **96.2%** | plain |
| LIBERO-Plus, 10,030 episodes | **89.9%** (instructions in their intended wording) | plain |
| LIBERO-Pro 2.0 test (December 2026 version) | 69.5% overall; 7th of 26 on the leaderboard of 23 Dec 2026 | plain + run-time rules **not included in this release** |

"Plain" acting is what `PlainActing` does: a plan every 2 steps, each executed step the average of the stored plans that
cover it, the gripper by majority vote. NCM R0.1 has 96,941,049 parameters in all; one call takes about 35 ms on an
NVIDIA A100 (median, batch 1).

It was trained on LIBERO's human demonstrations and additional scenes generated from LIBERO's tasks; no benchmark
test case was used in training.

## Install

```
pip install -e .            # torch, numpy, transformers, sentencepiece
huggingface-cli download maqia/NCM-R0.1 --local-dir NCM-R0.1-weights
```

## Use

```python
from ncm_r01 import NCMR01, PlainActing
from ncm_r01.libero_obs import observation      # LIBERO / robosuite observation -> what the model reads

model = NCMR01("NCM-R0.1-weights")              # GPU if available
acting = PlainActing(replan=2)
plan = model.plan([observation(obs)], ["put the black bowl on the plate"])[0]   # (10, 7)
actions = acting.take(plan)                     # the 2 actions to execute now
```

- `examples/quickstart.py`: one plan on a dummy observation.
- `examples/libero_eval.py`: a LIBERO suite with our protocol (LIBERO's fixed start states, 10 settling steps,
  step limits 220 / 280 / 300 / 520, cameras 256 x 256). Needs LIBERO installed.

LIBERO's 40 instructions are looked up in `text_features/`; other wording is encoded by the small text reader.

## Citation

```
@misc{ncm_r01_2026,
  title  = {NCM R0.1: robot control with Next-Concept Modeling},
  author = {maqia},
  year   = {2026},
  url    = {https://maqia.ai/research/ncm-r0-1/}
}
```

Please also cite Next-Concept Modeling (github.com/HazyResearch/ncm).
