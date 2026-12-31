# NCM R0.1

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25577921.svg)](https://doi.org/10.5281/zenodo.25577921)

**Paper:** [Next-Concept Modeling for Robot Control: Deciding Where Before How, from Coarse to Fine](https://doi.org/10.5281/zenodo.25577921)

**[Model page: videos, results and side-by-side comparisons](https://maqia.ai/research/ncm-r0-1/)** · Weights: [maqia/NCM-R0.1-release](https://huggingface.co/maqia/NCM-R0.1-release) on Hugging Face · Licence: Apache 2.0

<p align="center"><img src="media/wall.gif" width="100%" alt="Nine successful runs of NCM R0.1 in simulation, in a grid of three rows and three columns"></p>
<p align="center"><sub>Nine successful runs of NCM R0.1 in simulation, at simulation speed. Top row: the recorded start, nothing moved. Middle: objects in new places. Bottom: objects in new places and other changes (camera, surfaces, light). Full video: <a href="media/wall.mp4">media/wall.mp4</a></sub></p>

NCM R0.1 is a robot manipulation policy by maqia. It is built on Next-Concept Modeling (NCM; Kumbong et al., Hazy
Research, Stanford University): each stretch of 10 future actions is written as discrete codes on four levels of
detail (1, 2, 5 and 10 codes), from coarse to fine, and all codes of a level come out in one parallel pass. It reads
the scene and wrist camera pictures, the arm's state and one written instruction.

This repository contains the code to **run** NCM R0.1. The weights are on Hugging Face. Training code and training data
are not released.

## Results

The LIBERO-MAX and LIBERO-Pro 2.0 results are **official leaderboard entries**, reviewed by the benchmark teams. The other two
are our runs of these exact weights.

| Benchmark | Result | Acting |
|---|---|---|
| [LIBERO-MAX](https://liberomax.github.io/), all 8,000 pairs | **68.9%** after the change, 83.0% unchanged: **1st of the 17 trained policies** on the official leaderboard; only two LLM coding agents, at 4 to 8 minutes per episode, score higher | plain |
| [LIBERO-Pro 2.0](https://racingemperor.github.io/LIBERO-Pro2.0/) test (December 2026 version) | **69.5%** overall, 95.4% unchanged: **7th of 26** on the official leaderboard, the best policy under one billion parameters | plain + run-time rules **not included in this release** |
| LIBERO, four suites, 2,000 episodes | **96.2%** | plain |
| LIBERO-Plus, 10,030 episodes | **89.9%** (instructions in their intended wording) | plain |

"Plain" acting is what `PlainActing` does: a plan every 2 steps, each executed step the average of the stored plans that
cover it, the gripper by majority vote. NCM R0.1 has 96,941,049 parameters in all; one call takes about 35 ms on an
NVIDIA A100 (median, batch 1).

It was trained on LIBERO's human demonstrations and additional scenes generated from LIBERO's tasks; no benchmark
test case was used in training.

## Videos

NCM R0.1 on four LIBERO-Pro 2.0 test scenes: one filmed run per scene, from the robot's scene camera. More, side by side with
Cosmos Policy and π0.5 on the same scenes, on the [model page](https://maqia.ai/research/ncm-r0-1/).

<table>
<tr>
<td align="center" width="25%"><img src="media/libero_object-8_D07_ncm.gif" width="100%" alt="Camera motion"><br><sub><b>Camera motion</b><br>"pick up the chocolate pudding and place it in the basket"<br>solved after 141 steps (7.1 s)</sub></td>
<td align="center" width="25%"><img src="media/libero_object-1_D02_ncm.gif" width="100%" alt="Receiver pose update"><br><sub><b>Receiver pose update</b><br>"pick up the cream cheese and place it in the basket"<br>solved after 191 steps (9.6 s)</sub></td>
<td align="center" width="25%"><img src="media/libero_10-8_D17_ncm.gif" width="100%" alt="Grasp failure result"><br><sub><b>Grasp failure result</b><br>"put both moka pots on the stove"<br>solved after 340 steps (17.0 s)</sub></td>
<td align="center" width="25%"><img src="media/libero_10-5_S11_ncm.gif" width="100%" alt="Similar distractors"><br><sub><b>Similar distractors</b><br>"pick up the book and place it in the back compartment of the caddy"<br>solved after 120 steps (6.0 s)</sub></td>
</tr>
</table>

These test-scene runs used the run-time rules of our LIBERO-Pro 2.0 runs, which are not part of this release. Full-size
clips are in [`media/`](media/).

## Install

```
pip install -e .            # torch, numpy, transformers, sentencepiece
huggingface-cli download maqia/NCM-R0.1-release --local-dir NCM-R0.1-weights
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

If you use NCM R0.1, please cite the paper:

```bibtex
@misc{rodrigues2026ncmr01,
  author    = {Rodrigues, Tom{\'a}s and Rodrigues, Pedro},
  title     = {Next-Concept Modeling for Robot Control: Deciding Where Before How, from Coarse to Fine},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25577921},
  url       = {https://doi.org/10.5281/zenodo.25577921}
}
```

Please also cite Next-Concept Modeling (arXiv:2610.14162; github.com/HazyResearch/ncm).

The code and the weights are licensed under Apache 2.0 (LICENSE); the paper is licensed under CC BY 4.0.
