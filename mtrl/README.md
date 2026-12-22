# DiBS MTRL

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/facebookresearch/mtrl/blob/main/LICENSE)
[![Python 3.6+](https://img.shields.io/badge/python-3.6+-blue.svg)](https://www.python.org/downloads/release/python-360/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Zulip Chat](https://img.shields.io/badge/zulip-join_chat-brightgreen.svg)](https://mtenv.zulipchat.com)

---

## Overview  
This directory contains the multi-task reinforcement learning experiments for the accompanying submission.

This codebase builds on the [MTRL Repository](https://github.com/facebookresearch/mtrl).  
Our experiments are performed on [MetaWorld Benchmarks](https://github.com/Farama-Foundation/Metaworld).

**Python version:** 3.6.13  

---

## Table of Contents  
- [License](#license)  
- [Citing MTRL](#citing-mtrl)  
- [Setup](#setup)  

---

## License  
- MTRL uses the [MIT License](https://github.com/facebookresearch/mtrl/blob/main/LICENSE).  
- [Terms of Use](https://opensource.facebook.com/legal/terms)  
- [Privacy Policy](https://opensource.facebook.com/legal/privacy)  

---

## Citing MTRL  
If you use MTRL in your research, please cite it using the following BibTeX entry:

```bibtex
@Misc{Sodhani2021MTRL,
  author       = {Shagun Sodhani and Amy Zhang},
  title        = {MTRL - Multi Task RL Algorithms},
  howpublished = {Github},
  year         = {2021},
  url          = {https://github.com/facebookresearch/mtrl}
}
```

---

## Setup (Conda)

> **Tested Python:** 3.6.13

### Quick Commands

1. **Extract the submission archive and open the experiment directory**
   ```bash
   cd dibs-mtl/mtrl
   ```

2. **Create and activate a conda environment**
   ```bash
   conda create -n dibs-mtrl python=3.6.13 -y
   conda activate dibs-mtrl
   ```

3. **Install Python dependencies**
   ```bash
   pip install -r requirements/dev.txt
   pip install -r requirements.txt
   ```

4. **Install MetaWorld (pinned commit, editable)**
   ```bash
   git clone https://github.com/Farama-Foundation/Metaworld.git
   cd Metaworld
   git checkout d9a75c451a15b0ba39d8b7a8b6d18d883b8655d8
   pip install -e .
   cd ..
   ```

5. **Run methods**
   ```bash
   # From dibs-mtl/mtrl
   bash run_{method}.sh
   ```

6. **Toggle Transforms**

To enable or disable task transformations, update the `transform_flag` parameter in these files:

- `mtrl/config/experiment/metaworld.yaml`  
- `mtrl/tests/experiment/utils.py`

Currently, the only included transform is an **exponential transformation applied to the Window-Open task**.  
You can inspect or modify the transform implementation in:

- `mtrl/mtrl/env/vec_env_transformed.py`  
  (additional transformation equations are listed in the comments)

After editing the `transform_flag`, re-run your experiment to apply the new transform settings.

## Test actor-objective invariance

From `mtrl/`, run the paired CPU check with the MTRL Python dependencies installed. It runs the project's SAC actor, critic, and update code on synthetic replay data and compares the task gradients, combined actor gradient, and optimizer step.

```bash
python test_actor_objective_invariance.py --task-id 8 --seed 7
```

The check prints each task's scalar actor loss and gradient norm before and after the transform. It also reports the norm, cosine similarity, and angle of the combined actor gradient before the optimizer step. Add `--output-dir diagnostics` to save the numerical summary in `diagnostics.json` and the gradient vectors in `gradient_vectors.npz`. With CVXPY and ECOS installed, add `--compare-nash` to apply the repository's Nash-MTL aggregation to the same captured SAC task gradients. This compares freshly solved Nash weights and a shared cache fitted on the nominal gradients.

To use a trained MT10 checkpoint, supply the run directory containing `config.json` and `model/`, the saved checkpoint step, and a trusted replay chunk containing the selected task and at least one other task.

```bash
python test_actor_objective_invariance.py \
  --run-dir /path/to/run --checkpoint-step 30000 \
  --replay-chunk /path/to/run/buffer/20000_29999.pt --task-id 8
```

To train transformed DiBS-MTL and Nash-MTL, activate the MTRL and MetaWorld environment and run the launcher from `mtrl/` on a CUDA machine. Nash-MTL requires CVXPY with ECOS.

```bash
CUDA_VISIBLE_DEVICES=0 bash run_mt10_actor_invariance.sh 1
```

The launcher runs each method once, sequentially on one GPU, with the same seed and the legacy full-run budget of 2,000,000 vector steps. It uses the legacy evaluation setting `experiment.eval_freq=10000`. DiBS-MTL uses radius 0.025 and Nash-MTL refreshes its weights every 100 gradient calls. Logs and checkpoints go into separate run directories under `logs/`. Add `--dry-run` before the seed to preview the two commands.

Both methods apply `x + x^3` to task ID 8's scalar SAC actor loss after averaging its replay samples. Environment reward transformations are disabled.

