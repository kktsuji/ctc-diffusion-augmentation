# ctc-diffusion-augmentation

Code for the paper "Evaluation of Diffusion-Based Data Augmentation for Classification of Imbalanced Circulating Tumor Cells under Matched Transfer Depth and Class Balancing".

The study fine-tunes a pretrained diffusion model (ADM, ImageNet 64 x 64) on the positive class, adds the generated images to the training data of an image classifier, and compares the result with upsampling and other class balancing methods at the same transfer depth. It covers two datasets (an in-house circulating tumor cell dataset and BloodMNIST) and three backbones (ResNet50, InceptionV3, Swin-T). Every comparison uses 10 splits (5-fold cross-validation repeated twice) with 5 seeds each.

## Contents

| Folder                                            | Contents                                                                               |
| ------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `experiments/`                                    | One folder per experiment. `configs/` holds a base config and one sweep per stage.     |
| `src/`                                            | Training, generation, sample selection and evaluation (`python -m src.main <config>`). |
| `scripts/run_campaign.py`                         | Expands a sweep into one config per (arm, split, seed) and runs it.                    |
| `scripts/analysis/`                               | Analyses for the tables and figures of the paper.                                      |
| `scripts/prepare_bloodmnist*.py`, `configs/data/` | Data preparation.                                                                      |
| `scripts/build_pool.py`                           | Turns a sample selection into the pool of synthetic images the classifiers read.       |
| `scripts/build_random_pool.py`                    | Draws the synthetic images of the random-selection arms (`*__rand-d4`).                |

| Experiment                                                                                 | Paper                                                                                  |
| ------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------- |
| `generation-inhouse`, `generation-bloodmnist`                                              | Diffusion model fine-tuning, generation (500 images per split), selection (best 80%)   |
| `inhouse-resnet50`, `inhouse-inceptionv3`, `bloodmnist-resnet50`, `bloodmnist-inceptionv3` | Main results: Figs. 2, 4 and 5, Table 2, Supplementary Tables S1 to S4                 |
| `inhouse-swin-t`                                                                           | Swin-T in Figs. 2 and 5                                                                |
| `*__usadd-d1` to `*__usadd-d3` arms                                                        | Upsampling that adds as many duplicated positive images as d1 to d3 add synthetic ones |
| `ft-full__d4` arms                                                                         | Synthetic images (d4) when all layers are trained (learning rate 1e-5)                 |
| `*__rand-d4` arms (ResNet50)                                                               | d4 with 300 of the 500 generated images drawn at random instead of the best 300        |
| `inhouse-resnet50` (arms `ft-layer4__aug-*`)                                               | Strong augmentation                                                                    |
| `*__tstr` arms                                                                             | Classifiers whose only positive training images are synthetic                          |
| `bloodmnist-budget`                                                                        | Number of real images, N = 64 to 512 (Supplementary Table S5)                          |

Arm names give the transfer depth and the class balancing or synthetic condition. For example, `ft-layer4__us` trains layer4 of ResNet50 with upsampling, and `ft-layer4__d2` adds synthetic images at the second amount: d1 to d4 add the best 36, 72, 144 and 300 pool images, about 0.5, 1 and 2 times the 71 or 72 real positive training images, and the amount that balances the two classes. The synthetic arms use no other class balancing. `ft-layer4__usadd-d2` instead adds 72 duplicated real positive images (`data.balancing.upsampling.add_samples`). `baseline__us` is full fine-tuning at a learning rate of 1e-3. `ft-head__us` trains only the head (learning rate 1e-3), and `ft-full__us` trains all layers (1e-5). The reference depth uses 1e-4.

## Setup

Python 3.13 and a CUDA GPU. The package versions are pinned to those used for the paper.

```bash
pip install -r requirements.txt
```

The `Dockerfile` builds the same environment (CUDA 12.8). The ImageNet weights of the classifiers (torchvision) and of ADM (`models/adm/64x64_diffusion.pt`, 1.2 GB) are downloaded on first use. Run every command from the repository root.

## Data

**BloodMNIST** (immature granulocytes vs. neutrophils, 40 x 40 pixels):

```bash
python -m scripts.prepare_bloodmnist                      # download (1.5 GB, MD5-checked), 652 images
python -m src.main configs/data/bloodmnist-splits.yaml    # 10 split files
python -m scripts.prepare_bloodmnist_budget               # data of the budget experiment
```

**In-house images** cannot be shared (see the data availability statement of the paper). With your own images in the same layout (`data/inhouse/images/abnormal/` and `data/inhouse/images/normal/<subtype>/`), `configs/data/inhouse-splits.yaml` writes the split files.

## Running

Each stage is one sweep. A run whose completion marker exists is skipped, so an interrupted sweep can be restarted with the same command. `--jobs N` runs N runs at a time.

1. Generate the synthetic images and build the pools (BloodMNIST shown; for the in-house data use `generation-inhouse`, no `--cleanup`, and `--expect 401`):

   ```bash
   E=experiments/generation-bloodmnist
   for s in sweep-adm-train.yaml sweep-adm-generate.yaml sweep-adm-select.yaml; do
     python -m scripts.run_campaign $E --sweep $s
   done
   for n in $(seq 0 9); do
     python -m scripts.build_pool $E/runs/split$n/adm-select/select-adm/seed0/reports/accepted_samples.json \
       $E/runs/split$n/adm-generate/generate-adm/seed0/generated $E/pools/split$n/accepted_samples.json \
       --cleanup --expect 400
   done
   ```

   The random-selection arms read a second pool per split, drawn from the same generated images:

   ```bash
   for n in $(seq 0 9); do
     python -m scripts.build_random_pool $E/runs/split$n/adm-generate/generate-adm/seed0/generated \
       $E/pools/split$n/random_samples.json --split $n --expect 500
   done
   ```

2. Train and evaluate the classifiers:

   ```bash
   for s in sweep-train.yaml sweep-test.yaml sweep-val.yaml; do
     python -m scripts.run_campaign experiments/bloodmnist-resnet50 --sweep $s
   done
   ```

   `--only ARM` restricts a sweep to the arms whose name contains `ARM`. `sweep-val.yaml` scores the validation set. The results of the paper do not use it, and the arms with synthetic images (d1 to d4, `*__aug-d4`, `*__tstr`, `ft-full__d4`, `*__rand-d4`) and `*__usadd-*` have no validation run.

3. For the budget experiment, run its sweeps per level N (64, 128, 256, 512) in the order `adm-train`, `adm-generate`, `adm-select`, then the pool, then `cls-train`, `cls-eval-test`, `cls-eval-val`. The pool replaces the selection file in place (the original is kept as `accepted_samples.raw.json`):

   ```bash
   R=experiments/bloodmnist-budget/runs/split$N
   python -m scripts.build_pool $R/adm-select/n$N-adm-select/seed0/reports/accepted_samples.json \
     $R/adm-generate/n$N-adm-generate/seed0/generated \
     $R/adm-select/n$N-adm-select/seed0/reports/accepted_samples.json --cleanup
   ```

4. Analyses (results go to `results/`):

   ```bash
   python -m scripts.analysis.comparisons    # equivalence.csv (Table 2, S1, S2), decomposition.csv (S4), arm_means.csv (S3)
   python -m scripts.analysis.figures        # Figs. 2, 4 and 5 from decomposition.csv
   python -m scripts.analysis.novelty        # distances of the synthetic images, Fig. 3
   python -m scripts.analysis.budget_trend   # Supplementary Table S5
   python -m scripts.analysis.additional_checks   # additional_checks.csv (the supplementary table of additional checks)
   ```

## Reproducibility

- The configs in `experiments/` expand to the configs of the runs reported in the paper, for every arm, split and seed. Only the paths differ.
- On the original runs, the analysis scripts give the numbers and figures of the paper exactly.
- Rerunning this repository with the pinned software gives the same BloodMNIST images and split files. ResNet50 training is bit-identical to the runs of the paper. Two parts are not bit-reproducible, because of mixed precision and nondeterministic cuDNN kernels. The first is the diffusion model training: a rerun of the BloodMNIST generator for one split kept 398 of the 400 pool images. The second is InceptionV3 when its Mixed blocks are trained: the results are close but not identical.
- The in-house pool of the main results comes from `generation-inhouse` as released. Its generator is trained with flips and rotations by multiples of 90°, as for BloodMNIST and the budget experiment. The diffusion model training is not bit-reproducible, so a new run gives a different pool.

## License

MIT (`LICENSE`). `src/experiments/diffusion_pretrained/guided_diffusion/` is a subset of OpenAI's guided-diffusion and keeps its own MIT license.
