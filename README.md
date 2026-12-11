# Video Game Storefront Modeling: A Multimodal Approach to Tagging

**[Read the paper](cs533_project_report.pdf)**

Predicts a game's Steam tags from its store description (fine-tuned BERT) and store images (frozen CLIP or
SigLIP 2 features), combined by an MLP. Data and training outputs are not included, unless they cannot be directly
reproduced using the source code contained in this repository.

## Results

| Model | Test mAP |
|---|---|
| Fused: text + images (main model) | 0.582 |
| Text only (BERT) | 0.562 |
| Images only (CLIP) | 0.479 |
| Random Baseline | ≈ 0.10 |

## Data flow

![Data flow: from the Hugging Face and Steam sources through dataset build, image download, embeddings and training to the analysis notebooks and slide deck](docs/data_flow.svg)

## Setup

Install `requirements.txt` in a venv (see its note on choosing the PyTorch build for your GPU) and run everything
from the repo root. You need a GPU PyTorch supports and about 30 GB of free disk.

Notebooks run headless with `jupyter nbconvert --to notebook --execute --inplace <notebook>`.

## Reproducing the experiments

**1. Build the datasets** (top-100 labels, and the hand-curated 113-label set):

```sh
jupyter nbconvert --to notebook --execute --inplace build_training_dataset.ipynb
MAPPING_PATH=data/tag_mapping_mason_curated.csv DATASET_DIR=data/training \
  jupyter nbconvert --to notebook --execute --inplace build_training_dataset.ipynb
```

**2. Download the images**, then re-run both builds from step 1 to attach the image paths:

```sh
python fetch_images.py --manifest data/training/image_manifest.csv
```

**3. Compute image embeddings:**

```sh
python compute_clip_embeddings.py   --games data/training/games.parquet
python compute_siglip_embeddings.py --games data/training/games.parquet
```

**4. Train.** Run these one at a time. The analysis notebooks look runs up by these names.

```sh
# Fused models
FUSION_RUN_NAME=20261203-180708 ./run_training.sh                                         # main model
FUSION_RUN_NAME=20261201-183005 FUSION_CFG='{"data_dir": "data/training", "epochs": 10}' ./run_training.sh   # 113 labels
FUSION_RUN_NAME=20261203-211444 FUSION_CFG='{"image_emb": "siglip2_vitb16_naflex256"}' ./run_training.sh
FUSION_RUN_NAME=20261204-140027 FUSION_CFG='{"image_pool": "mean"}' ./run_training.sh
FUSION_RUN_NAME=20261204-144546 FUSION_CFG='{"image_pool": "max"}' ./run_training.sh

# Single-modality baselines
TRAIN_NB=train_text_only.ipynb  FUSION_RUN_NAME=20261206-211624 ./run_training.sh
TRAIN_NB=train_image_only.ipynb FUSION_RUN_NAME=20261206-215517 ./run_training.sh
TRAIN_NB=train_image_only.ipynb FUSION_RUN_NAME=20261206-222551-siglip2 FUSION_CFG='{"image_emb": "siglip2_vitb16_naflex256"}' ./run_training.sh
TRAIN_NB=train_image_only.ipynb FUSION_RUN_NAME=20261206-222628-mean    FUSION_CFG='{"image_pool": "mean"}' ./run_training.sh
TRAIN_NB=train_image_only.ipynb FUSION_RUN_NAME=20261206-222705-max     FUSION_CFG='{"image_pool": "max"}' ./run_training.sh
```

Progress is in `runs/latest/status.txt`. `./stop_training.sh` stops a run and prints the command to resume it.

**5. Analyze and build the slides:**

```sh
jupyter nbconvert --to notebook --execute --inplace dataset_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace model_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace slide_figures.ipynb
cd deck && make        # needs Typst; see deck/README.md
```

## Hardware and software used

| | |
|---|---|
| GPU | AMD Radeon RX 7900 XTX, 24 GB VRAM (ROCm) |
| CPU | AMD Ryzen 9 7950X (16 cores, 32 threads) |
| RAM | 32 GB |
| OS | Arch Linux |
| Software | Python 3.13.11, PyTorch 2.14.1+rocm7.14, Typst 0.15.1 |

| Stage | Time | Disk |
|---|---|---|
| Image download | ~75 min | 17 GB |
| CLIP / SigLIP 2 embeddings | ~13 / ~16 min | 1.7 GB each |
| Dataset builds | ~2 min each | ~1–1.5 GB each |
| Training: fused or text-only | ~40 min per run (~53 min for 113 labels) | ~0.9 GB per run |
| Training: image-only | under 1 min per run | ~25 MB per run |
