# Phenmol

Phenmol is a multimodal molecular representation framework for phenotypic drug discovery. It learns aligned cell-morphology and molecular representations through domain-aware feature disentanglement, cross-modal alignment, and bidirectional interaction.

This submission repository contains the core training and evaluation code only. Datasets, pretrained checkpoints, experiment logs, figures, hyperparameter sweeps, and auxiliary research tasks are not included.

## Method overview

- **Domain-aware disentanglement:** separates each modality into shared and private representations with an orthogonality constraint.
- **Biological nuisance control:** uses plate prediction and gradient reversal to reduce batch effects in shared image features.
- **Chemical structure control:** uses scaffold prediction to regularize the private molecular representation.
- **Cross-modal interaction:** applies bidirectional attention between shared image and molecular representations.
- **Leakage-aware evaluation:** supports scaffold-based splitting and reuses saved split indices across training and retrieval evaluation.

The public model class is `models.main_model.MicroMoleculeAligner`.

## Repository layout

```text
Phenmol/
├── configs/
│   └── fusion_config.yaml       # Main experiment configuration
├── data/
│   └── dataset.py               # Multimodal dataset and metadata processing
├── models/                      # Projection, disentanglement, attention, and model modules
├── utils/                       # Losses, metrics, logging, and training utilities
├── pretrain.py                  # Multimodal pretraining
├── finetune_prediction.py       # Bioactivity prediction downstream task
├── eval_retrieval.py            # Cross-modal retrieval evaluation
└── requirements.txt             # Pinned Python dependencies
```

## Environment

Python 3.10 or newer is recommended. Install the PyTorch 2.8.0 build appropriate for your CUDA or CPU platform, then install the pinned dependencies:

```bash
pip install -r requirements.txt
```

The versions in `requirements.txt` match the environment used to validate this release. For CUDA-specific PyTorch wheels, follow the installation command provided by the official PyTorch selector while keeping the same PyTorch version.

## Data layout

The default configuration expects locally prepared data in the following layout:

```text
data/
├── cellpainting-all-imgpermol.csv
├── assays.csv
└── features/
    ├── image_embeddings_permol.npz
    └── image_embeddings_fingerprints_ECFP_2048.pt
```

Data files are intentionally excluded from version control. Paths can be changed in `configs/fusion_config.yaml`.

## Usage

Run all commands from the repository root.

### 1. Multimodal pretraining

```bash
python pretrain.py \
  --config configs/fusion_config.yaml \
  --split_strategy scaffold \
  --output_dir log/pretrain
```

The output directory contains the best checkpoint and `split_indices.pt`. Reuse this split file during retrieval evaluation to prevent evaluation-set drift.

### 2. Bioactivity prediction

```bash
python finetune_prediction.py \
  --config configs/fusion_config.yaml \
  --pretrained_ckpt log/pretrain/pretrain_best.pth \
  --output_dir log/finetune
```

This is the only downstream prediction task included in the submission repository.

### 3. Cross-modal retrieval

```bash
python eval_retrieval.py \
  --config configs/fusion_config.yaml \
  --pretrained_ckpt log/pretrain/pretrain_best.pth \
  --split_strategy scaffold \
  --split_indices_path log/pretrain/split_indices.pt
```

The evaluator reports bidirectional Recall@K, mean reciprocal rank, and random-retrieval baselines.

## Reproducibility notes

- Use the same `split_seed`, split strategy, and saved split indices across pretraining and evaluation.
- Generated checkpoints, caches, logs, predictions, and figures are excluded by `.gitignore`.
- External data and preprocessing artifacts must be prepared separately.

## License

No open-source license is currently provided. All rights are reserved unless explicit permission is granted.
