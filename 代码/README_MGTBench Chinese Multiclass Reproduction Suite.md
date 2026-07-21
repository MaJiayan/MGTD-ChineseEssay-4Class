# MGTBench Chinese Multiclass Reproduction Suite
## Overview
This repository provides full reproductions of all detection algorithms from the MGTBench paper, fully adapted for Chinese multiclass datasets. All scripts support train/val/test CSV input and automatically generate evaluation metrics, prediction files, and experiment logs.

### Script List
```
├── mgtbench_metric_repro.py               # Baseline unsupervised statistical features
├── mgtbench_detectgpt_repro.py            # DetectGPT perturbation detector
├── mgtbench_supervised_finetune_repro.py  # General supervised fine-tuning pipeline
├── mgtbench_multitude_electra_zh_multiclass_repro.py  # Chinese MULTITuDE ELECTRA detector
└── README.md
```

## Supported Detection Methods
### 1. Unsupervised Statistical Metrics (`mgtbench_metric_repro.py`)
No model fine-tuning required. Extract single-dimensional features via causal LLM and train a simple Logistic Regression classifier:
- Log-Likelihood
- Rank / Log-Rank
- Token Entropy
- GLTR four-bin rank distribution

### 2. DetectGPT (`mgtbench_detectgpt_repro.py`)
Mask-fill text perturbations powered by mT5. Compute score differences between original and perturbed text likelihoods for classification.

### 3. General Supervised Fine-Tuning (`mgtbench_supervised_finetune_repro.py`)
Universal sequence classification pipeline for any HuggingFace pre-trained model. Supports checkpoint resumption and multi-GPU DataParallel training.

### 4. MULTITuDE ELECTRA Chinese Detector (`mgtbench_multitude_electra_zh_multiclass_repro.py`)
Paper-aligned MULTITuDE implementation optimized for Chinese ELECTRA. Built-in early stopping, Adafactor optimizer, and gradient accumulation.

## Dependencies
```bash
pip install torch transformers sentence-transformers numpy scikit-learn tqdm
```

## Dataset Format
All CSV splits (train/val/test) must contain these two columns (names configurable via CLI args):
- `text`: Raw input text
- `label`: Classification label (binary or multiclass supported)

## Quick Start Commands
### 1. Unsupervised Baseline Metrics
```bash
python mgtbench_metric_repro.py \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --test-csv data/test.csv \
  --base-model-path ./mGPT \
  --methods "Rank,Log-Rank,Entropy,Log-Likelihood,GLTR_Rank"
```

### 2. DetectGPT Detector
```bash
python mgtbench_detectgpt_repro.py \
  --train-csv data/train.csv \
  --test-csv data/test.csv \
  --base-model-path ./mGPT \
  --mask-filling-model-path mt5-base \
  --n_perturbations 10
```

### 3. General Fine-Tuning Detector
```bash
python mgtbench_supervised_finetune_repro.py \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --test-csv data/test.csv \
  --detector-model-path distilbert-base-uncased \
  --epochs 5 --batch-size 16
```

### 4. Chinese MULTITuDE ELECTRA
```bash
python mgtbench_multitude_electra_zh_multiclass_repro.py \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --test-csv data/test.csv \
  --model-path chinese-electra-base-discriminator \
  --epochs 10 --gradient-accumulation-steps 4
```

## Common CLI Arguments
| Argument | Description |
|---------|-------------|
| --train/val/test-csv | File paths for dataset splits |
| --text-column / --label-column | Custom CSV column names for text & labels |
| --device | Compute device: `auto` / `cuda:0` / `cpu` |
| --seed | Global random seed for reproducibility |
| --output-dir | Root folder for all output artifacts |
| --cache-dir | Local cache directory for HuggingFace models |

## Output Directory Structure
Each script generates an independent output folder with standardized artifacts:
```
output_dir/
├── run_config.json          # Full snapshot of all runtime arguments
├── *_results.json           # Aggregated metrics: Acc, F1, AUC, confusion matrix
├── test_predictions.csv     # Per-sample predictions + probability scores (fine-tune scripts only)
├── classification_report.txt # Human-readable classification report
└── figures/                 # Visualization charts (partial scripts)
```

## Core Features
1. Native multiclass support: Auto map string labels to integer IDs
2. Training checkpoint resumption for fine-tuning workflows
3. Batched inference with tqdm progress bars to avoid OOM
4. Unified evaluation pipeline: Accuracy, Precision, Recall, Macro-F1, AUC, confusion matrix
5. Native Chinese language optimization for DetectGPT & MULTITuDE
6. Fully aligned experiment logic with the original MGTBench paper

