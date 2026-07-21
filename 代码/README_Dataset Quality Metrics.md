# Dataset Quality Metrics (Chinese Multiclass)
Chinese adaptation of 4 text dataset quality metrics from the original paper, with GPU acceleration, checkpoint resume, charts & CSV/JSON export.

## Files
```
├── ai_dataset_quality_common.py       # Shared utils (required)
├── ai_dataset_quality_phd_zh_multiclass.py
├── ai_dataset_quality_kltts_zh_multiclass.py
├── ai_dataset_quality_delta_shift_zh_multiclass.py
├── ai_dataset_quality_klshuffle_zh_multiclass.py
└── README.md
```

## Metrics Overview
1. **PHD**: Per-text intrinsic semantic dimension via Chinese RoBERTa token embeddings
2. **KLTTS**: Sliding-window PHD time series + pairwise KL divergence between labels
3. **Delta-Shift**: MLM masked token perturbation, cosine embedding shift
4. **KLshuffle**: Token shuffling perturbation, symmetric KL over shift distributions

## Requirements
```bash
pip install torch transformers sentence-transformers numpy scikit-learn matplotlib
```

## Dataset Format
CSV files (`train/val/test`) must contain:
- `text`: Input Chinese text
- `label`: Classification label
Custom column names via `--text-column` / `--label-column`

## Quick Start
### Run all metrics with default config
```bash
# PHD
python ai_dataset_quality_phd_zh_multiclass.py

# KLTTS
python ai_dataset_quality_kltts_zh_multiclass.py

# Delta-Shift (MLM perturbation)
python ai_dataset_quality_delta_shift_zh_multiclass.py

# KLshuffle (token shuffle)
python ai_dataset_quality_klshuffle_zh_multiclass.py
```

### Custom dataset & GPU
```bash
python ai_dataset_quality_phd_zh_multiclass.py \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --test-csv data/test.csv \
  --device cuda:0 \
  --output-dir exports/my_result
```

### Force full recompute (ignore checkpoint)
Add `--no-resume` argument:
```bash
python ai_dataset_quality_delta_shift_zh_multiclass.py --no-resume
```

## Output Structure
Each script writes to `--output-dir`:
- `figures/`: Boxplot, histogram, pairwise heatmap
- `*_per_sample.csv`: Metric value for every sample
- `*_summary_by_label.csv`: Mean/std/median per label
- `*_pairwise.csv`: Cross-label score matrix (KLTTS/Delta-Shift/KLshuffle)
- `*_results.json`: Full experiment config & aggregated metrics
- Checkpoint files for resume

## Key Params
### Delta-Shift unique
`--sample-ratio`: Ratio of tokens to mask & replace
`--top-k`: Top candidate tokens from MLM

### KLshuffle unique
`--shuffle-mode [repo/paper]`: Two shuffle strategies
`--shuffle-ratio`: Proportion of tokens shuffled

### KLTTS unique
`--window-size`: Sliding window token count
`--stride`: Window step length

## Notes
- All scripts support automatic checkpoint resume
- Dual heavy models (RoBERTa + E5) require ≥16GB GPU memory
- Invalid/short texts will fill NaN for metrics
- Only Chinese chars, letters and numbers are used for perturbation