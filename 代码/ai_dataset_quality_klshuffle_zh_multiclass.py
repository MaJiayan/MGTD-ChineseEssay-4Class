from __future__ import annotations

import argparse
from typing import Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_distances

from ai_dataset_quality_common import (
    DEFAULT_E5_PATH,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    auto_bin_edges,
    dump_csv,
    dump_json,
    ensure_dir,
    histogram_probabilities,
    kl_divergence,
    label_distribution,
    label_pairs,
    label_set,
    macro_average,
    merge_split_rows,
    numeric_sort_key,
    rows_with_progress_description,
    resolve_hist_bins,
    save_boxplot_by_label,
    save_histogram_overlay_by_label,
    save_pairwise_heatmap,
    seed_everything,
    shuffle_sentences,
    summarize_numeric,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chinese multiclass adaptation of the paper's KLshuffle metric."
    )
    parser.add_argument("--train-csv", type=str, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-csv", type=str, default=DEFAULT_VAL_CSV)
    parser.add_argument("--test-csv", type=str, default=DEFAULT_TEST_CSV)
    parser.add_argument("--text-column", type=str, default="text")
    parser.add_argument("--label-column", type=str, default="label")
    parser.add_argument(
        "--sentence-encoder-name",
        type=str,
        default=DEFAULT_E5_PATH,
        help="The survey paper used multilingual-e5-large for perturbation/shuffling embeddings.",
    )
    parser.add_argument(
        "--shuffle-mode",
        type=str,
        default="repo",
        choices=["repo", "paper"],
        help="repo: shuffle all sentences like the released code; paper: reverse a 70 percent subset.",
    )
    parser.add_argument("--shuffle-ratio", type=float, default=0.7)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hist-bins", type=str, default="fd")
    parser.add_argument("--epsilon", type=float, default=1e-10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="exports/ai_dataset_quality_klshuffle_zh_multiclass",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    import random

    rng = random.Random(args.seed)
    output_dir = ensure_dir(args.output_dir)
    figures_dir = ensure_dir(output_dir / "figures")
    rows = merge_split_rows(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        test_csv=args.test_csv,
        text_column=args.text_column,
        label_column=args.label_column,
    )

    labels = label_set(rows)
    print(f"[INFO] Loaded {len(rows)} samples from merged train/val/test.")
    print(f"[INFO] Labels discovered: {labels}")
    print(f"[INFO] Label distribution: {label_distribution(rows)}")

    encoder = SentenceTransformer(args.sentence_encoder_name, device=args.device)

    original_texts: List[str] = []
    shuffled_texts: List[str] = []
    row_cache: List[Dict[str, str]] = []

    for row in rows_with_progress_description(rows, "Shuffling sentences"):
        shuffled = shuffle_sentences(
            row["text"],
            rng=rng,
            mode=args.shuffle_mode,
            shuffle_ratio=args.shuffle_ratio,
        )
        original_texts.append(row["text"])
        shuffled_texts.append(shuffled)
        row_cache.append(dict(row))

    print("[INFO] Encoding original texts...")
    original_embeddings = encoder.encode(
        original_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    print("[INFO] Encoding shuffled texts...")
    shuffled_embeddings = encoder.encode(
        shuffled_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    shifts = cosine_distances(original_embeddings, shuffled_embeddings).diagonal()

    per_sample_rows: List[Dict[str, str | float]] = []
    per_label_shifts: Dict[str, List[float]] = {label: [] for label in labels}
    for row, shift in zip(row_cache, shifts):
        shift_value = float(shift)
        per_label_shifts[row["label"]].append(shift_value)
        per_sample_rows.append(
            {
                "sample_id": row["sample_id"],
                "split": row["split"],
                "label": row["label"],
                "shuffle_shift_sample": shift_value,
            }
        )

    summary_rows: List[Dict[str, str | int | float]] = []
    all_shift_values: List[float] = []
    for label in sorted(labels, key=numeric_sort_key):
        summary_rows.append({"label": label, **summarize_numeric(per_label_shifts[label])})
        all_shift_values.extend(per_label_shifts[label])

    bin_edges = auto_bin_edges(all_shift_values, bins=resolve_hist_bins(args.hist_bins))
    shift_distributions: Dict[str, np.ndarray] = {
        label: histogram_probabilities(values, bin_edges=bin_edges, epsilon=args.epsilon)
        for label, values in per_label_shifts.items()
        if values
    }

    pairwise_rows: List[Dict[str, str | float]] = []
    sym_scores: List[float] = []
    for left_label, right_label in label_pairs(labels):
        if left_label not in shift_distributions or right_label not in shift_distributions:
            continue
        left_dist = shift_distributions[left_label]
        right_dist = shift_distributions[right_label]
        kl_lr = kl_divergence(left_dist, right_dist, epsilon=args.epsilon)
        kl_rl = kl_divergence(right_dist, left_dist, epsilon=args.epsilon)
        sym_kl = 0.5 * (kl_lr + kl_rl)
        sym_scores.append(sym_kl)
        pairwise_rows.append(
            {
                "label_left": left_label,
                "label_right": right_label,
                "kl_left_right": kl_lr,
                "kl_right_left": kl_rl,
                "symmetric_klshuffle": sym_kl,
            }
        )

    save_boxplot_by_label(
        per_label_shifts,
        title="Embedding Shift after Sentence Shuffling",
        ylabel="Cosine Distance",
        output_path=figures_dir / "klshuffle_boxplot.png",
    )
    save_histogram_overlay_by_label(
        per_label_shifts,
        title="Embedding Shift Distribution after Sentence Shuffling",
        xlabel="Cosine Distance",
        output_path=figures_dir / "klshuffle_histogram.png",
    )
    save_pairwise_heatmap(
        labels,
        pairwise_rows=pairwise_rows,
        value_key="symmetric_klshuffle",
        title="KLshuffle Pairwise Heatmap",
        output_path=figures_dir / "klshuffle_heatmap.png",
        diagonal_value=0.0,
    )

    dump_csv(
        output_dir / "klshuffle_per_sample.csv",
        per_sample_rows,
        fieldnames=["sample_id", "split", "label", "shuffle_shift_sample"],
    )
    dump_csv(
        output_dir / "klshuffle_summary_by_label.csv",
        summary_rows,
        fieldnames=["label", "count", "valid_count", "nan_count", "mean", "std", "median", "min", "max"],
    )
    dump_csv(
        output_dir / "klshuffle_pairwise.csv",
        pairwise_rows,
        fieldnames=["label_left", "label_right", "kl_left_right", "kl_right_left", "symmetric_klshuffle"],
    )
    dump_json(
        output_dir / "klshuffle_results.json",
        {
            "method": "KLshuffle",
            "paper_reference": "Section 4.3, sentence shuffling and KL divergence between shift distributions",
            "dataset": {
                "train_csv": args.train_csv,
                "val_csv": args.val_csv,
                "test_csv": args.test_csv,
                "num_samples": len(rows),
                "labels": labels,
                "label_distribution": label_distribution(rows),
            },
            "config": {
                "sentence_encoder_name": args.sentence_encoder_name,
                "shuffle_mode": args.shuffle_mode,
                "shuffle_ratio": args.shuffle_ratio,
                "device": args.device,
                "batch_size": args.batch_size,
                "hist_bins": args.hist_bins,
                "epsilon": args.epsilon,
                "seed": args.seed,
            },
            "pairwise": pairwise_rows,
            "macro_symmetric_klshuffle": macro_average(sym_scores),
            "figures": {
                "klshuffle_boxplot_png": str((figures_dir / "klshuffle_boxplot.png").resolve()),
                "klshuffle_histogram_png": str((figures_dir / "klshuffle_histogram.png").resolve()),
                "klshuffle_heatmap_png": str((figures_dir / "klshuffle_heatmap.png").resolve()),
            },
            "note": (
                "The paper and repo describe sentence shuffling slightly differently. "
                "This script supports both the released repo behavior and a paper-style variant."
            ),
        },
    )

    print(f"[DONE] Saved KLshuffle outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
