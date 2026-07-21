from __future__ import annotations

import argparse
from typing import Dict, List

import numpy as np

from ai_dataset_quality_common import (
    DEFAULT_CHINESE_ROBERTA_PATH,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    auto_bin_edges,
    build_hf_encoder,
    compute_tts_series_for_points,
    dump_label_arrays_npz,
    dump_progress_json,
    dump_csv,
    dump_json,
    ensure_dir,
    flatten,
    histogram_probabilities,
    kl_divergence,
    label_distribution,
    label_pairs,
    label_set,
    load_json,
    load_label_arrays_npz,
    macro_average,
    merge_split_rows,
    numeric_sort_key,
    resolve_hist_bins,
    rows_with_progress_description,
    save_boxplot_by_label,
    save_histogram_overlay_by_label,
    save_line_examples_by_label,
    save_pairwise_heatmap,
    seed_everything,
    summarize_numeric,
    text_to_token_points,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chinese multiclass reproduction of KLTTS based on sliding-window PHD distributions."
    )
    parser.add_argument("--train-csv", type=str, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-csv", type=str, default=DEFAULT_VAL_CSV)
    parser.add_argument("--test-csv", type=str, default=DEFAULT_TEST_CSV)
    parser.add_argument("--text-column", type=str, default="text")
    parser.add_argument("--label-column", type=str, default="label")
    parser.add_argument(
        "--encoder-name",
        type=str,
        default=DEFAULT_CHINESE_ROBERTA_PATH,
        help="Chinese-compatible encoder. The survey paper itself reports roberta-base for topological features.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--window-size",
        type=int,
        default=100,
        help="TTS window size. The referenced TTS paper uses H=100 tokens.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Sliding stride. The referenced TTS paper uses S=1 for PHD time series.",
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--hist-bins", type=str, default="fd")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing checkpoint and recompute from scratch.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="exports/ai_dataset_quality_kltts_zh_multiclass",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    output_dir = ensure_dir(args.output_dir)
    figures_dir = ensure_dir(output_dir / "figures")
    checkpoint_path = output_dir / "kltts_checkpoint.json"
    progress_path = output_dir / "kltts_progress.json"
    partial_csv_path = output_dir / "kltts_per_text.partial.csv"
    series_checkpoint_path = output_dir / "kltts_series_by_label_checkpoint.npz"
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

    tokenizer, model = build_hf_encoder(args.encoder_name, args.device)

    per_text_rows: List[Dict[str, str | int | float]] = []
    per_label_series: Dict[str, List[float]] = {label: [] for label in labels}
    example_series_by_label: Dict[str, List[float]] = {}
    processed_ids: set[str] = set()

    checkpoint_payload = None if args.no_resume else load_json(checkpoint_path, default=None)
    if checkpoint_payload:
        per_text_rows = list(checkpoint_payload.get("per_text_rows", []))
        processed_ids = {str(item["sample_id"]) for item in per_text_rows if "sample_id" in item}
        restored_series = load_label_arrays_npz(series_checkpoint_path)
        restored_counts = {
            str(label): int(count)
            for label, count in checkpoint_payload.get("per_label_series_counts", {}).items()
        }
        if restored_counts:
            for label, expected_count in restored_counts.items():
                actual_count = len(restored_series.get(label, []))
                if actual_count != expected_count:
                    raise RuntimeError(
                        f"KLTTS checkpoint corruption detected for label {label}: "
                        f"expected {expected_count} values, got {actual_count}."
                    )
        for label in labels:
            per_label_series[label] = [float(value) for value in restored_series.get(label, [])]
        example_series_by_label = {
            str(label): [float(value) for value in values]
            for label, values in checkpoint_payload.get("example_series_by_label", {}).items()
        }
        print(
            f"[INFO] Resuming KLTTS from checkpoint: "
            f"{len(processed_ids)}/{len(rows)} samples already processed."
        )

    def save_checkpoint(stage: str, last_sample_id: str = "", completed: bool = False) -> None:
        dump_label_arrays_npz(series_checkpoint_path, per_label_series)
        dump_json(
            checkpoint_path,
            {
                "method": "KLTTS",
                "stage": stage,
                "completed": completed,
                "dataset": {
                    "train_csv": args.train_csv,
                    "val_csv": args.val_csv,
                    "test_csv": args.test_csv,
                    "num_samples": len(rows),
                    "labels": labels,
                },
                "config": {
                    "encoder_name": args.encoder_name,
                    "device": args.device,
                    "max_length": args.max_length,
                    "window_size": args.window_size,
                    "stride": args.stride,
                    "alpha": args.alpha,
                    "hist_bins": args.hist_bins,
                    "seed": args.seed,
                    "save_every": args.save_every,
                },
                "progress": {
                    "processed_samples": len(per_text_rows),
                    "total_samples": len(rows),
                    "last_sample_id": last_sample_id,
                },
                "per_text_rows": per_text_rows,
                "per_label_series_counts": {
                    label: len(values) for label, values in per_label_series.items()
                },
                "example_series_by_label": example_series_by_label,
                "series_checkpoint_path": str(series_checkpoint_path.resolve()),
            },
        )
        dump_csv(
            partial_csv_path,
            per_text_rows,
            fieldnames=[
                "sample_id",
                "split",
                "label",
                "num_token_points",
                "num_windows",
                "tts_mean",
                "tts_std",
                "tts_min",
                "tts_max",
            ],
        )
        dump_progress_json(
            progress_path,
            method="KLTTS",
            stage=stage,
            processed_samples=len(per_text_rows),
            total_samples=len(rows),
            completed=completed,
            extra={
                "last_sample_id": last_sample_id,
                "checkpoint_path": str(checkpoint_path.resolve()),
                "partial_csv_path": str(partial_csv_path.resolve()),
                "series_checkpoint_path": str(series_checkpoint_path.resolve()),
            },
        )

    pending_rows = [row for row in rows if row["sample_id"] not in processed_ids]
    if pending_rows:
        print(f"[INFO] Pending KLTTS samples: {len(pending_rows)}")
    else:
        print("[INFO] No pending KLTTS samples. Building final outputs from saved checkpoint data.")

    for row in rows_with_progress_description(pending_rows, "Computing TTS series"):
        points = text_to_token_points(
            row["text"],
            tokenizer=tokenizer,
            model=model,
            device=args.device,
            max_length=args.max_length,
        )
        tts_series = compute_tts_series_for_points(
            points,
            window_size=args.window_size,
            stride=args.stride,
            alpha=args.alpha,
        )
        per_label_series[row["label"]].extend(tts_series)
        if tts_series and row["label"] not in example_series_by_label:
            example_series_by_label[row["label"]] = list(tts_series)

        if tts_series:
            per_text_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "split": row["split"],
                    "label": row["label"],
                    "num_token_points": int(points.shape[0]),
                    "num_windows": len(tts_series),
                    "tts_mean": float(sum(tts_series) / len(tts_series)),
                    "tts_std": float(np.std(tts_series)),
                    "tts_min": float(min(tts_series)),
                    "tts_max": float(max(tts_series)),
                }
            )
        else:
            per_text_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "split": row["split"],
                    "label": row["label"],
                    "num_token_points": int(points.shape[0]),
                    "num_windows": 0,
                    "tts_mean": float("nan"),
                    "tts_std": float("nan"),
                    "tts_min": float("nan"),
                    "tts_max": float("nan"),
                }
        )
        if len(per_text_rows) % max(1, args.save_every) == 0:
            save_checkpoint(stage="computing", last_sample_id=row["sample_id"])

    save_checkpoint(stage="computed")

    all_values = flatten(per_label_series.values())
    if not all_values:
        raise RuntimeError("No valid TTS values were produced. The texts may be too short for the chosen window.")

    bin_edges = auto_bin_edges(all_values, bins=resolve_hist_bins(args.hist_bins))
    per_label_probs = {
        label: histogram_probabilities(values, bin_edges=bin_edges)
        for label, values in per_label_series.items()
        if values
    }

    pairwise_rows: List[Dict[str, str | float]] = []
    pairwise_scores: List[float] = []
    for left_label, right_label in label_pairs(labels):
        if left_label not in per_label_probs or right_label not in per_label_probs:
            continue
        kl_lr = kl_divergence(per_label_probs[left_label], per_label_probs[right_label])
        kl_rl = kl_divergence(per_label_probs[right_label], per_label_probs[left_label])
        klt_score = abs(kl_lr - kl_rl)
        pairwise_scores.append(klt_score)
        pairwise_rows.append(
            {
                "label_left": left_label,
                "label_right": right_label,
                "kl_left_right": kl_lr,
                "kl_right_left": kl_rl,
                "klt_score": klt_score,
            }
        )

    summary_rows: List[Dict[str, str | int | float]] = []
    summary_json: Dict[str, Dict[str, float | int]] = {}
    for label in sorted(labels, key=numeric_sort_key):
        stats = summarize_numeric(per_label_series[label])
        summary_rows.append({"label": label, **stats})
        summary_json[label] = stats

    save_line_examples_by_label(
        example_series_by_label,
        title="Topological Time Series by Label",
        ylabel="PHD",
        output_path=figures_dir / "tts_examples.png",
    )
    save_boxplot_by_label(
        per_label_series,
        title="TTS Distribution by Label",
        ylabel="Sliding-Window PHD",
        output_path=figures_dir / "tts_distribution_boxplot.png",
    )
    save_histogram_overlay_by_label(
        per_label_series,
        title="TTS Distribution Overlay",
        xlabel="Sliding-Window PHD",
        output_path=figures_dir / "tts_distribution_histogram.png",
    )
    save_pairwise_heatmap(
        labels,
        pairwise_rows=pairwise_rows,
        value_key="klt_score",
        title="KLTTS Pairwise Heatmap",
        output_path=figures_dir / "klt_score_heatmap.png",
        diagonal_value=0.0,
    )

    dump_csv(
        output_dir / "kltts_per_text.csv",
        per_text_rows,
        fieldnames=["sample_id", "split", "label", "num_token_points", "num_windows", "tts_mean", "tts_std", "tts_min", "tts_max"],
    )
    dump_csv(
        output_dir / "kltts_summary_by_label.csv",
        summary_rows,
        fieldnames=["label", "count", "valid_count", "nan_count", "mean", "std", "median", "min", "max"],
    )
    dump_csv(
        output_dir / "kltts_pairwise.csv",
        pairwise_rows,
        fieldnames=["label_left", "label_right", "kl_left_right", "kl_right_left", "klt_score"],
    )
    dump_json(
        output_dir / "kltts_results.json",
        {
            "method": "KLTTS",
            "paper_reference": "Section 4.2, symmetric score on distributions of sliding-window intrinsic dimensions",
            "dataset": {
                "train_csv": args.train_csv,
                "val_csv": args.val_csv,
                "test_csv": args.test_csv,
                "num_samples": len(rows),
                "labels": labels,
                "label_distribution": label_distribution(rows),
            },
            "config": {
                "encoder_name": args.encoder_name,
                "device": args.device,
                "max_length": args.max_length,
                "window_size": args.window_size,
                "stride": args.stride,
                "alpha": args.alpha,
                "hist_bins": args.hist_bins,
                "seed": args.seed,
            },
            "summary_by_label": summary_json,
            "pairwise": pairwise_rows,
            "macro_klt_score": macro_average(pairwise_scores),
            "figures": {
                "tts_examples_png": str((figures_dir / "tts_examples.png").resolve()),
                "tts_distribution_boxplot_png": str((figures_dir / "tts_distribution_boxplot.png").resolve()),
                "tts_distribution_histogram_png": str((figures_dir / "tts_distribution_histogram.png").resolve()),
                "klt_score_heatmap_png": str((figures_dir / "klt_score_heatmap.png").resolve()),
            },
        },
    )
    save_checkpoint(stage="completed", completed=True)

    print(f"[DONE] Saved KLTTS outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
