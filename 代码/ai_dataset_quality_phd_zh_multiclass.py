from __future__ import annotations

import argparse
from typing import Dict, List

from ai_dataset_quality_common import (
    DEFAULT_CHINESE_ROBERTA_PATH,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    build_hf_encoder,
    compute_phd_for_text_points,
    dump_progress_json,
    dump_csv,
    dump_json,
    ensure_dir,
    label_distribution,
    label_set,
    load_json,
    merge_split_rows,
    numeric_sort_key,
    rows_with_progress_description,
    save_boxplot_by_label,
    save_histogram_overlay_by_label,
    seed_everything,
    summarize_numeric,
    text_to_token_points,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chinese multiclass reproduction of the paper's PHD dataset-quality metric."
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
        help="Chinese-compatible encoder. The original paper used FacebookAI/roberta-base.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing checkpoint and recompute from scratch.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="exports/ai_dataset_quality_phd_zh_multiclass",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    output_dir = ensure_dir(args.output_dir)
    figures_dir = ensure_dir(output_dir / "figures")
    checkpoint_path = output_dir / "phd_checkpoint.json"
    progress_path = output_dir / "phd_progress.json"
    partial_csv_path = output_dir / "phd_per_sample.partial.csv"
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

    per_sample_rows: List[Dict[str, str | float | int]] = []
    per_label_values: Dict[str, List[float]] = {label: [] for label in labels}
    processed_ids: set[str] = set()

    checkpoint_payload = None if args.no_resume else load_json(checkpoint_path, default=None)
    if checkpoint_payload:
        per_sample_rows = list(checkpoint_payload.get("per_sample_rows", []))
        processed_ids = {str(item["sample_id"]) for item in per_sample_rows if "sample_id" in item}
        restored_values = checkpoint_payload.get("per_label_values", {})
        if restored_values:
            for label in labels:
                per_label_values[label] = [float(value) for value in restored_values.get(label, [])]
        else:
            for item in per_sample_rows:
                label = str(item["label"])
                if label in per_label_values:
                    per_label_values[label].append(float(item["phd"]))
        print(
            f"[INFO] Resuming PHD from checkpoint: "
            f"{len(processed_ids)}/{len(rows)} samples already processed."
        )

    def save_checkpoint(stage: str, last_sample_id: str = "", completed: bool = False) -> None:
        dump_json(
            checkpoint_path,
            {
                "method": "PHD",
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
                    "alpha": args.alpha,
                    "seed": args.seed,
                    "save_every": args.save_every,
                },
                "progress": {
                    "processed_samples": len(per_sample_rows),
                    "total_samples": len(rows),
                    "last_sample_id": last_sample_id,
                },
                "per_sample_rows": per_sample_rows,
                "per_label_values": per_label_values,
            },
        )
        dump_csv(
            partial_csv_path,
            per_sample_rows,
            fieldnames=["sample_id", "split", "label", "num_token_points", "phd"],
        )
        dump_progress_json(
            progress_path,
            method="PHD",
            stage=stage,
            processed_samples=len(per_sample_rows),
            total_samples=len(rows),
            completed=completed,
            extra={
                "last_sample_id": last_sample_id,
                "checkpoint_path": str(checkpoint_path.resolve()),
                "partial_csv_path": str(partial_csv_path.resolve()),
            },
        )

    pending_rows = [row for row in rows if row["sample_id"] not in processed_ids]
    if pending_rows:
        print(f"[INFO] Pending PHD samples: {len(pending_rows)}")
    else:
        print("[INFO] No pending PHD samples. Building final outputs from saved checkpoint data.")

    for row in rows_with_progress_description(pending_rows, "Computing PHD"):
        points = text_to_token_points(
            row["text"],
            tokenizer=tokenizer,
            model=model,
            device=args.device,
            max_length=args.max_length,
        )
        phd_value = compute_phd_for_text_points(points, alpha=args.alpha)
        per_label_values[row["label"]].append(phd_value)
        per_sample_rows.append(
            {
                "sample_id": row["sample_id"],
                "split": row["split"],
                "label": row["label"],
                "num_token_points": int(points.shape[0]),
                "phd": phd_value,
            }
        )
        if len(per_sample_rows) % max(1, args.save_every) == 0:
            save_checkpoint(stage="computing", last_sample_id=row["sample_id"])

    save_checkpoint(stage="computed")

    summary_rows: List[Dict[str, str | float | int]] = []
    summary_json: Dict[str, Dict[str, float | int]] = {}
    for label in sorted(labels, key=numeric_sort_key):
        stats = summarize_numeric(per_label_values[label])
        summary_rows.append({"label": label, **stats})
        summary_json[label] = stats

    save_boxplot_by_label(
        per_label_values,
        title="PHD Distribution by Label",
        ylabel="PHD",
        output_path=figures_dir / "phd_distribution_boxplot.png",
    )
    save_histogram_overlay_by_label(
        per_label_values,
        title="PHD Distribution Overlay",
        xlabel="PHD",
        output_path=figures_dir / "phd_distribution_histogram.png",
    )

    dump_csv(
        output_dir / "phd_per_sample.csv",
        per_sample_rows,
        fieldnames=["sample_id", "split", "label", "num_token_points", "phd"],
    )
    dump_csv(
        output_dir / "phd_summary_by_label.csv",
        summary_rows,
        fieldnames=["label", "count", "valid_count", "nan_count", "mean", "std", "median", "min", "max"],
    )
    dump_json(
        output_dir / "phd_results.json",
        {
            "method": "PHD",
            "paper_reference": "Section 4.2, PHD on each set of texts",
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
                "alpha": args.alpha,
                "seed": args.seed,
            },
            "summary_by_label": summary_json,
            "figures": {
                "phd_distribution_boxplot_png": str((figures_dir / "phd_distribution_boxplot.png").resolve()),
                "phd_distribution_histogram_png": str((figures_dir / "phd_distribution_histogram.png").resolve()),
            },
        },
    )
    save_checkpoint(stage="completed", completed=True)

    print(f"[DONE] Saved PHD outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
