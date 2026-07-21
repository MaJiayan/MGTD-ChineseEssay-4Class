from __future__ import annotations

import argparse
import math
import random
import re
from typing import Dict, List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_distances
from transformers import AutoModelForMaskedLM, AutoTokenizer

from ai_dataset_quality_common import (
    DEFAULT_CHINESE_ROBERTA_PATH,
    DEFAULT_E5_PATH,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    dump_progress_json,
    dump_csv,
    dump_json,
    ensure_dir,
    label_distribution,
    label_pairs,
    label_set,
    load_json,
    macro_average,
    merge_split_rows,
    numeric_sort_key,
    rows_with_progress_description,
    save_boxplot_by_label,
    save_histogram_overlay_by_label,
    save_pairwise_heatmap,
    seed_everything,
    summarize_numeric,
)

VALID_MLM_TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chinese multiclass adaptation of the paper's adversarial token perturbation Delta-Shift metric."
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
        "--mlm-name",
        type=str,
        default=DEFAULT_CHINESE_ROBERTA_PATH,
        help="Chinese MLM used to replace the original English WordNet synonym substitution.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--sample-ratio", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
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
        default="exports/ai_dataset_quality_delta_shift_zh_multiclass",
    )
    return parser.parse_args()


def is_valid_replacement_token(token: str) -> bool:
    if not token:
        return False
    if token.startswith("[") and token.endswith("]"):
        return False
    return bool(VALID_MLM_TOKEN_RE.search(token))


def perturb_text_with_mlm(
    text: str,
    tokenizer,
    mlm_model,
    device: str,
    rng: random.Random,
    sample_ratio: float,
    top_k: int,
    max_length: int,
) -> str:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    token_ids = encoded["input_ids"][0].tolist()
    if not token_ids:
        return text

    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    candidate_positions = [idx for idx, token in enumerate(tokens) if is_valid_replacement_token(token)]
    if not candidate_positions:
        return text

    num_to_replace = max(1, int(round(len(candidate_positions) * sample_ratio)))
    num_to_replace = min(num_to_replace, len(candidate_positions))
    selected_positions = rng.sample(candidate_positions, k=num_to_replace)

    working_ids = token_ids[:]
    for pos in selected_positions:
        masked_ids = working_ids[:]
        masked_ids[pos] = tokenizer.mask_token_id
        input_ids = torch.tensor([masked_ids], device=device)
        with torch.no_grad():
            logits = mlm_model(input_ids=input_ids).logits[0, pos]
        top_ids = torch.topk(logits, k=top_k).indices.tolist()
        replacement_id = working_ids[pos]
        for candidate_id in top_ids:
            candidate_token = tokenizer.convert_ids_to_tokens([candidate_id])[0]
            if candidate_id == working_ids[pos]:
                continue
            if is_valid_replacement_token(candidate_token):
                replacement_id = candidate_id
                break
        working_ids[pos] = replacement_id

    return tokenizer.decode(working_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    rng = random.Random(args.seed)

    output_dir = ensure_dir(args.output_dir)
    figures_dir = ensure_dir(output_dir / "figures")
    checkpoint_path = output_dir / "delta_shift_checkpoint.json"
    progress_path = output_dir / "delta_shift_progress.json"
    perturbation_csv_path = output_dir / "delta_shift_perturbations.partial.csv"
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

    tokenizer = AutoTokenizer.from_pretrained(args.mlm_name)
    mlm_model = AutoModelForMaskedLM.from_pretrained(args.mlm_name).to(args.device)
    mlm_model.eval()
    encoder = SentenceTransformer(args.sentence_encoder_name, device=args.device)

    original_texts: List[str] = []
    perturbed_texts: List[str] = []
    row_cache: List[Dict[str, str]] = []
    processed_ids: set[str] = set()

    checkpoint_payload = None if args.no_resume else load_json(checkpoint_path, default=None)
    if checkpoint_payload:
        row_cache = [dict(item) for item in checkpoint_payload.get("row_cache", [])]
        perturbed_texts = [str(item) for item in checkpoint_payload.get("perturbed_texts", [])]
        processed_ids = {str(item["sample_id"]) for item in row_cache if "sample_id" in item}
        if len(row_cache) != len(perturbed_texts):
            raise RuntimeError(
                "Checkpoint corruption detected: row_cache and perturbed_texts length mismatch."
            )
        print(
            f"[INFO] Resuming Delta-Shift from checkpoint: "
            f"{len(processed_ids)}/{len(rows)} samples already perturbed."
        )

    def save_checkpoint(stage: str, last_sample_id: str = "", completed: bool = False) -> None:
        dump_json(
            checkpoint_path,
            {
                "method": "Delta-Shift",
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
                    "sentence_encoder_name": args.sentence_encoder_name,
                    "mlm_name": args.mlm_name,
                    "device": args.device,
                    "sample_ratio": args.sample_ratio,
                    "top_k": args.top_k,
                    "max_length": args.max_length,
                    "batch_size": args.batch_size,
                    "seed": args.seed,
                    "save_every": args.save_every,
                },
                "progress": {
                    "processed_samples": len(row_cache),
                    "total_samples": len(rows),
                    "last_sample_id": last_sample_id,
                },
                "row_cache": row_cache,
                "perturbed_texts": perturbed_texts,
            },
        )
        dump_csv(
            perturbation_csv_path,
            [
                {
                    "sample_id": row["sample_id"],
                    "split": row["split"],
                    "label": row["label"],
                    "perturbed_text": perturbed,
                }
                for row, perturbed in zip(row_cache, perturbed_texts)
            ],
            fieldnames=["sample_id", "split", "label", "perturbed_text"],
        )
        dump_progress_json(
            progress_path,
            method="Delta-Shift",
            stage=stage,
            processed_samples=len(row_cache),
            total_samples=len(rows),
            completed=completed,
            extra={
                "last_sample_id": last_sample_id,
                "checkpoint_path": str(checkpoint_path.resolve()),
                "perturbation_csv_path": str(perturbation_csv_path.resolve()),
            },
        )

    pending_rows = [row for row in rows if row["sample_id"] not in processed_ids]
    if pending_rows:
        print(f"[INFO] Pending Delta-Shift perturbations: {len(pending_rows)}")
    else:
        print("[INFO] Perturbation stage already complete in checkpoint. Resuming from encoding stage.")

    for row in rows_with_progress_description(pending_rows, "Perturbing texts with Chinese MLM"):
        perturbed = perturb_text_with_mlm(
            row["text"],
            tokenizer=tokenizer,
            mlm_model=mlm_model,
            device=args.device,
            rng=rng,
            sample_ratio=args.sample_ratio,
            top_k=args.top_k,
            max_length=args.max_length,
        )
        perturbed_texts.append(perturbed)
        row_cache.append(dict(row))
        if len(row_cache) % max(1, args.save_every) == 0:
            save_checkpoint(stage="perturbing", last_sample_id=row["sample_id"])

    save_checkpoint(stage="perturbation_complete")
    original_texts = [row["text"] for row in row_cache]

    print("[INFO] Encoding original texts...")
    dump_progress_json(
        progress_path,
        method="Delta-Shift",
        stage="encoding_original",
        processed_samples=len(row_cache),
        total_samples=len(rows),
        extra={"checkpoint_path": str(checkpoint_path.resolve())},
    )
    original_embeddings = encoder.encode(
        original_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    print("[INFO] Encoding perturbed texts...")
    dump_progress_json(
        progress_path,
        method="Delta-Shift",
        stage="encoding_perturbed",
        processed_samples=len(row_cache),
        total_samples=len(rows),
        extra={"checkpoint_path": str(checkpoint_path.resolve())},
    )
    perturbed_embeddings = encoder.encode(
        perturbed_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    shifts = cosine_distances(original_embeddings, perturbed_embeddings).diagonal()
    dump_progress_json(
        progress_path,
        method="Delta-Shift",
        stage="aggregating",
        processed_samples=len(row_cache),
        total_samples=len(rows),
        extra={"checkpoint_path": str(checkpoint_path.resolve())},
    )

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
                "delta_shift_sample": shift_value,
            }
        )

    summary_rows: List[Dict[str, str | int | float]] = []
    for label in sorted(labels, key=numeric_sort_key):
        summary_rows.append({"label": label, **summarize_numeric(per_label_shifts[label])})

    pairwise_rows: List[Dict[str, str | float]] = []
    pairwise_scores: List[float] = []
    for left_label, right_label in label_pairs(labels):
        left_mean = max(float(np.mean(per_label_shifts[left_label])), 1e-10)
        right_mean = max(float(np.mean(per_label_shifts[right_label])), 1e-10)
        delta_score = abs(math.log(left_mean) - math.log(right_mean))
        pairwise_scores.append(delta_score)
        pairwise_rows.append(
            {
                "label_left": left_label,
                "label_right": right_label,
                "mean_left": left_mean,
                "mean_right": right_mean,
                "delta_shift_pair": delta_score,
            }
        )

    save_boxplot_by_label(
        per_label_shifts,
        title="Embedding Shift after Adversarial Token Perturbation",
        ylabel="Cosine Distance",
        output_path=figures_dir / "delta_shift_boxplot.png",
    )
    save_histogram_overlay_by_label(
        per_label_shifts,
        title="Embedding Shift Distribution after Adversarial Token Perturbation",
        xlabel="Cosine Distance",
        output_path=figures_dir / "delta_shift_histogram.png",
    )
    save_pairwise_heatmap(
        labels,
        pairwise_rows=pairwise_rows,
        value_key="delta_shift_pair",
        title="Delta-Shift Pairwise Heatmap",
        output_path=figures_dir / "delta_shift_heatmap.png",
        diagonal_value=0.0,
    )

    dump_csv(
        output_dir / "delta_shift_per_sample.csv",
        per_sample_rows,
        fieldnames=["sample_id", "split", "label", "delta_shift_sample"],
    )
    dump_csv(
        output_dir / "delta_shift_summary_by_label.csv",
        summary_rows,
        fieldnames=["label", "count", "valid_count", "nan_count", "mean", "std", "median", "min", "max"],
    )
    dump_csv(
        output_dir / "delta_shift_pairwise.csv",
        pairwise_rows,
        fieldnames=["label_left", "label_right", "mean_left", "mean_right", "delta_shift_pair"],
    )
    dump_json(
        output_dir / "delta_shift_results.json",
        {
            "method": "Delta-Shift",
            "paper_reference": "Section 4.3, adversarial token perturbation",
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
                "mlm_name": args.mlm_name,
                "device": args.device,
                "sample_ratio": args.sample_ratio,
                "top_k": args.top_k,
                "max_length": args.max_length,
                "batch_size": args.batch_size,
                "seed": args.seed,
            },
            "pairwise": pairwise_rows,
            "macro_delta_shift_pair": macro_average(pairwise_scores),
            "figures": {
                "delta_shift_boxplot_png": str((figures_dir / "delta_shift_boxplot.png").resolve()),
                "delta_shift_histogram_png": str((figures_dir / "delta_shift_histogram.png").resolve()),
                "delta_shift_heatmap_png": str((figures_dir / "delta_shift_heatmap.png").resolve()),
            },
            "note": (
                "The original repo uses English WordNet synonym substitution. "
                "For Chinese data this script replaces that step with masked-LM substitution."
            ),
        },
    )
    save_checkpoint(stage="completed", completed=True)

    print(f"[DONE] Saved Delta-Shift outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
