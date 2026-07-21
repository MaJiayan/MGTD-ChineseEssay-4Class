#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import Dataset
from transformers import (
    Adafactor,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from transformers.optimization import AdafactorSchedule


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def sort_labels(labels: Sequence[str]) -> List[str]:
    unique = list(dict.fromkeys(labels))
    try:
        return sorted(unique, key=lambda item: float(item))
    except ValueError:
        return sorted(unique)


def load_split(csv_path: str, split_name: str, text_column: str, label_column: str) -> Dict[str, List[str]]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{split_name} split not found: {csv_path}")

    texts: List[str] = []
    labels: List[str] = []
    skipped = 0

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{split_name} split has no header: {csv_path}")
        for required in (text_column, label_column):
            if required not in reader.fieldnames:
                raise ValueError(
                    f"{split_name} split missing column '{required}'. "
                    f"Available columns: {reader.fieldnames}"
                )

        for row in reader:
            text = (row.get(text_column) or "").strip()
            label = (row.get(label_column) or "").strip()
            if not text or not label:
                skipped += 1
                continue
            texts.append(text)
            labels.append(label)

    if not texts:
        raise ValueError(f"{split_name} split has no usable rows: {csv_path}")

    return {
        "text": texts,
        "label_raw": labels,
        "skipped": [str(skipped)],
        "path": [csv_path],
    }


def attach_label_ids(data: Dict[str, Dict[str, List[str]]]) -> Tuple[Dict[str, Dict[str, List[str]]], List[str], Dict[str, int]]:
    ordered_labels = sort_labels(
        data["train"]["label_raw"] + data["val"]["label_raw"] + data["test"]["label_raw"]
    )
    label2id = {label: idx for idx, label in enumerate(ordered_labels)}
    for split in data.values():
        split["label"] = [label2id[label] for label in split["label_raw"]]
    return data, ordered_labels, label2id


@dataclass
class EncodedDataset(Dataset):
    encodings: Dict[str, Sequence[Sequence[int]]]
    labels: Sequence[int]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: torch.tensor(value[idx]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def build_dataset(
    tokenizer,
    texts: Sequence[str],
    labels: Sequence[int],
    max_length: int,
) -> EncodedDataset:
    encodings = tokenizer(
        list(texts),
        truncation=True,
        padding=True,
        max_length=max_length,
    )
    return EncodedDataset(encodings=encodings, labels=labels)


def compute_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    try:
        if probs.shape[1] == 2:
            return float(roc_auc_score(y_true, probs[:, 1]))
        return float(
            roc_auc_score(
                y_true,
                probs,
                multi_class="ovr",
                average="macro",
                labels=list(range(probs.shape[1])),
            )
        )
    except ValueError:
        return float("nan")


def compute_eval_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "ACC": float(accuracy_score(labels, preds)),
        "MacroF1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "MAE": float(mean_absolute_error(labels, preds)),
        "MacroPrecision": float(
            precision_score(labels, preds, average="macro", zero_division=0)
        ),
        "MacroRecall": float(recall_score(labels, preds, average="macro", zero_division=0)),
    }


class StableAdafactorSchedule(AdafactorSchedule):
    def __init__(self, optimizer, fallback_lr: float):
        self.fallback_lr = fallback_lr
        super().__init__(optimizer)

    def get_lr(self):
        opt = self.optimizer
        first_param = opt.param_groups[0]["params"][0]
        if "step" in opt.state[first_param]:
            return [
                opt._get_lr(group, opt.state[param])
                for group in opt.param_groups
                for param in group["params"]
            ]
        return [self.fallback_lr]


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Official-style MULTITuDE ELECTRA fine-tuning adapted to Chinese four-class data."
    )
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--output-dir",
        default="exports/mgtbench_multitude_electra_zh_multiclass_repro",
    )
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--metric-for-best-model", default="MacroF1")
    parser.add_argument("--logging-samples", type=int, default=2000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--no-fp16", action="store_true")
    return parser


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    set_seed(args.seed)

    data = {
        "train": load_split(args.train_csv, "train", args.text_column, args.label_column),
        "val": load_split(args.val_csv, "val", args.text_column, args.label_column),
        "test": load_split(args.test_csv, "test", args.text_column, args.label_column),
    }
    data, ordered_labels, label2id = attach_label_ids(data)
    id2label = {idx: label for label, idx in label2id.items()}

    print("Loaded dataset:")
    for split_name in ("train", "val", "test"):
        split = data[split_name]
        counts: Dict[str, int] = {}
        for label in split["label_raw"]:
            counts[label] = counts.get(label, 0) + 1
        print(
            f"  - {split_name}: {len(split['text'])} samples, "
            f"skipped={split['skipped'][0]}, label_counts={counts}"
        )
    print(f"Label mapping: {label2id}")

    if args.cache_dir:
        os.environ["HF_HOME"] = args.cache_dir

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, cache_dir=args.cache_dir)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path,
        cache_dir=args.cache_dir,
        num_labels=len(ordered_labels),
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )
    model.resize_token_embeddings(len(tokenizer))
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    train_dataset = build_dataset(
        tokenizer,
        data["train"]["text"],
        data["train"]["label"],
        args.max_length,
    )
    val_dataset = build_dataset(
        tokenizer,
        data["val"]["text"],
        data["val"]["label"],
        args.max_length,
    )
    test_dataset = build_dataset(
        tokenizer,
        data["test"]["text"],
        data["test"]["label"],
        args.max_length,
    )

    steps = max(
        1,
        round(args.logging_samples / (args.batch_size * args.gradient_accumulation_steps)),
    )
    model_name = os.path.basename(os.path.normpath(args.model_path))
    use_fp16 = torch.cuda.is_available() and (not args.no_fp16) and ("mdeberta" not in model_name.lower())

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="steps",
        save_strategy="steps",
        logging_steps=steps,
        save_steps=steps,
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model=args.metric_for_best_model,
        greater_is_better=True,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        weight_decay=args.weight_decay,
        push_to_hub=False,
        report_to="none",
        fp16=use_fp16,
        seed=args.seed,
        data_seed=args.seed,
    )

    optimizer = Adafactor(
        model.parameters(),
        scale_parameter=True,
        relative_step=True,
        warmup_init=True,
        lr=None,
    )
    lr_scheduler = StableAdafactorSchedule(optimizer, fallback_lr=args.learning_rate)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_eval_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
        optimizers=(optimizer, lr_scheduler),
    )

    config_payload = {
        "paper": "MULTITuDE (Macko et al., EMNLP 2023)",
        "official_scripts": [
            "03_finetune_detector.py",
            "04_test_detector.py",
        ],
        "adaptation_note": (
            "Training pipeline follows official 03/04 logic, but uses local Chinese four-class splits "
            "and the user-provided chinese-electra-base-discriminator checkpoint."
        ),
        "train_csv": args.train_csv,
        "val_csv": args.val_csv,
        "test_csv": args.test_csv,
        "text_column": args.text_column,
        "label_column": args.label_column,
        "label2id": label2id,
        "model_path": args.model_path,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_length": args.max_length,
        "logging_steps": steps,
        "fp16": use_fp16,
        "seed": args.seed,
        "device_request": args.device,
        "resolved_device": resolve_device(args.device),
    }
    with open(os.path.join(args.output_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump(config_payload, handle, ensure_ascii=False, indent=2)

    start_time = time.time()
    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    train_minutes = (time.time() - start_time) / 60.0

    finetuned_dir = os.path.join(args.output_dir, "finetuned_model")
    shutil.rmtree(finetuned_dir, ignore_errors=True)
    trainer.save_model(finetuned_dir)
    tokenizer.save_pretrained(finetuned_dir)

    test_output = trainer.predict(test_dataset)
    test_logits = test_output.predictions
    test_probs = torch.softmax(torch.tensor(test_logits), dim=-1).cpu().numpy()
    test_preds = np.argmax(test_probs, axis=1)
    test_true = np.asarray(data["test"]["label"], dtype=np.int64)

    summary_metrics = {
        "Accuracy": float(accuracy_score(test_true, test_preds)),
        "Precision": float(
            precision_score(test_true, test_preds, average="macro", zero_division=0)
        ),
        "Recall": float(recall_score(test_true, test_preds, average="macro", zero_division=0)),
        "Macro-F1": float(f1_score(test_true, test_preds, average="macro", zero_division=0)),
        "AUC": compute_auc(test_true, test_probs),
        "Weighted-Precision": float(
            precision_score(test_true, test_preds, average="weighted", zero_division=0)
        ),
        "Weighted-Recall": float(
            recall_score(test_true, test_preds, average="weighted", zero_division=0)
        ),
        "Weighted-F1": float(
            f1_score(test_true, test_preds, average="weighted", zero_division=0)
        ),
    }

    report_text = classification_report(
        test_true,
        test_preds,
        labels=list(range(len(ordered_labels))),
        target_names=ordered_labels,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        test_true,
        test_preds,
        labels=list(range(len(ordered_labels))),
        target_names=ordered_labels,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    predictions_path = os.path.join(args.output_dir, "test_predictions.csv")
    with open(predictions_path, "w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "text",
            "gold_label_raw",
            "gold_label_id",
            "pred_label_raw",
            "pred_label_id",
            "probabilities_json",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for idx, text in enumerate(data["test"]["text"]):
            writer.writerow(
                {
                    "text": text,
                    "gold_label_raw": data["test"]["label_raw"][idx],
                    "gold_label_id": int(test_true[idx]),
                    "pred_label_raw": id2label[int(test_preds[idx])],
                    "pred_label_id": int(test_preds[idx]),
                    "probabilities_json": json.dumps(test_probs[idx].tolist(), ensure_ascii=False),
                }
            )

    result_payload = {
        "summary_metrics": summary_metrics,
        "classification_report": report_dict,
        "train_runtime_minutes": train_minutes,
        "train_metrics": train_result.metrics,
        "test_loss": float(test_output.metrics.get("test_loss", float("nan"))),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "global_step": trainer.state.global_step,
        "label2id": label2id,
        "id2label": {str(key): value for key, value in id2label.items()},
        "predictions_path": predictions_path,
        "finetuned_model_path": finetuned_dir,
    }
    with open(os.path.join(args.output_dir, "test_results.json"), "w", encoding="utf-8") as handle:
        json.dump(result_payload, handle, ensure_ascii=False, indent=2)

    with open(os.path.join(args.output_dir, "classification_report.txt"), "w", encoding="utf-8") as handle:
        handle.write(report_text)
        handle.write("\n")

    print("\n===== TEST RESULT =====")
    for key in ("Accuracy", "Precision", "Recall", "Macro-F1", "AUC"):
        value = summary_metrics[key]
        if isinstance(value, float) and np.isnan(value):
            print(f"{key}=nan")
        else:
            print(f"{key}={value:.4f}")

    print(f"Saved fine-tuned model to local path: {finetuned_dir}")
    print(f"Saved test predictions to local path: {predictions_path}")
    print(
        "Saved test summary to local path: "
        f"{os.path.join(args.output_dir, 'test_results.json')}"
    )


if __name__ == "__main__":
    main()
