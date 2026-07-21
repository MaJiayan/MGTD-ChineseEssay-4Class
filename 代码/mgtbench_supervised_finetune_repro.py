#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import time
import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

try:
    from transformers import AdamW
except ImportError:  # pragma: no cover
    from torch.optim import AdamW


DEFAULT_TEXT_COLUMN = "text"
DEFAULT_LABEL_COLUMN = "label"
DEFAULT_NUM_LABELS = 4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


class CustomDataset(Dataset):
    def __init__(self, encodings: Dict[str, Sequence[int]], labels: Sequence[int]):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self) -> int:
        return len(self.labels)


def load_csv_split(
    csv_path: str,
    split_name: str,
    text_column: str,
    label_column: str,
) -> Dict[str, List[str]]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{split_name} CSV not found: {csv_path}")

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{split_name} CSV has no header: {csv_path}")

        missing_columns = [
            column_name
            for column_name in (label_column, text_column)
            if column_name not in reader.fieldnames
        ]
        if missing_columns:
            raise ValueError(
                f"{split_name} CSV {csv_path} is missing required columns "
                f"{missing_columns}. Available columns: {list(reader.fieldnames)}"
            )

        texts: List[str] = []
        labels: List[str] = []
        skipped_rows = 0
        for row_idx, row in enumerate(reader, start=2):
            text_value = (row.get(text_column) or "").strip()
            label_value = (row.get(label_column) or "").strip()
            if not text_value or label_value == "":
                skipped_rows += 1
                continue
            texts.append(text_value)
            labels.append(label_value)

    if not texts:
        raise ValueError(f"{split_name} CSV contains no usable rows: {csv_path}")

    if skipped_rows > 0:
        print(f"{split_name}: skipped {skipped_rows} rows with empty text or label from {csv_path}")

    return {
        "text": texts,
        "label_raw": labels,
        "text_column": text_column,
        "label_column": label_column,
        "path": csv_path,
    }


def maybe_sort_labels(labels: Iterable[str]) -> List[str]:
    unique_labels = list(dict.fromkeys(labels))
    try:
        numeric_pairs = [(int(label), label) for label in unique_labels]
    except ValueError:
        return unique_labels
    return [label for _, label in sorted(numeric_pairs, key=lambda item: item[0])]


def encode_labels(
    data: Dict[str, Dict[str, List[str]]]
) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, int]]:
    all_labels: List[str] = []
    for split_name in ("train", "val", "test"):
        split = data.get(split_name)
        if not split:
            continue
        all_labels.extend(split["label_raw"])

    ordered_labels = maybe_sort_labels(all_labels)
    label_to_id = {label: idx for idx, label in enumerate(ordered_labels)}

    for split in data.values():
        split["label"] = [label_to_id[label] for label in split["label_raw"]]

    return data, label_to_id


def summarize_dataset(data: Dict[str, Dict[str, List[str]]]) -> None:
    print("Loaded dataset:")
    for split_name in ("train", "val", "test"):
        split = data.get(split_name)
        if not split:
            continue
        print(
            f"  - {split_name}: {len(split['text'])} samples "
            f"(text column='{split['text_column']}', label column='{split['label_column']}')"
        )


def load_detector_and_tokenizer(
    model_path: str,
    num_labels: int,
    cache_dir: Optional[str],
    trust_remote_code: bool,
    device: torch.device,
) -> Tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizer]:
    detector = transformers.AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=num_labels,
        cache_dir=cache_dir,
        trust_remote_code=trust_remote_code,
        ignore_mismatched_sizes=True,
    ).to(device)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_path,
        cache_dir=cache_dir,
        trust_remote_code=trust_remote_code,
    )
    return detector, tokenizer


def maybe_load_state_dict(
    detector: transformers.PreTrainedModel,
    state_dict_path: Optional[str],
    state_dict_key: Optional[str],
) -> None:
    if state_dict_path and state_dict_key:
        detector.load_state_dict(
            torch.load(state_dict_path, map_location="cpu")[state_dict_key]
        )


def get_model_to_save(
    model: transformers.PreTrainedModel,
) -> transformers.PreTrainedModel:
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def move_optimizer_to_device(
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def save_training_checkpoint(
    checkpoint_dir: str,
    model: transformers.PreTrainedModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step_in_epoch: int,
    global_step: int,
    checkpoint_name: str,
) -> str:
    ensure_dir(checkpoint_dir)
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
    latest_path = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
    payload = {
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "global_step": global_step,
        "model_state_dict": get_model_to_save(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    torch.save(payload, checkpoint_path)
    if checkpoint_path != latest_path:
        shutil.copyfile(checkpoint_path, latest_path)
    return checkpoint_path


def load_training_checkpoint(
    checkpoint_path: str,
    model: transformers.PreTrainedModel,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    get_model_to_save(model).load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    move_optimizer_to_device(optimizer, device)

    rng_state = checkpoint.get("rng_state")
    if rng_state:
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])
        if torch.cuda.is_available() and rng_state.get("cuda") is not None:
            torch.cuda.set_rng_state_all(rng_state["cuda"])

    return checkpoint


def fine_tune_model(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
    data: Dict[str, Dict[str, List[int]]],
    batch_size: int,
    device: torch.device,
    pos_bit: int = 1,
    num_labels: int = 2,
    epochs: int = 3,
    learning_rate: float = 1e-5,
    max_length: int = 512,
    checkpoint_dir: Optional[str] = None,
    save_every_steps: int = 0,
    resume_from_checkpoint: Optional[str] = None,
    seed: int = 0,
) -> None:
    train_text = data["train"]["text"]
    train_label = data["train"]["label"]
    test_text = data["test"]["text"]
    test_label = data["test"]["label"]

    if pos_bit == 0 and num_labels == 2:
        train_label = [1 if label == 0 else 0 for label in train_label]
        test_label = [1 if label == 0 else 0 for label in test_label]

    train_encodings = tokenizer(
        train_text,
        truncation=True,
        padding=True,
        max_length=max_length,
    )
    test_encodings = tokenizer(
        test_text,
        truncation=True,
        padding=True,
        max_length=max_length,
    )

    train_dataset = CustomDataset(train_encodings, train_label)
    _ = CustomDataset(test_encodings, test_label)

    model.train()

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.01,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=learning_rate)

    start_epoch = 0
    resume_step_in_epoch = 0
    global_step = 0

    if resume_from_checkpoint:
        checkpoint = load_training_checkpoint(
            resume_from_checkpoint,
            model=model,
            optimizer=optimizer,
            device=device,
        )
        start_epoch = int(checkpoint.get("epoch", 0))
        resume_step_in_epoch = int(checkpoint.get("step_in_epoch", 0))
        global_step = int(checkpoint.get("global_step", 0))
        print(
            f"Resumed training from local checkpoint: {resume_from_checkpoint} "
            f"(epoch={start_epoch}, step_in_epoch={resume_step_in_epoch}, global_step={global_step})"
        )

    for epoch in range(start_epoch, epochs):
        epoch_generator = torch.Generator()
        epoch_generator.manual_seed(seed + epoch)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=epoch_generator,
        )
        progress = tqdm(train_loader, desc=f"Fine-tuning: {epoch} epoch", leave=False)
        running_loss = 0.0
        effective_steps = 0
        for step, batch in enumerate(progress, start=1):
            if epoch == start_epoch and step <= resume_step_in_epoch:
                progress.set_postfix(resumed=f"{step}/{resume_step_in_epoch}")
                continue

            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(
                input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs[0]
            loss.backward()
            optimizer.step()

            global_step += 1
            effective_steps += 1
            running_loss += loss.item()
            progress.set_postfix(loss=f"{running_loss / effective_steps:.4f}")

            if checkpoint_dir and save_every_steps > 0 and global_step % save_every_steps == 0:
                checkpoint_path = save_training_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    step_in_epoch=step,
                    global_step=global_step,
                    checkpoint_name=f"checkpoint_step_{global_step}.pt",
                )
                print(f"Saved training checkpoint to local path: {checkpoint_path}")

        resume_step_in_epoch = 0
        if checkpoint_dir:
            checkpoint_path = save_training_checkpoint(
                checkpoint_dir=checkpoint_dir,
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                step_in_epoch=0,
                global_step=global_step,
                checkpoint_name=f"checkpoint_epoch_{epoch + 1}.pt",
            )
            print(f"Saved epoch checkpoint to local path: {checkpoint_path}")

    model.eval()


def predict_multiclass(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
    texts: Sequence[str],
    batch_size: int,
    device: torch.device,
    desc: str,
    max_length: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    all_probs: List[List[float]] = []
    all_preds: List[int] = []

    with torch.no_grad():
        for start in tqdm(range(0, len(texts), batch_size), desc=desc, leave=False):
            end = min(start + batch_size, len(texts))
            batch_texts = list(texts[start:end])
            batch_data = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**batch_data).logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=1)
            all_probs.extend(probs.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    return np.asarray(all_probs, dtype=np.float32), np.asarray(all_preds, dtype=np.int64)


def compute_auc_roc(y_true: Sequence[int], y_prob: np.ndarray) -> float:
    try:
        if y_prob.ndim == 1 or y_prob.shape[1] == 1:
            return float(roc_auc_score(y_true, y_prob.reshape(-1)))
        if y_prob.shape[1] == 2:
            return float(roc_auc_score(y_true, y_prob[:, 1]))
        return float(
            roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="weighted",
            )
        )
    except ValueError:
        return float("nan")


def evaluate_split(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: np.ndarray,
    label_ids: Sequence[int],
) -> Dict[str, object]:
    report_text = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    auc = compute_auc_roc(y_true, y_prob)

    return {
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc_roc": auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=label_ids).tolist(),
        "y_true": list(map(int, y_true)),
        "y_pred": list(map(int, y_pred)),
        "y_prob": y_prob.tolist(),
    }


def print_split_report(split_name: str, metrics: Dict[str, object]) -> None:
    print(f"{split_name} results:")
    print(metrics["classification_report_text"])
    print(f"===== {split_name.upper()} RESULT =====")
    print(f"Acc={metrics['accuracy']:.4f}")
    print(f"Precision={metrics['precision']:.4f}")
    print(f"Recall={metrics['recall']:.4f}")
    print(f"F1={metrics['f1']:.4f}")
    auc = metrics["auc_roc"]
    if isinstance(auc, float) and np.isnan(auc):
        print("AUC-ROC=nan")
    else:
        print(f"AUC-ROC={auc:.4f}")


def restore_binary_label_orientation(
    probs: np.ndarray,
    preds: np.ndarray,
    pos_bit: int,
    num_labels: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Restore predictions to the original label ids when binary training flips labels."""
    if pos_bit == 0 and num_labels == 2:
        probs = probs[:, [1, 0]]
        preds = np.argmax(probs, axis=1)
    return probs, preds


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_results(output_dir: str, result: Dict[str, object]) -> str:
    ensure_dir(output_dir)
    save_path = os.path.join(output_dir, "supervised_finetune_results.json")
    with open(save_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    return save_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MGTBench supervised fine-tuning reproduction for local multiclass CSV data."
    )
    parser.add_argument("--train-csv", type=str, default="/hdd2_data/mjy/ai-dect/data/train.csv")
    parser.add_argument("--val-csv", type=str, default="/hdd2_data/mjy/ai-dect/data/val.csv")
    parser.add_argument("--test-csv", type=str, default="/hdd2_data/mjy/ai-dect/data/test.csv")
    parser.add_argument("--text-column", type=str, default=DEFAULT_TEXT_COLUMN)
    parser.add_argument("--label-column", type=str, default=DEFAULT_LABEL_COLUMN)
    parser.add_argument(
        "--detector-model-path",
        type=str,
        default="/hdd2_data/mjy/distilbert-base-uncased",
    )
    parser.add_argument(
        "--base-model-path",
        type=str,
        default="/hdd2_data/mjy/mGPT",
        help="Accepted for compatibility with the broader MGTBench workflow. Unused here.",
    )
    parser.add_argument(
        "--mask-filling-model-path",
        type=str,
        default="/hdd2_data/mjy/mt5-base",
        help="Accepted for compatibility with the broader MGTBench workflow. Unused here.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="exports/mgtbench_supervised_finetune_repro")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--save-every-steps", type=int, default=500)
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument("--num-labels", type=int, default=DEFAULT_NUM_LABELS)
    parser.add_argument("--pos-bit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--state-dict-path", type=str, default=None)
    parser.add_argument("--state-dict-key", type=str, default=None)
    parser.add_argument("--save-finetuned-dir", type=str, default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--no-finetune", action="store_true")
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    args = parse_args()
    device = resolve_device(args.device)
    finetune = not args.no_finetune

    print("Configuration:")
    print(
        json.dumps(
            {
                **vars(args),
                "resolved_device": str(device),
                "finetune": finetune,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(
        "Note: base_model_path and mask_filling_model_path are accepted for "
        "workflow compatibility but are not used by the supervised fine-tuning method."
    )

    set_seed(args.seed)
    data = {
        "train": load_csv_split(args.train_csv, "train", args.text_column, args.label_column),
        "val": load_csv_split(args.val_csv, "val", args.text_column, args.label_column),
        "test": load_csv_split(args.test_csv, "test", args.text_column, args.label_column),
    }
    data, label_to_id = encode_labels(data)
    summarize_dataset(data)

    print(f"Beginning supervised evaluation with {args.detector_model_path}...")
    detector, tokenizer = load_detector_and_tokenizer(
        args.detector_model_path,
        num_labels=args.num_labels,
        cache_dir=args.cache_dir,
        trust_remote_code=args.trust_remote_code,
        device=device,
    )
    maybe_load_state_dict(detector, args.state_dict_path, args.state_dict_key)
    # ----- 新增：多 GPU 数据并行 -----
    if torch.cuda.device_count() > 1 and device.type == 'cuda':
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel.")
        detector = torch.nn.DataParallel(detector)
    # --------------------------------

    if finetune:
        fine_tune_model(
            detector,
            tokenizer,
            data,
            batch_size=args.batch_size,
            device=device,
            pos_bit=args.pos_bit,
            num_labels=args.num_labels,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            max_length=args.max_length,
            checkpoint_dir=args.checkpoint_dir,
            save_every_steps=args.save_every_steps,
            resume_from_checkpoint=args.resume_from_checkpoint,
            seed=args.seed,
        )
        
        save_finetuned_dir = args.save_finetuned_dir or os.path.join(
            args.output_dir,
            "finetuned_detector",
        )
        ensure_dir(save_finetuned_dir)
        # 如果是 DataParallel，取出原始模型再保存
        model_to_save = get_model_to_save(detector)
        model_to_save.save_pretrained(save_finetuned_dir)
        tokenizer.save_pretrained(save_finetuned_dir)
        print(f"Saved fine-tuned detector to local path: {save_finetuned_dir}")

    result: Dict[str, object] = {
        "method": "Supervised-Finetune",
        "model_path": args.detector_model_path,
        "label_to_id": label_to_id,
        "finetune": finetune,
        "info": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "num_labels": args.num_labels,
            "pos_bit": args.pos_bit,
        },
        "splits": {},
    }

    for split_name in ("train", "val", "test"):
        split = data[split_name]
        probs, preds = predict_multiclass(
            detector,
            tokenizer,
            split["text"],
            batch_size=args.batch_size,
            device=device,
            desc=f"Evaluating {split_name}",
            max_length=args.max_length,
        )
        probs, preds = restore_binary_label_orientation(
            probs,
            preds,
            pos_bit=args.pos_bit,
            num_labels=args.num_labels,
        )
        labels = np.asarray(split["label"], dtype=np.int64)
        metrics = evaluate_split(labels, preds, probs, list(label_to_id.values()))
        result["splits"][split_name] = {
            "num_samples": int(len(labels)),
            "metrics": metrics,
        }
        print_split_report(split_name.capitalize(), metrics)

    ensure_dir(args.output_dir)
    config_path = os.path.join(args.output_dir, "run_config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                **vars(args),
                "resolved_device": str(device),
                "finetune": finetune,
                "label_to_id": label_to_id,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Saved run config to local path: {config_path}")

    result_path = save_results(args.output_dir, result)
    print(f"Saved supervised fine-tune results to local path: {result_path}")

    del detector
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
