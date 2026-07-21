#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import warnings
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


SUPPORTED_METHODS = (
    "Rank",
    "Log-Rank",
    "Entropy",
    "Log-Likelihood",
    "GLTR_Rank",
)

DEFAULT_TEXT_COLUMN = "text"
DEFAULT_LABEL_COLUMN = "label"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    labels = list(dict.fromkeys(labels))
    try:
        numeric_pairs = [(int(label), label) for label in labels]
    except ValueError:
        return labels
    return [label for _, label in sorted(numeric_pairs, key=lambda item: item[0])]


def encode_labels(data: Dict[str, Dict[str, List[str]]]) -> Tuple[Dict[str, Dict[str, List[int]]], Dict[str, int]]:
    ordered_raw_labels: List[str] = []
    for split_name in ("train", "val", "test"):
        split = data.get(split_name)
        if not split:
            continue
        ordered_raw_labels.extend(split["label_raw"])

    ordered_raw_labels = maybe_sort_labels(ordered_raw_labels)
    label_to_id = {label: idx for idx, label in enumerate(ordered_raw_labels)}

    for split_name, split in data.items():
        split["label"] = [label_to_id[label] for label in split["label_raw"]]

    return data, label_to_id


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_base_model_and_tokenizer(
    model_path: str,
    cache_dir: Optional[str],
    trust_remote_code: bool,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        cache_dir=cache_dir,
        trust_remote_code=trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        cache_dir=cache_dir,
        trust_remote_code=trust_remote_code,
    )

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        elif tokenizer.unk_token_id is not None:
            tokenizer.pad_token_id = tokenizer.unk_token_id
        elif tokenizer.sep_token_id is not None:
            tokenizer.pad_token_id = tokenizer.sep_token_id

    return model, tokenizer


def get_ll(
    text: str,
    base_model: AutoModelForCausalLM,
    base_tokenizer: AutoTokenizer,
    device: torch.device,
) -> float:
    with torch.no_grad():
        tokenized = base_tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        ).to(device)
        labels = tokenized.input_ids
        return -base_model(**tokenized, labels=labels).loss.item()


def _get_rank_positions(
    text: str,
    base_model: AutoModelForCausalLM,
    base_tokenizer: AutoTokenizer,
    device: torch.device,
) -> torch.Tensor:
    with torch.no_grad():
        tokenized = base_tokenizer(
            text,
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        ).to(device)
        logits = base_model(**tokenized).logits[:, :-1]
        labels = tokenized.input_ids[:, 1:]

        matches = (
            logits.argsort(-1, descending=True) == labels.unsqueeze(-1)
        ).nonzero()

        if matches.shape[1] != 3:
            raise RuntimeError(
                f"Expected 3 dimensions in matches tensor, got {matches.shape}."
            )

        ranks, timesteps = matches[:, -1], matches[:, -2]
        expected = torch.arange(len(timesteps), device=timesteps.device)
        if not (timesteps == expected).all():
            raise RuntimeError("Expected one match per timestep.")

        return ranks.float()


def get_rank(
    text: str,
    base_model: AutoModelForCausalLM,
    base_tokenizer: AutoTokenizer,
    device: torch.device,
    log: bool = False,
) -> float:
    ranks = _get_rank_positions(text, base_model, base_tokenizer, device) + 1.0
    if log:
        ranks = torch.log(ranks)
    return ranks.float().mean().item()


def get_rank_gltr(
    text: str,
    base_model: AutoModelForCausalLM,
    base_tokenizer: AutoTokenizer,
    device: torch.device,
) -> np.ndarray:
    ranks = _get_rank_positions(text, base_model, base_tokenizer, device)
    res = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    for rank in ranks:
        if rank < 10:
            res[0] += 1
        elif rank < 100:
            res[1] += 1
        elif rank < 1000:
            res[2] += 1
        else:
            res[3] += 1

    total = res.sum()
    if total > 0:
        res = res / total
    return res


def get_entropy(
    text: str,
    base_model: AutoModelForCausalLM,
    base_tokenizer: AutoTokenizer,
    device: torch.device,
) -> float:
    with torch.no_grad():
        tokenized = base_tokenizer(
            text,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        logits = base_model(**tokenized).logits[:, :-1]
        neg_entropy = F.softmax(logits, dim=-1) * F.log_softmax(logits, dim=-1)
        return -neg_entropy.sum(-1).mean().item()


def _safe_masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_float = mask.to(values.dtype)
    denom = mask_float.sum(dim=-1)
    mean = (values * mask_float).sum(dim=-1) / denom.clamp(min=1)
    mean = torch.where(denom > 0, mean, torch.full_like(mean, float("nan")))
    return mean


def extract_shared_metric_features(
    texts: Sequence[str],
    requested_methods: Sequence[str],
    base_model: AutoModelForCausalLM,
    base_tokenizer: AutoTokenizer,
    device: torch.device,
    batch_size: int,
    desc: str,
) -> Dict[str, np.ndarray]:
    requested = set(requested_methods)
    feature_map: Dict[str, List[np.ndarray]] = {method_name: [] for method_name in requested}

    for start in tqdm(range(0, len(texts), batch_size), desc=desc, leave=False):
        end = min(start + batch_size, len(texts))
        batch_texts = list(texts[start:end])
        tokenized = base_tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            logits = base_model(**tokenized).logits[:, :-1, :]

        labels = tokenized.input_ids[:, 1:]
        valid_mask = tokenized.attention_mask[:, 1:].bool()
        log_probs = F.log_softmax(logits, dim=-1)
        gathered_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

        if "Log-Likelihood" in requested:
            ll = _safe_masked_mean(gathered_log_probs, valid_mask)
            feature_map["Log-Likelihood"].extend(
                ll.unsqueeze(-1).cpu().numpy().astype(np.float32)
            )

        if {"Rank", "Log-Rank", "GLTR_Rank"} & requested:
            true_logits = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            zero_based_ranks = (logits > true_logits.unsqueeze(-1)).sum(dim=-1).float()
            one_based_ranks = zero_based_ranks + 1.0

            if "Rank" in requested:
                rank = -_safe_masked_mean(one_based_ranks, valid_mask)
                feature_map["Rank"].extend(
                    rank.unsqueeze(-1).cpu().numpy().astype(np.float32)
                )

            if "Log-Rank" in requested:
                log_rank = -_safe_masked_mean(torch.log(one_based_ranks), valid_mask)
                feature_map["Log-Rank"].extend(
                    log_rank.unsqueeze(-1).cpu().numpy().astype(np.float32)
                )

            if "GLTR_Rank" in requested:
                totals = valid_mask.sum(dim=-1).clamp(min=1).to(torch.float32).unsqueeze(-1)
                gltr = torch.stack(
                    [
                        ((zero_based_ranks < 10) & valid_mask).sum(dim=-1),
                        ((zero_based_ranks >= 10) & (zero_based_ranks < 100) & valid_mask).sum(dim=-1),
                        ((zero_based_ranks >= 100) & (zero_based_ranks < 1000) & valid_mask).sum(dim=-1),
                        ((zero_based_ranks >= 1000) & valid_mask).sum(dim=-1),
                    ],
                    dim=-1,
                ).to(torch.float32)
                gltr = gltr / totals
                feature_map["GLTR_Rank"].extend(gltr.cpu().numpy().astype(np.float32))

    return {method_name: np.stack(values, axis=0) for method_name, values in feature_map.items()}


def extract_entropy_features(
    texts: Sequence[str],
    base_model: AutoModelForCausalLM,
    base_tokenizer: AutoTokenizer,
    device: torch.device,
    batch_size: int,
    desc: str,
) -> np.ndarray:
    features: List[np.ndarray] = []
    for start in tqdm(range(0, len(texts), batch_size), desc=desc, leave=False):
        end = min(start + batch_size, len(texts))
        batch_texts = list(texts[start:end])
        tokenized = base_tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            logits = base_model(**tokenized).logits[:, :-1, :]

        valid_mask = tokenized.attention_mask[:, 1:].bool()
        neg_entropy = F.softmax(logits, dim=-1) * F.log_softmax(logits, dim=-1)
        token_entropy = -neg_entropy.sum(dim=-1)
        entropy = _safe_masked_mean(token_entropy, valid_mask)
        features.extend(entropy.unsqueeze(-1).cpu().numpy().astype(np.float32))

    return np.stack(features, axis=0)


def build_feature_cache(
    methods: Sequence[str],
    data: Dict[str, Dict[str, List[str]]],
    base_model: AutoModelForCausalLM,
    base_tokenizer: AutoTokenizer,
    device: torch.device,
    batch_size: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    cache: Dict[str, Dict[str, np.ndarray]] = {}
    shared_methods = [method for method in methods if method in {"Rank", "Log-Rank", "Log-Likelihood", "GLTR_Rank"}]

    for split_name in ("train", "val", "test"):
        split = data.get(split_name)
        if not split:
            continue

        split_cache: Dict[str, np.ndarray] = {}
        texts = split["text"]
        if shared_methods:
            split_cache.update(
                extract_shared_metric_features(
                    texts=texts,
                    requested_methods=shared_methods,
                    base_model=base_model,
                    base_tokenizer=base_tokenizer,
                    device=device,
                    batch_size=batch_size,
                    desc=f"{split_name} | shared-metrics",
                )
            )
        if "Entropy" in methods:
            split_cache["Entropy"] = extract_entropy_features(
                texts=texts,
                base_model=base_model,
                base_tokenizer=base_tokenizer,
                device=device,
                batch_size=batch_size,
                desc=f"{split_name} | entropy",
            )
        cache[split_name] = split_cache

    return cache


def fit_classifier(x_train: np.ndarray, y_train: Sequence[int]) -> LogisticRegression:
    clf = LogisticRegression(random_state=0)
    clf.fit(x_train, y_train)
    return clf


def compute_auc_roc(
    y_true: Sequence[int],
    y_prob: np.ndarray,
) -> float:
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
    clf: LogisticRegression,
    x_split: np.ndarray,
    y_split: Sequence[int],
    label_ids: Sequence[int],
) -> Dict[str, object]:
    y_pred = clf.predict(x_split)
    y_prob = clf.predict_proba(x_split)

    report_text = classification_report(
        y_split,
        y_pred,
        labels=label_ids,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_split,
        y_pred,
        labels=label_ids,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    accuracy = float(accuracy_score(y_split, y_pred))
    precision = float(precision_score(y_split, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y_split, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_split, y_pred, average="weighted", zero_division=0))
    auc = compute_auc_roc(y_split, y_prob)

    return {
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc_roc": auc,
        "confusion_matrix": confusion_matrix(y_split, y_pred, labels=label_ids).tolist(),
        "y_true": list(map(int, y_split)),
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


def sanitize_method_name(method_name: str) -> str:
    return method_name.lower().replace("-", "_")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_method_result(
    output_dir: str,
    method_name: str,
    result: Dict[str, object],
) -> str:
    ensure_dir(output_dir)
    save_path = os.path.join(
        output_dir, f"{sanitize_method_name(method_name)}_results.json"
    )
    with open(save_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    return save_path


def parse_methods(methods_arg: str) -> List[str]:
    methods = [item.strip() for item in methods_arg.split(",") if item.strip()]
    invalid = [item for item in methods if item not in SUPPORTED_METHODS]
    if invalid:
        raise ValueError(
            f"Unsupported methods: {invalid}. Supported: {list(SUPPORTED_METHODS)}"
        )
    return methods


def build_dataset(args: argparse.Namespace) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, int]]:
    data: Dict[str, Dict[str, List[str]]] = {
        "train": load_csv_split(
            args.train_csv,
            "train",
            args.text_column,
            args.label_column,
        ),
        "test": load_csv_split(
            args.test_csv,
            "test",
            args.text_column,
            args.label_column,
        ),
    }

    if args.val_csv:
        data["val"] = load_csv_split(
            args.val_csv,
            "val",
            args.text_column,
            args.label_column,
        )

    data, label_to_id = encode_labels(data)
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


def run_method(
    method_name: str,
    data: Dict[str, Dict[str, List[str]]],
    feature_cache: Dict[str, Dict[str, np.ndarray]],
    output_dir: str,
    label_to_id: Dict[str, int],
) -> str:
    print(f"\n========== Running {method_name} ==========")
    x_train = feature_cache["train"][method_name]
    y_train = np.asarray(data["train"]["label"], dtype=np.int64)
    clf = fit_classifier(x_train, y_train)

    result: Dict[str, object] = {
        "method": method_name,
        "feature_dim": int(x_train.shape[1]),
        "label_to_id": label_to_id,
        "train": {
            "features": x_train.tolist(),
            "labels": y_train.tolist(),
        },
        "splits": {},
    }

    for split_name in ("val", "test"):
        split = data.get(split_name)
        if not split:
            continue
        x_split = feature_cache[split_name][method_name]
        y_split = np.asarray(split["label"], dtype=np.int64)
        metrics = evaluate_split(clf, x_split, y_split, list(label_to_id.values()))
        result["splits"][split_name] = {
            "features": x_split.tolist(),
            "labels": y_split.tolist(),
            "metrics": metrics,
        }

        if split_name == "test":
            print_split_report("Test", metrics)
        else:
            print_split_report(split_name.capitalize(), metrics)

    save_path = save_method_result(output_dir, method_name, result)
    print(f"Saved {method_name} results to local path: {save_path}")
    return save_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict reproduction of MGTBench metric-based methods."
    )
    parser.add_argument(
        "--train-csv",
        type=str,
        default="/hdd2_data/mjy/ai-dect/data/train.csv",
        help="Training CSV path.",
    )
    parser.add_argument(
        "--val-csv",
        type=str,
        default="/hdd2_data/mjy/ai-dect/data/val.csv",
        help="Validation CSV path.",
    )
    parser.add_argument(
        "--test-csv",
        type=str,
        default="/hdd2_data/mjy/ai-dect/data/test.csv",
        help="Test CSV path.",
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default=DEFAULT_TEXT_COLUMN,
        help="Text column name. Default is 'text'.",
    )
    parser.add_argument(
        "--label-column",
        type=str,
        default=DEFAULT_LABEL_COLUMN,
        help="Label column name. Default is 'label'.",
    )
    parser.add_argument(
        "--base-model-path",
        type=str,
        default="/hdd2_data/mjy/mGPT",
        help="Local causal language model path used by MGTBench metric methods.",
    )
    parser.add_argument(
        "--mask-filling-model-path",
        type=str,
        default="/hdd2_data/mjy/mt5-base",
        help="Kept only for benchmark CLI compatibility. Unused by these methods.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="Rank,Log-Rank,Entropy,Log-Likelihood,GLTR_Rank",
        help="Comma-separated methods to run.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: auto, cpu, cuda, cuda:0, ...",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Optional HuggingFace cache dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="exports/mgtbench_metric_repro",
        help="Directory to save JSON results.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed, aligned with the provided MGTBench code.",
    )
    parser.add_argument(
        "--inference-batch-size",
        type=int,
        default=4,
        help="Batch size for metric feature extraction.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading the model/tokenizer.",
    )
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    args = parse_args()
    methods = parse_methods(args.methods)
    device = resolve_device(args.device)

    print("Configuration:")
    print(json.dumps(vars(args), ensure_ascii=False, indent=2))
    print(f"Resolved device: {device}")
    print(
        "Note: mask_filling_model_path is accepted for compatibility but is not "
        "used by Rank / Log-Rank / Entropy / Log-Likelihood / GLTR_Rank."
    )

    set_seed(args.seed)
    data, label_to_id = build_dataset(args)
    summarize_dataset(data)

    print(f"Loading base model from: {args.base_model_path}")
    base_model, base_tokenizer = load_base_model_and_tokenizer(
        args.base_model_path,
        cache_dir=args.cache_dir,
        trust_remote_code=args.trust_remote_code,
    )
    base_model.to(device)
    base_model.eval()

    ensure_dir(args.output_dir)
    config_path = os.path.join(args.output_dir, "run_config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                **vars(args),
                "resolved_device": str(device),
                "label_to_id": label_to_id,
            },
            handle,
            ensure_ascii=False,
            indent=2,
    )
    print(f"Saved run config to local path: {config_path}")

    print("Precomputing metric features in batches...")
    feature_cache = build_feature_cache(
        methods=methods,
        data=data,
        base_model=base_model,
        base_tokenizer=base_tokenizer,
        device=device,
        batch_size=args.inference_batch_size,
    )

    saved_paths = []
    for method_name in tqdm(methods, desc="Methods", leave=True):
        saved_paths.append(
            run_method(
                method_name=method_name,
                data=data,
                feature_cache=feature_cache,
                output_dir=args.output_dir,
                label_to_id=label_to_id,
            )
        )

    print("\nAll requested methods completed.")
    print("Local result files:")
    for path in saved_paths:
        print(path)


if __name__ == "__main__":
    main()
