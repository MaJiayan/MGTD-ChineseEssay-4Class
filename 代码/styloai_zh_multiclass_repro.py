#!/usr/bin/env python3
"""Chinese four-class reproduction for selected StyloAI stylometric features.

This script adapts the English word-level feature definitions from:
  - StyloAI: Distinguishing AI-Generated Content with Stylometric Analysis
  - helper_functions.py

Target features:
  - UniqueWordCount
  - TTR
  - HapaxLegomenonRate
  - StopWordCount

Adaptations for the current task:
  - Chinese tokenization via jieba by default
  - User-provided Chinese stopword list
  - Four-class labels from train/val/test CSV files
  - Resumable feature extraction with progress snapshots
  - Optional RandomForest four-class classification on the extracted features
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

csv.field_size_limit(sys.maxsize)

try:
    import jieba  # type: ignore
except ImportError:  # pragma: no cover - runtime dependency
    jieba = None


FEATURE_NAMES = [
    "unique_word_count",
    "ttr",
    "hapax_legomenon_rate",
    "stop_word_count",
]

EXTRA_FEATURE_COLUMNS = [
    "text_char_count",
    "word_count",
    "hapax_legomenon_count",
]

ROW_FIELDS = [
    "split",
    "row_index",
    "label_raw",
    "label",
    "is_valid",
    "text_char_count",
    "word_count",
    "unique_word_count",
    "ttr",
    "hapax_legomenon_count",
    "hapax_legomenon_rate",
    "stop_word_count",
    "error_message",
]

SUMMARY_FIELDS = [
    "scope",
    "split",
    "label",
    "count",
]

SUMMARY_STATS = ["mean", "std", "median", "min", "max"]

TOKEN_CONTENT_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")
REGEX_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")


def iso_now() -> str:
    return datetime.now().astimezone().replace(microsecond=0).isoformat()


def normalize_label(label: str) -> str:
    text = (label or "").strip()
    if not text:
        return ""
    try:
        numeric = float(text)
        if numeric.is_integer():
            return str(int(numeric))
    except ValueError:
        pass
    return text


def token_has_content(token: str) -> bool:
    return bool(TOKEN_CONTENT_RE.search(token))


def normalize_token(token: str) -> str:
    return token.strip().lower()


def load_stopwords(path: Path) -> set[str]:
    stopwords = set()
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            token = normalize_token(line)
            if token:
                stopwords.add(token)
    return stopwords


def tokenize_text(text: str, tokenizer: str) -> List[str]:
    if tokenizer == "jieba":
        if jieba is None:
            raise RuntimeError("jieba is not installed, cannot use --tokenizer jieba")
        raw_tokens = jieba.lcut(text, cut_all=False)
    elif tokenizer == "regex":
        raw_tokens = REGEX_TOKEN_RE.findall(text)
    else:
        raise ValueError(f"Unsupported tokenizer: {tokenizer}")

    tokens: List[str] = []
    for token in raw_tokens:
        normalized = normalize_token(token)
        if not normalized:
            continue
        if not token_has_content(normalized):
            continue
        tokens.append(normalized)
    return tokens


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def extract_features(text: str, stopwords: set[str], tokenizer: str) -> Dict[str, float]:
    tokens = tokenize_text(text, tokenizer)
    token_counter = Counter(tokens)
    word_count = len(tokens)
    unique_word_count = len(token_counter)
    hapax_legomenon_count = sum(1 for count in token_counter.values() if count == 1)
    stop_word_count = sum(1 for token in tokens if token in stopwords)
    return {
        "text_char_count": float(len(text)),
        "word_count": float(word_count),
        "unique_word_count": float(unique_word_count),
        "ttr": float(safe_divide(unique_word_count, word_count)),
        "hapax_legomenon_count": float(hapax_legomenon_count),
        "hapax_legomenon_rate": float(safe_divide(hapax_legomenon_count, word_count)),
        "stop_word_count": float(stop_word_count),
    }


def make_invalid_row(split: str, row_index: int, label_raw: str, label: str, error: str) -> Dict[str, object]:
    row: Dict[str, object] = {
        "split": split,
        "row_index": row_index,
        "label_raw": label_raw,
        "label": label,
        "is_valid": 0,
        "error_message": error,
    }
    for field in EXTRA_FEATURE_COLUMNS + FEATURE_NAMES:
        row[field] = 0.0
    return row


def make_feature_row(
    split: str,
    row_index: int,
    label_raw: str,
    label: str,
    features: Dict[str, float],
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "split": split,
        "row_index": row_index,
        "label_raw": label_raw,
        "label": label,
        "is_valid": 1,
        "error_message": "",
    }
    row.update(features)
    return row


def count_data_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _ in reader)


def save_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def default_progress(args: argparse.Namespace, splits: Sequence[str]) -> Dict[str, object]:
    return {
        "script": Path(__file__).name,
        "paper": "StyloAI: Distinguishing AI-Generated Content with Stylometric Analysis",
        "source_helper": str(args.source_helper),
        "dataset_dir": str(args.dataset_dir),
        "stopword_path": str(args.stopword_path),
        "tokenizer": args.tokenizer,
        "save_every": args.save_every,
        "splits": {
            split: {
                "processed_rows": 0,
                "completed": False,
                "feature_csv": str(args.output_dir / f"features_{split}.csv"),
            }
            for split in splits
        },
        "updated_at": iso_now(),
        "completed": False,
    }


def reconcile_progress(progress: Dict[str, object], output_dir: Path, splits: Sequence[str]) -> Dict[str, object]:
    splits_state = progress.setdefault("splits", {})
    if not isinstance(splits_state, dict):
        raise ValueError("Invalid progress file: splits must be an object")

    for split in splits:
        split_state = splits_state.setdefault(split, {})
        if not isinstance(split_state, dict):
            raise ValueError(f"Invalid progress file: split state for {split} must be an object")
        feature_csv = output_dir / f"features_{split}.csv"
        existing_rows = count_data_rows(feature_csv)
        progress_rows = int(split_state.get("processed_rows", 0))
        split_state["processed_rows"] = min(progress_rows, existing_rows) if feature_csv.exists() else 0
        if existing_rows > progress_rows:
            split_state["processed_rows"] = existing_rows
        split_state["feature_csv"] = str(feature_csv)
        split_state["completed"] = bool(split_state.get("completed", False))

    progress["updated_at"] = iso_now()
    return progress


def open_feature_writer(path: Path, append: bool) -> Tuple[object, csv.DictWriter]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a" if append else "w", encoding="utf-8", newline="")
    writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS)
    if not append:
        writer.writeheader()
    return handle, writer


def process_split(
    split: str,
    input_path: Path,
    output_path: Path,
    stopwords: set[str],
    tokenizer: str,
    progress: Dict[str, object],
    progress_path: Path,
    save_every: int,
    limit: int | None = None,
) -> None:
    splits_state = progress["splits"]
    assert isinstance(splits_state, dict)
    split_state = splits_state[split]
    assert isinstance(split_state, dict)
    processed_rows = int(split_state.get("processed_rows", 0))
    append = processed_rows > 0 and output_path.exists()
    handle, writer = open_feature_writer(output_path, append=append)
    local_processed = processed_rows

    try:
        with input_path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            for row_index, row in enumerate(reader):
                if row_index < processed_rows:
                    continue
                if limit is not None and row_index >= limit:
                    break

                text = (row.get("text") or "").strip()
                label_raw = (row.get("label") or "").strip()
                label = normalize_label(label_raw)

                if not text:
                    feature_row = make_invalid_row(
                        split=split,
                        row_index=row_index,
                        label_raw=label_raw,
                        label=label,
                        error="empty_text",
                    )
                elif not label:
                    feature_row = make_invalid_row(
                        split=split,
                        row_index=row_index,
                        label_raw=label_raw,
                        label=label,
                        error="empty_label",
                    )
                else:
                    try:
                        features = extract_features(text=text, stopwords=stopwords, tokenizer=tokenizer)
                        feature_row = make_feature_row(
                            split=split,
                            row_index=row_index,
                            label_raw=label_raw,
                            label=label,
                            features=features,
                        )
                    except Exception as exc:  # pragma: no cover - defensive runtime guard
                        feature_row = make_invalid_row(
                            split=split,
                            row_index=row_index,
                            label_raw=label_raw,
                            label=label,
                            error=f"feature_error:{exc}",
                        )

                writer.writerow(feature_row)
                local_processed += 1

                if local_processed % save_every == 0:
                    handle.flush()
                    split_state["processed_rows"] = local_processed
                    split_state["completed"] = False
                    progress["updated_at"] = iso_now()
                    save_json(progress_path, progress)

        handle.flush()
        split_state["processed_rows"] = local_processed
        split_state["completed"] = limit is None
        progress["updated_at"] = iso_now()
        save_json(progress_path, progress)
    finally:
        handle.close()


def iter_feature_rows(path: Path) -> Iterator[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            yield row


def calc_summary_stats(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {key: 0.0 for key in SUMMARY_STATS}

    count = len(values)
    mean_value = sum(values) / count
    variance = sum((value - mean_value) ** 2 for value in values) / count
    return {
        "mean": mean_value,
        "std": math.sqrt(variance),
        "median": float(median(values)),
        "min": min(values),
        "max": max(values),
    }


def write_summary_rows(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_summaries(feature_paths: Dict[str, Path], output_dir: Path) -> Dict[str, object]:
    overall_store: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    split_store: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    invalid_rows = 0

    for split, path in feature_paths.items():
        for row in iter_feature_rows(path):
            if row["is_valid"] != "1":
                invalid_rows += 1
                continue
            label = row["label"]
            for feature_name in EXTRA_FEATURE_COLUMNS + FEATURE_NAMES:
                value = float(row[feature_name])
                overall_store[label][feature_name].append(value)
                split_store[(split, label)][feature_name].append(value)

    overall_rows: List[Dict[str, object]] = []
    split_rows: List[Dict[str, object]] = []

    for label in sorted(overall_store.keys(), key=lambda item: (float(item) if item.isdigit() else item)):
        row: Dict[str, object] = {
            "scope": "overall",
            "split": "all",
            "label": label,
            "count": len(overall_store[label]["word_count"]),
        }
        for feature_name in EXTRA_FEATURE_COLUMNS + FEATURE_NAMES:
            stats = calc_summary_stats(overall_store[label][feature_name])
            for stat_name, stat_value in stats.items():
                row[f"{feature_name}_{stat_name}"] = stat_value
        overall_rows.append(row)

    for split, label in sorted(
        split_store.keys(),
        key=lambda item: (
            item[0],
            float(item[1]) if item[1].isdigit() else item[1],
        ),
    ):
        row = {
            "scope": "split",
            "split": split,
            "label": label,
            "count": len(split_store[(split, label)]["word_count"]),
        }
        for feature_name in EXTRA_FEATURE_COLUMNS + FEATURE_NAMES:
            stats = calc_summary_stats(split_store[(split, label)][feature_name])
            for stat_name, stat_value in stats.items():
                row[f"{feature_name}_{stat_name}"] = stat_value
        split_rows.append(row)

    overall_path = output_dir / "summary_overall_by_label.csv"
    split_path = output_dir / "summary_by_split_and_label.csv"
    write_summary_rows(overall_rows, overall_path)
    write_summary_rows(split_rows, split_path)

    summary_json = {
        "paper": "StyloAI: Distinguishing AI-Generated Content with Stylometric Analysis",
        "feature_definitions": {
            "unique_word_count": "Number of unique segmented word tokens in the text.",
            "ttr": "Type-token ratio = unique_word_count / word_count.",
            "hapax_legomenon_rate": "Proportion of tokens that appear exactly once.",
            "stop_word_count": "Number of segmented tokens matching the provided Chinese stopword list.",
        },
        "invalid_rows": invalid_rows,
        "summary_overall_csv": str(overall_path),
        "summary_by_split_csv": str(split_path),
    }
    save_json(output_dir / "summary_manifest.json", summary_json)
    return summary_json


def maybe_train_random_forest(feature_paths: Dict[str, Path], output_dir: Path, seed: int) -> Dict[str, object]:
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("scikit-learn is required for --train-rf") from exc

    def load_xy(path: Path) -> Tuple[List[List[float]], List[str]]:
        features: List[List[float]] = []
        labels: List[str] = []
        for row in iter_feature_rows(path):
            if row["is_valid"] != "1":
                continue
            labels.append(row["label"])
            features.append([float(row[feature_name]) for feature_name in FEATURE_NAMES])
        return features, labels

    train_path = feature_paths["train"]
    val_path = feature_paths.get("val")
    test_path = feature_paths.get("test")

    x_train, y_train = load_xy(train_path)
    x_val, y_val = load_xy(val_path) if val_path is not None else ([], [])
    x_test, y_test = load_xy(test_path) if test_path is not None else ([], [])

    classifier = RandomForestClassifier(random_state=seed, n_jobs=-1)
    classifier.fit(x_train, y_train)

    ordered_labels = sorted(set(y_train + y_val + y_test), key=lambda item: (float(item) if item.isdigit() else item))

    def evaluate_split(name: str, x_data: List[List[float]], y_true: List[str]) -> Dict[str, object]:
        if not x_data:
            return {"num_samples": 0}
        y_pred = classifier.predict(x_data)
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=ordered_labels,
            average="macro",
            zero_division=0,
        )
        weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=ordered_labels,
            average="weighted",
            zero_division=0,
        )
        per_class_p, per_class_r, per_class_f1, per_class_support = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=ordered_labels,
            average=None,
            zero_division=0,
        )
        return {
            "num_samples": len(y_true),
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_precision": macro_p,
            "macro_recall": macro_r,
            "macro_f1": macro_f1,
            "weighted_precision": weighted_p,
            "weighted_recall": weighted_r,
            "weighted_f1": weighted_f1,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ordered_labels).tolist(),
            "per_class": {
                label: {
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "support": int(support),
                }
                for label, precision, recall, f1, support in zip(
                    ordered_labels,
                    per_class_p,
                    per_class_r,
                    per_class_f1,
                    per_class_support,
                )
            },
        }

    results = {
        "model": "RandomForestClassifier",
        "paper_alignment": "Uses the paper's classifier family, adapted from binary to four-class classification.",
        "feature_names": FEATURE_NAMES,
        "ordered_labels": ordered_labels,
        "feature_importances": {
            feature_name: float(importance)
            for feature_name, importance in zip(FEATURE_NAMES, classifier.feature_importances_)
        },
        "train": evaluate_split("train", x_train, y_train),
        "val": evaluate_split("val", x_val, y_val),
        "test": evaluate_split("test", x_test, y_test),
    }

    save_json(output_dir / "rf_metrics.json", results)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/hdd2_data/mjy/ai-dect/data"),
        help="Directory containing train.csv, val.csv and test.csv.",
    )
    parser.add_argument(
        "--stopword-path",
        type=Path,
        default=Path("/hdd2_data/mjy/ai-dect/data/stop_word.txt"),
        help="Chinese stopword list path.",
    )
    parser.add_argument(
        "--source-helper",
        type=Path,
        default=Path("/hdd2_data/ARIS/users/ou_c5270f5fe921cc11c1570e76e82c3df2/files/blobs/helper_functions.py"),
        help="Path to the original helper_functions.py reference file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/hdd2_data/ARIS/users/ou_c5270f5fe921cc11c1570e76e82c3df2/exports/styloai_zh_multiclass"),
        help="Directory for features, summaries, progress and model outputs.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="Dataset splits to process.",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["jieba", "regex"],
        default="jieba",
        help="Tokenization strategy for Chinese texts.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=500,
        help="Persist progress every N processed rows.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N rows of each split. Useful for validation.",
    )
    parser.add_argument(
        "--train-rf",
        action="store_true",
        help="Train and evaluate a four-class RandomForest on the extracted features.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for optional RandomForest training.",
    )
    parser.add_argument(
        "--reset-progress",
        action="store_true",
        help="Delete the existing output directory before running.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.reset_progress and args.output_dir.exists():
        shutil.rmtree(args.output_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.output_dir / "progress.json"

    stopwords = load_stopwords(args.stopword_path)
    if args.tokenizer == "jieba" and jieba is not None:
        jieba.initialize()

    progress = default_progress(args=args, splits=args.splits)
    if progress_path.exists():
        progress = load_json(progress_path)
    progress = reconcile_progress(progress=progress, output_dir=args.output_dir, splits=args.splits)
    save_json(progress_path, progress)

    feature_paths: Dict[str, Path] = {}
    for split in args.splits:
        input_path = args.dataset_dir / f"{split}.csv"
        output_path = args.output_dir / f"features_{split}.csv"
        feature_paths[split] = output_path
        process_split(
            split=split,
            input_path=input_path,
            output_path=output_path,
            stopwords=stopwords,
            tokenizer=args.tokenizer,
            progress=progress,
            progress_path=progress_path,
            save_every=args.save_every,
            limit=args.limit,
        )

    progress["completed"] = args.limit is None
    progress["updated_at"] = iso_now()
    save_json(progress_path, progress)

    summary_manifest = build_summaries(feature_paths=feature_paths, output_dir=args.output_dir)

    result_manifest = {
        "paper": "StyloAI: Distinguishing AI-Generated Content with Stylometric Analysis",
        "source_helper": str(args.source_helper),
        "dataset_dir": str(args.dataset_dir),
        "stopword_path": str(args.stopword_path),
        "tokenizer": args.tokenizer,
        "feature_names": FEATURE_NAMES,
        "output_dir": str(args.output_dir),
        "progress_json": str(progress_path),
        "feature_csvs": {split: str(path) for split, path in feature_paths.items()},
        "summary_manifest": summary_manifest,
        "random_forest_metrics": None,
    }

    if args.train_rf and args.limit is None:
        result_manifest["random_forest_metrics"] = maybe_train_random_forest(
            feature_paths=feature_paths,
            output_dir=args.output_dir,
            seed=args.seed,
        )

    save_json(args.output_dir / "result_manifest.json", result_manifest)
    print(json.dumps(result_manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
