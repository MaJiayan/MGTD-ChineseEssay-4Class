#!/usr/bin/env python3
"""Chinese four-class reproduction for StyloAI sentiment-related features.

Original paper / helper define these features in English:
  - EmotionWordCount
  - Polarity
  - Subjectivity
  - VaderCompound

This script adapts them to Chinese texts using Chinese-capable tools:
  - cnsenti sentiment/emotion lexicons for emotion counts and sentiment scores

Outputs:
  - per-sample feature CSVs for train/val/test
  - resumable progress snapshots
  - per-label summary tables
  - optional 4-class RandomForest evaluation on the extracted features
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Dict, Iterator, List, Sequence, Tuple

csv.field_size_limit(sys.maxsize)

try:
    from cnsenti import Emotion, Sentiment  # type: ignore
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit(
        "Missing runtime dependencies. Install them in mjyenv first: pip install cnsenti"
    ) from exc


FEATURE_NAMES = [
    "emotion_word_count",
    "polarity",
    "subjectivity",
    "vader_compound",
]

EXTRA_FEATURE_COLUMNS = [
    "text_char_count",
    "word_count",
    "sentiment_pos_count",
    "sentiment_neg_count",
]

ROW_FIELDS = [
    "split",
    "row_index",
    "label_raw",
    "label",
    "is_valid",
    "text_char_count",
    "word_count",
    "emotion_word_count",
    "polarity",
    "subjectivity",
    "vader_compound",
    "sentiment_pos_count",
    "sentiment_neg_count",
    "error_message",
]

SUMMARY_STATS = ["mean", "std", "median", "min", "max"]
EMOTION_KEYS = ["好", "乐", "哀", "怒", "惧", "恶", "惊"]

_EMOTION_LEXICON: Emotion | None = None
_SENTIMENT_LEXICON: Sentiment | None = None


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


def safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_lexicon_polarity(pos_count: int, neg_count: int) -> float:
    total = pos_count + neg_count
    if total == 0:
        return 0.0
    return (pos_count - neg_count) / total


def compute_vader_style_compound(pos_count: int, neg_count: int) -> float:
    # VADER's original compound is a normalized single score in [-1, 1].
    # For Chinese adaptation we use lexicon count difference and the same
    # normalization form to keep the score bounded and length-aware.
    raw = float(pos_count - neg_count)
    if raw == 0.0:
        return 0.0
    return raw / math.sqrt(raw * raw + 15.0)


def init_worker() -> None:
    global _EMOTION_LEXICON, _SENTIMENT_LEXICON
    _EMOTION_LEXICON = Emotion()
    _SENTIMENT_LEXICON = Sentiment()


def extract_features(text: str, emotion_lexicon: Emotion, sentiment_lexicon: Sentiment) -> Dict[str, float]:
    emotion_stats = emotion_lexicon.emotion_count(text)
    sentiment_stats = sentiment_lexicon.sentiment_count(text)

    word_count = int(sentiment_stats.get("words", 0))
    emotion_word_count = int(sum(int(emotion_stats.get(key, 0)) for key in EMOTION_KEYS))
    pos_count = int(sentiment_stats.get("pos", 0))
    neg_count = int(sentiment_stats.get("neg", 0))

    # Chinese subjectivity adaptation:
    # approximate subjective intensity by the ratio of sentiment-bearing words.
    subjectivity = safe_divide(pos_count + neg_count, word_count)

    polarity = compute_lexicon_polarity(pos_count=pos_count, neg_count=neg_count)
    vader_compound = compute_vader_style_compound(pos_count=pos_count, neg_count=neg_count)

    return {
        "text_char_count": float(len(text)),
        "word_count": float(word_count),
        "emotion_word_count": float(emotion_word_count),
        "polarity": float(polarity),
        "subjectivity": float(subjectivity),
        "vader_compound": float(vader_compound),
        "sentiment_pos_count": float(pos_count),
        "sentiment_neg_count": float(neg_count),
    }


def extract_features_from_globals(text: str) -> Dict[str, float]:
    global _EMOTION_LEXICON, _SENTIMENT_LEXICON
    if _EMOTION_LEXICON is None or _SENTIMENT_LEXICON is None:
        init_worker()
    assert _EMOTION_LEXICON is not None
    assert _SENTIMENT_LEXICON is not None
    return extract_features(
        text=text,
        emotion_lexicon=_EMOTION_LEXICON,
        sentiment_lexicon=_SENTIMENT_LEXICON,
    )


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


def process_task(task: Tuple[str, int, str, str, str]) -> Dict[str, object]:
    split, row_index, label_raw, label, text = task
    if not text:
        return make_invalid_row(split, row_index, label_raw, label, "empty_text")
    if not label:
        return make_invalid_row(split, row_index, label_raw, label, "empty_label")
    try:
        features = extract_features_from_globals(text)
        return make_feature_row(split, row_index, label_raw, label, features)
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        return make_invalid_row(split, row_index, label_raw, label, f"feature_error:{exc}")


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
        "splits": {
            split: {
                "processed_rows": 0,
                "completed": False,
                "feature_csv": str(args.output_dir / f"features_{split}.csv"),
            }
            for split in splits
        },
        "save_every": args.save_every,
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
    progress: Dict[str, object],
    progress_path: Path,
    save_every: int,
    num_workers: int,
    batch_size: int,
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
            executor = None
            if num_workers > 1:
                executor = ProcessPoolExecutor(max_workers=num_workers, initializer=init_worker)
            try:
                pending_tasks: List[Tuple[str, int, str, str, str]] = []
                reached_limit = False

                def flush_tasks(tasks: List[Tuple[str, int, str, str, str]]) -> None:
                    nonlocal local_processed
                    if not tasks:
                        return
                    if executor is None:
                        results = [process_task(task) for task in tasks]
                    else:
                        results = executor.map(process_task, tasks, chunksize=max(1, batch_size // max(1, num_workers * 4)))
                    for feature_row in results:
                        writer.writerow(feature_row)
                        local_processed += 1
                        if local_processed % save_every == 0:
                            handle.flush()
                            split_state["processed_rows"] = local_processed
                            split_state["completed"] = False
                            progress["updated_at"] = iso_now()
                            save_json(progress_path, progress)

                for row_index, row in enumerate(reader):
                    if row_index < processed_rows:
                        continue
                    if limit is not None and row_index >= limit:
                        reached_limit = True
                        break

                    text = (row.get("text") or "").strip()
                    label_raw = (row.get("label") or "").strip()
                    label = normalize_label(label_raw)
                    pending_tasks.append((split, row_index, label_raw, label, text))

                    if len(pending_tasks) >= batch_size:
                        flush_tasks(pending_tasks)
                        pending_tasks = []

                flush_tasks(pending_tasks)
            finally:
                if executor is not None:
                    executor.shutdown(wait=True)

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

    def label_sort_key(item: str) -> Tuple[int, str]:
        try:
            return (0, f"{int(item):08d}")
        except ValueError:
            return (1, item)

    for label in sorted(overall_store.keys(), key=label_sort_key):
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

    for split, label in sorted(split_store.keys(), key=lambda item: (item[0], label_sort_key(item[1]))):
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
        "adaptation_notes": {
            "emotion_word_count": "Sum of Chinese emotion lexicon matches across 好/乐/哀/怒/惧/恶/惊 from cnsenti.Emotion.",
            "polarity": "Chinese polarity adaptation from lexicon pos-neg counts: (pos-neg)/(pos+neg).",
            "subjectivity": "Chinese adaptation: ratio of sentiment-bearing words (pos+neg) to total segmented words.",
            "vader_compound": "Chinese VADER-style adaptation from lexicon pos-neg counts, normalized to [-1,1].",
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

    x_train, y_train = load_xy(feature_paths["train"])
    x_val, y_val = load_xy(feature_paths["val"])
    x_test, y_test = load_xy(feature_paths["test"])

    classifier = RandomForestClassifier(random_state=seed, n_jobs=-1)
    classifier.fit(x_train, y_train)

    ordered_labels = sorted(set(y_train + y_val + y_test), key=lambda item: (0, f"{int(item):08d}") if item.isdigit() else (1, item))

    def evaluate_split(x_data: List[List[float]], y_true: List[str]) -> Dict[str, object]:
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
        "train": evaluate_split(x_train, y_train),
        "val": evaluate_split(x_val, y_val),
        "test": evaluate_split(x_test, y_test),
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
        "--source-helper",
        type=Path,
        default=Path("/hdd2_data/ARIS/users/ou_c5270f5fe921cc11c1570e76e82c3df2/files/blobs/helper_functions.py"),
        help="Path to the original helper_functions.py reference file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/hdd2_data/ARIS/users/ou_c5270f5fe921cc11c1570e76e82c3df2/exports/styloai_zh_multiclass_sentiment"),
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
        "--save-every",
        type=int,
        default=250,
        help="Persist progress every N processed rows.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of worker processes for feature extraction. Use 1 for sequential mode.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Number of rows to dispatch in each processing batch.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N rows of each split. Useful for smoke tests.",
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

    init_worker()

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
            progress=progress,
            progress_path=progress_path,
            save_every=args.save_every,
            num_workers=max(1, args.num_workers),
            batch_size=max(1, args.batch_size),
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
