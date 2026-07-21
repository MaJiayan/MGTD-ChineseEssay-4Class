#!/usr/bin/env python3
"""Chinese four-class reproduction for discourse / POS distribution features.

Target features:
  - 重复词比例
  - 连接词比例
  - 名词占比
  - 动词占比
  - 形容词占比
  - 副词占比
  - 虚词占比
  - 连词占比
  - 结论句比例
  - 过渡句比例
  - “首先/其次/最后”模板化连接词比例

This script is a Chinese adaptation for four-class essay data. It supports:
  - per-sample feature extraction
  - resumable progress snapshots
  - per-label summary tables
  - RandomForest results for each single feature and all features
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Dict, Iterator, List, Sequence, Tuple

csv.field_size_limit(sys.maxsize)

try:
    import jieba  # type: ignore
    import jieba.posseg as pseg  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Missing runtime dependency: jieba") from exc


FEATURE_NAMES = [
    "repeated_word_ratio",
    "connective_ratio",
    "noun_ratio",
    "verb_ratio",
    "adjective_ratio",
    "adverb_ratio",
    "function_word_ratio",
    "conjunction_ratio",
    "conclusion_sentence_ratio",
    "transition_sentence_ratio",
    "template_connective_ratio",
]

EXTRA_FEATURE_COLUMNS = [
    "text_char_count",
    "sentence_count",
    "word_count",
    "repeated_word_count",
    "connective_count",
    "noun_count",
    "verb_count",
    "adjective_count",
    "adverb_count",
    "function_word_count",
    "conjunction_count",
    "conclusion_sentence_count",
    "transition_sentence_count",
    "template_connective_count",
]

ROW_FIELDS = [
    "split",
    "row_index",
    "label_raw",
    "label",
    "is_valid",
    *EXTRA_FEATURE_COLUMNS,
    *FEATURE_NAMES,
    "error_message",
]

SUMMARY_STATS = ["mean", "std", "median", "min", "max"]

SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;\n\r]+")
TOKEN_CONTENT_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")

FUNCTION_POS_PREFIXES = ("p", "c", "u", "y", "e", "o", "r")

CONNECTIVE_TERMS = {
    "因为",
    "所以",
    "因此",
    "因而",
    "于是",
    "然而",
    "但是",
    "不过",
    "可是",
    "并且",
    "而且",
    "此外",
    "另外",
    "同时",
    "接着",
    "随后",
    "然后",
    "首先",
    "其次",
    "最后",
    "总之",
    "综上",
    "例如",
    "比如",
    "一方面",
    "另一方面",
    "不仅",
    "反而",
    "反之",
}

CONJUNCTION_TERMS = {
    "和",
    "与",
    "及",
    "并",
    "并且",
    "而且",
    "而",
    "但",
    "但是",
    "然而",
    "不过",
    "或者",
    "或",
    "还是",
    "因为",
    "所以",
    "如果",
    "虽然",
    "且",
    "于是",
}

CONCLUSION_MARKERS = {
    "总之",
    "综上",
    "综上所述",
    "由此可见",
    "可见",
    "总的来说",
    "总而言之",
    "最后",
    "最终",
    "因此",
    "所以",
}

TRANSITION_MARKERS = {
    "然而",
    "但是",
    "不过",
    "与此同时",
    "同时",
    "另外",
    "此外",
    "接着",
    "随后",
    "然后",
    "于是",
    "一方面",
    "另一方面",
    "相反",
    "反之",
    "相比之下",
}

TEMPLATE_CONNECTIVE_MARKERS = {
    "首先",
    "其次",
    "最后",
    "第一",
    "第二",
    "第三",
    "一是",
    "二是",
    "三是",
}

FEATURE_GROUPS = {
    "repeated_word_ratio": ["repeated_word_ratio"],
    "connective_ratio": ["connective_ratio"],
    "noun_ratio": ["noun_ratio"],
    "verb_ratio": ["verb_ratio"],
    "adjective_ratio": ["adjective_ratio"],
    "adverb_ratio": ["adverb_ratio"],
    "function_word_ratio": ["function_word_ratio"],
    "conjunction_ratio": ["conjunction_ratio"],
    "conclusion_sentence_ratio": ["conclusion_sentence_ratio"],
    "transition_sentence_ratio": ["transition_sentence_ratio"],
    "template_connective_ratio": ["template_connective_ratio"],
    "all_features": FEATURE_NAMES,
}

_JIEBA_READY = False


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


def split_sentences(text: str) -> List[str]:
    sentences = [piece.strip() for piece in SENTENCE_SPLIT_RE.split(text) if piece.strip()]
    return sentences or ([text.strip()] if text.strip() else [])


def tokenize_pos(text: str) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    for token, flag in pseg.cut(text):
        normalized = token.strip()
        if not normalized:
            continue
        if not TOKEN_CONTENT_RE.search(normalized):
            continue
        items.append((normalized, flag))
    return items


def count_phrase_occurrences(text: str, phrases: Sequence[str] | set[str]) -> int:
    return sum(text.count(phrase) for phrase in phrases)


def count_sentences_with_markers(sentences: Sequence[str], markers: Sequence[str] | set[str]) -> int:
    count = 0
    for sentence in sentences:
        if any(marker in sentence for marker in markers):
            count += 1
    return count


def extract_features(text: str) -> Dict[str, float]:
    sentences = split_sentences(text)
    pos_tokens = tokenize_pos(text)
    tokens = [token for token, _ in pos_tokens]
    word_count = len(tokens)
    sentence_count = len(sentences)
    token_counter = Counter(tokens)

    repeated_word_count = sum(count - 1 for count in token_counter.values() if count > 1)
    connective_count = count_phrase_occurrences(text, CONNECTIVE_TERMS)

    noun_count = 0
    verb_count = 0
    adjective_count = 0
    adverb_count = 0
    function_word_count = 0
    conjunction_count = 0

    for token, flag in pos_tokens:
        if flag.startswith("n"):
            noun_count += 1
        if flag.startswith("v"):
            verb_count += 1
        if flag.startswith("a"):
            adjective_count += 1
        if flag.startswith("d"):
            adverb_count += 1
        if flag.startswith(FUNCTION_POS_PREFIXES):
            function_word_count += 1
        if flag.startswith("c") or token in CONJUNCTION_TERMS:
            conjunction_count += 1

    conclusion_sentence_count = count_sentences_with_markers(sentences, CONCLUSION_MARKERS)
    transition_sentence_count = count_sentences_with_markers(sentences, TRANSITION_MARKERS)
    template_connective_count = count_sentences_with_markers(sentences, TEMPLATE_CONNECTIVE_MARKERS)

    return {
        "text_char_count": float(len(text)),
        "sentence_count": float(sentence_count),
        "word_count": float(word_count),
        "repeated_word_count": float(repeated_word_count),
        "connective_count": float(connective_count),
        "noun_count": float(noun_count),
        "verb_count": float(verb_count),
        "adjective_count": float(adjective_count),
        "adverb_count": float(adverb_count),
        "function_word_count": float(function_word_count),
        "conjunction_count": float(conjunction_count),
        "conclusion_sentence_count": float(conclusion_sentence_count),
        "transition_sentence_count": float(transition_sentence_count),
        "template_connective_count": float(template_connective_count),
        "repeated_word_ratio": float(safe_divide(repeated_word_count, word_count)),
        "connective_ratio": float(safe_divide(connective_count, word_count)),
        "noun_ratio": float(safe_divide(noun_count, word_count)),
        "verb_ratio": float(safe_divide(verb_count, word_count)),
        "adjective_ratio": float(safe_divide(adjective_count, word_count)),
        "adverb_ratio": float(safe_divide(adverb_count, word_count)),
        "function_word_ratio": float(safe_divide(function_word_count, word_count)),
        "conjunction_ratio": float(safe_divide(conjunction_count, word_count)),
        "conclusion_sentence_ratio": float(safe_divide(conclusion_sentence_count, sentence_count)),
        "transition_sentence_ratio": float(safe_divide(transition_sentence_count, sentence_count)),
        "template_connective_ratio": float(safe_divide(template_connective_count, sentence_count)),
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


def init_worker() -> None:
    global _JIEBA_READY
    if not _JIEBA_READY:
        jieba.initialize()
        _JIEBA_READY = True


def process_task(task: Tuple[str, int, str, str, str]) -> Dict[str, object]:
    split, row_index, label_raw, label, text = task
    if not text:
        return make_invalid_row(split, row_index, label_raw, label, "empty_text")
    if not label:
        return make_invalid_row(split, row_index, label_raw, label, "empty_label")
    try:
        features = extract_features(text)
        return make_feature_row(split, row_index, label_raw, label, features)
    except Exception as exc:  # pragma: no cover
        return make_invalid_row(split, row_index, label_raw, label, f"feature_error:{exc}")


def default_progress(args: argparse.Namespace, splits: Sequence[str]) -> Dict[str, object]:
    return {
        "script": Path(__file__).name,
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

            def flush_tasks(tasks: List[Tuple[str, int, str, str, str]]) -> None:
                nonlocal local_processed
                if not tasks:
                    return
                if executor is None:
                    results = [process_task(task) for task in tasks]
                else:
                    results = executor.map(
                        process_task,
                        tasks,
                        chunksize=max(1, batch_size // max(1, num_workers * 2)),
                    )
                for feature_row in results:
                    writer.writerow(feature_row)
                    local_processed += 1
                    if local_processed % save_every == 0:
                        handle.flush()
                        split_state["processed_rows"] = local_processed
                        split_state["completed"] = False
                        progress["updated_at"] = iso_now()
                        save_json(progress_path, progress)

            try:
                pending_tasks: List[Tuple[str, int, str, str, str]] = []
                for row_index, row in enumerate(reader):
                    if row_index < processed_rows:
                        continue
                    if limit is not None and row_index >= limit:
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
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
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

    def label_sort_key(item: str) -> Tuple[int, str]:
        try:
            return (0, f"{int(item):08d}")
        except ValueError:
            return (1, item)

    overall_rows: List[Dict[str, object]] = []
    split_rows: List[Dict[str, object]] = []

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
        "adaptation_notes": {
            "repeated_word_ratio": "Repeated-token share: sum(max(count-1,0)) / word_count.",
            "connective_ratio": "Occurrences of curated Chinese connective phrases divided by word_count.",
            "noun/verb/adjective/adverb_ratio": "POS-based token share using jieba.posseg tags.",
            "function_word_ratio": "Share of tokens whose POS starts with p/c/u/y/e/o/r.",
            "conjunction_ratio": "Share of tokens tagged as conjunctions or matching common Chinese conjunctions.",
            "conclusion_sentence_ratio": "Share of sentences containing curated conclusion markers.",
            "transition_sentence_ratio": "Share of sentences containing curated transition markers.",
            "template_connective_ratio": "Share of sentences containing ‘首先/其次/最后/第一/第二/第三’ style markers.",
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
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("scikit-learn is required for --train-rf") from exc

    def load_xy(path: Path, selected_features: Sequence[str]) -> Tuple[List[List[float]], List[str]]:
        features: List[List[float]] = []
        labels: List[str] = []
        for row in iter_feature_rows(path):
            if row["is_valid"] != "1":
                continue
            labels.append(row["label"])
            features.append([float(row[feature_name]) for feature_name in selected_features])
        return features, labels

    _, y_train = load_xy(feature_paths["train"], FEATURE_NAMES[:1])
    _, y_val = load_xy(feature_paths["val"], FEATURE_NAMES[:1])
    _, y_test = load_xy(feature_paths["test"], FEATURE_NAMES[:1])
    ordered_labels = sorted(
        set(y_train + y_val + y_test),
        key=lambda item: (0, f"{int(item):08d}") if item.isdigit() else (1, item),
    )

    def evaluate_split(classifier: "RandomForestClassifier", x_data: List[List[float]], y_true: List[str]) -> Dict[str, object]:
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
        "ordered_labels": ordered_labels,
        "groups": {},
    }
    flat_rows: List[Dict[str, object]] = []

    for group_name, selected_features in FEATURE_GROUPS.items():
        x_train, y_train_local = load_xy(feature_paths["train"], selected_features)
        x_val, y_val_local = load_xy(feature_paths["val"], selected_features)
        x_test, y_test_local = load_xy(feature_paths["test"], selected_features)

        classifier = RandomForestClassifier(random_state=seed, n_estimators=300, n_jobs=-1)
        classifier.fit(x_train, y_train_local)

        group_result = {
            "feature_names": list(selected_features),
            "feature_importances": {
                feature_name: float(importance)
                for feature_name, importance in zip(selected_features, classifier.feature_importances_)
            },
            "train": evaluate_split(classifier, x_train, y_train_local),
            "val": evaluate_split(classifier, x_val, y_val_local),
            "test": evaluate_split(classifier, x_test, y_test_local),
        }
        results["groups"][group_name] = group_result

        for split in ["train", "val", "test"]:
            split_result = group_result[split]
            flat_rows.append(
                {
                    "group": group_name,
                    "split": split,
                    "num_features": len(selected_features),
                    "accuracy": split_result["accuracy"],
                    "macro_f1": split_result["macro_f1"],
                    "weighted_f1": split_result["weighted_f1"],
                    "macro_precision": split_result["macro_precision"],
                    "macro_recall": split_result["macro_recall"],
                }
            )

    save_json(output_dir / "rf_metrics.json", results)
    write_summary_rows(flat_rows, output_dir / "rf_metrics_flat.csv")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/hdd2_data/ARIS/users/ou_c5270f5fe921cc11c1570e76e82c3df2/data_balanced_4000"),
        help="Directory containing train.csv, val.csv and test.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/hdd2_data/ARIS/users/ou_c5270f5fe921cc11c1570e76e82c3df2/exports/styloai_zh_multiclass_discourse_pos_balanced4000"),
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
        help="Number of worker processes for feature extraction.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Rows to dispatch per processing batch.",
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
        help="Train and evaluate four-class RandomForest models on the extracted features.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for RandomForest training.",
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
        "dataset_dir": str(args.dataset_dir),
        "feature_names": FEATURE_NAMES,
        "feature_groups": FEATURE_GROUPS,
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
