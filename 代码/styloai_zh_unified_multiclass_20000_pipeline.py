#!/usr/bin/env python3
"""Unified Chinese multiclass feature pipeline over six existing scripts.

Workflow:
1. Merge the original train/val/test data.
2. Randomly sample 5000 texts per label from 4 labels.
3. Split the sampled 20k set into train/val/test.
4. Run the six existing feature scripts on the sampled dataset.
5. Merge all extracted features.
6. Export:
   - per-label mean score table for all requested single indicators
   - single-indicator RandomForest test results
   - 8 macro-group RandomForest test results
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


ROOT = Path("/hdd2_data/ARIS/users/ou_c5270f5fe921cc11c1570e76e82c3df2")
DEFAULT_DATASET_DIR = Path("/hdd2_data/mjy/ai-dect/data")
DEFAULT_STOPWORD_PATH = Path("/hdd2_data/mjy/ai-dect/data/stop_word.txt")
DEFAULT_PYTHON = Path("/home/wyb/anaconda3/bin/python")
DEFAULT_VENDOR = ROOT / ".vendor_py311"

SOURCE_SCRIPTS = {
    "lexical": ROOT / "styloai_zh_multiclass_repro.py",
    "sentiment": ROOT / "styloai_zh_multiclass_sentiment_repro.py",
    "readability_named": ROOT / "styloai_zh_multiclass_readability_named_repro.py",
    "discourse_pos": ROOT / "styloai_zh_multiclass_discourse_pos_repro.py",
    "sentence_punct": ROOT / "styloai_zh_multiclass_sentence_punct_repro.py",
    "deep_expression": ROOT / "essay_deep_expression_zh_multiclass_repro.py",
}

SCRIPT_SELECTED_FEATURES = {
    "lexical": [
        "unique_word_count",
        "ttr",
        "hapax_legomenon_rate",
        "stop_word_count",
    ],
    "sentiment": [
        "emotion_word_count",
        "polarity",
        "subjectivity",
        "vader_compound",
    ],
    "readability_named": [
        "flesch_reading_ease",
        "first_person_count",
        "direct_address_count",
        "person_entities",
    ],
    "discourse_pos": [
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
    ],
    "sentence_punct": [
        "avg_sentence_length",
        "punctuation_count",
        "question_count",
        "exclamation_count",
    ],
    "deep_expression": [
        "beautiful_sentence_ratio",
        "advanced_word_ratio",
        "metaphor_ratio",
        "personification_ratio",
        "parallelism_ratio",
        "speech_description_ratio",
        "action_description_ratio",
        "expression_description_ratio",
        "psychology_description_ratio",
        "appearance_description_ratio",
        "scenery_description_ratio",
    ],
}

FEATURE_DISPLAY_NAMES = {
    "unique_word_count": "UniqueWordCount",
    "ttr": "TTR",
    "hapax_legomenon_rate": "HapaxLegomenonRate",
    "stop_word_count": "StopWordCount",
    "repeated_word_ratio": "repeated_word_ratio",
    "function_word_ratio": "function_word_ratio",
    "noun_ratio": "noun_ratio",
    "verb_ratio": "verb_ratio",
    "adjective_ratio": "adjective_ratio",
    "adverb_ratio": "adverb_ratio",
    "conjunction_ratio": "conjunction_ratio",
    "advanced_word_ratio": "高级词汇占比",
    "emotion_word_count": "EmotionWordCount",
    "polarity": "Polarity",
    "subjectivity": "Subjectivity",
    "vader_compound": "VaderCompound",
    "metaphor_ratio": "比喻占比",
    "personification_ratio": "拟人占比",
    "parallelism_ratio": "排比占比",
    "beautiful_sentence_ratio": "优美句占比",
    "psychology_description_ratio": "心理描写占比",
    "speech_description_ratio": "语言描写占比",
    "action_description_ratio": "动作描写占比",
    "expression_description_ratio": "神态描写占比",
    "appearance_description_ratio": "外貌描写占比",
    "scenery_description_ratio": "景物描写占比",
    "avg_sentence_length": "avg_sentence_length",
    "punctuation_count": "punctuation_count",
    "question_count": "question_count",
    "exclamation_count": "exclamation_count",
    "connective_ratio": "connective_ratio",
    "template_connective_ratio": "template_connective_ratio",
    "transition_sentence_ratio": "transition_sentence_ratio",
    "conclusion_sentence_ratio": "conclusion_sentence_ratio",
    "first_person_count": "FirstPersonCount",
    "direct_address_count": "DirectAddressCount",
    "person_entities": "PersonEntities",
    "flesch_reading_ease": "FleschReadingEase",
}

ALL_SELECTED_FEATURES = [
    "unique_word_count",
    "ttr",
    "hapax_legomenon_rate",
    "repeated_word_ratio",
    "stop_word_count",
    "function_word_ratio",
    "noun_ratio",
    "verb_ratio",
    "adjective_ratio",
    "adverb_ratio",
    "conjunction_ratio",
    "advanced_word_ratio",
    "emotion_word_count",
    "polarity",
    "subjectivity",
    "vader_compound",
    "metaphor_ratio",
    "personification_ratio",
    "parallelism_ratio",
    "beautiful_sentence_ratio",
    "psychology_description_ratio",
    "speech_description_ratio",
    "action_description_ratio",
    "expression_description_ratio",
    "appearance_description_ratio",
    "scenery_description_ratio",
    "avg_sentence_length",
    "punctuation_count",
    "question_count",
    "exclamation_count",
    "connective_ratio",
    "template_connective_ratio",
    "transition_sentence_ratio",
    "conclusion_sentence_ratio",
    "first_person_count",
    "direct_address_count",
    "person_entities",
    "flesch_reading_ease",
]

MACRO_GROUPS = {
    "一、词汇丰富度与词性特征": [
        "unique_word_count",
        "ttr",
        "hapax_legomenon_rate",
        "repeated_word_ratio",
        "stop_word_count",
        "function_word_ratio",
        "noun_ratio",
        "verb_ratio",
        "adjective_ratio",
        "adverb_ratio",
        "conjunction_ratio",
        "advanced_word_ratio",
    ],
    "二、情感表达特征": [
        "emotion_word_count",
        "polarity",
        "subjectivity",
        "vader_compound",
    ],
    "三、修辞手法与文学性特征": [
        "metaphor_ratio",
        "personification_ratio",
        "parallelism_ratio",
        "beautiful_sentence_ratio",
    ],
    "四、描写手法特征": [
        "psychology_description_ratio",
        "speech_description_ratio",
        "action_description_ratio",
        "expression_description_ratio",
        "appearance_description_ratio",
        "scenery_description_ratio",
    ],
    "五、句式与标点特征": [
        "avg_sentence_length",
        "punctuation_count",
        "question_count",
        "exclamation_count",
    ],
    "六、话语衔接与篇章结构特征": [
        "connective_ratio",
        "template_connective_ratio",
        "transition_sentence_ratio",
        "conclusion_sentence_ratio",
    ],
    "七、人称与人物交互特征": [
        "first_person_count",
        "direct_address_count",
        "person_entities",
    ],
    "八、可读性与整体复杂度特征": [
        "flesch_reading_ease",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--stopword-path", type=Path, default=DEFAULT_STOPWORD_PATH)
    parser.add_argument("--python-bin", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--vendor-dir", type=Path, default=DEFAULT_VENDOR)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=ROOT / "exports" / "styloai_zh_unified_sampled20000",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-per-label", type=int, default=5000)
    parser.add_argument("--reset", action="store_true")
    return parser.parse_args()


def normalize_label(raw: object) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return str(int(float(text)))
    except Exception:
        return None


def load_source_dataset(dataset_dir: Path) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for split in ["train", "val", "test"]:
        path = dataset_dir / f"{split}.csv"
        frame = pd.read_csv(path, encoding="utf-8-sig")
        text_col = frame.columns[0]
        label_col = "label"
        if label_col not in frame.columns:
            raise ValueError(f"Missing label column in {path}")
        frame = frame.rename(columns={text_col: "text"})
        frame["label"] = frame["label"].map(normalize_label)
        frame["source_split"] = split
        frames.append(frame[["text", "label", "source_split"]])
    merged = pd.concat(frames, ignore_index=True)
    merged["text"] = merged["text"].fillna("").astype(str).str.strip()
    merged = merged[(merged["text"] != "") & (merged["label"].notna())].copy()
    merged["label"] = merged["label"].astype(str)
    merged = merged[merged["label"].isin(["0", "1", "2", "3"])].copy()
    return merged.reset_index(drop=True)


def build_sampled_dataset(df: pd.DataFrame, sample_per_label: int, seed: int) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    for label in ["0", "1", "2", "3"]:
        sub = df[df["label"] == label]
        if len(sub) < sample_per_label:
            raise ValueError(f"Label {label} only has {len(sub)} rows, need {sample_per_label}")
        parts.append(sub.sample(n=sample_per_label, random_state=seed))
    sampled = pd.concat(parts, ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return sampled[["text", "label"]]


def save_split_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def make_dataset_splits(sampled: pd.DataFrame, seed: int) -> Dict[str, pd.DataFrame]:
    train_df, temp_df = train_test_split(
        sampled,
        test_size=0.30,
        random_state=seed,
        stratify=sampled["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["label"],
    )
    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


def run_command(cmd: Sequence[str], env: Dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.run(
            list(cmd),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=False,
            env=env,
            cwd=str(ROOT),
            text=True,
        )
    if process.returncode != 0:
        raise RuntimeError(f"Command failed with code {process.returncode}: {' '.join(cmd)}")


def run_feature_scripts(
    dataset_dir: Path,
    work_dir: Path,
    python_bin: Path,
    vendor_dir: Path,
    stopword_path: Path,
) -> Dict[str, Path]:
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    vendor = str(vendor_dir)
    env["PYTHONPATH"] = vendor if not existing_pythonpath else f"{vendor}:{existing_pythonpath}"

    output_dirs: Dict[str, Path] = {}
    for name, script_path in SOURCE_SCRIPTS.items():
        output_dir = work_dir / "script_runs" / name
        if output_dir.exists():
            shutil.rmtree(output_dir)
        cmd = [str(python_bin), str(script_path), "--dataset-dir", str(dataset_dir), "--output-dir", str(output_dir), "--reset-progress"]
        if name == "lexical":
            cmd.extend(["--stopword-path", str(stopword_path)])
        if name in {"sentiment", "readability_named", "discourse_pos", "sentence_punct", "deep_expression"}:
            cmd.extend(["--num-workers", "8", "--batch-size", "512"])
        run_command(cmd, env=env, log_path=work_dir / "logs" / f"{name}.log")
        output_dirs[name] = output_dir
    return output_dirs


def valid_mask(series: pd.Series) -> pd.Series:
    return series.astype(str).isin(["1", "1.0", "True", "true"])


def load_selected_features(output_dirs: Dict[str, Path]) -> Dict[str, pd.DataFrame]:
    merged_by_split: Dict[str, pd.DataFrame] = {}
    key_cols = ["split", "row_index", "label"]
    for split in ["train", "val", "test"]:
        merged: pd.DataFrame | None = None
        for name, output_dir in output_dirs.items():
            feature_path = output_dir / f"features_{split}.csv"
            df = pd.read_csv(feature_path, encoding="utf-8")
            df = df[valid_mask(df["is_valid"])].copy()
            keep_cols = key_cols + SCRIPT_SELECTED_FEATURES[name]
            df = df[keep_cols].copy()
            df["label"] = df["label"].astype(str)
            if merged is None:
                merged = df
            else:
                merged = merged.merge(df, on=key_cols, how="inner")
        if merged is None:
            raise RuntimeError(f"Failed to load merged features for split {split}")
        merged_by_split[split] = merged.sort_values(["row_index"]).reset_index(drop=True)
    return merged_by_split


def compute_metrics(y_true: pd.Series, y_pred: Sequence[str]) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def compute_single_feature_rf(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    y_train = train_df["label"].astype(str)
    y_test = test_df["label"].astype(str)
    for feature in ALL_SELECTED_FEATURES:
        clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        clf.fit(train_df[[feature]], y_train)
        pred = clf.predict(test_df[[feature]])
        row: Dict[str, object] = {
            "feature_key": feature,
            "feature_name": FEATURE_DISPLAY_NAMES.get(feature, feature),
        }
        row.update(compute_metrics(y_test, pred))
        rows.append(row)
    return pd.DataFrame(rows)


def compute_group_rf(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    y_train = train_df["label"].astype(str)
    y_test = test_df["label"].astype(str)
    for group_name, features in MACRO_GROUPS.items():
        clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        clf.fit(train_df[features], y_train)
        pred = clf.predict(test_df[features])
        row: Dict[str, object] = {
            "group_name": group_name,
            "num_features": len(features),
            "features": ", ".join(features),
        }
        row.update(compute_metrics(y_test, pred))
        rows.append(row)
    return pd.DataFrame(rows)


def build_label_score_table(all_df: pd.DataFrame) -> pd.DataFrame:
    grouped = all_df.groupby("label", as_index=False)[ALL_SELECTED_FEATURES].mean()
    rename_map = {feature: FEATURE_DISPLAY_NAMES.get(feature, feature) for feature in ALL_SELECTED_FEATURES}
    return grouped.rename(columns=rename_map)


def save_tables(
    work_dir: Path,
    label_scores: pd.DataFrame,
    single_rf: pd.DataFrame,
    group_rf: pd.DataFrame,
    merged_by_split: Dict[str, pd.DataFrame],
    sampled_splits: Dict[str, pd.DataFrame],
) -> Dict[str, str]:
    result_dir = work_dir / "final_tables"
    result_dir.mkdir(parents=True, exist_ok=True)

    all_df = pd.concat(list(merged_by_split.values()), ignore_index=True)
    all_feature_path = result_dir / "merged_all_features.csv"
    label_path = result_dir / "label_feature_scores.csv"
    single_rf_path = result_dir / "single_metric_rf_test.csv"
    group_rf_path = result_dir / "macro_group_rf_test.csv"
    md_path = result_dir / "summary_tables.md"
    manifest_path = result_dir / "result_manifest.json"

    all_df.to_csv(all_feature_path, index=False, encoding="utf-8-sig")
    label_scores.to_csv(label_path, index=False, encoding="utf-8-sig")
    single_rf.to_csv(single_rf_path, index=False, encoding="utf-8-sig")
    group_rf.to_csv(group_rf_path, index=False, encoding="utf-8-sig")

    sampling_summary = {
        split: sampled_splits[split]["label"].value_counts().sort_index().to_dict()
        for split in ["train", "val", "test"]
    }

    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# 标签特征分数表\n\n")
        handle.write(label_scores.to_markdown(index=False, floatfmt=".6f"))
        handle.write("\n\n# 单指标随机森林测试结果\n\n")
        handle.write(single_rf.to_markdown(index=False, floatfmt=".4f"))
        handle.write("\n\n# 八大类随机森林测试结果\n\n")
        handle.write(group_rf.to_markdown(index=False, floatfmt=".4f"))

    manifest = {
        "sampled_dataset_dir": str(work_dir / "sampled_dataset"),
        "merged_feature_csv": str(all_feature_path),
        "label_feature_scores_csv": str(label_path),
        "single_metric_rf_csv": str(single_rf_path),
        "macro_group_rf_csv": str(group_rf_path),
        "markdown_tables": str(md_path),
        "sampling_summary": sampling_summary,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {key: str(value) for key, value in manifest.items()} | {"manifest": str(manifest_path)}


def main() -> int:
    args = parse_args()
    work_dir = args.work_dir
    if args.reset and work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    source_df = load_source_dataset(args.dataset_dir)
    sampled = build_sampled_dataset(source_df, sample_per_label=args.sample_per_label, seed=args.seed)
    sampled_splits = make_dataset_splits(sampled, seed=args.seed)

    sampled_dataset_dir = work_dir / "sampled_dataset"
    sampled_dataset_dir.mkdir(parents=True, exist_ok=True)
    for split, frame in sampled_splits.items():
        save_split_csv(frame[["text", "label"]], sampled_dataset_dir / f"{split}.csv")

    sampling_manifest = {
        "seed": args.seed,
        "sample_per_label": args.sample_per_label,
        "total_rows": int(len(sampled)),
        "overall_counts": sampled["label"].value_counts().sort_index().to_dict(),
        "split_counts": {
            split: frame["label"].value_counts().sort_index().to_dict()
            for split, frame in sampled_splits.items()
        },
    }
    (sampled_dataset_dir / "sampling_manifest.json").write_text(
        json.dumps(sampling_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    output_dirs = run_feature_scripts(
        dataset_dir=sampled_dataset_dir,
        work_dir=work_dir,
        python_bin=args.python_bin,
        vendor_dir=args.vendor_dir,
        stopword_path=args.stopword_path,
    )

    merged_by_split = load_selected_features(output_dirs)
    train_df = merged_by_split["train"]
    test_df = merged_by_split["test"]
    all_df = pd.concat(list(merged_by_split.values()), ignore_index=True)

    label_scores = build_label_score_table(all_df)
    single_rf = compute_single_feature_rf(train_df, test_df)
    group_rf = compute_group_rf(train_df, test_df)
    saved = save_tables(
        work_dir=work_dir,
        label_scores=label_scores,
        single_rf=single_rf,
        group_rf=group_rf,
        merged_by_split=merged_by_split,
        sampled_splits=sampled_splits,
    )
    print(json.dumps(saved, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
