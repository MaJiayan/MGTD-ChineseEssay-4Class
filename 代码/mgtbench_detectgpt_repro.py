#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import transformers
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
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer


MASK_PATTERN = re.compile(r"<extra_id_\d+>")
DEFAULT_TEXT_COLUMN = "text"
DEFAULT_LABEL_COLUMN = "label"
DEFAULT_METHOD_NAME = "DetectGPT"
DEFAULT_CRITERION = "z"
DEFAULT_N_PERTURBATIONS = 10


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


def load_base_model_and_tokenizer(
    model_path: str,
    cache_dir: Optional[str],
    trust_remote_code: bool,
    use_half: bool,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    model_kwargs = {}
    if use_half and torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        cache_dir=cache_dir,
        trust_remote_code=trust_remote_code,
        **model_kwargs,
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

    return model, tokenizer


def load_mask_model_and_tokenizer(
    args: argparse.Namespace,
) -> Tuple[AutoModelForSeq2SeqLM, AutoTokenizer]:
    int8_kwargs = {}
    half_kwargs = {}
    if args.int8:
        int8_kwargs = dict(
            load_in_8bit=True,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
    elif args.half:
        half_kwargs = dict(torch_dtype=torch.bfloat16)

    print(f"Loading mask filling model from: {args.mask_filling_model_path}")
    mask_model = AutoModelForSeq2SeqLM.from_pretrained(
        args.mask_filling_model_path,
        cache_dir=args.cache_dir,
        trust_remote_code=args.trust_remote_code,
        **int8_kwargs,
        **half_kwargs,
    )
    try:
        n_positions = mask_model.config.n_positions
    except AttributeError:
        n_positions = 512

    mask_tokenizer = AutoTokenizer.from_pretrained(
        args.mask_filling_model_path,
        model_max_length=n_positions,
        cache_dir=args.cache_dir,
        trust_remote_code=args.trust_remote_code,
    )
    return mask_model, mask_tokenizer


def load_mask_model_to_device(
    mask_model: AutoModelForSeq2SeqLM,
    device: torch.device,
    random_fills: bool,
) -> None:
    print("MOVING MASK MODEL TO DEVICE...", end="", flush=True)
    start = time.time()
    if not random_fills:
        mask_model.to(device)
    print(f"DONE ({time.time() - start:.2f}s)")


def get_ll(
    text: str,
    base_model: AutoModelForCausalLM,
    base_tokenizer: AutoTokenizer,
    device: torch.device,
) -> float:
    return get_lls([text], base_model, base_tokenizer, device, batch_size=1)[0]


def get_lls(
    texts: Sequence[str],
    base_model: AutoModelForCausalLM,
    base_tokenizer: AutoTokenizer,
    device: torch.device,
    batch_size: int = 8,
) -> List[float]:
    if not texts:
        return []

    all_lls: List[float] = []
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start : start + batch_size])
            tokenized = base_tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=1024,
                return_tensors="pt",
            ).to(device)
            outputs = base_model(**tokenized, use_cache=False)
            shift_logits = outputs.logits[:, :-1, :].contiguous()
            shift_labels = tokenized.input_ids[:, 1:].contiguous()
            shift_attention = tokenized.attention_mask[:, 1:].contiguous().float()

            token_losses = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            ).view(shift_labels.size())
            seq_losses = (token_losses * shift_attention).sum(dim=1) / shift_attention.sum(dim=1).clamp_min(1.0)
            all_lls.extend((-seq_losses).detach().cpu().tolist())

    return [float(item) for item in all_lls]


def tokenize_and_mask(
    text: str,
    span_length: int,
    buffer_size: int,
    pct: float,
    ceil_pct: bool = False,
) -> str:
    tokens = text.split(" ")
    if len(tokens) > 1024:
        tokens = tokens[:1024]

    mask_string = "<<<mask>>>"
    n_spans = pct * len(tokens) / (span_length + buffer_size * 2)
    if ceil_pct:
        n_spans = np.ceil(n_spans)
    n_spans = int(n_spans)

    n_masks = 0
    while n_masks < n_spans:
        start = np.random.randint(0, len(tokens) - span_length)
        end = start + span_length
        search_start = max(0, start - buffer_size)
        search_end = min(len(tokens), end + buffer_size)
        if mask_string not in tokens[search_start:search_end]:
            tokens[start:end] = [mask_string]
            n_masks += 1

    num_filled = 0
    for idx, token in enumerate(tokens):
        if token == mask_string:
            tokens[idx] = f"<extra_id_{num_filled}>"
            num_filled += 1

    if num_filled != n_masks:
        raise RuntimeError(f"num_filled {num_filled} != n_masks {n_masks}")

    return " ".join(tokens)


def count_masks(texts: Sequence[str]) -> List[int]:
    return [
        len([token for token in text.split() if token.startswith("<extra_id_")])
        for text in texts
    ]


def replace_masks(
    texts: Sequence[str],
    mask_model: AutoModelForSeq2SeqLM,
    mask_tokenizer: AutoTokenizer,
    mask_top_p: float,
    device: torch.device,
) -> List[str]:
    n_expected = count_masks(texts)
    stop_id = mask_tokenizer.encode(f"<extra_id_{max(n_expected)}>")[0]
    max_input_length = min(getattr(mask_tokenizer, "model_max_length", 512), 512)
    tokens = mask_tokenizer(
        list(texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_length,
    ).to(device)
    outputs = mask_model.generate(
        **tokens,
        max_length=150,
        do_sample=True,
        top_p=mask_top_p,
        num_return_sequences=1,
        eos_token_id=stop_id,
    )
    return mask_tokenizer.batch_decode(outputs, skip_special_tokens=False)


def extract_fills(texts: Sequence[str]) -> List[List[str]]:
    texts = [text.replace("<pad>", "").replace("</s>", "").strip() for text in texts]
    extracted_fills = [MASK_PATTERN.split(text)[1:-1] for text in texts]
    return [[fill.strip() for fill in fills] for fills in extracted_fills]


def apply_extracted_fills(
    masked_texts: Sequence[str],
    extracted_fills: Sequence[Sequence[str]],
) -> List[str]:
    tokens = [text.split(" ") for text in masked_texts]
    n_expected = count_masks(masked_texts)

    for idx, (text_tokens, fills, n_masks) in enumerate(
        zip(tokens, extracted_fills, n_expected)
    ):
        if len(fills) < n_masks:
            tokens[idx] = []
        else:
            for fill_idx in range(n_masks):
                text_tokens[text_tokens.index(f"<extra_id_{fill_idx}>")] = fills[fill_idx]

    return [" ".join(text_tokens) for text_tokens in tokens]


def build_fill_dictionary(data: Dict[str, Dict[str, List[str]]]) -> List[str]:
    vocabulary = set()
    for split_name in ("train", "val", "test"):
        split = data.get(split_name)
        if not split:
            continue
        for text in split["text"]:
            vocabulary.update(text.split())
    return sorted(vocabulary)


def perturb_texts_(
    args: argparse.Namespace,
    texts: Sequence[str],
    mask_model: AutoModelForSeq2SeqLM,
    mask_tokenizer: AutoTokenizer,
    base_tokenizer: AutoTokenizer,
    fill_dictionary: Optional[Sequence[str]],
    ceil_pct: bool = False,
) -> List[str]:
    span_length = args.span_length
    buffer_size = args.buffer_size
    mask_top_p = args.mask_top_p
    pct = args.pct_words_masked
    device = args.device_resolved

    if not args.random_fills:
        masked_texts = [
            tokenize_and_mask(text, span_length, buffer_size, pct, ceil_pct)
            for text in texts
        ]
        raw_fills = replace_masks(
            masked_texts,
            mask_model,
            mask_tokenizer,
            mask_top_p,
            device,
        )
        extracted_fills = extract_fills(raw_fills)
        perturbed_texts = apply_extracted_fills(masked_texts, extracted_fills)

        attempts = 1
        while "" in perturbed_texts:
            idxs = [idx for idx, text in enumerate(perturbed_texts) if text == ""]
            remasked_texts = [
                tokenize_and_mask(texts[idx], span_length, buffer_size, pct, ceil_pct)
                for idx in idxs
            ]
            raw_fills = replace_masks(
                remasked_texts,
                mask_model,
                mask_tokenizer,
                mask_top_p,
                device,
            )
            extracted_fills = extract_fills(raw_fills)
            new_perturbed_texts = apply_extracted_fills(remasked_texts, extracted_fills)
            for idx, new_text in zip(idxs, new_perturbed_texts):
                perturbed_texts[idx] = new_text
            attempts += 1
            if attempts > 10:
                raise RuntimeError("Failed to build valid perturbed texts after 10 attempts.")
    else:
        if args.random_fills_tokens:
            tokens = base_tokenizer(list(texts), return_tensors="pt", padding=True).to(device)
            valid_tokens = tokens.input_ids != base_tokenizer.pad_token_id
            replace_pct = args.pct_words_masked * (
                args.span_length / (args.span_length + 2 * args.buffer_size)
            )
            random_mask = torch.rand(tokens.input_ids.shape, device=device) < replace_pct
            random_mask &= valid_tokens
            random_tokens = torch.randint(
                0,
                base_tokenizer.vocab_size,
                (random_mask.sum(),),
                device=device,
            )
            while any(
                base_tokenizer.decode(token) in base_tokenizer.all_special_tokens
                for token in random_tokens
            ):
                random_tokens = torch.randint(
                    0,
                    base_tokenizer.vocab_size,
                    (random_mask.sum(),),
                    device=device,
                )
            tokens.input_ids[random_mask] = random_tokens
            perturbed_texts = base_tokenizer.batch_decode(
                tokens.input_ids,
                skip_special_tokens=True,
            )
        else:
            if not fill_dictionary:
                raise ValueError("fill_dictionary is required when random_fills is enabled.")
            masked_texts = [
                tokenize_and_mask(text, span_length, buffer_size, pct, ceil_pct)
                for text in texts
            ]
            perturbed_texts = list(masked_texts)
            for idx, text in enumerate(perturbed_texts):
                filled_text = text
                for fill_idx in range(count_masks([text])[0]):
                    fill = random.sample(fill_dictionary, span_length)
                    filled_text = filled_text.replace(
                        f"<extra_id_{fill_idx}>",
                        " ".join(fill),
                    )
                if count_masks([filled_text])[0] != 0:
                    raise RuntimeError("Failed to replace all masks")
                perturbed_texts[idx] = filled_text

    return perturbed_texts


def perturb_texts(
    args: argparse.Namespace,
    texts: Sequence[str],
    mask_model: AutoModelForSeq2SeqLM,
    mask_tokenizer: AutoTokenizer,
    base_tokenizer: AutoTokenizer,
    fill_dictionary: Optional[Sequence[str]],
    desc: str,
    ceil_pct: bool = False,
) -> List[str]:
    outputs: List[str] = []
    for start in tqdm(
        range(0, len(texts), args.chunk_size),
        desc=desc,
        leave=False,
    ):
        outputs.extend(
            perturb_texts_(
                args,
                texts[start : start + args.chunk_size],
                mask_model,
                mask_tokenizer,
                base_tokenizer,
                fill_dictionary,
                ceil_pct=ceil_pct,
            )
        )
    return outputs


def build_split_records(
    args: argparse.Namespace,
    split_name: str,
    split: Dict[str, List[str]],
    mask_model: AutoModelForSeq2SeqLM,
    mask_tokenizer: AutoTokenizer,
    base_model: AutoModelForCausalLM,
    base_tokenizer: AutoTokenizer,
    fill_dictionary: Optional[Sequence[str]],
    n_perturbations: int,
) -> List[Dict[str, object]]:
    texts = split["text"]
    labels = split["label"]

    if args.device_resolved.type == "cuda":
        base_model.to("cpu")
        if not args.random_fills:
            mask_model.to(args.device_resolved)
        torch.cuda.empty_cache()

    repeated_texts = [text for text in texts for _ in range(n_perturbations)]
    perturbed_texts = perturb_texts(
        args,
        repeated_texts,
        mask_model,
        mask_tokenizer,
        base_tokenizer,
        fill_dictionary,
        desc=f"{split_name} | Applying perturbations",
        ceil_pct=False,
    )

    for round_idx in range(args.n_perturbation_rounds - 1):
        try:
            perturbed_texts = perturb_texts(
                args,
                perturbed_texts,
                mask_model,
                mask_tokenizer,
                base_tokenizer,
                fill_dictionary,
                desc=f"{split_name} | Applying perturbations round {round_idx + 2}",
                ceil_pct=False,
            )
        except AssertionError:
            break

    expected_count = len(texts) * n_perturbations
    if len(perturbed_texts) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} perturbed samples for {split_name}, "
            f"got {len(perturbed_texts)}"
        )

    if args.device_resolved.type == "cuda":
        if not args.random_fills:
            mask_model.to("cpu")
        base_model.to(args.device_resolved)
        torch.cuda.empty_cache()

    records: List[Dict[str, object]] = []
    for idx, (text, label) in enumerate(zip(texts, labels)):
        records.append(
            {
                "text": text,
                "label": int(label),
                "perturbed_text": perturbed_texts[
                    idx * n_perturbations : (idx + 1) * n_perturbations
                ],
            }
        )

    for start in tqdm(
        range(0, len(records), args.ll_record_batch_size),
        desc=f"{split_name} | Computing log likelihoods",
        leave=False,
    ):
        batch_records = records[start : start + args.ll_record_batch_size]
        original_lls = get_lls(
            [record["text"] for record in batch_records],
            base_model,
            base_tokenizer,
            args.device_resolved,
            batch_size=args.ll_batch_size,
        )
        flat_perturbed = [text for record in batch_records for text in record["perturbed_text"]]
        perturbed_lls = get_lls(
            flat_perturbed,
            base_model,
            base_tokenizer,
            args.device_resolved,
            batch_size=args.ll_batch_size,
        )

        for idx, record in enumerate(batch_records):
            start_idx = idx * n_perturbations
            end_idx = start_idx + n_perturbations
            perturbed_ll = perturbed_lls[start_idx:end_idx]
            record["ll"] = float(original_lls[idx])
            record["all_perturbed_ll"] = perturbed_ll
            record["perturbed_ll_mean"] = float(np.mean(perturbed_ll))
            record["perturbed_ll_std"] = float(np.std(perturbed_ll)) if len(perturbed_ll) > 1 else 1.0

    return records


def build_detectgpt_scores(
    records: Sequence[Dict[str, object]],
    criterion: str,
) -> np.ndarray:
    scores: List[float] = []
    for record in records:
        ll = float(record["ll"])
        perturbed_ll_mean = float(record["perturbed_ll_mean"])
        perturbed_ll_std = float(record["perturbed_ll_std"])
        if criterion == "d":
            score = ll - perturbed_ll_mean
        elif criterion == "z":
            if perturbed_ll_std == 0:
                perturbed_ll_std = 1.0
            score = (ll - perturbed_ll_mean) / perturbed_ll_std
        else:
            raise ValueError(f"Unsupported DetectGPT criterion: {criterion}")
        scores.append(score)
    return np.asarray(scores, dtype=np.float32)


def remove_nan_rows(
    x: np.ndarray,
    y: np.ndarray,
    records: Sequence[Dict[str, object]],
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]]]:
    valid_mask = ~np.isnan(x)
    filtered_x = x[valid_mask]
    filtered_y = y[valid_mask]
    filtered_records = [record for keep, record in zip(valid_mask.tolist(), records) if keep]
    return filtered_x, filtered_y, filtered_records


def fit_classifier(x_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    clf = LogisticRegression(random_state=0)
    clf.fit(x_train, y_train)
    return clf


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
    clf: LogisticRegression,
    x_split: np.ndarray,
    y_split: np.ndarray,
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


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def serialize_records(records: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    serialized: List[Dict[str, object]] = []
    for record in records:
        serialized.append(
            {
                "text": record["text"],
                "label": int(record["label"]),
                "ll": float(record["ll"]),
                "perturbed_ll_mean": float(record["perturbed_ll_mean"]),
                "perturbed_ll_std": float(record["perturbed_ll_std"]),
                "all_perturbed_ll": [float(item) for item in record["all_perturbed_ll"]],
                "perturbed_text": list(record["perturbed_text"]),
            }
        )
    return serialized


def save_results(output_dir: str, result: Dict[str, object]) -> str:
    ensure_dir(output_dir)
    save_path = os.path.join(output_dir, "detectgpt_results.json")
    with open(save_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    return save_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DetectGPT reproduction for local multiclass CSV data.")
    parser.add_argument("--train-csv", type=str, default="/hdd2_data/mjy/ai-dect/data/train.csv")
    parser.add_argument("--val-csv", type=str, default="/hdd2_data/mjy/ai-dect/data/val.csv")
    parser.add_argument("--test-csv", type=str, default="/hdd2_data/mjy/ai-dect/data/test.csv")
    parser.add_argument("--text-column", type=str, default=DEFAULT_TEXT_COLUMN)
    parser.add_argument("--label-column", type=str, default=DEFAULT_LABEL_COLUMN)
    parser.add_argument("--base-model-path", type=str, default="/hdd2_data/mjy/mGPT")
    parser.add_argument("--mask-filling-model-path", type=str, default="/hdd2_data/mjy/mt5-base")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="exports/mgtbench_detectgpt_repro")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pct_words_masked", type=float, default=0.3)
    parser.add_argument("--span_length", type=int, default=2)
    parser.add_argument("--n_perturbation_rounds", type=int, default=1)
    parser.add_argument("--chunk_size", type=int, default=20)
    parser.add_argument("--buffer_size", type=int, default=1)
    parser.add_argument("--mask_top_p", type=float, default=1.0)
    parser.add_argument("--criterion", type=str, choices=["d", "z"], default=DEFAULT_CRITERION)
    parser.add_argument("--n_perturbations", type=int, default=DEFAULT_N_PERTURBATIONS)
    parser.add_argument("--ll-batch-size", type=int, default=8)
    parser.add_argument("--ll-record-batch-size", type=int, default=32)
    parser.add_argument("--base-half", action="store_true")
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--random_fills", action="store_true")
    parser.add_argument("--random_fills_tokens", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    args = parse_args()
    args.device_resolved = resolve_device(args.device)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print("Configuration:")
    print(json.dumps({**vars(args), "device_resolved": str(args.device_resolved)}, ensure_ascii=False, indent=2))

    set_seed(args.seed)
    data = {
        "train": load_csv_split(args.train_csv, "train", args.text_column, args.label_column),
        "val": load_csv_split(args.val_csv, "val", args.text_column, args.label_column),
        "test": load_csv_split(args.test_csv, "test", args.text_column, args.label_column),
    }
    data, label_to_id = encode_labels(data)
    summarize_dataset(data)

    print(f"Loading base model from: {args.base_model_path}")
    base_model, base_tokenizer = load_base_model_and_tokenizer(
        args.base_model_path,
        cache_dir=args.cache_dir,
        trust_remote_code=args.trust_remote_code,
        use_half=args.base_half,
    )
    base_model.to(args.device_resolved)
    base_model.eval()

    mask_model, mask_tokenizer = load_mask_model_and_tokenizer(args)
    load_mask_model_to_device(mask_model, args.device_resolved, args.random_fills)
    mask_model.eval()

    fill_dictionary = build_fill_dictionary(data) if args.random_fills else None

    all_records: Dict[str, List[Dict[str, object]]] = {}
    for split_name in ("train", "val", "test"):
        all_records[split_name] = build_split_records(
            args,
            split_name,
            data[split_name],
            mask_model,
            mask_tokenizer,
            base_model,
            base_tokenizer,
            fill_dictionary,
            args.n_perturbations,
        )

    x_train = build_detectgpt_scores(all_records["train"], args.criterion)
    y_train = np.asarray([record["label"] for record in all_records["train"]], dtype=np.int64)
    x_train, y_train, train_records = remove_nan_rows(x_train, y_train, all_records["train"])
    x_train = np.expand_dims(x_train, axis=-1)
    clf = fit_classifier(x_train, y_train)

    result: Dict[str, object] = {
        "method": DEFAULT_METHOD_NAME,
        "criterion": args.criterion,
        "label_to_id": label_to_id,
        "info": {
            "pct_words_masked": args.pct_words_masked,
            "span_length": args.span_length,
            "buffer_size": args.buffer_size,
            "mask_top_p": args.mask_top_p,
            "n_perturbations": args.n_perturbations,
            "n_perturbation_rounds": args.n_perturbation_rounds,
        },
        "classifier": {
            "classes": clf.classes_.tolist(),
            "coef": clf.coef_.tolist(),
            "intercept": clf.intercept_.tolist(),
        },
        "splits": {},
    }

    train_metrics = evaluate_split(clf, x_train, y_train, list(label_to_id.values()))
    result["splits"]["train"] = {
        "num_samples": int(len(y_train)),
        "features": x_train.squeeze(-1).tolist(),
        "metrics": train_metrics,
        "raw_records": serialize_records(train_records),
    }
    print_split_report("Train", train_metrics)

    for split_name in ("val", "test"):
        x_split = build_detectgpt_scores(all_records[split_name], args.criterion)
        y_split = np.asarray(
            [record["label"] for record in all_records[split_name]],
            dtype=np.int64,
        )
        x_split, y_split, split_records = remove_nan_rows(
            x_split,
            y_split,
            all_records[split_name],
        )
        x_split = np.expand_dims(x_split, axis=-1)
        metrics = evaluate_split(clf, x_split, y_split, list(label_to_id.values()))
        result["splits"][split_name] = {
            "num_samples": int(len(y_split)),
            "features": x_split.squeeze(-1).tolist(),
            "metrics": metrics,
            "raw_records": serialize_records(split_records),
        }
        print_split_report(split_name.capitalize(), metrics)

    ensure_dir(args.output_dir)
    config_path = os.path.join(args.output_dir, "run_config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                **vars(args),
                "device_resolved": str(args.device_resolved),
                "label_to_id": label_to_id,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Saved run config to local path: {config_path}")

    result_path = save_results(args.output_dir, result)
    print(f"Saved DetectGPT results to local path: {result_path}")


if __name__ == "__main__":
    main()
