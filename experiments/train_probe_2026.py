#!/usr/bin/env python3
"""Train family-specific probes on cached frozen claim features."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


LABEL_SPACES = {
    "OSM_EXISTING": ["SUPPORTED", "GEOMETRY_ANOMALY", "NOT_SUPPORTED", "UNVERIFIABLE"],
    "MODEL_WITHOUT_OSM": ["MISSING", "NOT_MISSING", "UNVERIFIABLE"],
    "ROAD_SEGMENT": [
        "ROAD_SUPPORTED",
        "ROAD_GEOMETRY_ANOMALY",
        "ROAD_NOT_SUPPORTED",
        "UNVERIFIABLE",
    ],
    "ROAD_INTERSECTION": [
        "TOPOLOGY_SUPPORTED",
        "TOPOLOGY_ANOMALY",
        "TOPOLOGY_NOT_SUPPORTED",
        "UNVERIFIABLE",
    ],
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray, classes: int) -> np.ndarray:
    result = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(result, (labels, predictions), 1)
    return result


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    label_names: list[str],
    bins: int = 15,
) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    matrix = confusion_matrix(labels, predictions, len(label_names))
    per_class = {}
    f1_values = []
    for index, name in enumerate(label_names):
        true_positive = int(matrix[index, index])
        false_positive = int(matrix[:, index].sum() - true_positive)
        false_negative = int(matrix[index, :].sum() - true_positive)
        support = int(matrix[index, :].sum())
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        f1_values.append(f1)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    confidence = probabilities.max(axis=1)
    correct = (predictions == labels).astype(np.float64)
    ece = 0.0
    for lower in np.linspace(0.0, 1.0, bins, endpoint=False):
        upper = lower + 1.0 / bins
        selected = (confidence > lower) & (confidence <= upper)
        if selected.any():
            ece += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    one_hot = np.eye(len(label_names), dtype=np.float64)[labels]
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    nll = float(-np.mean(np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0))))
    return {
        "sample_count": int(len(labels)),
        "accuracy": float(correct.mean()),
        "macro_f1": float(np.mean(f1_values)),
        "ece_15": float(ece),
        "brier": brier,
        "nll": nll,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


class Probe(nn.Module):
    def __init__(self, input_dimension: int, classes: int, head: str, dropout: float) -> None:
        super().__init__()
        normalization = nn.LayerNorm(input_dimension, elementwise_affine=False)
        if head == "linear":
            classifier: nn.Module = nn.Linear(input_dimension, classes)
        elif head == "mlp":
            classifier = nn.Sequential(
                nn.Linear(input_dimension, 512),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(512, classes),
            )
        else:
            raise ValueError(f"Unknown head: {head}")
        self.network = nn.Sequential(normalization, classifier)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.network(feature)


def load_features(root: Path) -> dict[str, dict[str, list[Any]]]:
    by_family: dict[str, dict[str, list[Any]]] = defaultdict(
        lambda: defaultdict(list)
    )
    paths = sorted(root.glob("*.pt"))
    if not paths:
        raise RuntimeError(f"No feature artifacts found under {root}")
    for path in paths:
        artifact = torch.load(path, map_location="cpu", weights_only=False)
        for claim in artifact["claims"]:
            family = str(claim["family"])
            by_family[family]["feature"].append(claim["feature"])
            by_family[family]["label"].append(int(claim["label_index"]))
            by_family[family]["split"].append(str(claim["split"]))
            by_family[family]["task_id"].append(str(claim["task_id"]))
            by_family[family]["scene_id"].append(str(claim["scene_id"]))
            by_family[family]["country_or_area"].append(str(claim.get("country_or_area")))
            by_family[family]["city"].append(str(claim.get("city")))
            by_family[family]["annotation_certainty"].append(
                str(claim.get("annotation_certainty"))
            )
    return by_family


def select_feature_blocks(
    data: dict[str, dict[str, list[Any]]], blocks: list[str]
) -> None:
    block_names = ["target", "ring", "global", "difference"]
    indices = [block_names.index(name) for name in blocks]
    for family_data in data.values():
        selected = []
        for feature in family_data["feature"]:
            if feature.ndim != 1 or feature.numel() % 4:
                raise ValueError(f"Expected a four-block claim vector, got {list(feature.shape)}")
            width = feature.numel() // 4
            selected.append(torch.cat([feature[index * width : (index + 1) * width] for index in indices]))
        family_data["feature"] = selected


def split_tensors(data: dict[str, list[Any]], split: str) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    indices = np.asarray([index for index, value in enumerate(data["split"]) if value == split])
    if not len(indices):
        raise ValueError(f"No records for split={split}")
    features = torch.stack([data["feature"][int(index)].float() for index in indices])
    labels = torch.tensor([data["label"][int(index)] for index in indices], dtype=torch.long)
    return features, labels, indices


def evaluate_logits(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(TensorDataset(features, labels), batch_size=batch_size, shuffle=False)
    logits = []
    output_labels = []
    model.eval()
    with torch.inference_mode():
        for batch_features, batch_labels in loader:
            batch_logits = model(batch_features.to(device, non_blocking=True))
            logits.append(batch_logits.float().cpu())
            output_labels.append(batch_labels)
    return torch.cat(output_labels).numpy(), torch.cat(logits).numpy()


def fit_temperature(logits: np.ndarray, labels: np.ndarray, device: torch.device) -> float:
    logits_tensor = torch.from_numpy(logits).to(device)
    labels_tensor = torch.from_numpy(labels).to(device)
    log_temperature = nn.Parameter(torch.zeros((), device=device))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=80, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = nn.functional.cross_entropy(logits_tensor / temperature, labels_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().clamp(0.05, 20.0).item())


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits.astype(np.float64) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exponent = np.exp(scaled)
    return exponent / exponent.sum(axis=1, keepdims=True)


def train_family(
    family: str,
    data: dict[str, list[Any]],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    label_names = LABEL_SPACES[family]
    train_features, train_labels, _ = split_tensors(data, "train")
    val_features, val_labels, _ = split_tensors(data, "val")
    model = Probe(train_features.shape[1], len(label_names), args.head, args.dropout).to(device)
    counts = torch.bincount(train_labels, minlength=len(label_names)).float()
    if torch.any(counts == 0):
        raise ValueError(f"{family} train split misses classes: {counts.tolist()}")
    class_weights = len(train_labels) / (len(label_names) * counts)
    class_weights = class_weights.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loader_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=args.batch_size,
        shuffle=True,
        generator=loader_generator,
        pin_memory=(device.type == "cuda"),
    )
    best_state = None
    best_macro_f1 = -1.0
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for features, labels in train_loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = nn.functional.cross_entropy(logits, labels, weight=class_weights)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()) * len(labels))
        val_label_array, val_logits = evaluate_logits(
            model, val_features, val_labels, device, args.batch_size * 2
        )
        val_metrics = classification_metrics(val_label_array, softmax(val_logits), label_names)
        item = {
            "epoch": epoch,
            "train_loss": sum(losses) / len(train_labels),
            "val_macro_f1": val_metrics["macro_f1"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history.append(item)
        print(json.dumps({"family": family, **item}), flush=True)
        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is None:
        raise RuntimeError(f"No best state for {family}")
    model.load_state_dict(best_state)

    split_results = {}
    predictions = {}
    val_label_array, val_logits = evaluate_logits(
        model, val_features, val_labels, device, args.batch_size * 2
    )
    temperature = fit_temperature(val_logits, val_label_array, device)
    for split in ("val", "id_test", "ood_test"):
        features, labels, indices = split_tensors(data, split)
        label_array, logits = evaluate_logits(model, features, labels, device, args.batch_size * 2)
        raw_probabilities = softmax(logits)
        calibrated_probabilities = softmax(logits, temperature)
        split_results[split] = {
            "raw": classification_metrics(label_array, raw_probabilities, label_names),
            "calibrated": classification_metrics(
                label_array, calibrated_probabilities, label_names
            ),
        }
        predictions[split] = {
            "indices": indices,
            "labels": label_array,
            "raw_probabilities": raw_probabilities,
            "calibrated_probabilities": calibrated_probabilities,
        }
    result = {
        "family": family,
        "label_names": label_names,
        "head": args.head,
        "best_epoch": best_epoch,
        "temperature": temperature,
        "train_class_counts": {
            label_names[index]: int(value) for index, value in enumerate(counts.tolist())
        },
        "history": history,
        "splits": split_results,
    }
    return result, predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--head", choices=("linear", "mlp"), default="linear")
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--experiment-name")
    parser.add_argument(
        "--feature-blocks",
        default="target,ring,global,difference",
        help="Comma-separated subset of target,ring,global,difference.",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.time()
    data = load_features(args.features_root)
    feature_blocks = [item.strip() for item in args.feature_blocks.split(",") if item.strip()]
    valid_blocks = {"target", "ring", "global", "difference"}
    if not feature_blocks or len(set(feature_blocks)) != len(feature_blocks):
        raise ValueError("feature-blocks must contain one or more unique block names")
    if not set(feature_blocks).issubset(valid_blocks):
        raise ValueError(f"Invalid feature block list: {feature_blocks}")
    select_feature_blocks(data, feature_blocks)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results = {}
    for family in LABEL_SPACES:
        if family not in data:
            raise ValueError(f"Feature cache misses family: {family}")
        result, predictions = train_family(family, data[family], args, device)
        all_results[family] = result
        prediction_path = args.output_dir / f"{family.lower()}_predictions.jsonl"
        with prediction_path.open("w", encoding="utf-8") as handle:
            family_data = data[family]
            for split, payload in predictions.items():
                for local_index, data_index in enumerate(payload["indices"]):
                    index = int(data_index)
                    handle.write(
                        json.dumps(
                            {
                                "task_id": family_data["task_id"][index],
                                "scene_id": family_data["scene_id"][index],
                                "split": split,
                                "country_or_area": family_data["country_or_area"][index],
                                "city": family_data["city"][index],
                                "annotation_certainty": family_data["annotation_certainty"][index],
                                "label_index": int(payload["labels"][local_index]),
                                "raw_probabilities": payload["raw_probabilities"][local_index].tolist(),
                                "calibrated_probabilities": payload["calibrated_probabilities"][local_index].tolist(),
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
    report = {
        "status": "PASS",
        "experiment": args.experiment_name or f"{args.features_root.name}_{args.head}_probe",
        "seed": args.seed,
        "feature_root": str(args.features_root),
        "feature_blocks": feature_blocks,
        "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "elapsed_second": time.time() - started,
        "families": all_results,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "PASS", "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
