#!/usr/bin/env python3
"""Train non-visual OpenMapTrust baselines from the frozen corpus.

The baselines deliberately isolate three potential shortcuts:
1. train-prior: label imbalance only;
2. geometry: target-map geometry only, without imagery or mining scores;
3. mining: candidate-generation statistics only, without imagery;
4. geometry_mining: the union of the two non-visual sources.
"""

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
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_probe import LABEL_SPACES, classification_metrics, fit_temperature, softmax


MINING_FIELDS: dict[str, list[tuple[str, str]]] = {
    "OSM_EXISTING": [
        ("mean_building_probability", "identity"),
        ("model_coverage", "identity"),
        ("model_coverage_tolerance_4px", "identity"),
        ("osm_area_pixel", "log1p"),
        ("osm_area_square_meter_approx", "log1p"),
    ],
    "MODEL_WITHOUT_OSM": [
        ("mean_building_probability", "identity"),
        ("nearest_osm_distance_pixel", "log1p"),
        ("candidate_area_pixel", "log1p"),
        ("candidate_area_square_meter_approx", "log1p"),
    ],
    "ROAD_SEGMENT": [
        ("mean_road_probability", "identity"),
        ("segment_length_pixel", "log1p"),
    ],
    "ROAD_INTERSECTION": [
        ("intersection_probability", "identity"),
        ("graph_degree", "log1p"),
        ("nearest_osm_junction_pixel", "log1p"),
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


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def coordinate_paths(value: Any) -> list[list[tuple[float, float]]]:
    if not isinstance(value, list) or not value:
        return []
    if (
        len(value) >= 2
        and isinstance(value[0], (int, float))
        and isinstance(value[1], (int, float))
    ):
        return [[(float(value[0]), float(value[1]))]]
    if all(
        isinstance(item, list)
        and len(item) >= 2
        and isinstance(item[0], (int, float))
        and isinstance(item[1], (int, float))
        for item in value
    ):
        return [[(float(item[0]), float(item[1])) for item in value]]
    result: list[list[tuple[float, float]]] = []
    for item in value:
        result.extend(coordinate_paths(item))
    return result


def path_length(path: list[tuple[float, float]]) -> float:
    return sum(
        math.hypot(right[0] - left[0], right[1] - left[1])
        for left, right in zip(path, path[1:])
    )


def ring_area(path: list[tuple[float, float]]) -> float:
    if len(path) < 3:
        return 0.0
    return abs(
        sum(
            left[0] * right[1] - right[0] * left[1]
            for left, right in zip(path, path[1:] + path[:1])
        )
    ) / 2.0


def geometry_features(row: dict[str, Any]) -> tuple[list[float], list[str]]:
    geometry = row["geometry_pixel"]
    geometry_type = str(geometry.get("type", "UNKNOWN"))
    paths = coordinate_paths(geometry.get("coordinates"))
    points = [point for path in paths for point in path]
    if not points:
        raise ValueError(f"Empty geometry for {row['candidate_id']}")
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    bbox_area = width * height
    length = sum(path_length(path) for path in paths)
    polygon_area = sum(ring_area(path) for path in paths) if "Polygon" in geometry_type else 0.0
    compactness = 4.0 * math.pi * polygon_area / max(1e-6, length * length)
    fill_ratio = polygon_area / max(1e-6, bbox_area)
    gsd_raw = row.get("resolution_meter_per_pixel")
    gsd_missing = gsd_raw is None or float(gsd_raw) <= 0
    if gsd_missing:
        gsd = 0.5 if str(row.get("corpus_partition")) == "GLOBAL" else 1.25
    else:
        gsd = float(gsd_raw)
    focus = row.get("focus_box") or {}
    focus_width = float(focus.get("width") or 0.0)
    focus_height = float(focus.get("height") or 0.0)
    values = [
        math.log1p(len(points)),
        math.log1p(width),
        math.log1p(height),
        math.log1p(bbox_area),
        math.log1p(length),
        math.log1p(polygon_area),
        math.log1p(length * gsd),
        math.log1p(polygon_area * gsd * gsd),
        math.log(max(width, 1e-6) / max(height, 1e-6)),
        compactness,
        fill_ratio,
        math.log1p(focus_width),
        math.log1p(focus_height),
        math.log1p(focus_width * focus_height),
        gsd,
        float(gsd_missing),
        float("Point" in geometry_type),
        float("LineString" in geometry_type),
        float("Polygon" in geometry_type),
        float(geometry_type.startswith("Multi")),
    ]
    names = [
        "log_vertex_count",
        "log_bbox_width",
        "log_bbox_height",
        "log_bbox_area",
        "log_path_length",
        "log_polygon_area",
        "log_physical_length",
        "log_physical_area",
        "log_aspect_ratio",
        "compactness",
        "fill_ratio",
        "log_focus_width",
        "log_focus_height",
        "log_focus_area",
        "resolution_meter_per_pixel",
        "resolution_missing",
        "is_point",
        "is_linestring",
        "is_polygon",
        "is_multi_geometry",
    ]
    return values, names


def mining_features(row: dict[str, Any], family: str) -> tuple[list[float], list[str]]:
    values: list[float] = []
    names: list[str] = []
    for field, transform in MINING_FIELDS[family]:
        raw = row.get(field)
        missing = raw is None or not math.isfinite(float(raw))
        value = float("nan") if missing else float(raw)
        if not missing and transform == "log1p":
            value = math.log1p(max(0.0, value))
        values.extend((value, float(missing)))
        names.extend((field, f"{field}_missing"))
    return values, names


def standardize_train_only(features: np.ndarray, splits: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    train = features[splits == "train"].copy()
    medians = np.zeros(features.shape[1], dtype=np.float64)
    for column in range(features.shape[1]):
        observed = train[np.isfinite(train[:, column]), column]
        medians[column] = float(np.median(observed)) if len(observed) else 0.0
    filled = features.copy()
    for column in range(features.shape[1]):
        missing = ~np.isfinite(filled[:, column])
        filled[missing, column] = medians[column]
    train_filled = filled[splits == "train"]
    means = train_filled.mean(axis=0)
    standard_deviations = train_filled.std(axis=0)
    standard_deviations[standard_deviations < 1e-8] = 1.0
    normalized = (filled - means) / standard_deviations
    return normalized.astype(np.float32), {
        "medians": medians.tolist(),
        "means": means.tolist(),
        "standard_deviations": standard_deviations.tolist(),
    }


class TabularProbe(nn.Module):
    def __init__(self, dimensions: int, classes: int, head: str, dropout: float) -> None:
        super().__init__()
        if head == "linear":
            self.network: nn.Module = nn.Linear(dimensions, classes)
        elif head == "mlp":
            self.network = nn.Sequential(
                nn.Linear(dimensions, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, classes),
            )
        else:
            raise ValueError(head)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


def evaluate_logits(
    model: nn.Module, features: torch.Tensor, labels: torch.Tensor, device: torch.device, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(TensorDataset(features, labels), batch_size=batch_size, shuffle=False)
    logits, output_labels = [], []
    model.eval()
    with torch.inference_mode():
        for batch_features, batch_labels in loader:
            logits.append(model(batch_features.to(device)).float().cpu())
            output_labels.append(batch_labels)
    return torch.cat(output_labels).numpy(), torch.cat(logits).numpy()


def train_tabular_family(
    family: str,
    feature_array: np.ndarray,
    labels: np.ndarray,
    splits: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    label_names = LABEL_SPACES[family]
    tensors = torch.from_numpy(feature_array)
    label_tensor = torch.from_numpy(labels.astype(np.int64))
    train_mask = splits == "train"
    val_mask = splits == "val"
    train_features, train_labels = tensors[train_mask], label_tensor[train_mask]
    val_features, val_labels = tensors[val_mask], label_tensor[val_mask]
    counts = torch.bincount(train_labels, minlength=len(label_names)).float()
    weights = (len(train_labels) / (len(label_names) * counts)).to(device)
    model = TabularProbe(feature_array.shape[1], len(label_names), args.head, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    best_state, best_macro_f1, best_epoch, stale = None, -1.0, 0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(batch_features), batch_labels, weight=weights)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_labels)
        val_label_array, val_logits = evaluate_logits(
            model, val_features, val_labels, device, args.batch_size * 2
        )
        val_metrics = classification_metrics(val_label_array, softmax(val_logits), label_names)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(train_labels),
                "val_macro_f1": val_metrics["macro_f1"],
                "val_accuracy": val_metrics["accuracy"],
            }
        )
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
        raise RuntimeError(f"No checkpoint for {family}")
    model.load_state_dict(best_state)
    val_label_array, val_logits = evaluate_logits(
        model, val_features, val_labels, device, args.batch_size * 2
    )
    temperature = fit_temperature(val_logits, val_label_array, device)
    split_results = {}
    for split in ("val", "id_test", "ood_test"):
        mask = splits == split
        output_labels, logits = evaluate_logits(
            model, tensors[mask], label_tensor[mask], device, args.batch_size * 2
        )
        split_results[split] = {
            "raw": classification_metrics(output_labels, softmax(logits), label_names),
            "calibrated": classification_metrics(
                output_labels, softmax(logits, temperature), label_names
            ),
        }
    return {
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


def prior_family(labels: np.ndarray, splits: np.ndarray, family: str) -> dict[str, Any]:
    label_names = LABEL_SPACES[family]
    train_labels = labels[splits == "train"]
    counts = np.bincount(train_labels, minlength=len(label_names)).astype(np.float64)
    priors = counts / counts.sum()
    split_results = {}
    for split in ("val", "id_test", "ood_test"):
        split_labels = labels[splits == split]
        probabilities = np.repeat(priors[None, :], len(split_labels), axis=0)
        metrics = classification_metrics(split_labels, probabilities, label_names)
        split_results[split] = {"raw": metrics, "calibrated": metrics}
    return {
        "family": family,
        "label_names": label_names,
        "head": "train_prior",
        "train_class_counts": {
            label_names[index]: int(value) for index, value in enumerate(counts.tolist())
        },
        "train_class_priors": {
            label_names[index]: float(value) for index, value in enumerate(priors.tolist())
        },
        "splits": split_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--formal-tasks", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--baseline",
        choices=("prior", "geometry", "mining", "geometry_mining"),
        required=True,
    )
    parser.add_argument("--head", choices=("linear", "mlp"), default="linear")
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    args = parser.parse_args()

    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.time()
    manifest = {str(row["task_id"]): row for row in iter_jsonl(args.manifest)}
    by_family: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    matched: set[str] = set()
    for formal in iter_jsonl(args.formal_tasks):
        task_id = str(formal["candidate_id"])
        item = manifest.get(task_id)
        if item is not None:
            by_family[str(item["family"])].append((item, formal))
            matched.add(task_id)
    if matched != set(manifest):
        missing = sorted(set(manifest) - matched)
        raise ValueError(f"Formal-task join misses {len(missing)} rows: {missing[:3]}")

    results = {}
    feature_schema = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for family in LABEL_SPACES:
        rows = by_family[family]
        labels = np.asarray([int(item[0]["label_index"]) for item in rows], dtype=np.int64)
        splits = np.asarray([str(item[0]["split"]) for item in rows])
        if args.baseline == "prior":
            results[family] = prior_family(labels, splits, family)
            feature_schema[family] = []
            continue
        values = []
        names: list[str] | None = None
        for _, formal in rows:
            row_values: list[float] = []
            row_names: list[str] = []
            if args.baseline in {"geometry", "geometry_mining"}:
                part_values, part_names = geometry_features(formal)
                row_values.extend(part_values)
                row_names.extend(part_names)
            if args.baseline in {"mining", "geometry_mining"}:
                part_values, part_names = mining_features(formal, family)
                row_values.extend(part_values)
                row_names.extend(part_names)
            if names is None:
                names = row_names
            elif names != row_names:
                raise RuntimeError("Inconsistent feature schema")
            values.append(row_values)
        feature_array, transform = standardize_train_only(np.asarray(values, dtype=np.float64), splits)
        result = train_tabular_family(
            family, feature_array, labels, splits, args, device
        )
        result["input_dimension"] = int(feature_array.shape[1])
        result["normalization"] = transform
        results[family] = result
        feature_schema[family] = names
        print(
            json.dumps(
                {
                    "family": family,
                    "baseline": args.baseline,
                    "head": args.head,
                    "id_macro_f1": result["splits"]["id_test"]["raw"]["macro_f1"],
                    "ood_macro_f1": result["splits"]["ood_test"]["raw"]["macro_f1"],
                }
            ),
            flush=True,
        )

    report = {
        "status": "PASS",
        "experiment": f"{args.baseline}_{'none' if args.baseline == 'prior' else args.head}_v1",
        "seed": args.seed,
        "baseline": args.baseline,
        "head": None if args.baseline == "prior" else args.head,
        "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "formal_tasks": str(args.formal_tasks),
        "formal_tasks_sha256": sha256(args.formal_tasks),
        "feature_schema": feature_schema,
        "elapsed_second": time.time() - started,
        "families": results,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "PASS", "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
