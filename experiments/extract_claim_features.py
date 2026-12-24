#!/usr/bin/env python3
"""Extract frozen DINOv3 scene features and raster-mask-conditioned claim vectors."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SAT493M_MEAN = [0.430, 0.411, 0.296]
SAT493M_STD = [0.213, 0.156, 0.143]
NORMALIZATION_STATS = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "sat493m": (SAT493M_MEAN, SAT493M_STD),
}
PATCH_SIZE = 16


def load_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    result = list(range(0, max(1, length - tile + 1), stride))
    last = length - tile
    if result[-1] != last:
        result.append(last)
    return result


def image_tensor(image: Image.Image, normalization: str) -> torch.Tensor:
    tensor = TF.to_tensor(image.convert("RGB"))
    mean, std = NORMALIZATION_STATS[normalization]
    return TF.normalize(tensor, mean, std)


def encode_scene(
    model: torch.nn.Module,
    image: Image.Image,
    device: torch.device,
    tile_size: int,
    stride: int,
    batch_size: int,
    normalization: str,
) -> torch.Tensor:
    width, height = image.size
    if tile_size % PATCH_SIZE or stride % PATCH_SIZE:
        raise ValueError("tile-size and stride must be divisible by 16")
    xs = positions(width, tile_size, stride)
    ys = positions(height, tile_size, stride)
    feature_height = math.ceil(height / PATCH_SIZE)
    feature_width = math.ceil(width / PATCH_SIZE)
    accumulator: torch.Tensor | None = None
    weights = torch.zeros((1, feature_height, feature_width), dtype=torch.float32)
    pending: list[torch.Tensor] = []
    pending_positions: list[tuple[int, int, int, int]] = []

    def flush() -> None:
        nonlocal accumulator, pending, pending_positions
        if not pending:
            return
        batch = torch.stack(pending).to(device, non_blocking=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            features = model.get_intermediate_layers(batch, n=1, reshape=True)[0]
        features = features.float().cpu()
        if accumulator is None:
            accumulator = torch.zeros(
                (features.shape[1], feature_height, feature_width), dtype=torch.float32
            )
        for feature, (x, y, actual_width, actual_height) in zip(features, pending_positions):
            feature = feature[:, : math.ceil(actual_height / PATCH_SIZE), : math.ceil(actual_width / PATCH_SIZE)]
            fx = x // PATCH_SIZE
            fy = y // PATCH_SIZE
            fh, fw = feature.shape[-2:]
            accumulator[:, fy : fy + fh, fx : fx + fw] += feature
            weights[:, fy : fy + fh, fx : fx + fw] += 1
        pending = []
        pending_positions = []

    for y in ys:
        for x in xs:
            tile = image.crop((x, y, min(width, x + tile_size), min(height, y + tile_size)))
            actual_width, actual_height = tile.size
            if tile.size != (tile_size, tile_size):
                padded = Image.new("RGB", (tile_size, tile_size))
                padded.paste(tile, (0, 0))
                tile = padded
            pending.append(image_tensor(tile, normalization))
            pending_positions.append((x, y, actual_width, actual_height))
            if len(pending) >= batch_size:
                flush()
    flush()
    if accumulator is None or torch.any(weights == 0):
        raise RuntimeError("Incomplete scene feature grid")
    return accumulator / weights


def geometry_parts(geometry: dict[str, Any]) -> Iterable[tuple[str, Any]]:
    kind = geometry.get("type")
    coordinates = geometry.get("coordinates")
    if kind == "Polygon":
        yield "polygon", coordinates
    elif kind == "MultiPolygon":
        for polygon in coordinates or []:
            yield "polygon", polygon
    elif kind == "LineString":
        yield "line", coordinates
    elif kind == "MultiLineString":
        for line in coordinates or []:
            yield "line", line
    elif kind == "Point":
        yield "point", coordinates
    elif kind == "MultiPoint":
        for point in coordinates or []:
            yield "point", point
    elif kind == "GeometryCollection":
        for child in geometry.get("geometries") or []:
            yield from geometry_parts(child)
    else:
        raise ValueError(f"Unsupported geometry type: {kind!r}")


def rasterize_claim(
    geometry: dict[str, Any],
    family: str,
    image_size: tuple[int, int],
    feature_size: tuple[int, int],
    gsd: float | None,
    oversample: int,
    ring_meter: float,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    width, height = image_size
    feature_height, feature_width = feature_size
    aux_width = feature_width * oversample
    aux_height = feature_height * oversample
    scale_x = aux_width / width
    scale_y = aux_height / height
    partition_is_global = width > 512 or height > 512
    imputed = not gsd or float(gsd) <= 0
    effective_gsd = float(gsd) if not imputed else (0.5 if partition_is_global else 1.25)
    mask_image = Image.new("L", (aux_width, aux_height), 0)
    draw = ImageDraw.Draw(mask_image)

    road_width_pixel = max(3.0, 6.0 / effective_gsd)
    junction_radius_pixel = max(4.0, 10.0 / effective_gsd)
    line_width = max(2, round(road_width_pixel * (scale_x + scale_y) / 2))
    point_radius = max(2, round(junction_radius_pixel * (scale_x + scale_y) / 2))

    def transform(points: Iterable[Iterable[float]]) -> list[tuple[float, float]]:
        return [(float(point[0]) * scale_x, float(point[1]) * scale_y) for point in points]

    for kind, coordinates in geometry_parts(geometry):
        if kind == "polygon":
            if not coordinates:
                continue
            outer = transform(coordinates[0])
            if len(outer) >= 3:
                draw.polygon(outer, fill=255)
            for hole in coordinates[1:]:
                transformed = transform(hole)
                if len(transformed) >= 3:
                    draw.polygon(transformed, fill=0)
        elif kind == "line":
            line = transform(coordinates or [])
            if len(line) >= 2:
                draw.line(line, fill=255, width=line_width, joint="curve")
        elif kind == "point" and coordinates:
            x = float(coordinates[0]) * scale_x
            y = float(coordinates[1]) * scale_y
            draw.ellipse(
                (x - point_radius, y - point_radius, x + point_radius, y + point_radius),
                fill=255,
            )

    auxiliary = torch.from_numpy(np.asarray(mask_image, dtype=np.float32) / 255.0)[None, None]
    target = F.adaptive_avg_pool2d(auxiliary, (feature_height, feature_width))[0, 0]
    if float(target.sum()) <= 0:
        focus = geometry.get("coordinates")
        raise ValueError(f"Empty rasterized target for family={family}, coordinates={str(focus)[:120]}")
    ring_radius_aux = max(1, round(ring_meter / (effective_gsd * width / aux_width)))
    # A square max filter is separable. Two 1-D passes are exactly equivalent
    # to a k-by-k max pool and avoid the O(k^2) CPU cost for sub-meter imagery,
    # where a fixed metric ring can require a large pixel radius.
    kernel = 2 * ring_radius_aux + 1
    dilated = F.max_pool2d(
        auxiliary,
        kernel_size=(1, kernel),
        stride=1,
        padding=(0, ring_radius_aux),
    )
    dilated = F.max_pool2d(
        dilated,
        kernel_size=(kernel, 1),
        stride=1,
        padding=(ring_radius_aux, 0),
    )
    ring_aux = (dilated - auxiliary).clamp_min(0)
    ring = F.adaptive_avg_pool2d(ring_aux, (feature_height, feature_width))[0, 0]
    if float(ring.sum()) <= 0:
        ring = (1.0 - (target > 0).float()).clamp_min(0)
    return target, ring, imputed


def weighted_pool(feature: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    denominator = weights.sum().clamp_min(1e-6)
    return (feature * weights.unsqueeze(0)).sum(dim=(1, 2)) / denominator


def claim_vector(
    feature: torch.Tensor,
    row: dict[str, Any],
    image_size: tuple[int, int],
    oversample: int,
    ring_meter: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    target_mask, ring_mask, imputed = rasterize_claim(
        row["geometry_pixel"],
        row["family"],
        image_size,
        feature.shape[-2:],
        row.get("resolution_meter_per_pixel"),
        oversample,
        ring_meter,
    )
    target = weighted_pool(feature, target_mask)
    ring = weighted_pool(feature, ring_mask)
    global_feature = feature.mean(dim=(1, 2))
    vector = torch.cat((target, ring, global_feature, target - ring)).to(torch.float16)
    diagnostics = {
        "target_weight": float(target_mask.sum()),
        "ring_weight": float(ring_mask.sum()),
        "gsd_imputed": imputed,
    }
    return vector, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dino-repo", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--tile-batch-size", type=int, default=4)
    parser.add_argument("--mask-oversample", type=int, default=4)
    parser.add_argument("--ring-meter", type=float, default=12.0)
    parser.add_argument(
        "--rgb-normalization",
        choices=sorted(NORMALIZATION_STATS),
        default="imagenet",
        help="RGB channel statistics; use sat493m for the official DINOv3-SAT preprocessing.",
    )
    parser.add_argument("--limit-scenes", type=int)
    parser.add_argument("--one-per-split", action="store_true")
    parser.add_argument("--one-per-family", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scene[row["scene_id"]].append(row)
    scene_items = sorted(by_scene.items())
    if args.one_per_split:
        selected: list[tuple[str, list[dict[str, Any]]]] = []
        seen_splits = set()
        for item in scene_items:
            split = item[1][0]["split"]
            if split not in seen_splits:
                selected.append(item)
                seen_splits.add(split)
        scene_items = selected
    if args.one_per_family:
        selected = []
        seen_families = set()
        for item in scene_items:
            families = {row["family"] for row in item[1]}
            if families - seen_families:
                selected.append(item)
                seen_families.update(families)
        scene_items = selected
    if args.limit_scenes is not None:
        scene_items = scene_items[: args.limit_scenes]

    device = torch.device("cuda")
    # Import the official backbone directly. Loading through hubconf also imports
    # optional segmentation/evaluation modules and unnecessarily requires
    # torchmetrics for a backbone-only experiment.
    sys.path.insert(0, str(args.dino_repo))
    from dinov3.hub.backbones import dinov3_vitl16

    model = dinov3_vitl16(weights=str(args.weights)).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    args.output_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    processed = 0
    for index, (scene_id, scene_rows) in enumerate(scene_items, start=1):
        output_path = args.output_root / f"{scene_id}.pt"
        if output_path.is_file() and not args.overwrite:
            print(json.dumps({"status": "SKIP", "scene_id": scene_id}), flush=True)
            continue
        image_path = Path(scene_rows[0]["image_path"])
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        scene_feature = encode_scene(
            model,
            image,
            device,
            args.tile_size,
            args.stride,
            args.tile_batch_size,
            args.rgb_normalization,
        )
        claims = []
        for row in scene_rows:
            vector, diagnostics = claim_vector(
                scene_feature,
                row,
                image.size,
                args.mask_oversample,
                args.ring_meter,
            )
            claims.append(
                {
                    "task_id": row["task_id"],
                    "scene_id": scene_id,
                    "family": row["family"],
                    "label_name": row["label_name"],
                    "label_index": row["label_index"],
                    "split": row["split"],
                    "corpus_partition": row["corpus_partition"],
                    "country_or_area": row["country_or_area"],
                    "city": row["city"],
                    "annotation_certainty": row["annotation_certainty"],
                    "feature": vector,
                    **diagnostics,
                }
            )
        artifact = {
            "format_version": "openmaptrust-dinov3-sat-maskpool-v1",
            "scene_id": scene_id,
            "image_path": str(image_path),
            "image_size": list(image.size),
            "spatial_feature_shape": list(scene_feature.shape),
            "tile_size": args.tile_size,
            "stride": args.stride,
            "ring_meter": args.ring_meter,
            "rgb_normalization": args.rgb_normalization,
            "rgb_mean": NORMALIZATION_STATS[args.rgb_normalization][0],
            "rgb_std": NORMALIZATION_STATS[args.rgb_normalization][1],
            "claims": claims,
        }
        temporary = output_path.with_suffix(".pt.tmp")
        torch.save(artifact, temporary)
        temporary.replace(output_path)
        processed += 1
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "scene": f"{index}/{len(scene_items)}",
                    "scene_id": scene_id,
                    "image_size": image.size,
                    "feature_shape": list(scene_feature.shape),
                    "claim_count": len(claims),
                    "elapsed_second": round(time.time() - started, 2),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "selected_scene_count": len(scene_items),
                "processed_scene_count": processed,
                "elapsed_second": round(time.time() - started, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
