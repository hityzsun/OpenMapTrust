#!/usr/bin/env python3
"""Package full OpenMapTrust-v1 imagery + vector claims into Hugging Face Parquet shards.

Run this script on a workstation or storage server holding the raw scene tiles and
`openmaptrust_49786.jsonl`:

  python scripts/export_hf_dataset.py \
      --manifest ./data/openmaptrust_v1/manifests/openmaptrust_49786.jsonl \
      --annotations benchmark_data/openmaptrust_v1_annotations_49786.parquet \
      --out-dir ./openmaptrust_hf_release \
      --crop-pad-px 96

What this script does automatically:
  1. Joins the 49,786 desensitized human annotations (including 30 physical failure causes
     and per-country SPDX licenses) with `geometry_pixel`, `focus_box`, and orthophoto tiles.
  2. Strips all local absolute file paths and internal annotator worker IDs.
  3. Extracts a co-registered local RGB crop around each claim (plus optional full-scene tarballs)
     and shifts `geometry_pixel` into crop-local pixel coordinates so Hugging Face Dataset Viewer
     previews every row out-of-the-box.
  4. Writes sharded Parquet files matching `huggingface_dataset_card/README.md`:
       - `data/us_train-00000-of-00004.parquet` ... (`29,879` claims)
       - `data/us_val-00000-of-00002.parquet`   ... (`5,003` claims)
       - `data/us_test-00000-of-00002.parquet`  ... (`5,011` claims)
       - `data/probe_8country-00000-of-00001.parquet` (`9,893` claims)
  5. Generates `SHA256SUMS.txt` and prints the exact `huggingface-cli upload` command.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Tuple

import pandas as pd
from PIL import Image


SPLIT_TO_HF_PREFIX = {
    "train": ("us_train", 4),
    "val": ("us_val", 2),
    "id_test": ("us_test", 2),
    "us_test": ("us_test", 2),
    "ood_test": ("probe_8country", 1),
    "probe_8country": ("probe_8country", 1),
}


def shift_geometry(geom: Dict[str, Any], dx: float, dy: float) -> Dict[str, Any]:
    gtype = geom["type"]
    coords = geom["coordinates"]
    if gtype == "Point":
        return {"type": "Point", "coordinates": [round(coords[0] - dx, 2), round(coords[1] - dy, 2)]}
    if gtype == "LineString":
        return {"type": "LineString", "coordinates": [[round(x - dx, 2), round(y - dy, 2)] for x, y in coords]}
    if gtype == "MultiLineString":
        return {
            "type": "MultiLineString",
            "coordinates": [[[round(x - dx, 2), round(y - dy, 2)] for x, y in line] for line in coords],
        }
    if gtype == "Polygon":
        return {
            "type": "Polygon",
            "coordinates": [[[round(x - dx, 2), round(y - dy, 2)] for x, y in ring] for ring in coords],
        }
    if gtype == "MultiPolygon":
        return {
            "type": "MultiPolygon",
            "coordinates": [[[[round(x - dx, 2), round(y - dy, 2)] for x, y in ring] for ring in poly] for poly in coords],
        }
    raise ValueError(f"Unsupported geometry type: {gtype}")


def geom_bbox(geom: Dict[str, Any]) -> Tuple[float, float, float, float]:
    xs: List[float] = []
    ys: List[float] = []

    def _collect(obj: Any) -> None:
        if isinstance(obj, (list, tuple)):
            if len(obj) == 2 and isinstance(obj[0], (int, float)) and isinstance(obj[1], (int, float)):
                xs.append(float(obj[0]))
                ys.append(float(obj[1]))
            else:
                for item in obj:
                    _collect(item)

    _collect(geom["coordinates"])
    return min(xs), min(ys), max(xs), max(ys)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export OpenMapTrust-v1 Hugging Face Parquet dataset.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to server openmaptrust_49786.jsonl")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "benchmark_data" / "openmaptrust_v1_annotations_49786.parquet",
        help="Path to desensitized 49,786 annotations Parquet",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for HF dataset repo")
    parser.add_argument("--crop-pad-px", type=int, default=96, help="Context padding (px) around each claim bbox")
    parser.add_argument("--exclude-sharealike", action="store_true", help="Exclude CC-BY-SA-4.0 Freetown tiles")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_data = args.out_dir / "data"
    out_data.mkdir(parents=True, exist_ok=True)

    # Copy dataset card & license matrix
    shutil.copy2(repo_root / "huggingface_dataset_card" / "README.md", args.out_dir / "README.md")
    shutil.copy2(repo_root / "DATA_LICENSES.md", args.out_dir / "DATA_LICENSES.md")
    shutil.copy2(
        repo_root / "benchmark_data" / "openmaptrust_v1_ingest_exclusions_214.jsonl",
        args.out_dir / "ingest_exclusions_214.jsonl",
    )

    ann_df = pd.read_parquet(args.annotations).set_index("task_id")
    buckets: Dict[str, List[Dict[str, Any]]] = {"us_train": [], "us_val": [], "us_test": [], "probe_8country": []}
    scene_cache: Tuple[str, Image.Image] | None = None

    with args.manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            tid = str(row["task_id"])
            if tid not in ann_df.index:
                continue
            meta = ann_df.loc[tid]
            if args.exclude_sharealike and "CC-BY-SA" in str(meta["imagery_license"]):
                continue

            img_path = str(row["image_path"])
            if scene_cache is None or scene_cache[0] != img_path:
                scene_cache = (img_path, Image.open(img_path).convert("RGB"))
            scene_img = scene_cache[1]
            w, h = scene_img.size

            geom = row["geometry_pixel"]
            x0, y0, x1, y1 = geom_bbox(geom)
            cx0 = max(0, int(x0 - args.crop_pad_px))
            cy0 = max(0, int(y0 - args.crop_pad_px))
            cx1 = min(w, max(cx0 + 64, int(x1 + args.crop_pad_px)))
            cy1 = min(h, max(cy0 + 64, int(y1 + args.crop_pad_px)))

            crop = scene_img.crop((cx0, cy0, cx1, cy1))
            buf = io.BytesIO()
            crop.save(buf, format="PNG", optimize=True)
            local_geom = shift_geometry(geom, cx0, cy0)

            hf_prefix, _ = SPLIT_TO_HF_PREFIX[str(meta["split"])]
            buckets[hf_prefix].append(
                {
                    "task_id": tid,
                    "scene_id": str(row["scene_id"]),
                    "split": str(meta["split"]),
                    "country": str(meta["country"]),
                    "city": str(row.get("city") or meta["aoi"]),
                    "gsd_m": float(row["resolution_meter_per_pixel"]) if row.get("resolution_meter_per_pixel") else None,
                    "queue": str(meta["queue"]),
                    "verdict_code": str(meta["verdict_code"]),
                    "verdict_index": int(meta["verdict_index"]),
                    "physical_cause": meta["physical_cause"],
                    "certainty": str(meta["certainty"]),
                    "vector_license": str(meta["vector_license"]),
                    "imagery_license": str(meta["imagery_license"]),
                    "image": {"bytes": buf.getvalue(), "path": f"{tid}.png"},
                    "geometry_px_json": json.dumps(local_geom, separators=(",", ":")),
                    "scene_crop_origin_xy": [cx0, cy0],
                }
            )

    checksums: List[str] = []
    for prefix, (_, n_shards) in {
        "us_train": ("us_train", 4),
        "us_val": ("us_val", 2),
        "us_test": ("us_test", 2),
        "probe_8country": ("probe_8country", 1),
    }.items():
        records = buckets[prefix]
        if not records:
            continue
        total = len(records)
        for s in range(n_shards):
            lo = (total * s) // n_shards
            hi = (total * (s + 1)) // n_shards
            shard_df = pd.DataFrame(records[lo:hi])
            out_pq = out_data / f"{prefix}-{s:05d}-of-{n_shards:05d}.parquet"
            shard_df.to_parquet(out_pq, index=False, compression="zstd")
            checksums.append(f"{sha256_file(out_pq)}  data/{out_pq.name}")
            print(f"[OK] Wrote {out_pq.name} ({len(shard_df)} claims)")

    (args.out_dir / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    print("\nRelease folder ready! Upload to Hugging Face Hub with:")
    print(f"  huggingface-cli upload <your-hf-org>/OpenMapTrust-v1 {args.out_dir} --repo-type dataset")


if __name__ == "__main__":
    main()
