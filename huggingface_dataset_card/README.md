---
pretty_name: OpenMapTrust-v1
language:
  - en
license: other
license_name: multi-source-open-geospatial
license_link: https://huggingface.co/datasets/hityzsun/OpenMapTrust-v1/blob/main/DATA_LICENSES.md
size_categories:
  - 10K<n<100K
task_categories:
  - image-classification
  - zero-shot-classification
  - other
tags:
  - remote-sensing
  - earth-observation
  - openstreetmap
  - open-vector-maps
  - geospatial-foundation-models
  - map-verification
  - uncertainty-calibration
  - selective-prediction
configs:
  - config_name: us_core
    data_files:
      - split: train
        path: data/us_train-*.parquet
      - split: validation
        path: data/us_val-*.parquet
      - split: test
        path: data/us_test-*.parquet
  - config_name: global_probe_8country
    data_files:
      - split: test
        path: data/probe_8country-*.parquet
---

# OpenMapTrust-v1: Object-Level Verification of Open Vector Maps Against Earth Observation Evidence

**OpenMapTrust-v1** reframes open vector maps—exemplified by OpenStreetMap—from unverified training supervision into **explicit, falsifiable geographic claims** audited against independent overhead imagery (`0.10–1.25 m` GSD across `19` study regions in `9` countries).

Rather than predicting another dense pixel segmentation mask and discarding object identity, OpenMapTrust takes an individual vector claim $c_i = (g_i, \tau_i, s_i)$ paired with co-registered orthophoto evidence $I_{s_i}$ and evaluates four decision-centric capabilities:
1. **4-Way Evidential Verification** (`Supported`, `Misaligned / Reshaped`, `Contradicted / Absent`, and `Unverifiable` due to canopy, deep shadow, blur, low resolution, or tile-edge clipping);
2. **7-Way Physical Failure-Mechanism Attribution** across defective existing buildings and candidate omission proposals;
3. **Intrinsic Self-Error Detection & Selective Abstention** (temperature-scaled Expected Calibration Error, error-detection AUROC, and risk-coverage curves);
4. **Budgeted Human-in-the-Loop Defect Triage** (defect recall, precision, and lift over random patrol at `1%`–`50%` human review budgets).

---

## Package Contents (`3.99 GB` Total · `49,786` Usable Claims · `2,576` Full Scenes)

This release provides **both** ready-to-preview Hugging Face Parquet shards and lossless original full-scene archives (with ShareAlike imagery cleanly isolated):

- **`data/*.parquet` (`807 MB`, 10 shards)**: All `49,786` claims with co-registered local RGB aerial/UAV crops, crop-local pixel GeoJSON geometries, 30 physical failure codes, and SPDX license tags—compatible with Hugging Face Dataset Viewer and `datasets.load_dataset()`.
- **`scenes/` (`3.19 GB`, 3 lossless archives)**: All `2,576` untouched full-scene orthophotos for full-scene foundation-model sliding-window extraction:
  - `scenes/us_naip_1600.tar` (`1.02 GB`, 1,600 U.S. `1.25 m` NAIP `.png` tiles · Public Domain)
  - `scenes/global_probe_non_sa_904.tar` (`2.10 GB`, 904 non-ShareAlike international GeoTIFF `.tif` tiles across France, New Zealand, Switzerland, Netherlands, Colombia, Nepal, and Australia)
  - `scenes/global_probe_freetown_ccbysa_72.tar` (`156 MB`, 72 Freetown `0.15 m` UAV GeoTIFF `.tif` tiles · isolated for `CC BY-SA 4.0` compliance)
- **`metadata/` (`8.4 MB`)**:
  - `openmaptrust_v1_claims_49786.jsonl.gz`: Full desensitized claim manifest linking `image_relpath` (matching unpacked `scenes/*.tar`), full-scene `geometry_pixel`, `focus_box`, exact `image_width` / `image_height`, GSD, 30 causes, and licenses.
  - `openmaptrust_v1_annotations_49786.parquet`: Compact tabular annotations (`49,786 × 14`).
  - `scene_split_manifest_2576.json`: Frozen scene-disjoint spatial splits.
  - `openmaptrust_v1_ingest_exclusions_214.jsonl`: All `214` documented tile-boundary/ingest exclusions (`49,786 + 214 = 50,000` audited claims).
- **`SHA256SUMS.txt`** & **`DATA_LICENSES.md`**: File integrity checksums and full per-country attribution matrix.

---

## Dataset Composition (`49,786` Usable Claims; `50,000` Audited)

| Subset & Split | Geography & Study Regions | Imagery GSD | Usable Claims | Usable Scenes | Role |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`us_core` / `train`** | 5 U.S. regions (Atlanta, Chicago, Dallas, Philadelphia, U.S. West Zone 11) | `1.25 m` NAIP | `29,879` | `1,312` | Linear probe fitting |
| **`us_core` / `validation`** | 5 U.S. regions (scene-disjoint spatial split) | `1.25 m` NAIP | `5,003` | `144` | L-BFGS temperature scaling (`T_cal`) & model selection |
| **`us_core` / `test`** | 5 U.S. regions (scene-disjoint spatial split) | `1.25 m` NAIP | `5,011` | `144` | Matched-domain aerial benchmark (`7.76%` base defect rate) |
| **`global_probe_8country` / `test`** | 14 regions across 8 countries (Lyon, Toulouse, Auckland, Wellington, Basel, Zurich, Eindhoven, Utrecht, Medellín, Banepa, Freetown, Brisbane, Gold Coast, Townsville) | `0.10–0.50 m` | `9,893` | `976` | Zero-shot cross-continent & cross-sensor transfer probe (`17.00%` base defect rate) |
| **Total Usable** | **9 countries · 19 study regions** | **`0.10–1.25 m`** | **`49,786`** | **`2,576`** | *(+ `214` logged ingest exclusions = `50,000` audited)* |

### Four Operational Verification Queues

| Verification Queue (`queue`) | Usable Claims | `Supported` / `Confirmed` | `Misaligned` | `Contradicted` / `Rejected` | `Unverifiable` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `existing_building` | `29,845` | `20,318` (`68.1%`) | `1,520` (`5.1%`) | `674` (`2.3%`) | `7,333` (`24.6%`) |
| `candidate_omission` | `12,468` | `2,698` (`21.6%`) | — *(3-way)* | `7,169` (`57.5%`) | `2,601` (`20.9%`) |
| `road_segment` | `5,480` | `4,813` (`87.8%`) | `108` (`2.0%`) | `130` (`2.4%`) | `429` (`7.8%`) |
| `road_junction` | `1,993` | `700` (`35.1%`) | `270` (`13.5%`) | `890` (`44.7%`) | `133` (`6.7%`) |

---

## Quickstart with `datasets` + `openmaptrust`

```python
from datasets import load_dataset
import json, torch
from openmaptrust import extract_claim_embedding_4d

ds = load_dataset("hityzsun/OpenMapTrust-v1", "global_probe_8country", split="test")
sample = ds[0]

# Extract parameter-free 4D claim-conditioned features from any frozen spatial grid [D, Hf, Wf]
dummy_tokens = torch.randn(1024, 32, 32)
z_claim = extract_claim_embedding_4d(
    scene_feature_map=dummy_tokens,
    geometry_px=json.loads(sample["geometry_px_json"]),
    scene_hw=sample["image"].size[::-1],
    gsd_m=sample["gsd_m"] or 0.50,
)  # -> Tensor [4096]: [z_tgt; z_ring (12 m); z_glb; z_tgt - z_ring]
```

## Licensing & Attribution

Please consult [`DATA_LICENSES.md`](DATA_LICENSES.md) for per-country orthophoto attribution, OpenStreetMap ODbL 1.0 terms, and the `98.6%` non-ShareAlike subset (`49,081` claims across `2,504` scenes).
