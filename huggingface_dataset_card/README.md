---
pretty_name: OpenMapTrust-v1
language:
  - en
license: other
license_name: multi-source-open-geospatial (CC-BY-4.0 / ODbL-1.0 / Public-Domain)
license_link: DATA_LICENSES.md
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

## Dataset Composition (`49,786` Usable Claims; `50,000` Audited)

Out of `50,000` audited claim tasks across `2,583` scenes in `19` study regions, `214` tasks (`0.43%`) encountered tile-boundary or raster-ingest defects and are documented separately in `ingest_exclusions_214.jsonl`, yielding **`49,786` usable claim-evidence pairs across `2,576` scenes**:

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

## Record Schema

Each row in the Parquet shards exported by `scripts/export_hf_dataset.py` contains:

- `task_id` (`string`): Stable globally unique claim identifier.
- `scene_id` (`string`): Non-overlapping parent scene identifier (`2,576` usable scenes).
- `split` (`string`): `"train"` (`29,879`), `"val"` (`5,003`), `"us_test"` (`5,011`), or `"probe_8country"` (`9,893`).
- `country` (`string`), `city` (`string`): Country and study region identifier.
- `gsd_m` (`float32`, nullable): Ground sample distance in meters per pixel (`0.10`, `0.15`, `0.50`, `1.25`; `null` for the 185 New Zealand scenes where per-scene GSD was unlisted upstream).
- `queue` (`string`): One of `existing_building`, `candidate_omission`, `road_segment`, `road_junction`.
- `verdict_code` (`string`) & `verdict_index` (`int32`): Queue-specific verification verdict and integer class index.
- `physical_cause` (`string`, nullable): Mandatory physical failure or abstention code (30 distinct codes across geometry anomalies, absent features, proposal false alarms, and visual occlusion).
- `certainty` (`string`): Human reviewer confidence rating (`HIGH`, `MEDIUM`, `LOW`).
- `vector_license` (`string`) & `imagery_license` (`string`): Per-claim vector and orthophoto SPDX license tags.
- `image` (`Image`): Co-registered RGB overhead crop centered on the claim.
- `geometry_px_json` (`string`): Claim geometry in crop-local pixel coordinates (GeoJSON `Polygon`, `LineString`, or `Point`).

---

## Quickstart with `datasets` + `openmaptrust`

```python
from datasets import load_dataset
import json, torch
from openmaptrust import extract_claim_embedding_4d

ds = load_dataset("OpenMapTrust/OpenMapTrust-v1", "global_probe_8country", split="test")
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

## Licensing & Citation

Please consult [`DATA_LICENSES.md`](DATA_LICENSES.md) for per-country orthophoto attribution and OpenStreetMap ODbL terms.
