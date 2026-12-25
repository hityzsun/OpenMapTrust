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
  - arxiv:2612.40468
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

<div align="center">

# OpenMapTrust-v1

### Object-Level Verification of Open Vector Maps Against Earth Observation Evidence

*49,786 Audited Vector Claims · 2,576 Co-Registered Aerial &amp; UAV Scenes · 9 Countries · 30 Physical Failure Causes*

<p>
  <a href="https://arxiv.org/abs/2612.40468"><img src="https://img.shields.io/badge/arXiv-2612.40468-991B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://hityzsun.github.io/OpenMapTrust/"><img src="https://img.shields.io/badge/Project_Page-Live_Interactive-0F7B67?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://github.com/hityzsun/OpenMapTrust"><img src="https://img.shields.io/badge/Code_%26_SDK-GitHub-1F2937?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"></a>
  <a href="https://pan.baidu.com/s/1YTy_w_7m1lfzWmSsRJX2aQ?pwd=efsf"><img src="https://img.shields.io/badge/China_Mirror-Baidu_Netdisk_(efsf)-0E6E5B?style=for-the-badge" alt="Baidu Netdisk"></a>
  <img src="https://img.shields.io/badge/Claims-49%2C786-2468A2?style=for-the-badge" alt="49,786 Claims">
  <img src="https://img.shields.io/badge/Non--ShareAlike-98.6%25-475569?style=for-the-badge" alt="98.6% Non-ShareAlike">
</p>

**Yuzhe Sun · Zhe Dong · Haochen Jiang · Yuchen Ma · Tianzhu Liu · Yanfeng Gu**  
*Harbin Institute of Technology · arXiv:2612.40468 (2026)*

<br/>

<img src="../docs/assets/figures/fig4_global_corpus.png" width="96%" alt="OpenMapTrust-v1 Nine-Country Corpus and Resolution Span">
<br/>
<sub><em><b>Global Corpus Coverage:</b> 9 countries, 19 urban regions, 5 continents, and a 12.5× spatial resolution span from 1.25 m U.S. NAIP aerial tiles down to 0.10 m community UAV mosaics.</em></sub>

</div>

<br/>

<div align="center">

| **`49,786`** Usable Claims | **`2,576`** Full Scenes | **`9` Countries · `19` Regions** | **`30`** Failure Causes | **`3.99 GB`** Dual Package |
| :---: | :---: | :---: | :---: | :---: |
| `50,000` reviewed (`214` ingest exclusions logged) | `1,600` U.S. NAIP + `976` 8-country GeoTIFFs | `0.10 m` UAV to `1.25 m` national aerial | Separates defects from `21.1%` *Unverifiable* | `807 MB` Parquet crops + `3.19 GB` lossless scenes |

</div>

---

## Visual Overview: Protocol, Real Cases &amp; Interactive Verification

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="../docs/assets/figures/fig3_protocol_outcomes.png" width="100%" alt="Verification Protocol and 30 Failure Causes">
      <br/>
      <sub><b>Observational Verification Protocol &amp; Outcomes:</b> 4 operational queues with target footprints, physical 12 m exterior rings, and 30 mandatory failure/abstention causes.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="../docs/assets/previews/preview_live_demo.jpg" width="100%" alt="Commercial Map Verification Preview">
      <br/>
      <sub><b>Object-Level Map Auditing:</b> Commercial OpenStreetMap vector footprints paired with high-resolution overhead close-ups and calibrated 4-class verification posteriors.</sub>
    </td>
  </tr>
</table>

<div align="center">
  <img src="../docs/assets/figures/fig6_hitl_workflow.png" width="96%" alt="Ten Multi-Country Audited Claims and Calibrated Half-Violin Posteriors">
  <br/>
  <sub><em><b>Qualitative Multi-Country Examples:</b> Confident auto-passes and confirmed omissions (a–f), high-entropy canopy/ramp deferrals routed to human review (g–h), and residual failure cases (i–j).</em></sub>
</div>

---

## Package Structure (`3.99 GB` · Ready for Both Streaming &amp; Full-Scene Reproduction)

| Directory / Archive | Size | Contents &amp; Intended Use |
| :--- | ---: | :--- |
| **`data/*.parquet`** *(10 shards)* | `807 MB` | All `49,786` claims with co-registered local RGB aerial/UAV crops (`struct<bytes, path>`), crop-local GeoJSON polygons/lines/points, 30 cause codes, and SPDX licenses — **works immediately with `datasets.load_dataset()` and Hugging Face Dataset Viewer**. |
| **`scenes/us_naip_1600.tar`** | `1,019 MB` | All `1,600` untouched U.S. `1.25 m` NAIP full-scene `.png` tiles (`512×512`, **Public Domain**). |
| **`scenes/global_probe_non_sa_904.tar`** | `2,095 MB` | `904` untouched non-ShareAlike international GeoTIFF `.tif` scenes across France, New Zealand, Switzerland, Netherlands, Colombia, Nepal, and Australia (georeferencing preserved). |
| **`scenes/global_probe_freetown_ccbysa_72.tar`** | `156 MB` | `72` Freetown `0.15 m` UAV GeoTIFF scenes isolated cleanly due to upstream **`CC BY-SA 4.0`** license (skip this single archive for the `98.6%` non-ShareAlike subset: `49,081` claims / `2,504` scenes). |
| **`metadata/openmaptrust_v1_claims_49786.jsonl.gz`** | `7.2 MB` | Complete desensitized claim manifest with full-scene `geometry_pixel`, `focus_box`, exact `image_width`/`image_height`, `image_relpath` matching unpacked `scenes/*.tar`, 30 causes, and licenses. |
| **`metadata/openmaptrust_v1_annotations_49786.parquet`** | `0.6 MB` | Pure tabular annotations (`49,786 × 14`) + `scene_split_manifest_2576.json` + `openmaptrust_v1_ingest_exclusions_214.jsonl`. |

> **China High-Speed Mirror (百度网盘):** Download the byte-identical full release archive [`OpenMapTrust_v1_Release.zip`](https://pan.baidu.com/s/1YTy_w_7m1lfzWmSsRJX2aQ?pwd=efsf) with extraction code (`提取码`): **`efsf`**.

---

## Quickstart

### Option A · Stream Parquet Crops Directly (`datasets` + `openmaptrust`)

```python
import json, torch
from datasets import load_dataset
from openmaptrust import extract_claim_embedding_4d

# Load the zero-shot 8-country transfer probe (or "us_core" with split="train"/"validation"/"test")
ds = load_dataset("hityzsun/OpenMapTrust-v1", "global_probe_8country", split="test")

# Optional: 1-line filter for the 98.6% strictly non-ShareAlike subset (excludes 705 Freetown CC BY-SA tasks)
ds_non_sa = ds.filter(lambda x: "CC-BY-SA" not in x["imagery_license"])

sample = ds[0]
dummy_tokens = torch.randn(1024, 32, 32)
z_claim = extract_claim_embedding_4d(
    scene_feature_map=dummy_tokens,
    geometry_px=json.loads(sample["geometry_px_json"]),
    scene_hw=sample["image"].size[::-1],
    gsd_m=sample["gsd_m"] or 0.50,
)  # -> Tensor [4096]: [z_tgt; z_ring (12 m); z_glb; z_tgt - z_ring]
```

### Option B · Download Lossless Full-Scene GeoTIFF / PNG Archives

```python
from huggingface_hub import hf_hub_download

manifest_gz = hf_hub_download("hityzsun/OpenMapTrust-v1", "metadata/openmaptrust_v1_claims_49786.jsonl.gz", repo_type="dataset")
us_tar      = hf_hub_download("hityzsun/OpenMapTrust-v1", "scenes/us_naip_1600.tar", repo_type="dataset")
global_tar  = hf_hub_download("hityzsun/OpenMapTrust-v1", "scenes/global_probe_non_sa_904.tar", repo_type="dataset")
# Optional (CC BY-SA 4.0):
freetown_tar = hf_hub_download("hityzsun/OpenMapTrust-v1", "scenes/global_probe_freetown_ccbysa_72.tar", repo_type="dataset")
```

---

## Dataset Splits &amp; Four Operational Queues

| Subset &amp; Split | Geography &amp; Study Regions | Imagery GSD | Usable Claims | Usable Scenes | Base Defect Rate |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **`us_core` / `train`** | 5 U.S. regions (Atlanta, Chicago, Dallas, Philadelphia, U.S. West Zone 11) | `1.25 m` NAIP | `29,879` | `1,312` | — |
| **`us_core` / `validation`** | 5 U.S. regions (scene-disjoint spatial split) | `1.25 m` NAIP | `5,003` | `144` | — |
| **`us_core` / `test`** | 5 U.S. regions (scene-disjoint spatial split) | `1.25 m` NAIP | `5,011` | `144` | `7.76%` |
| **`global_probe_8country` / `test`** | 14 regions across 8 countries (Lyon, Toulouse, Auckland, Wellington, Basel, Zurich, Eindhoven, Utrecht, Medellín, Banepa, Freetown, Brisbane, Gold Coast, Townsville) | `0.10–0.50 m` | `9,893` | `976` | `17.00%` |
| **Total Usable** | **9 countries · 19 study regions** | **`0.10–1.25 m`** | **`49,786`** | **`2,576`** | *(+ `214` ingest exclusions)* |

| Verification Queue (`queue`) | Usable Claims | `Supported` / `Confirmed` | `Misaligned` | `Contradicted` / `Rejected` | `Unverifiable` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `existing_building` | `29,845` | `20,318` (`68.1%`) | `1,520` (`5.1%`) | `674` (`2.3%`) | `7,333` (`24.6%`) |
| `candidate_omission` | `12,468` | `2,698` (`21.6%`) | — *(3-way)* | `7,169` (`57.5%`) | `2,601` (`20.9%`) |
| `road_segment` | `5,480` | `4,813` (`87.8%`) | `108` (`2.0%`) | `130` (`2.4%`) | `429` (`7.8%`) |
| `road_junction` | `1,993` | `700` (`35.1%`) | `270` (`13.5%`) | `890` (`44.7%`) | `133` (`6.7%`) |

<details>
<summary><b>Parquet Column Schema (17 Fields)</b></summary>

- `task_id` (`string`): Stable globally unique claim identifier.
- `scene_id` (`string`): Non-overlapping parent scene identifier (`2,576` scenes).
- `split` (`string`): `"train"`, `"val"`, `"us_test"`, or `"probe_8country"`.
- `country` (`string`), `city` (`string`): Country and study region identifier.
- `gsd_m` (`float64`, nullable): Ground sample distance in meters per pixel (`0.10–1.25`; `null` for 185 New Zealand scenes where per-scene GSD was unlisted upstream).
- `queue` (`string`): `existing_building`, `candidate_omission`, `road_segment`, or `road_junction`.
- `verdict_code` (`string`), `verdict_index` (`int64`): Queue-specific verdict label and class index.
- `physical_cause` (`string`, nullable): Mandatory physical failure or visual abstention code (`30` distinct codes).
- `certainty` (`string`): Reviewer confidence rating (`HIGH`, `MEDIUM`, `LOW`).
- `vector_license` (`string`), `imagery_license` (`string`): Per-claim SPDX attribution strings.
- `image` (`Image`): Co-registered local RGB crop around the claim (`struct<bytes, path>`).
- `geometry_px_json` (`string`): Claim geometry in crop-local pixel coordinates (GeoJSON).
- `scene_crop_origin_xy` (`list<int64>`): Top-left `[x0, y0]` offset inside the parent full scene.
- `scene_image_relpath` (`string`): Relative path matching unpacked `scenes/*.tar`.

</details>

---

## Licensing &amp; Citation

Please consult [`DATA_LICENSES.md`](DATA_LICENSES.md) for per-country orthophoto attribution (`USDA NAIP`, `IGN`, `LINZ`, `swisstopo`, `PDOK`, `QSpatial`, `OpenAerialMap`) and OpenStreetMap `ODbL 1.0` terms. Human audit verdicts and cause tags are released under **CC BY 4.0**.

```bibtex
@misc{sun2026openmaptrust,
  title         = {Maps as Claims: {OpenMapTrust} for Verifying Open Vector Maps Against Earth Observation Evidence},
  author        = {Sun, Yuzhe and Dong, Zhe and Jiang, Haochen and Ma, Yuchen and Liu, Tianzhu and Gu, Yanfeng},
  year          = {2026},
  eprint        = {2612.40468},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.40468}
}
```
