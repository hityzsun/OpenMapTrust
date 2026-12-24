<div align="center">

# Maps as Claims: OpenMapTrust for Verifying Open Vector Maps Against Earth Observation Evidence

**Benchmark, Spatial Probing SDK, Interactive Project Page & Live Demo**  
*arXiv Preprint · 2026*

[![arXiv](https://img.shields.io/badge/arXiv-Coming_Soon-B31B1B?style=flat-square)](README.md#citation)
[![Project Page](https://img.shields.io/badge/Project_Page-Live_Interactive-137966?style=flat-square)](https://hityzsun.github.io/OpenMapTrust/)
[![Hugging Face](https://img.shields.io/badge/Dataset-Hugging_Face-2468A2?style=flat-square)](https://huggingface.co/datasets/hityzsun/OpenMapTrust-v1)
[![Baidu Netdisk](https://img.shields.io/badge/Mirror-Baidu_Netdisk_(efsf)-0E1F24?style=flat-square)](https://pan.baidu.com/s/1YTy_w_7m1lfzWmSsRJX2aQ?pwd=efsf)
[![Live Demo](https://img.shields.io/badge/Live_Demo-5_Cities_%C3%97_5_FMs-B27E18?style=flat-square)](https://hityzsun.github.io/OpenMapTrust/#demo-studio)
[![License](https://img.shields.io/badge/Code-MIT-51666C?style=flat-square)](LICENSE)

**Yuzhe Sun · Zhe Dong · Haochen Jiang · Yuchen Ma · Tianzhu Liu · Yanfeng Gu**  
*Harbin Institute of Technology*

</div>

---

<p align="center">
  <img src="docs/assets/figures/fig1_open_vector_maps.png" width="96%" alt="OpenMapTrust: Open Vector Maps as Falsifiable Geographic Claims">
</p>

## Why OpenMapTrust?

Open vector maps—exemplified by **OpenStreetMap (OSM)**—serve both as critical operational geospatial infrastructure and as default pixel-level training supervision for modern Earth observation (EO) pipelines. Yet open vector databases carry **no object-level guarantee of completeness, geometric alignment, or temporal currency**. Standard pixel-wise segmentation treats map defects as label noise while discarding individual vector feature identity, leaving human mappers and downstream geospatial systems without calibrated, actionable quality signals.

**OpenMapTrust** reformulates open-map quality assessment as **object-level evidential verification**: every vector feature or candidate map addition $c_i = (g_i, \tau_i, s_i)$ is treated as an explicit, falsifiable geographic claim audited against independent high-resolution overhead imagery $I_{s_i}$ (`0.10–1.25 m` GSD across `19` study regions in `9` countries), strictly separating **visible physical agreement** from unobservable real-world change timing.

### Highlights at a Glance

- **49,786 Usable Audited Claims (`50,000` Reviewed across `2,576` Usable Scenes)** across **4 operational queues** (`existing_building`, `candidate_omission`, `road_segment`, `road_junction`), **5 U.S. NAIP regions (`39,893` claims at `1.25 m`)**, and an **8-country, 14-region zero-shot transfer probe (`9,893` claims at `0.10–0.50 m` national aerial & community UAV imagery)** across `5` continents.
- **30 Mandatory Physical Failure Codes & Explicit Abstention**: Separates true map defects (`rigid offset`, `outline mismatch`, `parcel merge`, `demolished/absent feature`, `confirmed missing building`, `roof-edge spillover`, `surface clutter`) from visually **`Unverifiable`** claims (`21.1%` of all claims — `10,496 / 49,786`: tree canopy, deep shadow, optical blur, resolution limit, tile-edge clipping).
- **13 Vision & EO Foundation Models (+ 2 Historical Baselines) Under One Frozen Probe**: Evaluates **5 architectural paradigms** (`G1` EO Masked Modeling, `G2` Sub-Meter Orbital SSL, `G3` Open-World SSL, `G4` Map & Mask Supervision, `G5` Vision–Language Alignment) with parameter-free **4× upsampled target + 12-meter Euclidean ring pooling** (`[z_tgt; z_ring; z_glb; z_tgt - z_ring]`).
- **Task-Driven Architecture Coupling, Not One Universal Winner**: Four distinct models span the cross-domain Pareto frontier, while calibrated verification scores raise `@10%` review-budget defect yield to **`4.71×`** on U.S. aerial (`SatlasPretrain`) and **`2.93×`** on zero-shot 8-country transfer (`DINOv3-SAT`).

<p align="center">
  <img src="docs/assets/figures/fig5_pareto_radar.png" width="96%" alt="Cross-Domain Pareto Frontier and 6-Axis Capability Radar">
</p>

---

## Quickstart

### 1. Install the `openmaptrust` Probing & Benchmark SDK

```bash
git clone https://github.com/hityzsun/OpenMapTrust.git
cd OpenMapTrust
pip install -e .
```

Verify your installation, print the full 15-model (`13` FMs + `2` historical controls) benchmark table, and run an end-to-end 4D spatial mask pooling + LayerNorm linear probe + L-BFGS temperature calibration smoke test:

```bash
openmaptrust-eval --sort-by probe_f1 --include-historical --smoke-test
```

### 2. Explore the Live Project Website & Interactive Commercial-Map Demo (Zero Dependencies)

Visit the hosted GitHub Pages site at **[`https://hityzsun.github.io/OpenMapTrust/`](https://hityzsun.github.io/OpenMapTrust/)** (or open [`docs/index.html`](docs/index.html) offline in any browser):
- **Interactive 3D Global OSM Density Globe & 6-Continent OSM↔EO Lens**: Explore global open-map density alongside synchronized real OpenStreetMap cartography and official overhead imagery across 6 continents and all 19 audit sites;
- **Raw Berlin Orthophoto + Live Programmatic SVG OSM Overlay**: Swipe across untouched 0.26 m GDI Berlin DOP imagery overlaid with live building footprints, road centerlines, and the physical 12 m Euclidean context ring;
- **Auto-Animated Multi-Role Visual Leaderboard**: Watch 13 frozen foundation models dynamically re-rank across cross-domain transfer reversal, 0.10 m UAV accuracy, zero-shot calibration ECE, `@10%` defect lift, and self-error AUROC, plus a collapsible 15-model full numeric table;
- **Single-Screen Commercial-Map Verification Demo (`#demo-studio`)**: Hover to preview or click to pin **706 real buildings, roads, and junctions** across **5 global cities** (*Basel, Lyon, Medellín, Freetown, Banepa*) with real calibrated predictions from **5 foundation-model paradigms** (*DINOv3-Web, SatlasPretrain, DINOv3-SAT, SigLIP 2, Clay v1.5*) and a smooth 60-FPS satellite close-up loupe.

### 3. Launch the Live Verification Studio (`Gradio` Space or Built-in `Flask` Server)

```bash
python demo/app.py
```

- Automatically launches **Gradio** (`http://127.0.0.1:7860`) if `gradio` is installed (`pip install -r demo/requirements.txt`), or falls back seamlessly to a **zero-install local Flask web studio** (`http://127.0.0.1:7860`) backed by live Python `openmaptrust.pooling`.
- Upload your own aerial/UAV crop, paste or edit a GeoJSON claim (`Polygon`, `LineString`, or `Point`), inspect the exact rasterized target + `12 m` Euclidean contrast ring masks, and export ready-to-review **MapRoulette `.geojson` QA tasks**.

---

## Plug In Your Own Foundation Backbone in `< 20` Lines

```python
import torch
from openmaptrust import register_backbone, extract_claim_embedding_4d, SpatialLinearProbe

@register_backbone("my_rsfm_vit", paradigm="G1", stride=16, embed_dim=1024, window_px=512)
def build_my_rsfm(device: torch.device):
    model = MyPretrainedEOEncoder.from_pretrained("org/my-rsfm-vit-l16").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    # Return a callable mapping (rgb_batch [B,3,H,W], gsd_m) -> spatial feature grid [B,D,Hf,Wf]
    return lambda rgb_batch, gsd_m: model.forward_spatial_tokens(rgb_batch, gsd=gsd_m)

# Parameter-free 4x upsampled target + physical 12-meter exterior ring pooling:
# z_claim = [z_tgt ; z_ring (12 m) ; z_glb ; z_tgt - z_ring] in R^(4D)
z_claim = extract_claim_embedding_4d(
    scene_feature_map=spatial_tokens,   # Tensor [D, Hf, Wf]
    geometry_px=claim_geojson_px,       # GeoJSON Polygon, LineString, or Point in pixel coords
    scene_hw=(512, 512),
    gsd_m=0.25,                         # Adapts 12-m contrast ring to native sensor GSD
)
```

---

## 13-Model Foundation Benchmark Summary (`3` Seeds: Mean ± SD)

| Model | Paradigm | Backbone (`/Stride`) | U.S. Aerial Macro-F1 (`1.25 m`) | 8-Country Probe Macro-F1 (`0.10–0.50 m`) | `0.10 m` UAV F1 | Cal. Probe ECE ↓ | 7-Way Cause F1 | Self-Error AUROC | `@10%` Defect Lift |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DINOv3-Web** ★ | `G3` Open-World SSL | ViT-L/16 (`/16`) | `0.4744 ± 0.006` | **`0.4638 ± 0.006`** | `0.3321` | `0.0880` | **`0.3905`** | **`0.6739`** | `2.87×` |
| **DINOv2** | `G3` Open-World SSL | ViT-L/14 (`/14`) | `0.4627 ± 0.015` | `0.4432 ± 0.020` | **`0.3495`** | `0.0621` | `0.3470` | `0.6358` | `2.85×` |
| **SigLIP 2** | `G5` Vision–Language | ViT-L/16 (`/16`) | `0.4419 ± 0.007` | `0.4273 ± 0.018` | `0.3254` | `0.0581` | `0.3468` | `0.6480` | `2.89×` |
| **DINOv3-SAT** ★ | `G2` Orbital SSL | ViT-L/16 (`/16`) | `0.4755 ± 0.004` | `0.4191 ± 0.018` | `0.2649` | `0.0868` | `0.3806` | `0.6460` | **`2.93×`** |
| **RemoteCLIP** | `G5` Vision–Language | ViT-L/14 (`/14`) | `0.4180 ± 0.005` | `0.4081 ± 0.018` | `0.2789` | **`0.0504`** | `0.2973` | `0.6143` | `2.08×` |
| **SAM 3** ★ | `G4` Map & Mask Sup. | ViT-32L/14 (`/14`) | `0.4781 ± 0.009` | `0.3987 ± 0.021` | `0.3070` | `0.1187` | `0.3852` | `0.6026` | `2.67×` |
| **SatlasPretrain** ★ | `G4` Map & Mask Sup. | Swin-B (`/16`) | **`0.4977 ± 0.008`** | `0.3803 ± 0.009` | `0.2356` | `0.1522` | `0.3803` | `0.5835` | `2.40×` *(U.S. **`4.71×`**)* |
| **DOFA** | `G1` EO Masked | ViT-L/16 (`/16`) | `0.4211 ± 0.008` | `0.3613 ± 0.005` | `0.2811` | `0.0705` | `0.2288` | `0.5878` | `1.90×` |
| **Scale-MAE** | `G1` EO Masked | ViT-L/16 (`/16`) | `0.4475 ± 0.005` | `0.3609 ± 0.002` | `0.2935` | `0.1180` | `0.3447` | `0.5613` | `1.75×` |
| **Clay v1.5** | `G1` EO Masked | ViT-L/8 (`/8`) | `0.4762 ± 0.013` | `0.3590 ± 0.001` | `0.2546` | `0.1001` | `0.2634` | `0.5670` | `2.25×` |
| **Copernicus-FM** | `G1` EO Masked | ViT-L/16 (`/16`) | `0.4193 ± 0.011` | `0.3583 ± 0.002` | `0.2738` | `0.0881` | `0.2424` | `0.5916` | `2.08×` |
| **SkySense-HR** | `G2` Orbital SSL | Swin-v2-H (`/32`) | `0.4431 ± 0.005` | `0.3463 ± 0.008` | `0.2430` | `0.1752` | `0.2531` | `0.5909` | `2.13×` |
| **TerraMind 1.0** | `G1` EO Masked | ViT-B/16 (`/16`) | `0.4541 ± 0.013` | `0.3375 ± 0.007` | `0.2226` | `0.1392` | `0.2172` | `0.6263` | `1.67×` |

*(★ denotes cross-domain Pareto-optimal backbones. Historical baselines `SatMAE` and `ImageNet ResNet-50` are available via `openmaptrust-eval --include-historical` and in [`benchmark_data/leaderboard_15models.json`](benchmark_data/leaderboard_15models.json).)*

---

## Repository Structure

```text
OpenMapTrust/
├── openmaptrust/                  # Clean pip-installable Python Probing & Benchmark SDK
│   ├── pooling.py                 # 4x upsampled target + 12-meter Euclidean ring mask pooling
│   ├── probes.py                  # LayerNorm linear probe, L-BFGS temp scaling, ECE & triage lift
│   ├── registry.py                # <20-line @register_backbone plug-in decorator
│   └── cli.py                     # `openmaptrust-eval` CLI scorecard & end-to-end smoke test
├── docs/                          # Self-contained GitHub Pages Interactive Project Website
│   ├── index.html                 # 3D OSM globe, Berlin vector overlay, animated leaderboard & live map demo
│   ├── style.css                  # Light editorial theme & single-screen verification studio layout
│   ├── app.js                     # Autonomous tour loop, hover-follow map demo & scroll-spy outline
│   ├── globe3d.js                 # Custom WebGL flat-porcelain 3D Earth renderer with steadicam flight
│   ├── demo_scenes.js             # 706 real vector claims × 5 paradigm calibrated predictions (5 cities)
│   ├── data.js                    # Embedded authentic 15-model metrics & multi-country site metadata
│   └── assets/                    # Official orthophotos, commercial OSM Carto maps & 6 paper figures
├── demo/                          # Hugging Face Space (Gradio) + Zero-Install Local Flask Studio
│   ├── app.py                     # Multi-country explorer, custom GeoJSON audit & MapRoulette export
│   ├── requirements.txt           # Space dependencies
│   └── README.md                  # Hugging Face Spaces YAML header & launch guide
├── benchmark_data/                # Complete 50K human labels + verified 15-model scorecards
│   ├── openmaptrust_v1_annotations_49786.parquet   # Desensitized 49,786 human verdicts, 30 causes & splits
│   ├── openmaptrust_v1_ingest_exclusions_214.jsonl # All 214 documented tile-ingest exclusions
│   ├── scene_split_manifest_2576.json              # Frozen spatial split across 9 countries & 19 regions
│   ├── leaderboard_15models.json  # Complete 3-seed metrics, GSD buckets, calibration & triage curves
│   ├── demo_cases_13models.json   # 10 multi-country claims with 4 empirical posterior tracks
│   └── sample_manifest_10.jsonl   # Schema reference for OpenMapTrust-v1 Parquet/JSONL shards
├── scripts/
│   └── export_hf_dataset.py       # Turnkey packager joining server imagery tiles -> HF Parquet shards
├── experiments/                   # Full feature-extraction & 3-seed probe reproduction scripts
├── huggingface_dataset_card/      # Hugging Face Dataset Hub card (`OpenMapTrust-v1`)
├── DATA_LICENSES.md               # Per-country orthophoto & OpenStreetMap ODbL attribution matrix
├── LICENSE                        # MIT License for software & SDK
└── pyproject.toml                 # Package build & CLI entrypoint specification
```

---

## Dataset Access (`3.99 GB` · `49,786` Claims · `2,576` Full Scenes)

| Mirror | Link | Access Details |
| :--- | :--- | :--- |
| **Hugging Face Datasets** | [`hityzsun/OpenMapTrust-v1`](https://huggingface.co/datasets/hityzsun/OpenMapTrust-v1) | 10 Parquet crop shards (`807 MB`, Dataset Viewer ready) + 3 lossless full-scene archives (`3.19 GB`) + desensitized manifests & `SHA256SUMS.txt` |
| **Baidu Netdisk (百度网盘)** | [`OpenMapTrust_v1_Release.zip`](https://pan.baidu.com/s/1YTy_w_7m1lfzWmSsRJX2aQ?pwd=efsf) | Extraction code (`提取码`): **`efsf`** — complete China mirror identical to the Hugging Face release |

---

## Licensing & Attribution

- **Software & Probing SDK**: Distributed under the [**MIT License**](LICENSE).
- **Benchmark Annotations**: Human verification verdicts and physical failure-cause tags are released under **CC BY 4.0**.
- **Vector Geometries & Overhead Imagery**: OpenStreetMap vector geometries remain under **ODbL 1.0** (`© OpenStreetMap contributors`), and overhead imagery crops retain the open licenses of their upstream national/community programs (`USDA NAIP` Public Domain, `LINZ` / `QSpatial` / `OpenAerialMap` CC BY 4.0 or CC BY-SA 4.0, `IGN France` Licence Ouverte 2.0, `PDOK` Open Data, `swisstopo` OGD). See [**`DATA_LICENSES.md`**](DATA_LICENSES.md) for full attribution strings and license-filtering guidance.

---

## Citation

```bibtex
@misc{sun2026openmaptrust,
  title         = {Maps as Claims: {OpenMapTrust} for Verifying Open Vector Maps Against Earth Observation Evidence},
  author        = {Sun, Yuzhe and Dong, Zhe and Jiang, Haochen and Ma, Yuchen and Liu, Tianzhu and Gu, Yanfeng},
  year          = {2026},
  eprint        = {26xx.xxxxx},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```
