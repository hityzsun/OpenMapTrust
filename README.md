<div align="center">

# Maps as Claims: OpenMapTrust

### Verifying Open Vector Maps Against Earth Observation Evidence

*Benchmark · Frozen Spatial Probing SDK · Interactive 3D Globe & Live Map-Verification Studio*  
**arXiv:2612.40468 · 2026**

<p>
  <a href="https://hityzsun.github.io/OpenMapTrust/"><img src="https://img.shields.io/badge/Project_Page-Live_Interactive-0F7B67?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://hityzsun.github.io/OpenMapTrust/#demo-studio"><img src="https://img.shields.io/badge/Live_Demo-5_Cities_%C3%97_5_FMs-1B4D5C?style=for-the-badge&logo=leaflet&logoColor=white" alt="Live Demo"></a>
  <a href="https://arxiv.org/abs/2612.40468"><img src="https://img.shields.io/badge/arXiv-2612.40468-991B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/hityzsun/OpenMapTrust-v1"><img src="https://img.shields.io/badge/Dataset-Hugging_Face_(3.99_GB)-2468A2?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face Dataset"></a>
  <a href="https://pan.baidu.com/s/1YTy_w_7m1lfzWmSsRJX2aQ?pwd=efsf"><img src="https://img.shields.io/badge/China_Mirror-Baidu_Netdisk_(efsf)-0E6E5B?style=for-the-badge" alt="Baidu Netdisk"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-475569?style=for-the-badge" alt="MIT License"></a>
</p>

**Yuzhe Sun · Zhe Dong · Haochen Jiang · Yuchen Ma · Tianzhu Liu · Yanfeng Gu**  
*School of Electronics and Information Engineering, Harbin Institute of Technology*

<br/>

<a href="https://hityzsun.github.io/OpenMapTrust/">
  <img src="docs/assets/previews/preview_globe_hero.jpg" width="96%" alt="OpenMapTrust Interactive 3D Global OSM Density Globe and Regional OSM-to-EO Audit Lens">
</a>
<br/>
<sub><em>Interactive Project Page: 3D WebGL Global OpenStreetMap Density Globe paired with synchronized real cartography &amp; overhead imagery across 6 continents and 19 audit sites.</em></sub>

</div>

<br/>

<div align="center">

| **`49,786`** Audited Claims | **`9` Countries · `19` Regions** | **`13 + 2`** Foundation Models | **`4.71×` / `2.93×`** `@10%` Lift |
| :---: | :---: | :---: | :---: |
| `50,000` reviewed · `4` queues · `30` physical causes | `2,576` scenes · `0.10–1.25 m` GSD (`12.5×` span) | `5` paradigms (`G1–G5`) under one frozen spatial probe | Calibrated defect capture on U.S. aerial &amp; 8-country transfer |

</div>

> [!IMPORTANT]
> **Everything in One Place**
> - **Interactive Project Page & Zero-Backend Map Demo**: Launch [**`hityzsun.github.io/OpenMapTrust`**](https://hityzsun.github.io/OpenMapTrust/) (or open [`docs/index.html`](docs/index.html) offline) to explore the 3D OSM density globe, raw Berlin vector overlay, animated multi-role leaderboard, and clickable 5-city commercial-map verification demo.
> - **Full Dual-Format Dataset (`3.99 GB`)**: Download from [**Hugging Face (`hityzsun/OpenMapTrust-v1`)**](https://huggingface.co/datasets/hityzsun/OpenMapTrust-v1) or [**Baidu Netdisk (`提取码: efsf`)**](https://pan.baidu.com/s/1YTy_w_7m1lfzWmSsRJX2aQ?pwd=efsf) — includes both ready-to-stream Parquet crops (`807 MB`) and all `2,576` lossless original full scenes (`3.19 GB`).
> - **Plug-and-Play Evaluation SDK**: Install `openmaptrust` via `pip install -e .` and benchmark any frozen vision or EO backbone in `< 20` lines of PyTorch.

---

## Interactive Commercial-Map Verification Demo

<div align="center">
  <a href="https://hityzsun.github.io/OpenMapTrust/#demo-studio">
    <img src="docs/assets/previews/preview_live_demo.jpg" width="96%" alt="OpenMapTrust Single-Screen Commercial-Map Verification Studio">
  </a>
  <br/>
  <sub><em>Hover any building, road, or junction across 5 global cities (Basel, Lyon, Medellín, Freetown, Banepa — 706 real objects) for a smooth 60-FPS satellite close-up and calibrated 4-class posteriors across all 5 foundation-model paradigms (DINOv3-Web, SatlasPretrain, DINOv3-SAT, SigLIP 2, Clay v1.5). Click to pin and compare backbones.</em></sub>
</div>

---

## Why OpenMapTrust?

Open vector maps—exemplified by **OpenStreetMap (OSM)**—power humanitarian response, navigation, and urban analytics while doubling as default pixel-level supervision for Earth observation (EO) foundation models. Yet collaborative vector databases offer **no object-level guarantee of completeness, geometric alignment, or temporal currency**.

**OpenMapTrust** reframes open-map quality assessment as **object-level evidential verification**: every vector object or candidate addition $c_i = (g_i, \tau_i, s_i)$ is audited as an explicit, falsifiable geographic claim against co-registered overhead imagery $I_{s_i}$, cleanly separating **visible physical agreement** (`Supported`, `Misaligned`, `Contradicted`, `Unverifiable`) from unobservable real-world change timing.

<div align="center">
  <img src="docs/assets/figures/fig1_open_vector_maps.png" width="96%" alt="Fig. 1: Open Vector Maps as Falsifiable Geographic Claims">
  <br/>
  <sub><em><b>Fig. 1 · Open vector maps as falsifiable geographic claims (Berlin-Mitte).</b> Collaborative mapping density, point/line/polygon primitives, and pervasive quality lags: asynchronous update years, omitted wings, and stale tags.</em></sub>
</div>

### Core Empirical Findings

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>1. Cross-Domain Reversal</strong><br/>
      Map supervision (<code>SatlasPretrain</code>, G4) leads matched U.S. 1.25 m aerial auditing (<code>0.4977</code> Macro-F1) yet drops <code>−0.118</code> zero-shot. Multi-distance open-world SSL flips the ranking: <code>DINOv3-Web</code> leads 8-country transfer (<code>0.4638</code>, <code>−0.011</code> drop) and <code>DINOv2</code> leads 0.10 m UAV tiles (<code>0.3495</code>).
    </td>
    <td width="50%" valign="top">
      <strong>2. Explicit Spatial Localization Matters</strong><br/>
      Global scene pooling (<code>z_glb</code>) collapses to <code>0.3286</code> U.S. / <code>0.2398</code> 8-country Macro-F1. Parameter-free 4× upsampled target + <code>12 m</code> exterior ring pooling (<code>[z_tgt; z_ring; z_glb; z_tgt − z_ring]</code>) restores <code>+0.134</code> / <code>+0.203</code> Macro-F1.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>3. Calibration &amp; Explicit Abstention</strong><br/>
      <code>21.1%</code> of audited claims (<code>10,496</code>) are visually <em>Unverifiable</em> due to canopy, shadow, blur, or resolution limits. Vision–language backbones anchor cross-continent calibration (<code>RemoteCLIP</code> <code>0.0504</code> ECE), while <code>DINOv3-Web</code> leads self-error detection (<code>0.6739</code> AUROC).
    </td>
    <td width="50%" valign="top">
      <strong>4. Task-Driven Architecture Coupling</strong><br/>
      Four distinct backbones span the cross-domain Pareto frontier. Stride-8 reconstruction (<code>Clay v1.5</code>) preserves small roofs (&lt;50 m²), while orbital SSL (<code>DINOv3-SAT</code>) maximizes zero-shot defect triage yield (<code>2.93×</code> lift@10%, vs. <code>1.43×</code> raw heuristics).
    </td>
  </tr>
</table>

<div align="center">
  <img src="docs/assets/figures/fig5_pareto_radar.png" width="96%" alt="Fig. 5: Cross-Domain Pareto Frontier and Six-Axis Diagnostic Capabilities">
  <br/>
  <sub><em><b>Fig. 5 · Cross-domain Pareto frontier and six-axis capability profiles.</b> No single foundation model wins every operational verification role.</em></sub>
</div>

<details>
<summary><b>Explore All Publication Plates (Fig. 2 · Fig. 3 · Fig. 4 · Fig. 6)</b></summary>
<br/>
<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/figures/fig2_model_lineage.png" width="100%" alt="Fig. 2: Five Pretraining Paradigms">
      <sub><b>Fig. 2</b> · Five foundation-model paradigms (G1–G5)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/figures/fig3_protocol_outcomes.png" width="100%" alt="Fig. 3: Verification Protocol and Outcomes">
      <sub><b>Fig. 3</b> · Observational verification protocol &amp; 30 failure causes</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/figures/fig4_global_corpus.png" width="100%" alt="Fig. 4: Nine-Country Global Corpus">
      <sub><b>Fig. 4</b> · 9-country corpus, 12.5× GSD span &amp; spatial splits</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/figures/fig6_hitl_workflow.png" width="100%" alt="Fig. 6: HITL Workflow and Multi-Country Cases">
      <sub><b>Fig. 6</b> · Human-in-the-loop triage &amp; 10 calibrated half-violin cases</sub>
    </td>
  </tr>
</table>
</details>

---

## 13-Model Foundation Benchmark (`3` Seeds: Mean ± SD)

| Model | Paradigm | Backbone (`/Stride`) | U.S. Aerial F1 (`1.25 m`) | 8-Country F1 (`0.10–0.50 m`) | `0.10 m` UAV F1 | Cal. ECE ↓ | 7-Way Cause F1 | Error AUROC | `@10%` Lift |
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

<sub><em>★ denotes cross-domain Pareto-optimal backbones. Historical controls (<code>SatMAE</code>, <code>ImageNet ResNet-50</code>) are included in <a href="benchmark_data/leaderboard_15models.json"><code>benchmark_data/leaderboard_15models.json</code></a> and via <code>openmaptrust-eval --include-historical</code>.</em></sub>

---

## Dataset Access (`3.99 GB` · Dual-Format Release)

| Mirror | Link | Contents &amp; Access |
| :--- | :--- | :--- |
| **Hugging Face Datasets** | [**`hityzsun/OpenMapTrust-v1`**](https://huggingface.co/datasets/hityzsun/OpenMapTrust-v1) | `data/*.parquet` (`807 MB`, 10 shards with local RGB crops &amp; Dataset Viewer) + `scenes/*.tar` (`3.19 GB`, all `2,576` lossless full-scene orthophotos) + `metadata/` &amp; `SHA256SUMS.txt` |
| **Baidu Netdisk (百度网盘)** | [**`OpenMapTrust_v1_Release.zip`**](https://pan.baidu.com/s/1YTy_w_7m1lfzWmSsRJX2aQ?pwd=efsf) | Extraction code (`提取码`): **`efsf`** — complete China mirror byte-identical to the Hugging Face release |
| **Tabular Annotations Only** | [**`openmaptrust_v1_annotations_49786.parquet`**](benchmark_data/openmaptrust_v1_annotations_49786.parquet) | Direct `590 KB` download inside this repo (`49,786` verdicts, `30` physical causes, frozen splits &amp; SPDX licenses) |

> [!TIP]
> **98.6% Non-ShareAlike Subset Built In**: Only Freetown's `72` UAV scenes (`705` claims) carry a `CC BY-SA 4.0` imagery license, and they are isolated in their own archive (`scenes/global_probe_freetown_ccbysa_72.tar`). Users requiring strictly non-ShareAlike imagery can simply skip that single tarball (`49,081` claims across `2,504` scenes).

---

## Quickstart &amp; `< 20`-Line Backbone Plug-In

### 1. Install SDK &amp; Run Smoke Test

```bash
git clone https://github.com/hityzsun/OpenMapTrust.git
cd OpenMapTrust
pip install -e .
openmaptrust-eval --sort-by probe_f1 --include-historical --smoke-test
```

### 2. Evaluate Your Own Frozen Foundation Backbone

```python
import torch
from openmaptrust import register_backbone, extract_claim_embedding_4d

@register_backbone("my_rsfm_vit", paradigm="G1", stride=16, embed_dim=1024, window_px=512)
def build_my_rsfm(device: torch.device):
    model = MyPretrainedEOEncoder.from_pretrained("org/my-rsfm-vit-l16").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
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

### 3. Launch Local Verification Studio (Gradio / Flask)

```bash
python demo/app.py   # Opens http://127.0.0.1:7860 with custom GeoJSON audit & MapRoulette export
```

<details>
<summary><b>Repository Structure</b></summary>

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
│   └── assets/                    # Official orthophotos, commercial OSM Carto maps, previews & 6 paper figures
├── demo/                          # Hugging Face Space (Gradio) + Zero-Install Local Flask Studio
├── benchmark_data/                # Complete 50K tabular labels + verified 15-model scorecards
├── scripts/export_hf_dataset.py   # Turnkey packager producing HF Parquet shards + SHA-256 sums
├── experiments/                   # Full feature-extraction & 3-seed probe reproduction scripts
├── huggingface_dataset_card/      # Hugging Face Dataset Hub card (`hityzsun/OpenMapTrust-v1`)
├── DATA_LICENSES.md               # Per-country orthophoto & OpenStreetMap ODbL attribution matrix
├── LICENSE                        # MIT License for software & SDK
└── pyproject.toml                 # Package build & CLI entrypoint specification
```

</details>

---

## Licensing &amp; Attribution

- **Software &amp; Probing SDK**: [**MIT License**](LICENSE).
- **Human Audit Verdicts &amp; Failure Causes**: **CC BY 4.0**.
- **Vector Geometries &amp; Overhead Imagery**: OpenStreetMap vectors remain under **ODbL 1.0** (`© OpenStreetMap contributors`), and overhead imagery retains upstream open program licenses (`USDA NAIP` Public Domain, `LINZ` / `QSpatial` / `OpenAerialMap` CC BY 4.0 or CC BY-SA 4.0, `IGN France` Licence Ouverte 2.0, `PDOK` Open Data, `swisstopo` OGD). See [**`DATA_LICENSES.md`**](DATA_LICENSES.md) for complete attribution details.

---

## Citation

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
