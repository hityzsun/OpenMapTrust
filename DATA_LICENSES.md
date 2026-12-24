# OpenMapTrust-v1 Data Licensing & Attribution Matrix

OpenMapTrust-v1 links open vector map claims with independent high-resolution Earth observation imagery across **19 study regions in 9 countries** (`49,786` usable claims across `2,576` scenes, out of `50,000` audited tasks across `2,583` scenes). Because open vector databases and national/community orthophoto archives carry distinct open-data licenses, OpenMapTrust separates **code**, **derived verification annotations**, **vector map claims**, and **overhead imagery crops** under explicit per-component terms.

---

## 1. Component License Summary

| Release Component | File / Artifact | License | Redistribution & Attribution Scope |
| :--- | :--- | :--- | :--- |
| **Probing SDK, CLI, Web Explorer & Demo** | `openmaptrust/`, `docs/`, `demo/`, `experiments/`, `scripts/` | **MIT License** | Unrestricted academic and commercial use with copyright notice (`LICENSE`). |
| **OpenMapTrust Human Verification Labels, 30 Physical Cause Codes & Frozen Split** | `benchmark_data/openmaptrust_v1_annotations_49786.parquet`, `openmaptrust_v1_ingest_exclusions_214.jsonl`, `scene_split_manifest_2576.json` | **CC BY 4.0** | Human verification verdicts, failure-mechanism tags, certainty ratings, and scene-disjoint split assignments created by the OpenMapTrust authors. |
| **OpenStreetMap Vector Claims & Context Roads** | `vector_license == "ODbL-1.0 (OpenStreetMap)"` | **ODbL 1.0** | © OpenStreetMap contributors (`https://www.openstreetmap.org/copyright`). Adapted databases of OSM vector geometries remain subject to ODbL 1.0 terms. |
| **Overhead Earth Observation Imagery Crops (9 Countries)** | Hugging Face `OpenMapTrust-v1` Parquet shards (`scripts/export_hf_dataset.py`) | **Per-Archive Open Licenses** | Preserves upstream public-domain or open-government/community terms listed in Section 2 below. |

---

## 2. Per-Country Overhead Imagery Archive Licenses & Exact Claim Counts (`N = 49,786`)

Every claim record in `openmaptrust_v1_annotations_49786.parquet` carries `vector_license` and `imagery_license` columns so downstream users can filter by license regime programmatically.

| Country | Study Region(s) (`19` Total) | Usable Claims / Scenes | Sensor & Benchmark GSD | Upstream Archive | License | Required Attribution String |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **United States** *(Core Split)* | Atlanta (`7,498`), Chicago (`7,497`), Dallas (`7,483`), Philadelphia (`7,453`), U.S. West Zone 11 (`9,962`) | **`39,893`** / `1,600` | National airborne RGB orthophoto (`1.25 m`) | **USDA NAIP** | **Public Domain** (`US-Gov`) | Imagery courtesy of the U.S. Department of Agriculture (USDA) National Agriculture Imagery Program (NAIP). |
| **France** *(Probe)* | Lyon (`1,000`), Toulouse (`1,000`) | **`2,000`** / `200` | National airborne orthophoto (`0.50 m`) | **IGN France BD ORTHO®** | **Licence Ouverte 2.0** (`Etalab-2.0`) | IGN BD ORTHO® — © Institut national de l'information géographique et forestière (Licence Ouverte 2.0). |
| **New Zealand** *(Probe)* | Auckland (`997`), Wellington (`1,000`) | **`1,997`** / `185` | Municipal airborne orthophoto (`Unlisted` per-scene GSD) | **Toitū Te Whenua LINZ Data Service** | **CC BY 4.0** | Sourced from the LINZ Data Service and licensed for reuse under CC BY 4.0. |
| **Switzerland** *(Probe)* | Basel (`755`), Zurich (`759`) | **`1,514`** / `150` | Federal airborne orthophoto (`0.50 m`) | **swisstopo SWISSIMAGE** | **swisstopo OGD** | © swisstopo (SWISSIMAGE Open Government Data; source attribution required). |
| **Netherlands** *(Probe)* | Eindhoven (`742`), Utrecht (`742`) | **`1,484`** / `150` | National airborne orthophoto (`0.50 m`) | **PDOK Aerial Ortho** | **PDOK Open Data** (`CC0 / CC-BY`) | Imagery courtesy of Beeldmateriaal Nederland / PDOK Open Data. |
| **Colombia** *(Probe)* | Medellín (`756`) | **`756`** / `75` | Community UAV mosaic (`0.10 m`) | **OpenAerialMap (OAM)** | **CC BY 4.0** | Imagery from OpenAerialMap contributors (Medellín UAV survey), licensed under CC BY 4.0. |
| **Australia** *(Probe)* | Brisbane (`242`), Gold Coast (`242`), Townsville (`242`) | **`726`** / `73` | State airborne orthophoto (`0.50 m`) | **State of Queensland (QSpatial)** | **CC BY 4.0** | © State of Queensland (Department of Resources), licensed under CC BY 4.0. |
| **Nepal** *(Probe)* | Banepa (`711`) | **`711`** / `71` | Community UAV mosaic (`0.15 m`) | **OpenAerialMap (OAM)** | **CC BY 4.0** | Imagery from OpenAerialMap contributors (Banepa UAV survey), licensed under CC BY 4.0. |
| **Sierra Leone** *(Probe)* | Freetown (`705`) | **`705`** / `72` | Community UAV mosaic (`0.15 m`) | **OpenAerialMap (OAM)** | **CC BY-SA 4.0** | Imagery from OpenAerialMap contributors (Freetown UAV survey), licensed under CC BY-SA 4.0. |

---

## 3. Compliance Notes for Redistribution & Commercial Filtering

1. **Share-Alike Isolation (`Freetown, Sierra Leone` — `CC BY-SA 4.0`)**:
   - Only the Freetown UAV mosaic (`705` claims across `72` scenes in the 8-country probe) carries a `CC BY-SA 4.0` image license. Users requiring strictly non-ShareAlike imagery can pass `--exclude-sharealike` to `scripts/export_hf_dataset.py` or filter `~df["imagery_license"].str.contains("CC-BY-SA")`, retaining **`49,081` of `49,786` usable claims (`98.58%`)**.
2. **ODbL Vector Boundary Separation**:
   - Vector claim geometries originating from OpenStreetMap are tagged with `vector_license = "ODbL-1.0 (OpenStreetMap)"` (`37,318` claims across existing buildings, road segments, and OSM junctions), whereas model-generated omission proposals carry `vector_license = "CC-BY-4.0 (Model Proposal)"` (`12,468` claims), consistent with ODbL Collective Database guidelines.
3. **Annotator Privacy & Server Path Desensitization**:
   - All public annotation files in `benchmark_data/` and Parquet shards exported by `scripts/export_hf_dataset.py` strip internal annotator worker IDs, session timestamps, and internal server filesystem paths.
