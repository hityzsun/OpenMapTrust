---
title: OpenMapTrust Live Map-Claim Verifier
emoji: 🗺️
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: "4.44.1"
app_file: app.py
pinned: false
license: mit
short_description: Audit open vector map claims against EO imagery with 12m ring pooling
---

# OpenMapTrust Interactive Demo (Gradio / Hugging Face Space + Local Flask Server)

This folder powers both the **Hugging Face Space (`Gradio`)** deployment and a **zero-install local Flask web server** (`http://127.0.0.1:7860`) if `gradio` is not installed in your local Python environment.

## Run Locally

```bash
# From the repository root:
python demo/app.py
```

- If `gradio` is installed (`pip install -r demo/requirements.txt`), `app.py` launches the full 3-tab Gradio interface on `http://127.0.0.1:7860`.
- If `gradio` is not installed, `app.py` automatically starts the built-in Flask interactive studio on `http://127.0.0.1:7860`, including click-to-draw polygon/road/junction claims on custom uploaded aerial or UAV imagery backed by `openmaptrust.pooling`.
