"""Command-line interface for OpenMapTrust leaderboard inspection and spatial-probe smoke testing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .pooling import extract_claim_embedding_4d
from .probes import SpatialLinearProbe, calibration_ece, inverse_class_weights, normalized_shannon_entropy, triage_lift_at_budget


def _default_leaderboard_path() -> Path:
    return Path(__file__).resolve().parent.parent / "benchmark_data" / "leaderboard_15models.json"


def print_leaderboard(include_historical: bool = False, sort_by: str = "probe_f1") -> None:
    data = json.loads(_default_leaderboard_path().read_text(encoding="utf-8"))
    rows = [m for m in data["models"] if include_historical or not m["historical"]]
    reverse = sort_by != "probe_ece_cal"
    rows.sort(key=lambda m: (m.get(sort_by) is not None, m.get(sort_by, 0.0)), reverse=reverse)

    print(f"\nOpenMapTrust-v1 Verified Benchmark ({data['usable_claims']:,} claims | {data['usable_scenes']:,} scenes | {data['countries']} countries)")
    print("-" * 104)
    print(f"{'Rank':<5}{'Model':<20}{'Group':<7}{'Backbone (/s)':<16}{'U.S. F1':>10}{'8-Ctry F1':>11}{'0.10m UAV':>11}{'Probe ECE':>11}{'Lift@10%':>11}")
    print("-" * 104)
    for idx, m in enumerate(rows, 1):
        uav = f"{m['uav_010_f1']:.4f}" if m.get("uav_010_f1") is not None else "  --  "
        lift = f"{m['lift10_probe']:.2f}x" if m.get("lift10_probe") is not None else "  -- "
        star = " *" if m.get("pareto") else ""
        bstr = f"{m['backbone']} (/{m['stride']})"
        print(
            f"{idx:<5}{(m['name'] + star):<20}{m['paradigm']:<7}{bstr:<16}"
            f"{m['us_f1']:>10.4f}{m['probe_f1']:>11.4f}{uav:>11}{m['probe_ece_cal']:>11.4f}{lift:>11}"
        )
    print("-" * 104)
    print("* Pareto-optimal across U.S. matched aerial (1.25 m) and zero-shot 8-country transfer (0.10-0.50 m).\n")


def run_smoke_test() -> None:
    """Verify 4D spatial mask pooling + LayerNorm linear head + L-BFGS temperature scaling end-to-end."""
    torch.manual_seed(2026)
    np.random.seed(2026)
    feat_map = torch.randn(64, 32, 32)  # Simulated [D=64, Hf=32, Wf=32] frozen scene lattice for 512x512 tile
    sample_poly = {
        "type": "Polygon",
        "coordinates": [[[180.0, 180.0], [236.0, 180.0], [236.0, 228.0], [180.0, 228.0], [180.0, 180.0]]],
    }
    z_4d = extract_claim_embedding_4d(feat_map, sample_poly, scene_hw=(512, 512), gsd_m=0.50, upsample_factor=4)
    assert z_4d.shape == (256,)

    probe = SpatialLinearProbe(in_dim=256, num_classes=4)
    val_z = torch.randn(120, 256)
    val_y = torch.randint(0, 4, (120,))
    w = inverse_class_weights(val_y.numpy(), 4)
    t_cal = probe.fit_temperature(val_z, val_y)
    probs = probe.predict_proba(val_z, calibrated=True).detach().numpy()
    ent = normalized_shannon_entropy(probs)
    ece = calibration_ece(val_y.numpy(), probs)
    triage = triage_lift_at_budget((val_y.numpy() == 1) | (val_y.numpy() == 2), probs[:, 1] + probs[:, 2], 0.10)
    print(
        f"[OK] OpenMapTrust spatial probe smoke test passed | 4D dim={z_4d.numel()} | "
        f"class_weights={np.round(w.numpy(), 2).tolist()} | T_cal={t_cal:.3f} | "
        f"ECE={ece:.4f} | mean_entropy={ent.mean():.3f} | Lift@10%={triage['lift']:.2f}x"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenMapTrust benchmark evaluation & leaderboard CLI.")
    parser.add_argument("--sort-by", default="probe_f1", choices=["us_f1", "probe_f1", "uav_010_f1", "probe_ece_cal", "err_auroc_probe"])
    parser.add_argument("--include-historical", action="store_true", help="Include 1st-gen SatMAE and ResNet-50 baselines.")
    parser.add_argument("--smoke-test", action="store_true", help="Run end-to-end 4D pooling and temperature-calibrated probe test.")
    args = parser.parse_args()
    print_leaderboard(include_historical=args.include_historical, sort_by=args.sort_by)
    if args.smoke_test:
        run_smoke_test()


if __name__ == "__main__":
    main()
