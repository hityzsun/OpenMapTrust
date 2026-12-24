"""Standardized parameter-free LayerNorm linear probe, temperature scaling, and HITL metrics."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LABEL_SPACES: Dict[str, List[str]] = {
    "OSM_EXISTING": ["SUPPORTED", "GEOMETRY_ANOMALY", "NOT_SUPPORTED", "UNVERIFIABLE"],
    "MODEL_WITHOUT_OSM": ["MISSING", "NOT_MISSING", "UNVERIFIABLE"],
    "ROAD_SEGMENT": ["ROAD_SUPPORTED", "ROAD_GEOMETRY_ANOMALY", "ROAD_NOT_SUPPORTED", "UNVERIFIABLE"],
    "ROAD_INTERSECTION": ["TOPOLOGY_SUPPORTED", "TOPOLOGY_ANOMALY", "TOPOLOGY_NOT_SUPPORTED", "UNVERIFIABLE"],
}

DEFECT_INDICES: Dict[str, Tuple[int, ...]] = {
    "OSM_EXISTING": (1, 2),
    "MODEL_WITHOUT_OSM": (0,),
    "ROAD_SEGMENT": (1, 2),
    "ROAD_INTERSECTION": (1, 2),
}


class SpatialLinearProbe(nn.Module):
    """Parameter-free LayerNorm + linear head + scalar validation temperature T_tau (Eq. 3)."""

    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, elementwise_affine=False)
        self.head = nn.Linear(in_dim, num_classes)
        self.register_buffer("temperature", torch.ones(1, dtype=torch.float32))

    def forward_logits(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(z))

    def predict_proba(self, z: torch.Tensor, calibrated: bool = True) -> torch.Tensor:
        logits = self.forward_logits(z)
        if calibrated:
            logits = logits / self.temperature.clamp(min=1e-3)
        return F.softmax(logits, dim=-1)

    def fit_temperature(self, val_z: torch.Tensor, val_y: torch.Tensor, max_iter: int = 50) -> float:
        """Fit single scalar temperature T_tau via L-BFGS strictly on validation logits."""
        self.eval()
        with torch.no_grad():
            logits = self.forward_logits(val_z).detach()
        log_t = nn.Parameter(torch.zeros(1, device=logits.device))
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

        def closure() -> torch.Tensor:
            opt.zero_grad()
            t = torch.exp(log_t).clamp(0.05, 20.0)
            loss = F.cross_entropy(logits / t, val_y)
            loss.backward()
            return loss

        opt.step(closure)
        t_val = float(torch.exp(log_t.detach()).clamp(0.05, 20.0).item())
        self.temperature.fill_(t_val)
        return t_val


def inverse_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    total = float(len(labels))
    weights = total / (num_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def normalized_shannon_entropy(probs: np.ndarray) -> np.ndarray:
    """Normalized Shannon entropy in [0, 1] across K_tau verdict classes (Eq. 4)."""
    k = probs.shape[-1]
    clipped = np.clip(probs, 1e-12, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=-1) / math.log(k)


def calibration_ece(labels: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    preds = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    acc = (preds == labels).astype(np.float64)
    ece = 0.0
    for b0 in np.linspace(0.0, 1.0, n_bins, endpoint=False):
        b1 = b0 + 1.0 / n_bins
        m = (conf > b0) & (conf <= b1)
        if np.any(m):
            ece += float(m.mean() * abs(acc[m].mean() - conf[m].mean()))
    return ece


def triage_lift_at_budget(is_defect: np.ndarray, defect_score: np.ndarray, budget_alpha: float = 0.10) -> Dict[str, float]:
    """Compute Recall(alpha), Precision(alpha), and Lift(alpha) at review fraction alpha (Eq. 5)."""
    n = len(is_defect)
    k = max(1, int(round(budget_alpha * n)))
    order = np.argsort(-defect_score)[:k]
    base_rate = float(np.mean(is_defect))
    precision = float(np.mean(is_defect[order]))
    recall = float(np.sum(is_defect[order]) / max(1, np.sum(is_defect)))
    lift = precision / max(base_rate, 1e-12)
    return {"budget": budget_alpha, "precision": precision, "recall": recall, "lift": lift, "base_rate": base_rate}
