"""OpenMapTrust: Object-level verification of open vector map claims against EO imagery."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .pooling import (
    DEFAULT_GSD_M,
    RING_RADIUS_M,
    extract_claim_embedding_4d,
    rasterize_claim_and_ring,
)
from .probes import (
    LABEL_SPACES,
    SpatialLinearProbe,
    calibration_ece,
    normalized_shannon_entropy,
    triage_lift_at_budget,
)
from .registry import BACKBONE_REGISTRY, list_backbones, register_backbone

__version__ = "1.0.0"
__all__ = [
    "BACKBONE_REGISTRY",
    "DEFAULT_GSD_M",
    "LABEL_SPACES",
    "RING_RADIUS_M",
    "SpatialLinearProbe",
    "calibration_ece",
    "extract_claim_embedding_4d",
    "list_backbones",
    "normalized_shannon_entropy",
    "rasterize_claim_and_ring",
    "register_backbone",
    "triage_lift_at_budget",
]
