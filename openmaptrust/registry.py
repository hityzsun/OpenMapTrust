"""20-line plug-in registry for benchmarking custom vision & EO foundation models on OpenMapTrust."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import torch

BACKBONE_REGISTRY: Dict[str, "BackboneSpec"] = {}


@dataclass
class BackboneSpec:
    name: str
    paradigm: str
    stride: int
    embed_dim: int
    window_px: int
    upsample_factor: int
    builder: Callable[[torch.device], Callable[[torch.Tensor, float], torch.Tensor]]


def register_backbone(
    name: str,
    *,
    paradigm: str = "Custom",
    stride: int = 16,
    embed_dim: int = 1024,
    window_px: int = 512,
    upsample_factor: int = 4,
):
    """Decorator to register any frozen encoder returning [B, D, Hf, Wf] spatial tokens.

    Example
    -------
    >>> @register_backbone("my_eo_vit", paradigm="G1", stride=16, embed_dim=1024)
    ... def build_my_eo_vit(device):
    ...     model = load_my_pretrained_vit().to(device).eval()
    ...     return lambda rgb_batch, gsd_m: model.forward_spatial_features(rgb_batch)
    """
    def decorator(fn: Callable[[torch.device], Callable[[torch.Tensor, float], torch.Tensor]]):
        BACKBONE_REGISTRY[name] = BackboneSpec(
            name=name,
            paradigm=paradigm,
            stride=stride,
            embed_dim=embed_dim,
            window_px=window_px,
            upsample_factor=upsample_factor,
            builder=fn,
        )
        return fn
    return decorator


def list_backbones() -> List[Tuple[str, str, int, int]]:
    return [(k, v.paradigm, v.stride, v.embed_dim) for k, v in sorted(BACKBONE_REGISTRY.items())]
