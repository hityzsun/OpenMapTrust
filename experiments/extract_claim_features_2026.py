#!/usr/bin/env python3
"""Unified frozen feature extractor for 2024-2026 vision & EO foundation models.

Maintains strict protocol parity with extract_claim_features_backbone.py and
extract_claim_features_satnorm.py:
  - Tile-wise dense spatial encoding stitched onto scene feature lattice
  - 4x mask oversampling + 12-m physical neighborhood ring
  - 4D claim feature vector: [target; ring; global; target - ring]
  - Compatible with Python 3.8+ (PyTorch 1.13+) and Python 3.11/3.12 (PyTorch 2.x)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import functional as TF

from extract_claim_features import claim_vector, load_manifest


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HALF_MEAN = (0.5, 0.5, 0.5)
HALF_STD = (0.5, 0.5, 0.5)
OPENAI_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
TERRAMIND_RGB_MEAN = (87.271 / 255.0, 80.931 / 255.0, 66.667 / 255.0)
TERRAMIND_RGB_STD = (58.767 / 255.0, 47.663 / 255.0, 42.631 / 255.0)
CLAY_NAIP_MEAN = (110.16 / 255.0, 115.41 / 255.0, 98.15 / 255.0)
CLAY_NAIP_STD = (47.23 / 255.0, 39.82 / 255.0, 35.43 / 255.0)


def safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def load_safetensors_or_pt(path: Path) -> Dict[str, torch.Tensor]:
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")
    obj = safe_torch_load(path)
    if isinstance(obj, dict):
        for k in ("model", "state_dict"):
            if k in obj and isinstance(obj[k], dict):
                return obj[k]
        return obj
    raise TypeError(f"Unsupported checkpoint type: {type(obj)}")


class BaseAdapter:
    model_id: str
    patch_size: int
    tile_size: int
    stride: int
    mean: Optional[Tuple[float, float, float]]
    std: Optional[Tuple[float, float, float]]
    amp_dtype: torch.dtype = torch.bfloat16

    def __init__(self, model: nn.Module, device: torch.device) -> None:
        model.to(device)
        model.eval()
        self.model = model
        self.device = device
        for p in self.model.parameters():
            p.requires_grad = False

    def tensor(self, image: Image.Image) -> torch.Tensor:
        val = TF.to_tensor(image.convert("RGB"))
        if self.mean is not None and self.std is not None:
            val = TF.normalize(val, self.mean, self.std)
        return val

    def encode_batch(self, batch: torch.Tensor, resolution: float) -> torch.Tensor:
        raise NotImplementedError


# 1. DINOv3-Web (LVD-1689M ViT-L/16, Meta 2025.08)
class TimmViTAdapter(BaseAdapter):
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        model_id: str,
        patch_size: int,
        tile_size: int,
        stride: int,
        mean: Tuple[float, float, float],
        std: Tuple[float, float, float],
    ) -> None:
        self.model_id = model_id
        self.patch_size = patch_size
        self.tile_size = tile_size
        self.stride = stride
        self.mean = mean
        self.std = std
        super().__init__(model, device)

    def encode_batch(self, batch: torch.Tensor, resolution: float) -> torch.Tensor:
        del resolution
        feats = self.model.forward_intermediates(
            batch, indices=[-1], norm=True, intermediates_only=True, output_fmt="NCHW"
        )
        return feats[-1]


# 2. Pure-PyTorch OpenAI/OpenCLIP ViT-L/14 for RemoteCLIP (TGRS 2024)
class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, quick_gelu: bool = False) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=False)
        self.ln_1 = nn.LayerNorm(d_model)
        act: nn.Module = QuickGELU() if quick_gelu else nn.GELU()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            act,
            nn.Linear(d_model * 4, d_model),
        )
        self.ln_2 = nn.LayerNorm(d_model)
        # Match OpenCLIP named submodules c_fc / c_proj
        self.mlp = nn.ModuleDict({
            "c_fc": nn.Linear(d_model, d_model * 4),
            "gelu": act,
            "c_proj": nn.Linear(d_model * 4, d_model),
        })

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ln1 = self.ln_1(x)
        attn_out, _ = self.attn(ln1, ln1, ln1, need_weights=False)
        x = x + attn_out
        ln2 = self.ln_2(x)
        mlp_out = self.mlp["c_proj"](self.mlp["gelu"](self.mlp["c_fc"](ln2)))
        x = x + mlp_out
        return x


class OpenClipViTL14Visual(nn.Module):
    def __init__(self, quick_gelu: bool = False) -> None:
        super().__init__()
        width = 1024
        layers = 24
        heads = 16
        patch_size = 14
        self.patch_size = patch_size
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.positional_embedding = nn.Parameter(torch.zeros(257, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.ModuleDict({
            "resblocks": nn.ModuleList([ResidualAttentionBlock(width, heads, quick_gelu=quick_gelu) for _ in range(layers)])
        })
        self.ln_post = nn.LayerNorm(width)

    def forward_spatial(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        gh, gw = h // self.patch_size, w // self.patch_size
        x = self.conv1(x)  # [B, C, gh, gw]
        x = x.reshape(b, x.shape[1], -1).permute(0, 2, 1)  # [B, L, C]
        cls = self.class_embedding.to(x.dtype).unsqueeze(0).unsqueeze(0).expand(b, 1, -1)
        x = torch.cat([cls, x], dim=1)

        pos_cls = self.positional_embedding[:1].to(x.dtype)
        pos_spatial = self.positional_embedding[1:].to(x.dtype)
        orig_g = int(math.sqrt(pos_spatial.shape[0]))
        if (orig_g, orig_g) != (gh, gw):
            pos_spatial = pos_spatial.reshape(1, orig_g, orig_g, -1).permute(0, 3, 1, 2)
            pos_spatial = F.interpolate(pos_spatial.float(), size=(gh, gw), mode="bicubic", align_corners=False).to(x.dtype)
            pos_spatial = pos_spatial.permute(0, 2, 3, 1).reshape(gh * gw, -1)
        pos = torch.cat([pos_cls, pos_spatial], dim=0).unsqueeze(0)
        x = self.ln_pre(x + pos)
        x = x.permute(1, 0, 2)  # [1+L, B, C]
        for blk in self.transformer["resblocks"]:
            x = blk(x)
        x = x.permute(1, 0, 2)  # [B, 1+L, C]
        spatial = self.ln_post(x[:, 1:, :])
        return spatial.permute(0, 2, 1).reshape(b, -1, gh, gw)


class RemoteClipAdapter(BaseAdapter):
    model_id = "remoteclip_vitl14"
    patch_size = 14
    tile_size = 518
    stride = 504
    mean = OPENAI_CLIP_MEAN
    std = OPENAI_CLIP_STD

    def encode_batch(self, batch: torch.Tensor, resolution: float) -> torch.Tensor:
        del resolution
        return self.model.forward_spatial(batch)


# 3. SAM 3 Perception Encoder ViT-32L/14 (Meta 2025.11)
class Sam3Adapter(BaseAdapter):
    model_id = "sam3_pe_vitl14"
    patch_size = 14
    tile_size = 1008  # Native SAM 3 1008x1008 (72x72 patches = 3x3 windows of 24, exact RoPE freqs_cis)
    stride = 980      # Divisible by 14
    mean = HALF_MEAN
    std = HALF_STD
    amp_dtype = torch.float32  # RoPE view_as_complex requires float32

    def encode_batch(self, batch: torch.Tensor, resolution: float) -> torch.Tensor:
        del resolution
        out = self.model(batch)
        feat = out[-1] if isinstance(out, (list, tuple)) else out
        return feat.float()


# 4. SkySense-HR Swin-v2-Huge 654M (CVPR 2024 / NMI 2025)
class SkySenseHrAdapter(BaseAdapter):
    model_id = "skysense_hr_swinv2h"
    patch_size = 32  # Stage 3 final pretrained representation (with pretrained norm3); pair with mask_oversample=8 -> 4px sub-grid
    tile_size = 512
    stride = 512
    mean = IMAGENET_MEAN
    std = IMAGENET_STD
    amp_dtype = torch.float16  # PyTorch 1.13+ / mmcv environment

    def encode_batch(self, batch: torch.Tensor, resolution: float) -> torch.Tensor:
        del resolution
        return self.model(batch)[0]


# 5. TerraMind 1.0 (IBM & ESA 2025)
class TerraMindAdapter(BaseAdapter):
    model_id = "terramind_v1_base"
    patch_size = 16
    tile_size = 512
    stride = 512
    mean = TERRAMIND_RGB_MEAN
    std = TERRAMIND_RGB_STD

    def encode_batch(self, batch: torch.Tensor, resolution: float) -> torch.Tensor:
        del resolution
        b, _, h, w = batch.shape
        gh, gw = h // self.patch_size, w // self.patch_size
        tokens = self.model({"RGB": batch})[-1]  # [B, L, D]
        if tokens.shape[1] == gh * gw + 1:
            tokens = tokens[:, 1:, :]
        return tokens.permute(0, 2, 1).reshape(b, -1, gh, gw)


# 6. DOFA ViT-L/16 (TUM 2024/2025)
class DofaAdapter(BaseAdapter):
    model_id = "dofa_vitl16"
    patch_size = 16
    tile_size = 512
    stride = 512
    mean = IMAGENET_MEAN
    std = IMAGENET_STD

    def encode_batch(self, batch: torch.Tensor, resolution: float) -> torch.Tensor:
        del resolution
        return self.model(batch, [0.66, 0.56, 0.48])[-1]


# 7. Copernicus-FM ViT-L/16 (TUM 2025.03)
class CopernicusFmAdapter(BaseAdapter):
    model_id = "copernicus_fm_vitl16"
    patch_size = 16
    tile_size = 512
    stride = 512
    mean = IMAGENET_MEAN
    std = IMAGENET_STD

    def encode_batch(self, batch: torch.Tensor, resolution: float) -> torch.Tensor:
        b = batch.shape[0]
        area_km2 = ((self.tile_size * float(resolution)) / 1000.0) ** 2
        nan = float("nan")
        meta = torch.tensor([[nan, nan, nan, area_km2]] * b, device=batch.device, dtype=torch.float32)
        outs = self.model.forward_features(
            batch,
            meta,
            None,
            [665.0, 560.0, 490.0],
            [30.0, 35.0, 65.0],
            None,
            "spectral",
            16,
        )
        return outs[-1]


# 8. Clay v1.5 ViT-L/8 (2024.11 / 2026 report, explicit GSD conditioning)
class ClayV15Adapter(BaseAdapter):
    model_id = "clay_v15_vitl8"
    patch_size = 8
    tile_size = 256  # 32x32 tokens per tile at patch_size=8 (matches native 256px pretraining)
    stride = 256
    mean = CLAY_NAIP_MEAN
    std = CLAY_NAIP_STD

    def encode_batch(self, batch: torch.Tensor, resolution: float) -> torch.Tensor:
        b, _, h, w = batch.shape
        gh, gw = h // self.patch_size, w // self.patch_size
        datacube = {
            "pixels": batch,
            "time": torch.zeros((b, 4), device=batch.device, dtype=batch.dtype),
            "latlon": torch.zeros((b, 4), device=batch.device, dtype=batch.dtype),
            "gsd": torch.tensor(float(resolution), device=batch.device, dtype=torch.float32),
            "waves": torch.tensor([0.65, 0.56, 0.48], device=batch.device, dtype=torch.float32),
        }
        patches = self.model(datacube)  # [B, L, 1024]
        return patches.permute(0, 2, 1).reshape(b, -1, gh, gw)


def interpolate_2d_pos_embed(pos_embed: torch.Tensor, new_grid: int) -> torch.Tensor:
    cls_pos = pos_embed[:, :1, :]
    spatial = pos_embed[:, 1:, :]
    old_grid = int(math.sqrt(spatial.shape[1]))
    if old_grid == new_grid:
        return pos_embed
    dim = spatial.shape[-1]
    spatial = spatial.reshape(1, old_grid, old_grid, dim).permute(0, 3, 1, 2).float()
    spatial = F.interpolate(spatial, size=(new_grid, new_grid), mode="bicubic", align_corners=False)
    spatial = spatial.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, dim)
    return torch.cat([cls_pos.float(), spatial], dim=1)


def build_2026_adapter(
    backbone: str, weights_dir: Path, device: torch.device
) -> Tuple[BaseAdapter, Dict[str, Any]]:
    if backbone == "dinov3_web_vitl16":
        import timm
        wpath = weights_dir / "dinov3_vitl16_lvd1689m_timm.safetensors"
        model = timm.create_model("vit_large_patch16_dinov3", pretrained=False, num_classes=0, dynamic_img_size=True)
        sd = load_safetensors_or_pt(wpath)
        msg = model.load_state_dict(sd, strict=True)
        return (
            TimmViTAdapter(model, device, "dinov3_web_vitl16", 16, 512, 512, IMAGENET_MEAN, IMAGENET_STD),
            {"weights": str(wpath), "missing": len(msg.missing_keys), "unexpected": len(msg.unexpected_keys)},
        )

    if backbone == "siglip2_vitl16":
        import timm
        wpath = weights_dir / "siglip2_vitl16_512_timm.safetensors"
        model = timm.create_model("vit_large_patch16_siglip_512", pretrained=False, num_classes=0)
        sd = load_safetensors_or_pt(wpath)
        # Filter out attention_pool head keys if num_classes=0 drops them, or load with strict=False after verifying trunk
        msg = model.load_state_dict(sd, strict=False)
        trunk_missing = [k for k in msg.missing_keys if not k.startswith(("attn_pool", "head"))]
        if trunk_missing:
            raise RuntimeError(f"SigLIP2 trunk missing keys: {trunk_missing[:10]}")
        return (
            TimmViTAdapter(model, device, "siglip2_vitl16", 16, 512, 512, HALF_MEAN, HALF_STD),
            {"weights": str(wpath), "missing": len(msg.missing_keys), "unexpected": len(msg.unexpected_keys)},
        )

    if backbone == "remoteclip_vitl14":
        wpath = weights_dir / "RemoteCLIP-ViT-L-14.pt"
        raw = safe_torch_load(wpath)
        # OpenCLIP checkpoint stores visual.* keys
        vis_sd = {}
        for k, v in raw.items():
            if k.startswith("visual."):
                nk = k[len("visual."):]
                if nk == "proj":
                    continue
                vis_sd[nk] = v
        # OpenAI CLIP ViT-L-14 uses QuickGELU by default in OpenAI weights (check open_clip convention: ViT-L-14 uses GELU or QuickGELU; weights shape is identical)
        model = OpenClipViTL14Visual(quick_gelu=False)
        msg = model.load_state_dict(vis_sd, strict=True)
        return (
            RemoteClipAdapter(model, device),
            {"weights": str(wpath), "matched_keys": len(vis_sd)},
        )

    if backbone == "sam3_pe_vitl14":
        sys.path.insert(0, str(weights_dir / "repos" / "sam3"))
        from sam3.model_builder import _create_vit_backbone
        wpath = weights_dir / "sam3.pt"
        raw = safe_torch_load(wpath)
        sdict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        prefix = "detector.backbone.vision_backbone.trunk."
        sub = {
            k[len(prefix):]: (v.float() if (not v.is_complex() and v.is_floating_point()) else v)
            for k, v in sdict.items()
            if k.startswith(prefix)
        }
        vit = _create_vit_backbone()
        vit.load_state_dict(sub, strict=True)
        # Ensure standard dtype-preserving MLP forward on both CPU and CUDA
        import types
        for mod in vit.modules():
            if hasattr(mod, "fc1") and hasattr(mod, "fc2") and hasattr(mod, "act"):
                def _mlp_fwd(self_m: nn.Module, x: torch.Tensor) -> torch.Tensor:
                    x = self_m.act(self_m.fc1(x))
                    x = self_m.drop1(x)
                    x = self_m.norm(x)
                    x = self_m.fc2(x)
                    x = self_m.drop2(x)
                    return x
                mod.forward = types.MethodType(_mlp_fwd, mod)
        return (
            Sam3Adapter(vit, device),
            {"weights": str(wpath), "matched_keys": len(sub)},
        )

    if backbone == "skysense_hr_swinv2h":
        sys.path.insert(0, str(weights_dir / "repos" / "SkySense"))
        from models.swin_transformer_v2 import SwinTransformerV2
        wpath = weights_dir / "skysense_model_backbone_hr.pth"
        raw = safe_torch_load(wpath)
        if any(k.startswith("backbone.") for k in raw.keys()):
            sub = {k.replace("backbone.", ""): v for k, v in raw.items() if k.startswith("backbone.")}
        else:
            sub = {k: v for k, v in raw.items() if k != "mask_token"}
        model = SwinTransformerV2(out_indices=(3,))
        # Drop mismatched static window buffer shapes when tile size differs from pretrain window buffer
        msd = model.state_dict()
        filtered = {}
        for k, v in sub.items():
            if k in msd and msd[k].shape == v.shape:
                filtered[k] = v
            elif "relative_coords_table" in k or "relative_position_index" in k:
                continue
        msg = model.load_state_dict(filtered, strict=False)
        non_buffer_missing = [
            k for k in msg.missing_keys
            if "relative_coords_table" not in k and "relative_position_index" not in k
        ]
        if non_buffer_missing:
            raise RuntimeError(f"SkySense unexpected missing learned keys: {non_buffer_missing[:10]}")
        return (
            SkySenseHrAdapter(model, device),
            {"weights": str(wpath), "matched_keys": len(filtered)},
        )

    if backbone == "terramind_v1_base":
        os.environ["HF_HUB_OFFLINE"] = "1"
        from terratorch.registry import BACKBONE_REGISTRY
        wpath = weights_dir / "TerraMind_v1_base.pt"
        model = BACKBONE_REGISTRY.build(
            "terramind_v1_base", pretrained=True, ckpt_path=str(wpath), modalities=["RGB"]
        )
        return (
            TerraMindAdapter(model, device),
            {"weights": str(wpath)},
        )

    if backbone == "dofa_vitl16":
        dofa_repo = weights_dir / "repos" / "DOFA"
        sys.path.insert(0, str(dofa_repo))
        from downstream_tasks.geobench_segmentation.model import vit_large_patch16
        wpath = weights_dir / "DOFA_ViT_large_e100.pth"
        model = vit_large_patch16(img_size=512, drop_path_rate=0.0)
        model.out_indices = [23]
        # Add final norm layer if present in checkpoint
        sd = load_safetensors_or_pt(wpath)
        if "norm.weight" in sd:
            model.norm = nn.LayerNorm(1024, eps=1e-6)
        sd["pos_embed"] = interpolate_2d_pos_embed(sd["pos_embed"], 512 // 16)
        msg = model.load_state_dict(sd, strict=False)
        real_missing = [k for k in msg.missing_keys if not k.startswith(("head", "fc_norm"))]
        if real_missing:
            raise RuntimeError(f"DOFA missing keys: {real_missing[:10]}")
        # Patch forward to apply model.norm before reshaping final block if model.norm exists
        if hasattr(model, "norm"):
            orig_blocks = model.blocks
            def _forward_normed(x: torch.Tensor, wave_list: List[float]) -> List[torch.Tensor]:
                wavelengths = torch.tensor(wave_list, device=x.device).float()
                x, _ = model.patch_embed(x, wavelengths)
                hw = x.shape[1]
                g = int(math.sqrt(hw))
                x = x + model.pos_embed[:, 1:, :]
                cls_token = model.cls_token + model.pos_embed[:, :1, :]
                x = torch.cat((cls_token.expand(x.shape[0], -1, -1), x), dim=1)
                for blk in orig_blocks:
                    x = blk(x)
                x = model.norm(x)
                out = x[:, 1:].reshape(x.shape[0], g, g, -1).permute(0, 3, 1, 2).contiguous()
                return [out]
            model.forward = _forward_normed  # type: ignore
        return (
            DofaAdapter(model, device),
            {"weights": str(wpath), "missing": len(msg.missing_keys)},
        )

    if backbone == "copernicus_fm_vitl16":
        cfm_src = weights_dir / "repos" / "Copernicus-FM" / "Copernicus-Bench" / "src"
        cfm_root = cfm_src / "foundation_models"
        sys.path.insert(0, str(cfm_src))
        sys.path.insert(0, str(cfm_root))
        from CopernicusFM.models_dwv_seg import vit_large_patch16 as cfm_vit_large
        wpath = weights_dir / "CopernicusFM_ViT_large_varlang_e100.pth"
        model = cfm_vit_large()
        model.out_indices = [23]
        sd = load_safetensors_or_pt(wpath)
        if "norm.weight" in sd and not hasattr(model, "norm"):
            model.norm = nn.LayerNorm(1024, eps=1e-6)
        msg = model.load_state_dict(sd, strict=False)
        real_missing = [k for k in msg.missing_keys if not k.startswith(("head", "fc_norm"))]
        if real_missing:
            raise RuntimeError(f"Copernicus-FM missing keys: {real_missing[:10]}")
        return (
            CopernicusFmAdapter(model, device),
            {"weights": str(wpath), "missing": len(msg.missing_keys)},
        )

    if backbone == "clay_v15_vitl8":
        clay_repo = weights_dir / "repos" / "Clay-model"
        sys.path.insert(0, str(clay_repo))
        from claymodel.finetune.segment.factory import SegmentEncoder
        wpath = weights_dir / "clay-v1.5.ckpt"
        model = SegmentEncoder(
            mask_ratio=0.0,
            patch_size=8,
            shuffle=False,
            dim=1024,
            depth=24,
            heads=16,
            dim_head=64,
            mlp_ratio=4.0,
            ckpt_path=None,
        )
        raw = safe_torch_load(wpath)
        state_dict = raw["state_dict"]
        sub = {
            k[len("model.encoder."):]: v
            for k, v in state_dict.items()
            if k.startswith("model.encoder.")
        }
        msg = model.load_state_dict(sub, strict=True)
        return (
            ClayV15Adapter(model, device),
            {"weights": str(wpath), "matched_keys": len(sub)},
        )

    raise ValueError(f"Unsupported backbone: {backbone}")


def tile_positions(length: int, tile: int, stride: int) -> List[int]:
    if length <= tile:
        return [0]
    result = list(range(0, max(1, length - tile + 1), stride))
    last = length - tile
    # Ensure last position is aligned to patch grid when possible, or use stride grid + edge padding
    if result[-1] != last:
        result.append(last)
    return result


def aligned_positions(length: int, tile: int, stride: int) -> List[int]:
    if length <= tile:
        return [0]
    return list(range(0, length, stride))


def effective_resolution(scene_rows: List[Dict[str, Any]], image: Image.Image) -> float:
    value = scene_rows[0].get("resolution_meter_per_pixel")
    if value and float(value) > 0:
        return float(value)
    return 0.5 if max(image.size) > 512 else 1.25


def encode_scene(
    adapter: BaseAdapter,
    image: Image.Image,
    resolution: float,
    batch_size: int,
) -> torch.Tensor:
    width, height = image.size
    patch = adapter.patch_size
    tile = adapter.tile_size
    stride = adapter.stride
    xs = aligned_positions(width, tile, stride)
    ys = aligned_positions(height, tile, stride)
    feature_height = math.ceil(height / patch)
    feature_width = math.ceil(width / patch)
    accumulator: Optional[torch.Tensor] = None
    weights = torch.zeros((1, feature_height, feature_width), dtype=torch.float32)
    pending: List[torch.Tensor] = []
    locations: List[Tuple[int, int, int, int]] = []

    use_cuda_amp = adapter.device.type == "cuda"
    use_cpu_bf16 = (
        adapter.device.type == "cpu"
        and adapter.amp_dtype == torch.bfloat16
        and int(torch.__version__.split(".")[0]) >= 2
    )

    def flush() -> None:
        nonlocal accumulator, pending, locations
        if not pending:
            return
        batch = torch.stack(pending).to(adapter.device, non_blocking=True)
        with torch.no_grad():
            if use_cuda_amp:
                with torch.cuda.amp.autocast(dtype=adapter.amp_dtype):
                    output = adapter.encode_batch(batch, resolution).float().cpu()
            elif use_cpu_bf16:
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    output = adapter.encode_batch(batch, resolution).float().cpu()
            else:
                output = adapter.encode_batch(batch, resolution).float().cpu()
        if accumulator is None:
            accumulator = torch.zeros(
                (output.shape[1], feature_height, feature_width), dtype=torch.float32
            )
        for feature, (x, y, actual_width, actual_height) in zip(output, locations):
            feature = feature[:, : math.ceil(actual_height / patch), : math.ceil(actual_width / patch)]
            fx = x // patch
            fy = y // patch
            fh, fw = feature.shape[-2:]
            accumulator[:, fy : fy + fh, fx : fx + fw] += feature
            weights[:, fy : fy + fh, fx : fx + fw] += 1
        pending = []
        locations = []

    for y in ys:
        for x in xs:
            crop = image.crop((x, y, min(width, x + tile), min(height, y + tile)))
            actual_width, actual_height = crop.size
            if crop.size != (tile, tile):
                padded = Image.new("RGB", (tile, tile))
                padded.paste(crop, (0, 0))
                crop = padded
            pending.append(adapter.tensor(crop))
            locations.append((x, y, actual_width, actual_height))
            if len(pending) >= batch_size:
                flush()
    flush()
    if accumulator is None or torch.any(weights == 0):
        raise RuntimeError("Incomplete scene feature grid")
    return accumulator / weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--backbone",
        choices=(
            "dinov3_web_vitl16",
            "siglip2_vitl16",
            "remoteclip_vitl14",
            "sam3_pe_vitl14",
            "skysense_hr_swinv2h",
            "terramind_v1_base",
            "dofa_vitl16",
            "copernicus_fm_vitl16",
            "clay_v15_vitl8",
        ),
        required=True,
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=Path("./pretrained_models"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tile-batch-size", type=int, default=8)
    parser.add_argument("--mask-oversample", type=int, default=4)
    parser.add_argument("--ring-meter", type=float, default=12.0)
    parser.add_argument("--limit-scenes", type=int)
    parser.add_argument("--scene-start-index", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scene[row["scene_id"]].append(row)
    scene_items = sorted(by_scene.items())
    if args.shard_index is not None and args.num_shards is not None:
        scene_items = scene_items[args.shard_index :: args.num_shards]
    else:
        scene_items = scene_items[args.scene_start_index :]
        if args.limit_scenes is not None:
            scene_items = scene_items[: args.limit_scenes]

    device = torch.device(args.device)
    adapter, load_report = build_2026_adapter(args.backbone, args.weights_dir, device)
    print(json.dumps({"status": "MODEL_READY", "backbone": args.backbone, "device": str(device), **load_report}), flush=True)
    args.output_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    processed = 0
    for index, (scene_id, scene_rows) in enumerate(scene_items, start=1):
        output_path = args.output_root / f"{scene_id}.pt"
        if output_path.is_file() and not args.overwrite:
            continue
        image_path = Path(scene_rows[0]["image_path"])
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        resolution = effective_resolution(scene_rows, image)
        scene_feature = encode_scene(adapter, image, resolution, args.tile_batch_size)
        claims = []
        for row in scene_rows:
            vector, diagnostics = claim_vector(
                scene_feature, row, image.size, args.mask_oversample, args.ring_meter
            )
            claims.append(
                {
                    "task_id": row["task_id"],
                    "scene_id": scene_id,
                    "family": row["family"],
                    "label_name": row["label_name"],
                    "label_index": row["label_index"],
                    "split": row["split"],
                    "corpus_partition": row["corpus_partition"],
                    "country_or_area": row["country_or_area"],
                    "city": row["city"],
                    "annotation_certainty": row["annotation_certainty"],
                    "feature": vector,
                    **diagnostics,
                }
            )
        artifact = {
            "format_version": f"openmaptrust-{adapter.model_id}-maskpool-v1",
            "backbone": adapter.model_id,
            "scene_id": scene_id,
            "image_path": str(image_path),
            "image_size": list(image.size),
            "spatial_feature_shape": list(scene_feature.shape),
            "tile_size": adapter.tile_size,
            "stride": adapter.stride,
            "patch_size": adapter.patch_size,
            "resolution_meter_per_pixel": resolution,
            "ring_meter": args.ring_meter,
            "claims": claims,
        }
        temporary = output_path.with_suffix(".pt.tmp")
        torch.save(artifact, str(temporary))
        temporary.replace(output_path)
        processed += 1
        if processed == 1 or processed % 100 == 0 or index == len(scene_items):
            print(
                json.dumps(
                    {
                        "status": "PASS",
                        "backbone": adapter.model_id,
                        "scene": f"{index}/{len(scene_items)}",
                        "processed": processed,
                        "scene_id": scene_id,
                        "feature_shape": list(scene_feature.shape),
                        "claim_dim": int(claims[0]["feature"].numel()) if claims else 0,
                        "elapsed_second": round(time.time() - started, 2),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "backbone": adapter.model_id,
                "selected_scene_count": len(scene_items),
                "processed_scene_count": processed,
                "elapsed_second": round(time.time() - started, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
