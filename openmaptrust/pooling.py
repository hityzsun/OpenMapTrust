"""Parameter-free spatial mask pooling in native scene coordinates (Eq. 2 of the paper).

Pools four regional vectors over an upsampled dense scene feature map:
  1. z_tgt: interior footprint / minimal-stroke polyline or junction node mask
  2. z_ring: exterior 12-meter Euclidean neighborhood ring mask
  3. z_glb: complete-scene global context vector (also serves as unlocalized control)
  4. z_tgt - z_ring: explicit figure-ground boundary contrast vector
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from shapely.geometry import shape

RING_RADIUS_M: float = 12.0
DEFAULT_GSD_M: float = 0.50


def _draw_geometry(draw: ImageDraw.ImageDraw, geom_dict: Dict[str, Any], scale: float, line_width: int) -> None:
    gtype = geom_dict.get("type")
    coords = geom_dict.get("coordinates")
    if gtype == "Polygon":
        rings = [coords]
    elif gtype == "MultiPolygon":
        rings = coords or []
    else:
        rings = []

    for poly in rings:
        if not poly:
            continue
        ext = [(float(x) * scale, float(y) * scale) for x, y in poly[0]]
        if len(ext) >= 3:
            draw.polygon(ext, fill=1)
        for hole in poly[1:]:
            h_pts = [(float(x) * scale, float(y) * scale) for x, y in hole]
            if len(h_pts) >= 3:
                draw.polygon(h_pts, fill=0)

    if gtype == "LineString":
        pts = [(float(x) * scale, float(y) * scale) for x, y in coords]
        if len(pts) >= 2:
            draw.line(pts, fill=1, width=max(1, line_width))
    elif gtype == "MultiLineString":
        for seg in coords or []:
            pts = [(float(x) * scale, float(y) * scale) for x, y in seg]
            if len(pts) >= 2:
                draw.line(pts, fill=1, width=max(1, line_width))
    elif gtype == "Point":
        cx, cy = float(coords[0]) * scale, float(coords[1]) * scale
        r = max(1.5, line_width * 0.75)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=1)


def rasterize_claim_and_ring(
    geometry_px: Dict[str, Any],
    scene_hw: Tuple[int, int],
    lattice_hw: Tuple[int, int],
    gsd_m: Optional[float] = None,
    ring_meters: float = RING_RADIUS_M,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterize interior target mask M_tgt and exterior 12-m Euclidean ring M_ring onto lattice_hw."""
    sh, sw = scene_hw
    lh, lw = lattice_hw
    sx = lw / float(sw)
    sy = lh / float(sh)
    scale = 0.5 * (sx + sy)
    eff_gsd = float(gsd_m) if (gsd_m is not None and gsd_m > 0) else DEFAULT_GSD_M

    stroke_lat = max(2, int(round(2.0 * scale)))
    tgt_img = Image.new("L", (lw, lh), 0)
    _draw_geometry(ImageDraw.Draw(tgt_img), geometry_px, scale, stroke_lat)
    m_tgt = np.asarray(tgt_img, dtype=np.float32)

    # Guarantee non-empty interior mask even for sub-pixel geometries
    if m_tgt.sum() == 0:
        g = shape(geometry_px)
        c = g.centroid
        cx = int(np.clip(round(c.x * sx), 0, lw - 1))
        cy = int(np.clip(round(c.y * sy), 0, lh - 1))
        m_tgt[cy, cx] = 1.0

    # Exterior 12-meter Euclidean buffer converted to scene pixels then rasterized on lattice
    ring_scene_px = ring_meters / eff_gsd
    g_buffered = shape(geometry_px).buffer(ring_scene_px, resolution=24)
    buf_img = Image.new("L", (lw, lh), 0)
    _draw_geometry(ImageDraw.Draw(buf_img), g_buffered.__geo_interface__, scale, stroke_lat)
    m_buf = np.asarray(buf_img, dtype=np.float32)
    m_ring = np.clip(m_buf - m_tgt, 0.0, 1.0)
    return m_tgt, m_ring


def extract_claim_embedding_4d(
    scene_feature_map: torch.Tensor,
    geometry_px: Dict[str, Any],
    scene_hw: Tuple[int, int],
    gsd_m: Optional[float] = None,
    ring_meters: float = RING_RADIUS_M,
    upsample_factor: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Pool [z_tgt; z_ring; z_glb; z_tgt - z_ring] in R^{4D} from scene feature map [D, Hf, Wf]."""
    if scene_feature_map.ndim != 3:
        raise ValueError(f"Expected [D, Hf, Wf] scene feature map, got {tuple(scene_feature_map.shape)}")
    d_dim, hf, wf = scene_feature_map.shape
    lh, lw = hf * upsample_factor, wf * upsample_factor

    f_up = F.interpolate(
        scene_feature_map.unsqueeze(0).float(),
        size=(lh, lw),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)  # [D, lh, lw]

    m_tgt_np, m_ring_np = rasterize_claim_and_ring(
        geometry_px, scene_hw, (lh, lw), gsd_m=gsd_m, ring_meters=ring_meters
    )
    m_tgt = torch.from_numpy(m_tgt_np).to(f_up.device)
    m_ring = torch.from_numpy(m_ring_np).to(f_up.device)

    z_tgt = (f_up * m_tgt).sum(dim=(1, 2)) / (m_tgt.sum() + eps)
    z_ring = (f_up * m_ring).sum(dim=(1, 2)) / (m_ring.sum() + eps)
    z_glb = f_up.mean(dim=(1, 2))
    z_diff = z_tgt - z_ring
    out = torch.cat([z_tgt, z_ring, z_glb, z_diff], dim=0)
    assert out.shape == (4 * d_dim,)
    return out
