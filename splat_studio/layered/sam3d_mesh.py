"""Pure-PyTorch SLatMeshDecoder and sparse FlexiCubes mesh extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import nn

from splat_studio.layered.moge3 import build_neighbor_cache
from splat_studio.layered.sam3d_models import (
    AbsolutePositionEmbedder,
    GsDecoderConfig,
    LayerNorm32,
    SpconvSubmanifoldConv3d,
    _partition_windows,
    _SwinSparseBlock,
)
from splat_studio.layered.sam3d_sparse import SparseTensor, _pack_coords_3d

_CORNER_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (1, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
)
_CUBE_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
_OUT_CHUNK_SIZE = 131_072
# Per-axis dual-quad incident cell offsets (du0, du1, du2, du3) for edges
# along X (+0), Y (+1), and Z (+2) sharing edge (v0 -> v1).
_DUAL_AXIS_SPECS: tuple[
    tuple[tuple[int, int, int], tuple[tuple[int, int, int], ...]], ...
] = (
    (
        (1, 0, 0),
        ((0, -1, -1), (0, 0, -1), (0, 0, 0), (0, -1, 0)),
    ),
    (
        (0, 1, 0),
        ((-1, 0, -1), (-1, 0, 0), (0, 0, 0), (0, 0, -1)),
    ),
    (
        (0, 0, 1),
        ((-1, -1, 0), (0, -1, 0), (0, 0, 0), (-1, 0, 0)),
    ),
)


@dataclass(frozen=True)
class Mesh3D:
    """Triangle mesh in canonical or camera-space coordinates.

    Attributes:
        vertices: Float32 vertex coordinates of shape ``(V, 3)``.
        faces: Int32 triangle indices of shape ``(F, 3)``.
        vertex_colors: Optional uint8 sRGB vertex colors of shape ``(V, 3)``.
        uvs: Optional float32 UV coordinates of shape ``(V, 2)`` in ``[0, 1]``
            using OpenGL bottom-left origin (``v = 1.0`` maps to image row 0,
            matching ``trimesh.visual.TextureVisuals`` directly).
        vertex_normals: Optional float32 unit normals of shape ``(V, 3)``.
        albedo_png: Optional uint8 sRGB texture image of shape ``(H, W, 3)``.
    """

    vertices: npt.NDArray[np.float32]
    faces: npt.NDArray[np.int32]
    vertex_colors: npt.NDArray[np.uint8] | None = None
    uvs: npt.NDArray[np.float32] | None = None
    vertex_normals: npt.NDArray[np.float32] | None = None
    albedo_png: npt.NDArray[np.uint8] | None = None


@dataclass(frozen=True)
class MeshDecoderConfig:
    """Configuration parsed from ``slat_decoder_mesh.yaml``."""

    resolution: int = 64
    model_channels: int = 768
    latent_channels: int = 8
    num_blocks: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    window_size: int = 8
    use_color: bool = True


def _subdivide_coords(
    coords: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Subdivide ``(M, 4)`` coords 2x along XYZ returning coords and parent."""
    device = coords.device
    offsets = torch.tensor(_CORNER_OFFSETS, dtype=torch.int32, device=device)
    n_vox = int(coords.shape[0])
    scaled = coords.clone()
    scaled[:, 1:] = scaled[:, 1:] * 2
    batch_col = scaled[:, :1].unsqueeze(1).expand(n_vox, 8, 1)
    xyz_sub = scaled[:, 1:].unsqueeze(1) + offsets.unsqueeze(0)
    coords_sub = torch.cat((batch_col, xyz_sub), dim=-1).reshape(-1, 4)
    parent = (
        torch.arange(n_vox, device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand(n_vox, 8)
        .reshape(-1)
    )
    return coords_sub, parent


class SparseSubdivisionBlock3d(nn.Module):
    """2x sparse voxel subdivision residual block matching spconv checkpoints."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Initialize pre-norm, 3x3x3 submanifold convs, and 1x1x1 skip."""
        super().__init__()
        self.act_layers = nn.Sequential(
            LayerNorm32(in_channels, eps=1e-6),
            nn.SiLU(),
        )
        self.out_layers = nn.Sequential(
            SpconvSubmanifoldConv3d(in_channels, out_channels, kernel_size=3),
            LayerNorm32(out_channels, eps=1e-6),
            nn.SiLU(),
            SpconvSubmanifoldConv3d(out_channels, out_channels, kernel_size=3),
        )
        self.skip_connection = SpconvSubmanifoldConv3d(
            in_channels, out_channels, kernel_size=1
        )

    def _apply_skip(self, feats: torch.Tensor) -> torch.Tensor:
        conv = self.skip_connection.conv
        weight = conv.weight.reshape(conv.weight.shape[0], -1)
        return F.linear(
            feats, weight.to(feats.dtype), conv.bias.to(feats.dtype)
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        """Upsample active voxels 2x per axis and apply residual 3D convs."""
        h_act = self.act_layers(x.feats)
        skip_base = self._apply_skip(x.feats)
        coords_sub, parent = _subdivide_coords(x.coords)
        sub_shape = (
            x.spatial_shape[0] * 2,
            x.spatial_shape[1] * 2,
            x.spatial_shape[2] * 2,
        )
        feats_sub = h_act[parent]
        skip_sub = skip_base[parent]
        del h_act, skip_base
        grid_shape = torch.Size([x.batch_size, *sub_shape, feats_sub.shape[-1]])
        cache = build_neighbor_cache(coords_sub, grid_shape)
        sp = SparseTensor(
            feats=feats_sub,
            coords=coords_sub,
            spatial_shape=sub_shape,
            neighbor_cache=cache,
        )
        sp = self.out_layers[0](sp)
        sp = sp.replace(self.out_layers[2](self.out_layers[1](sp.feats)))
        sp = self.out_layers[3](sp)
        out = SparseTensor(
            feats=sp.feats + skip_sub,
            coords=coords_sub,
            spatial_shape=sub_shape,
            neighbor_cache=None,
        )
        del cache, skip_sub
        return out


@dataclass(frozen=True)
class _CornerGrid:
    """Unique shared ``(res+1)^3`` corner attributes aggregated from cells."""

    keys: torch.Tensor
    sdf: torch.Tensor
    deform: torch.Tensor
    color: torch.Tensor


def _scatter_corner_attributes(
    feats: torch.Tensor,
    coords: torch.Tensor,
    res: int,
) -> _CornerGrid:
    """Average corner SDF, deform, and RGB across adjacent active cells."""
    device = coords.device
    v_res = res + 1
    offsets = torch.tensor(_CORNER_OFFSETS, dtype=torch.int32, device=device)
    xyz_c = (coords[:, 1:].unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1, 3)
    batch_c = torch.zeros((xyz_c.shape[0], 1), dtype=torch.int32, device=device)
    keys = _pack_coords_3d(torch.cat((batch_c, xyz_c), dim=1), (v_res,) * 3)
    uniq_keys, inv = torch.unique(keys, sorted=True, return_inverse=True)
    n_verts = int(uniq_keys.shape[0])
    counts = torch.zeros((n_verts,), dtype=torch.float32, device=device)
    counts.index_add_(0, inv, torch.ones_like(inv, dtype=torch.float32))
    inv_cnt = (1.0 / counts.clamp(min=1.0)).unsqueeze(1)

    sdf_raw = feats[:, 0:8].reshape(-1, 1)
    deform_raw = feats[:, 8:32].reshape(-1, 3)
    color_raw = feats[:, 53:101].reshape(-1, 8, 6)[..., :3].reshape(-1, 3)

    sdf = torch.zeros((n_verts, 1), dtype=torch.float32, device=device)
    deform = torch.zeros((n_verts, 3), dtype=torch.float32, device=device)
    color = torch.zeros((n_verts, 3), dtype=torch.float32, device=device)
    sdf.index_add_(0, inv, sdf_raw)
    deform.index_add_(0, inv, deform_raw)
    color.index_add_(0, inv, color_raw)
    sdf_avg = (sdf * inv_cnt).squeeze(1)
    # Close narrow-band exterior corners (counts < 8) so no quads are dropped.
    sdf_closed = torch.where(counts < 8.0, sdf_avg.clamp(min=1e-3), sdf_avg)
    return _CornerGrid(
        keys=uniq_keys,
        sdf=sdf_closed,
        deform=deform * inv_cnt,
        color=color * inv_cnt,
    )


def _lookup_sorted_keys(
    query: torch.Tensor, sorted_keys: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.searchsorted(sorted_keys, query)
    valid = idx < sorted_keys.shape[0]
    safe = idx.clamp(max=max(0, int(sorted_keys.shape[0]) - 1))
    found = valid & (sorted_keys[safe] == query)
    return safe, found


def _compute_dual_vertices(
    grid: _CornerGrid,
    coords: torch.Tensor,
    res: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute dual vertex positions & colors for SDF sign-crossing cells."""
    device = coords.device
    v_res = res + 1
    offsets = torch.tensor(_CORNER_OFFSETS, dtype=torch.int32, device=device)
    n_cells = int(coords.shape[0])
    xyz_c = (coords[:, 1:].unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1, 3)
    b_zero = torch.zeros((xyz_c.shape[0], 1), dtype=torch.int32, device=device)
    c_keys = _pack_coords_3d(torch.cat((b_zero, xyz_c), dim=1), (v_res,) * 3)
    v_idx, _ = _lookup_sorted_keys(c_keys, grid.keys)
    v_idx = v_idx.reshape(n_cells, 8)
    cell_sdf = grid.sdf[v_idx]
    crossing = (cell_sdf.min(dim=1).values < 0.0) & (
        cell_sdf.max(dim=1).values >= 0.0
    )
    active_ids = torch.nonzero(crossing, as_tuple=False).squeeze(1)
    if active_ids.numel() == 0:
        empty_f = torch.zeros((0, 3), dtype=torch.float32, device=device)
        return (
            empty_f,
            empty_f,
            torch.zeros((0,), dtype=torch.int64, device=device),
            torch.zeros((0,), dtype=torch.int32, device=device),
        )
    a_vidx = v_idx[active_ids]
    a_sdf = grid.sdf[a_vidx]
    a_xyz = coords[active_ids, 1:].float().unsqueeze(1) + offsets.float()
    a_pos = (a_xyz + 0.5 * torch.tanh(grid.deform[a_vidx])) / float(res) - 0.5
    a_col = grid.color[a_vidx]
    pos_acc = torch.zeros(
        (active_ids.shape[0], 3), dtype=torch.float32, device=device
    )
    col_acc = torch.zeros_like(pos_acc)
    w_acc = torch.zeros(
        (active_ids.shape[0], 1), dtype=torch.float32, device=device
    )
    for c0, c1 in _CUBE_EDGES:
        s0, s1 = a_sdf[:, c0], a_sdf[:, c1]
        hit = ((s0 < 0.0) != (s1 < 0.0)).float().unsqueeze(1)
        t = (s0 / (s0 - s1).clamp(min=1e-6).abs().copysign(s0 - s1)).clamp(
            0.0, 1.0
        )
        t_u = t.unsqueeze(1)
        pos_acc = pos_acc + hit * (
            a_pos[:, c0] * (1.0 - t_u) + a_pos[:, c1] * t_u
        )
        col_acc = col_acc + hit * (
            a_col[:, c0] * (1.0 - t_u) + a_col[:, c1] * t_u
        )
        w_acc = w_acc + hit
    inv_w = 1.0 / w_acc.clamp(min=1.0)
    cell_keys = _pack_coords_3d(coords[active_ids], (res,) * 3)
    return (
        pos_acc * inv_w,
        col_acc * inv_w,
        cell_keys,
        active_ids.to(torch.int32),
    )


def _emit_axis_quads(
    grid: _CornerGrid,
    sorted_cell_keys: torch.Tensor,
    cell_order: torch.Tensor,
    res: int,
    axis_spec: tuple[tuple[int, int, int], tuple[tuple[int, int, int], ...]],
) -> torch.Tensor:
    """Emit oriented dual triangles for sign-changing edges along one axis."""
    device = grid.keys.device
    v_res = res + 1
    step, inc_offs = axis_spec
    # Recover vertex integer coordinates from sorted keys.
    b_zero = torch.zeros(
        (grid.keys.shape[0], 1), dtype=torch.int32, device=device
    )
    yz = v_res * v_res
    vx = torch.div(grid.keys, yz, rounding_mode="floor")
    rem = grid.keys - vx * yz
    vy = torch.div(rem, v_res, rounding_mode="floor")
    vz = rem - vy * v_res
    v_xyz = torch.stack((vx, vy, vz), dim=1).to(torch.int32)
    step_t = torch.tensor(step, dtype=torch.int32, device=device)
    v1_xyz = v_xyz + step_t
    in_b = (v1_xyz < v_res).all(dim=1)
    v1_keys = _pack_coords_3d(torch.cat((b_zero, v1_xyz), dim=1), (v_res,) * 3)
    v1_idx, v1_ok = _lookup_sorted_keys(v1_keys, grid.keys)
    s0 = grid.sdf
    s1 = grid.sdf[v1_idx]
    flip = (s0 < 0.0) & (s1 >= 0.0)
    edge_hit = in_b & v1_ok & ((s0 < 0.0) != (s1 < 0.0))
    hit_ids = torch.nonzero(edge_hit, as_tuple=False).squeeze(1)
    if hit_ids.numel() == 0:
        return torch.zeros((0, 3), dtype=torch.int32, device=device)
    base_xyz = v_xyz[hit_ids]
    is_neg_to_pos = flip[hit_ids]
    quad_ids: list[torch.Tensor] = []
    valid_all = torch.ones((hit_ids.shape[0],), dtype=torch.bool, device=device)
    for off in inc_offs:
        c_xyz = base_xyz + torch.tensor(off, dtype=torch.int32, device=device)
        c_in = (c_xyz >= 0).all(dim=1) & (c_xyz < res).all(dim=1)
        bz = torch.zeros(
            (hit_ids.shape[0], 1), dtype=torch.int32, device=device
        )
        ck = _pack_coords_3d(torch.cat((bz, c_xyz), dim=1), (res,) * 3)
        ci, c_ok = _lookup_sorted_keys(ck, sorted_cell_keys)
        valid_all &= c_in & c_ok
        quad_ids.append(cell_order[ci])
    if not bool(valid_all.any().item()):
        return torch.zeros((0, 3), dtype=torch.int32, device=device)
    q = torch.stack(quad_ids, dim=1)[valid_all]
    pos_dir = is_neg_to_pos[valid_all]
    t1_a = torch.stack((q[:, 0], q[:, 1], q[:, 2]), dim=1)
    t2_a = torch.stack((q[:, 0], q[:, 2], q[:, 3]), dim=1)
    t1_b = torch.stack((q[:, 0], q[:, 2], q[:, 1]), dim=1)
    t2_b = torch.stack((q[:, 0], q[:, 3], q[:, 2]), dim=1)
    f1 = torch.where(pos_dir.unsqueeze(1), t1_a, t1_b)
    f2 = torch.where(pos_dir.unsqueeze(1), t2_a, t2_b)
    return torch.cat((f1, f2), dim=0).to(torch.int32)


def extract_mesh_from_sparse_features(
    feats_101: torch.Tensor,
    coords: torch.Tensor,
    res: int = 256,
) -> Mesh3D:
    """Extract a canonical ``[-0.5, 0.5]`` ``Mesh3D`` via sparse FlexiCubes.

    Args:
        feats_101: Decoded ``(M, 101)`` float32 voxel features from
            ``SLatMeshDecoder``.
        coords: ``(M, 4)`` int32 ``(batch, x, y, z)`` voxel coordinates.
        res: Dense grid resolution (default ``256``).

    Returns:
        Extracted ``Mesh3D`` on CPU with optional sRGB uint8 vertex colors.
    """
    if coords.shape[0] == 0 or feats_101.shape[0] == 0:
        return Mesh3D(
            vertices=np.zeros((0, 3), dtype=np.float32),
            faces=np.zeros((0, 3), dtype=np.int32),
            vertex_colors=np.zeros((0, 3), dtype=np.uint8),
        )
    feats = feats_101.float()
    grid = _scatter_corner_attributes(feats, coords, res)
    verts, cols, cell_keys, _ = _compute_dual_vertices(grid, coords, res)
    if verts.shape[0] == 0:
        return Mesh3D(
            vertices=np.zeros((0, 3), dtype=np.float32),
            faces=np.zeros((0, 3), dtype=np.int32),
            vertex_colors=np.zeros((0, 3), dtype=np.uint8),
        )
    order = torch.argsort(cell_keys)
    sorted_ck = cell_keys[order]
    face_parts = [
        _emit_axis_quads(grid, sorted_ck, order, res, spec)
        for spec in _DUAL_AXIS_SPECS
    ]
    faces = torch.cat(face_parts, dim=0)
    rgb_u8 = (
        (torch.sigmoid(cols).clamp(0.0, 1.0) * 255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    return Mesh3D(
        vertices=np.asarray(verts.cpu().numpy(), dtype=np.float32),
        faces=np.asarray(faces.cpu().numpy(), dtype=np.int32),
        vertex_colors=np.asarray(rgb_u8, dtype=np.uint8),
    )


def _mesh_to_swin_cfg(cfg: MeshDecoderConfig) -> GsDecoderConfig:
    """Adapt ``MeshDecoderConfig`` to reuse ``_SwinSparseBlock``."""
    return GsDecoderConfig(
        resolution=cfg.resolution,
        model_channels=cfg.model_channels,
        latent_channels=cfg.latent_channels,
        num_blocks=cfg.num_blocks,
        num_heads=cfg.num_heads,
        mlp_ratio=cfg.mlp_ratio,
        window_size=cfg.window_size,
        num_gaussians=1,
        voxel_size=1.0,
        perturb_offset=False,
        min_kernel_size=0.0,
        scaling_bias=0.0,
        opacity_bias=0.0,
        scaling_activation="softplus",
        lr_xyz=1.0,
        lr_features_dc=1.0,
        lr_opacity=1.0,
        lr_scaling=1.0,
        lr_rotation=1.0,
    )


class SLatMeshDecoder(nn.Module):
    """Pure-PyTorch 3D Swin + 2x subdivision FlexiCubes mesh decoder."""

    def __init__(self, cfg: MeshDecoderConfig) -> None:
        """Initialize Swin transformer blocks, 2x upsamplers, and 101-ch head."""
        super().__init__()
        self.cfg = cfg
        swin_cfg = _mesh_to_swin_cfg(cfg)
        self.pos_embedder = AbsolutePositionEmbedder(cfg.model_channels, 3)
        self.input_layer = nn.Linear(cfg.latent_channels, cfg.model_channels)
        self.blocks = nn.ModuleList(
            [
                _SwinSparseBlock(swin_cfg, (cfg.window_size // 2) * (idx % 2))
                for idx in range(cfg.num_blocks)
            ]
        )
        c0 = cfg.model_channels
        self.upsample = nn.ModuleList(
            [
                SparseSubdivisionBlock3d(c0, c0 // 4),
                SparseSubdivisionBlock3d(c0 // 4, c0 // 8),
            ]
        )
        self.out_layer = nn.Linear(c0 // 8, 101)

    def _run_out_head(self, feats: torch.Tensor) -> torch.Tensor:
        out_w = self.out_layer.weight.float()
        out_b = self.out_layer.bias.float()
        last_ch = feats.shape[-1]
        parts: list[torch.Tensor] = []
        for start in range(0, int(feats.shape[0]), _OUT_CHUNK_SIZE):
            chunk = feats[start : start + _OUT_CHUNK_SIZE].float()
            normed = F.layer_norm(chunk, (last_ch,))
            parts.append(F.linear(normed, out_w, out_b))
        return torch.cat(parts, dim=0)

    def forward_features(
        self, x: SparseTensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode ``(M, 8)`` SLat features to ``(M*64, 101)`` cube features."""
        h = x.replace(
            self.input_layer(x.feats)
            + self.pos_embedder(x.coords[:, 1:]).to(x.feats.dtype)
        )
        even_p = _partition_windows(x.coords, self.cfg.window_size, 0)
        odd_p = _partition_windows(
            x.coords, self.cfg.window_size, self.cfg.window_size // 2
        )
        for idx, blk in enumerate(self.blocks):
            h = blk(h, even_p if idx % 2 == 0 else odd_p)
        for up in self.upsample:
            h = up(h)
        feats_101 = self._run_out_head(h.feats)
        return feats_101, h.coords

    def forward(self, x: SparseTensor) -> Mesh3D:
        """Decode ``(M, 8)`` SLat features into a canonical ``Mesh3D``."""
        feats_101, coords_256 = self.forward_features(x)
        res = self.cfg.resolution * 4
        return extract_mesh_from_sparse_features(feats_101, coords_256, res=res)


def build_slat_mesh_decoder_from_config(cfg: dict[str, Any]) -> SLatMeshDecoder:
    """Instantiate ``SLatMeshDecoder`` from ``slat_decoder_mesh.yaml``."""
    rep = cast(dict[str, Any], cfg.get("representation_config", {}))
    mesh_cfg = MeshDecoderConfig(
        resolution=int(cfg.get("resolution", 64)),
        model_channels=int(cfg.get("model_channels", 768)),
        latent_channels=int(cfg.get("latent_channels", 8)),
        num_blocks=int(cfg.get("num_blocks", 12)),
        num_heads=int(cfg.get("num_heads", 12)),
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        window_size=int(cfg.get("window_size", 8)),
        use_color=bool(rep.get("use_color", True)),
    )
    return SLatMeshDecoder(mesh_cfg)


__all__ = [
    "Mesh3D",
    "MeshDecoderConfig",
    "SLatMeshDecoder",
    "SparseSubdivisionBlock3d",
    "build_slat_mesh_decoder_from_config",
    "extract_mesh_from_sparse_features",
]
