//! Native `wgpu` Hybrid 3D engine rendering `.glb` FlexiCubes meshes, hero instances,
//! depth-tested Gaussian splats, line wireframes, selection highlights, camera paths,
//! and real-time light/ray/mist/wind effects from `hybrid/scene.json` + `effects.json`.

use std::collections::{HashMap, HashSet};
use std::f32::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3, Vec4};
use splat_core::import_scene_file;
use splat_core::spv1::{merge_spv1_layers, MAX_COMPOSED_SPLATS};
use splat_core::{Spv1Scene, DEFAULT_SPV1_LIMIT};
use wgpu::util::DeviceExt;

use crate::camera::{CameraPose, FreeCameraState, BG_CLEAR_COLOR};
use crate::hybrid_types::{
    gltf_to_cv_pos, resolve_initial_display, HybridInstanceMeta, HybridObjectMeta,
    HybridSceneManifest, HybridShading, HybridViewMode, LightEmitter, ObjectDisplayMode,
    SceneEffects,
};
use crate::renderer::{RenderError, SplatFxLight, SplatRenderer, SplatWaterUniforms};

const HYBRID_NEAR: f32 = 0.1;
const HYBRID_FAR: f32 = 5000.0;
const MIST_LAYER_COUNT: usize = 3;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MistVertex {
    pos: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MistUniforms {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    params: [f32; 4], // x=phase, y=density, z=layer_seed, w=target_is_srgb
    color: [f32; 4],  // rgb=color_rgb (sRGB), a=1.0
}

const _: () = assert!(std::mem::size_of::<MistUniforms>() == 160);

// Unit quad in OpenCV space (+Y down): bottom is v=0, top is v=1 to match Three.js PlaneGeometry UVs.
const MIST_QUAD_VERTS: [MistVertex; 4] = [
    MistVertex {
        pos: [-0.5, 0.5, 0.0],
        uv: [0.0, 0.0],
    },
    MistVertex {
        pos: [0.5, 0.5, 0.0],
        uv: [1.0, 0.0],
    },
    MistVertex {
        pos: [0.5, -0.5, 0.0],
        uv: [1.0, 1.0],
    },
    MistVertex {
        pos: [-0.5, -0.5, 0.0],
        uv: [0.0, 1.0],
    },
];
const MIST_QUAD_INDICES: [u32; 6] = [0, 1, 2, 0, 2, 3];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    color: [f32; 4],
}

/// Keywords matching `hybridHelpers.js::HANGING_SWAY_KEYWORDS` for top-pivoted hanging sway.
pub const HANGING_SWAY_KEYWORDS: &[&str] = &[
    "lantern", "lamp", "flag", "banner", "curtain", "hanging", "pendant", "chime", "streamer",
    "tassel", "garland",
];

/// Keywords matching `hybridHelpers.js::GROUND_SWAY_KEYWORDS` for bottom-pivoted ground sway.
pub const GROUND_SWAY_KEYWORDS: &[&str] = &[
    "tree", "plant", "bush", "foliage", "leaf", "leaves", "branch", "flower", "grass", "palm",
    "shrub", "vine",
];

/// Keywords matching `hybridHelpers.js::LIGHT_PROP_KEYWORDS` for emissive prop glow.
pub const LIGHT_PROP_KEYWORDS: &[&str] = &[
    "lantern",
    "lamp",
    "light",
    "neon",
    "candle",
    "torch",
    "bulb",
    "chandelier",
    "glow",
    "headlight",
    "taillight",
];

/// Return `true` if `text` matches any hanging sway keyword (case-insensitive).
pub fn is_hanging_sway_type(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    HANGING_SWAY_KEYWORDS.iter().any(|tok| low.contains(tok))
}

/// Return `true` if `text` matches any default hanging or ground sway keyword (case-insensitive).
pub fn is_default_wind_type(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    HANGING_SWAY_KEYWORDS.iter().any(|tok| low.contains(tok))
        || GROUND_SWAY_KEYWORDS.iter().any(|tok| low.contains(tok))
}

/// Return `true` if `text` matches any emissive light-prop keyword (case-insensitive).
pub fn is_light_prop_type(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    LIGHT_PROP_KEYWORDS.iter().any(|tok| low.contains(tok))
}

/// Golden-ratio default `(sway_amp, sway_phase)` stagger matching `hybridHelpers.js::defaultSwayParams`.
pub fn default_sway_params(idx: usize) -> (f32, f32) {
    let amp_raw = 0.035_f64 + (0.02_f64 * ((idx * 37) % 10) as f64) / 10.0;
    // Match `hybridHelpers.js` literal exactly for cross-platform parity.
    #[allow(clippy::approx_constant)]
    let phase_raw = (idx as f64 * 1.6180339_f64) % std::f64::consts::TAU;
    let amp = ((amp_raw * 10_000.0).round() / 10_000.0) as f32;
    let phase = ((phase_raw * 10_000.0).round() / 10_000.0) as f32;
    (amp, phase)
}

fn item_sway_text<'a>(prompt: Option<&'a str>, label: &'a str) -> &'a str {
    prompt
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(label)
}

fn resolve_item_pivot(explicit: Option<&str>, prompt: Option<&str>, label: &str) -> String {
    if let Some(p) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return p.to_ascii_lowercase();
    }
    if is_hanging_sway_type(item_sway_text(prompt, label)) {
        "top".to_string()
    } else {
        "bottom".to_string()
    }
}

/// Normalize an item's wind target class key (`label || prompt || "object"`), lowercased.
pub fn normalize_object_type_key(item: &HybridItemState) -> String {
    let raw = if !item.label.trim().is_empty() {
        item.label.trim()
    } else {
        item.prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("object")
    };
    raw.to_ascii_lowercase()
}

/// Return whether wind sway applies to `item` given optional `effects.wind_object_types`.
pub fn is_object_wind_enabled(
    item: &HybridItemState,
    wind_object_types: Option<&[String]>,
) -> bool {
    if let Some(allowed) = wind_object_types {
        let key = normalize_object_type_key(item);
        return allowed.iter().any(|t| {
            let norm = t.trim().to_ascii_lowercase();
            !norm.is_empty() && norm == key
        });
    }
    item.sway_amp.is_some_and(|a| a.is_finite() && a > 0.0)
        || is_default_wind_type(item_sway_text(item.prompt.as_deref(), &item.label))
}

fn compute_item_sway_angles(
    item: &HybridItemState,
    local_idx: usize,
    phase_rad: f32,
    wind_sway: f32,
    wind_object_types: Option<&[String]>,
) -> Option<(f32, f32)> {
    if !wind_sway.is_finite() || wind_sway <= 0.001 {
        return None;
    }
    if !is_object_wind_enabled(item, wind_object_types) {
        return None;
    }
    let (def_amp, def_phase) = default_sway_params(local_idx);
    let amp = item
        .sway_amp
        .filter(|a| a.is_finite() && *a > 0.0)
        .unwrap_or(def_amp);
    let p = item
        .sway_phase
        .filter(|ph| ph.is_finite())
        .unwrap_or(def_phase);
    let angle_z = ((phase_rad + p).sin() * amp * wind_sway).clamp(-0.35, 0.35);
    let angle_x = ((phase_rad + p * 1.3).cos() * amp * 0.5 * wind_sway).clamp(-0.35, 0.35);
    Some((angle_z, angle_x))
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FxVertex {
    pos: [f32; 3],
    uv: [f32; 2],
    color_opacity: [f32; 4],
    params: [f32; 4], // x=effect_type (0=halo,1=cone,2=blade), y=kind_mode/core, z=phase, w=factor
    normal: [f32; 3],
}

const _: () = assert!(std::mem::size_of::<FxVertex>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshUniforms {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    params: [f32; 4], // x=brightness, y=lit_mode, z=alpha_opacity, w=point_light_count
    tint: [f32; 4],   // rgb=instance tint (linear), a=1.0
    normal_mat_c0: [f32; 4],
    normal_mat_c1: [f32; 4],
    normal_mat_c2: [f32; 4],
    base_color_factor: [f32; 4],
    shading_flags: [f32; 4], // x=alpha_cutoff (<0 disables discard), y=target_is_srgb, z=is_blend, w=0
    point_lights_pos: [[f32; 4]; 4],
    point_lights_col: [[f32; 4]; 4],
}

const _: () = assert!(std::mem::size_of::<MeshUniforms>() == 368);

#[derive(Clone, Copy, Debug, PartialEq)]
enum GlbAlphaMode {
    Opaque,
    Mask(f32),
    Blend,
}

impl GlbAlphaMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Opaque => "opaque",
            Self::Mask(_) => "mask",
            Self::Blend => "blend",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GlbSamplerKey {
    wrap_u: wgpu::AddressMode,
    wrap_v: wgpu::AddressMode,
    mag_filter: wgpu::FilterMode,
    min_filter: wgpu::FilterMode,
    mipmap_filter: wgpu::MipmapFilterMode,
}

impl Default for GlbSamplerKey {
    fn default() -> Self {
        Self {
            wrap_u: wgpu::AddressMode::ClampToEdge,
            wrap_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
        }
    }
}

/// Lightweight summary of a loaded `.glb` primitive for diagnostics and tests.
#[derive(Debug, Clone, PartialEq)]
pub struct GlbPrimitiveSummary {
    pub vertex_count: usize,
    pub index_count: usize,
    pub wire_index_count: usize,
    pub triangle_count: usize,
    pub first_normal_cv: [f32; 3],
    pub base_color_factor: [f32; 4],
    pub has_texture: bool,
    pub alpha_mode: &'static str,
}

/// Lightweight summary of a loaded `.glb` mesh cached in [`HybridRenderer`].
#[derive(Debug, Clone, PartialEq)]
pub struct GlbMeshSummary {
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub primitives: Vec<GlbPrimitiveSummary>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<LineUniforms>() == 80);

/// Unified runtime entry for both `objects[]` and `instances[]` in the Scene Outliner.
#[derive(Debug, Clone)]
pub struct HybridItemState {
    pub id: String,
    pub label: String,
    pub prompt: Option<String>,
    pub prompt_slug: Option<String>,
    pub is_instance: bool,
    pub depth_m: f32,
    pub display: ObjectDisplayMode,
    pub has_mesh: bool,
    pub has_splat: bool,
    pub cutout_applied: bool,
    pub length_factor: f32,
    pub pivot: String,
    pub axis_long: [f32; 3],
    pub z_front: f32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub base_pos: [f32; 3],
    pub base_scale: [f32; 3],
    pub yaw_deg: f32,
    pub tint_rgb: Option<[f32; 3]>,
    pub sway_amp: Option<f32>,
    pub sway_phase: Option<f32>,
    pub glb_rel: Option<String>,
    pub splat_rel: Option<String>,
}

/// Projected 2D screen-space label tag for a hovered or selected object.
#[derive(Debug, Clone)]
pub struct ProjectedTag {
    pub id: String,
    pub x: f32,
    pub y: f32,
    pub depth_m: f32,
    pub selected: bool,
}

struct GpuPrimitive {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    wire_buf: wgpu::Buffer,
    wire_count: u32,
    tex_view: wgpu::TextureView,
    sampler_key: GlbSamplerKey,
    base_color_factor: [f32; 4],
    alpha_mode: GlbAlphaMode,
    has_texture: bool,
    vertex_count: usize,
    first_normal_cv: [f32; 3],
    triangles: Vec<[[f32; 3]; 3]>,
}

struct GpuMesh {
    primitives: Vec<GpuPrimitive>,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

struct ItemPrimSlot {
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct ItemUniformSlot {
    glb_rel: String,
    prims: Vec<ItemPrimSlot>,
}

/// Loaded CPU data for a single `.glb` mesh primitive prior to GPU upload.
struct LoadedGlbPrimitive {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    wire_indices: Vec<u32>,
    triangles: Vec<[[f32; 3]; 3]>,
    albedo_image_idx: Option<usize>,
    sampler_key: GlbSamplerKey,
    base_color_factor: [f32; 4],
    alpha_mode: GlbAlphaMode,
    has_texture: bool,
}

/// Loaded CPU data for a `.glb` mesh scene graph prior to GPU upload.
struct LoadedGlbAsset {
    primitives: Vec<LoadedGlbPrimitive>,
    images: HashMap<usize, (Vec<u8>, u32, u32)>,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

/// Snapshot of live viewer render settings transferred into offline Hybrid MP4 export.
#[derive(Debug, Clone)]
pub struct HybridRenderSnapshot {
    pub view_mode: HybridViewMode,
    pub shading: HybridShading,
    pub wireframe: bool,
    pub brightness: f32,
    pub accent_rgb: [f32; 3],
    pub clear_color: wgpu::Color,
    pub effects: Option<SceneEffects>,
    pub item_overrides: HashMap<String, (ObjectDisplayMode, f32)>,
}

/// Multi-pass native `wgpu` Hybrid 3D renderer.
pub struct HybridRenderer {
    target_format: wgpu::TextureFormat,
    mesh_pipeline: wgpu::RenderPipeline,
    mesh_blend_pipeline: wgpu::RenderPipeline,
    wire_mesh_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    fx_pipeline: wgpu::RenderPipeline,
    mist_pipeline: wgpu::RenderPipeline,
    mesh_bgl: wgpu::BindGroupLayout,
    sampler_cache: HashMap<GlbSamplerKey, wgpu::Sampler>,
    line_uniform_buf: wgpu::Buffer,
    line_bind_group: wgpu::BindGroup,
    mist_quad_vb: wgpu::Buffer,
    mist_quad_ib: wgpu::Buffer,
    mist_uniform_bufs: [wgpu::Buffer; MIST_LAYER_COUNT],
    mist_bind_groups: [wgpu::BindGroup; MIST_LAYER_COUNT],
    depth_texture: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    depth_size: (u32, u32),
    color_texture: Option<wgpu::Texture>,
    color_view: Option<wgpu::TextureView>,
    color_size: (u32, u32),
    street_splats: SplatRenderer,
    composed_splats: SplatRenderer,
    use_composed_splats: bool,
    composed_signature: Vec<String>,
    fused_splats: Option<SplatRenderer>,
    bookend_fused_spv1_cache: Option<Arc<Spv1Scene>>,
    street_spv1: Option<Arc<Spv1Scene>>,
    object_spv1_cache: HashMap<String, Arc<Spv1Scene>>,
    phase_b_spv1: Option<Arc<Spv1Scene>>,
    loaded_phase_b_rel: Option<String>,
    loaded_flow_key: Option<(PathBuf, u64)>,
    failed_flow_key: Option<(PathBuf, u64)>,
    failed_splat_paths: HashSet<String>,
    street_splat_count_cached: u32,
    street_rev: Option<u64>,
    sort_wake_cb: Option<Arc<dyn Fn() + Send + Sync>>,
    mesh_cache: HashMap<String, GpuMesh>,
    item_uniforms: HashMap<String, ItemUniformSlot>,
    pub items: Vec<HybridItemState>,
    pub view_mode: HybridViewMode,
    pub shading: HybridShading,
    pub wireframe: bool,
    pub brightness: f32,
    pub accent_rgb: [f32; 3],
    pub clear_color: wgpu::Color,
    pub selected_id: Option<String>,
    pub selected_light_id: Option<String>,
    pub hovered_id: Option<String>,
    pub effects: SceneEffects,
    pub anim_time_s: f32,
    pub flow_map_rev: u64,
    pub scene_dir: Option<PathBuf>,
    pub focal_px: f32,
    pub image_hw: [u32; 2],
    pub default_fov_deg: f32,
    pub pivot_depth_m: f32,
    pub street_has_backup: bool,
    pub fused_ply_rel: Option<String>,
    pub camera_path_points: Vec<[f32; 3]>,
}

impl HybridRenderer {
    /// Create a new Hybrid 3D renderer targeting `target_format`.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hybrid-mesh-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("hybrid_mesh.wgsl").into()),
        });

        let mesh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hybrid-mesh-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<MeshUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hybrid-mesh-layout"),
            bind_group_layouts: &[Some(&mesh_bgl)],
            immediate_size: 0,
        });

        let mesh_vb_attrs = [
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 24,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 32,
                shader_location: 3,
                format: wgpu::VertexFormat::Float32x4,
            },
        ];
        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hybrid-mesh-pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<MeshVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &mesh_vb_attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let mesh_blend_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hybrid-mesh-blend-pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<MeshVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &mesh_vb_attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let wire_mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hybrid-wire-mesh-pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_wire_mesh"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<MeshVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: wgpu::VertexFormat::Float32x3,
                    }],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_wire_mesh"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let line_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hybrid-line-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(
                        std::mem::size_of::<LineUniforms>() as u64,
                    ),
                },
                count: None,
            }],
        });

        let line_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hybrid-line-uniform"),
            size: std::mem::size_of::<LineUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let line_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hybrid-line-bg"),
            layout: &line_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: line_uniform_buf.as_entire_binding(),
            }],
        });

        let line_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hybrid-line-layout"),
            bind_group_layouts: &[Some(&line_bgl)],
            immediate_size: 0,
        });

        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hybrid-line-pipeline"),
            layout: Some(&line_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_line"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LineVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x4,
                        },
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let fx_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hybrid-fx-pipeline"),
            layout: Some(&line_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_fx"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<FxVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                        wgpu::VertexAttribute {
                            offset: 20,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x4,
                        },
                        wgpu::VertexAttribute {
                            offset: 36,
                            shader_location: 3,
                            format: wgpu::VertexFormat::Float32x4,
                        },
                        wgpu::VertexAttribute {
                            offset: 52,
                            shader_location: 4,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_fx"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let mist_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hybrid-mist-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(
                        std::mem::size_of::<MistUniforms>() as u64,
                    ),
                },
                count: None,
            }],
        });

        let mist_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hybrid-mist-layout"),
            bind_group_layouts: &[Some(&mist_bgl)],
            immediate_size: 0,
        });

        let mist_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hybrid-mist-pipeline"),
            layout: Some(&mist_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mist"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<MistVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: 0,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: 12,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mist"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let mist_quad_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hybrid-mist-quad-vb"),
            contents: bytemuck::cast_slice(&MIST_QUAD_VERTS),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let mist_quad_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hybrid-mist-quad-ib"),
            contents: bytemuck::cast_slice(&MIST_QUAD_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });
        let mist_uniform_bufs: [wgpu::Buffer; MIST_LAYER_COUNT] = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("hybrid-mist-uniform-{i}")),
                size: std::mem::size_of::<MistUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let mist_bind_groups: [wgpu::BindGroup; MIST_LAYER_COUNT] = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("hybrid-mist-bg-{i}")),
                layout: &mist_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: mist_uniform_bufs[i].as_entire_binding(),
                }],
            })
        });

        let default_key = GlbSamplerKey::default();
        let default_sampler = create_glb_sampler(device, default_key);
        let mut sampler_cache = HashMap::new();
        sampler_cache.insert(default_key, default_sampler);

        Self {
            target_format,
            mesh_pipeline,
            mesh_blend_pipeline,
            wire_mesh_pipeline,
            line_pipeline,
            fx_pipeline,
            mist_pipeline,
            mesh_bgl,
            sampler_cache,
            line_uniform_buf,
            line_bind_group,
            mist_quad_vb,
            mist_quad_ib,
            mist_uniform_bufs,
            mist_bind_groups,
            depth_texture: None,
            depth_view: None,
            depth_size: (0, 0),
            color_texture: None,
            color_view: None,
            color_size: (0, 0),
            street_splats: SplatRenderer::new(device, target_format),
            composed_splats: SplatRenderer::new(device, target_format),
            use_composed_splats: false,
            composed_signature: Vec::new(),
            fused_splats: None,
            bookend_fused_spv1_cache: None,
            street_spv1: None,
            object_spv1_cache: HashMap::new(),
            phase_b_spv1: None,
            loaded_phase_b_rel: None,
            loaded_flow_key: None,
            failed_flow_key: None,
            failed_splat_paths: HashSet::new(),
            street_splat_count_cached: 0,
            street_rev: None,
            sort_wake_cb: None,
            mesh_cache: HashMap::new(),
            item_uniforms: HashMap::new(),
            items: Vec::new(),
            view_mode: HybridViewMode::Hybrid,
            shading: HybridShading::Unlit,
            wireframe: false,
            brightness: 1.0,
            accent_rgb: [0.96, 0.65, 0.14],
            clear_color: BG_CLEAR_COLOR,
            selected_id: None,
            selected_light_id: None,
            hovered_id: None,
            effects: SceneEffects::default(),
            anim_time_s: 0.0,
            flow_map_rev: 0,
            scene_dir: None,
            focal_px: 1000.0,
            image_hw: [720, 1280],
            default_fov_deg: 45.0,
            pivot_depth_m: 20.0,
            street_has_backup: false,
            fused_ply_rel: None,
            camera_path_points: Vec::new(),
        }
    }

    /// Register a wake callback forwarded to all Hybrid background splat sorters.
    pub fn set_sort_wake_callback(&mut self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
        self.sort_wake_cb = cb;
        self.street_splats
            .set_sort_wake_callback(self.sort_wake_cb.clone());
        self.composed_splats
            .set_sort_wake_callback(self.sort_wake_cb.clone());
        if let Some(fused) = &mut self.fused_splats {
            fused.set_sort_wake_callback(self.sort_wake_cb.clone());
        }
    }

    /// Return the scene's photo-matched home [`FreeCameraState`] (camera at origin looking down `+Z`).
    pub fn home_free_camera(&self) -> FreeCameraState {
        let z = self.pivot_depth_m.max(0.5);
        FreeCameraState {
            target: [0.0, 0.0, z],
            distance: z,
            yaw: 0.0,
            pitch: 0.0,
            fov_deg: self.default_fov_deg.clamp(5.0, 140.0),
        }
    }

    /// Return the scene's photo-matched home [`CameraPose`].
    pub fn home_camera_pose(&self) -> CameraPose {
        CameraPose {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, self.pivot_depth_m.max(0.5)],
            fov_deg: self.default_fov_deg.clamp(5.0, 140.0),
        }
    }

    /// Load a local `hybrid/scene.json` bundle (plus optional `effects.json`, street splats, and `.glb` meshes).
    pub fn load_scene_json(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene_json_path: &Path,
    ) -> Result<(), RenderError> {
        let raw = fs::read_to_string(scene_json_path)
            .map_err(|e| RenderError::DeviceRequest(format!("read scene.json failed: {e}")))?;
        let manifest: HybridSceneManifest = serde_json::from_str(&raw)
            .map_err(|e| RenderError::DeviceRequest(format!("parse scene.json failed: {e}")))?;
        let base_dir = scene_json_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();

        let cam = manifest.camera.as_ref();
        self.scene_dir = Some(base_dir.clone());
        self.image_hw = cam
            .and_then(|c| c.image_hw)
            .or(manifest.image_hw)
            .unwrap_or([720, 1280]);
        self.focal_px = cam
            .and_then(|c| c.focal_px)
            .or(manifest.focal_px)
            .filter(|f| f.is_finite() && *f > 0.0)
            .unwrap_or(1000.0);
        self.default_fov_deg = cam
            .and_then(|c| c.fov_y_deg)
            .filter(|v| v.is_finite() && *v > 1.0 && *v < 150.0)
            .unwrap_or_else(|| {
                (2.0 * (0.5 * self.image_hw[0].max(1) as f32 / self.focal_px.max(1.0)).atan())
                    .to_degrees()
                    .clamp(5.0, 140.0)
            });
        self.street_has_backup = manifest.street_has_backup;
        self.street_rev = manifest.street_rev;
        self.fused_ply_rel = manifest.fused_ply.clone();
        self.fused_splats = None;
        self.bookend_fused_spv1_cache = None;
        self.street_spv1 = None;
        self.phase_b_spv1 = None;
        self.loaded_phase_b_rel = None;
        self.loaded_flow_key = None;
        self.failed_flow_key = None;
        self.object_spv1_cache.clear();
        self.failed_splat_paths.clear();
        self.use_composed_splats = false;
        self.composed_signature.clear();
        self.street_splat_count_cached = 0;
        self.street_splats.clear_scene();
        self.street_splats.clear_flow_map(device, queue);
        self.composed_splats.clear_scene();
        self.composed_splats.clear_flow_map(device, queue);
        self.mesh_cache.clear();
        self.item_uniforms.clear();
        self.items.clear();
        self.selected_id = None;
        self.selected_light_id = None;
        self.hovered_id = None;

        // Load optional effects.json (phase_b_ply is loaded lazily only for waterfall_cascade).
        let fx_path = base_dir.join("effects.json");
        if fx_path.is_file() {
            if let Ok(fx_text) = fs::read_to_string(&fx_path) {
                if let Ok(fx) = serde_json::from_str::<SceneEffects>(&fx_text) {
                    self.effects = fx;
                }
            }
        }

        // Load street 3DGS splats if present.
        let mut street_median_depth = None;
        if let Some(street_rel) = &manifest.street_ply {
            if let Some(spv) =
                load_splat_with_neg_cache(&mut self.failed_splat_paths, &base_dir, street_rel)
            {
                street_median_depth = Some(spv.median_depth());
                self.street_splat_count_cached = spv.count as u32;
                self.street_splats.upload_spv1(device, queue, &spv);
                self.street_spv1 = Some(Arc::new(spv));
            }
        }

        for (obj_idx, obj) in manifest.objects.iter().enumerate() {
            let mut item = item_from_object(obj, obj_idx);
            if let Some(glb_rel) = &obj.glb {
                if let Some(mesh) = self.ensure_glb_loaded(device, queue, &base_dir, glb_rel) {
                    item.bounds_min = mesh.bounds_min;
                    item.bounds_max = mesh.bounds_max;
                    if obj.z_front.is_none() {
                        item.z_front = mesh.bounds_min[2];
                    }
                }
            }
            self.items.push(item);
        }

        for (inst_idx, inst) in manifest.instances.iter().enumerate() {
            let mut item = item_from_instance(inst, inst_idx);
            if let Some(glb_rel) = &inst.glb {
                if let Some(mesh) = self.ensure_glb_loaded(device, queue, &base_dir, glb_rel) {
                    let s = [
                        item.base_scale[0].max(0.01),
                        item.base_scale[1].max(0.01),
                        item.base_scale[2].max(0.01),
                    ];
                    let pos = item.base_pos;
                    item.bounds_min = [
                        pos[0] + mesh.bounds_min[0] * s[0],
                        pos[1] + mesh.bounds_min[1] * s[1],
                        pos[2] + mesh.bounds_min[2] * s[2],
                    ];
                    item.bounds_max = [
                        pos[0] + mesh.bounds_max[0] * s[0],
                        pos[1] + mesh.bounds_max[1] * s[1],
                        pos[2] + mesh.bounds_max[2] * s[2],
                    ];
                }
            }
            self.items.push(item);
        }

        // Preload per-object splats for items whose initial display mode is Splat.
        let splat_ids: Vec<String> = self
            .items
            .iter()
            .filter(|it| it.display == ObjectDisplayMode::Splat && it.has_splat)
            .map(|it| it.id.clone())
            .collect();
        for id in splat_ids {
            self.ensure_object_splat_loaded(device, queue, &id);
        }
        self.rebuild_composed_splats(device, queue);

        // Resolve pivot depth from manifest camera, else median/first item depth, else street median depth.
        self.pivot_depth_m = cam
            .and_then(|c| c.pivot_depth_m)
            .filter(|z| z.is_finite() && *z > 0.1)
            .or_else(|| {
                let mut depths: Vec<f32> = self
                    .items
                    .iter()
                    .filter_map(|it| {
                        (it.depth_m.is_finite() && it.depth_m > 0.1).then_some(it.depth_m)
                    })
                    .collect();
                if depths.is_empty() {
                    None
                } else {
                    depths.sort_by(f32::total_cmp);
                    Some(depths[depths.len() / 2])
                }
            })
            .or_else(|| street_median_depth.filter(|z| z.is_finite() && *z > 0.1))
            .unwrap_or(20.0);

        Ok(())
    }

    /// Apply a live viewer [`HybridRenderSnapshot`] so offline renders match the viewport.
    pub fn apply_render_snapshot(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        snapshot: &HybridRenderSnapshot,
    ) {
        self.view_mode = snapshot.view_mode;
        self.shading = snapshot.shading;
        self.wireframe = snapshot.wireframe;
        self.brightness = snapshot.brightness;
        self.accent_rgb = snapshot.accent_rgb;
        self.clear_color = snapshot.clear_color;
        if let Some(fx) = &snapshot.effects {
            self.effects = fx.clone();
        }

        let mut need_splat_load = Vec::new();
        for item in &mut self.items {
            if let Some(&(display, length_factor)) = snapshot.item_overrides.get(&item.id) {
                item.display = display;
                item.length_factor = length_factor;
            }
            if item.display == ObjectDisplayMode::Splat && item.has_splat {
                need_splat_load.push(item.id.clone());
            }
        }
        for id in need_splat_load {
            self.ensure_object_splat_loaded(device, queue, &id);
        }
        if self.view_mode == HybridViewMode::Fused {
            self.ensure_fused_loaded(device, queue);
        }
        self.loaded_flow_key = None;
        self.failed_flow_key = None;
    }

    /// Return the number of unique `.glb` meshes currently uploaded to the GPU.
    pub fn loaded_mesh_count(&self) -> usize {
        self.mesh_cache.len()
    }

    /// Return a lightweight summary of the loaded `.glb` mesh cached under `rel`.
    pub fn glb_mesh_summary(&self, rel: &str) -> Option<GlbMeshSummary> {
        let mesh = self.mesh_cache.get(rel)?;
        Some(GlbMeshSummary {
            bounds_min: mesh.bounds_min,
            bounds_max: mesh.bounds_max,
            primitives: mesh
                .primitives
                .iter()
                .map(|p| GlbPrimitiveSummary {
                    vertex_count: p.vertex_count,
                    index_count: p.index_count as usize,
                    wire_index_count: p.wire_count as usize,
                    triangle_count: p.triangles.len(),
                    first_normal_cv: p.first_normal_cv,
                    base_color_factor: p.base_color_factor,
                    has_texture: p.has_texture,
                    alpha_mode: p.alpha_mode.as_str(),
                })
                .collect(),
        })
    }

    /// Return the number of per-object fallback splat layers currently cached on CPU/GPU.
    pub fn loaded_object_splat_count(&self) -> usize {
        self.object_spv1_cache.len()
    }

    /// Return the number of unique splat paths currently cached as failed.
    pub fn failed_splat_load_count(&self) -> usize {
        self.failed_splat_paths.len()
    }

    /// Return `true` if `rel` is currently recorded in the negative splat load cache.
    pub fn is_splat_path_failed(&self, rel: &str) -> bool {
        self.failed_splat_paths.contains(rel)
    }

    /// Return `true` if waterfall phase-B splats are currently loaded in memory.
    pub fn has_phase_b_loaded(&self) -> bool {
        self.phase_b_spv1.is_some()
    }

    fn clear_all_flow_maps(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.street_splats.clear_flow_map(device, queue);
        self.composed_splats.clear_flow_map(device, queue);
        if let Some(fused) = &mut self.fused_splats {
            fused.clear_flow_map(device, queue);
        }
    }

    fn sync_flow_map(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let desired = if self.effects.water.enabled {
            self.scene_dir.as_deref().and_then(|base_dir| {
                self.effects
                    .water
                    .flow_map_file
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .and_then(|rel| resolve_safe_rel(base_dir, rel))
            })
        } else {
            None
        };
        let Some(flow_path) = desired else {
            if self.loaded_flow_key.is_some() {
                self.clear_all_flow_maps(device, queue);
            }
            self.loaded_flow_key = None;
            self.failed_flow_key = None;
            return;
        };

        let key = (flow_path.clone(), self.flow_map_rev);
        if self.loaded_flow_key.as_ref() == Some(&key)
            || self.failed_flow_key.as_ref() == Some(&key)
        {
            return;
        }
        match image::open(&flow_path).map(|img| img.to_rgba8()) {
            Ok(rgba) if rgba.width() > 0 && rgba.height() > 0 => {
                let (w, h) = (rgba.width(), rgba.height());
                let raw = rgba.as_raw();
                self.street_splats
                    .upload_flow_map_rgba(device, queue, raw, w, h);
                self.composed_splats
                    .upload_flow_map_rgba(device, queue, raw, w, h);
                if let Some(fused) = &mut self.fused_splats {
                    fused.upload_flow_map_rgba(device, queue, raw, w, h);
                }
                self.loaded_flow_key = Some(key);
                self.failed_flow_key = None;
            }
            Ok(_) => {
                if self.loaded_flow_key.is_some() {
                    self.clear_all_flow_maps(device, queue);
                }
                self.loaded_flow_key = None;
                self.failed_flow_key = Some(key);
            }
            Err(e) => {
                eprintln!(
                    "[hybrid] failed to load flow_map {}: {e}",
                    flow_path.display()
                );
                if self.loaded_flow_key.is_some() {
                    self.clear_all_flow_maps(device, queue);
                }
                self.loaded_flow_key = None;
                self.failed_flow_key = Some(key);
            }
        }
    }

    /// Rebuild the unified depth-sorted `composed_splats` buffer when the active layer set changes.
    pub fn rebuild_composed_splats(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut splat_ids: Vec<&str> = self
            .items
            .iter()
            .filter(|it| {
                it.display == ObjectDisplayMode::Splat
                    && self.object_spv1_cache.contains_key(&it.id)
            })
            .map(|it| it.id.as_str())
            .collect();
        splat_ids.sort_unstable();

        let want_phase_b =
            self.effects.water.enabled && self.effects.water.preset == "waterfall_cascade";
        let desired_pb_rel = want_phase_b
            .then(|| {
                self.effects
                    .water
                    .phase_b_ply
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
            .flatten();
        if desired_pb_rel != self.loaded_phase_b_rel {
            self.phase_b_spv1 = None;
            self.loaded_phase_b_rel = None;
            if let (Some(base_dir), Some(pb_rel)) = (self.scene_dir.as_deref(), &desired_pb_rel) {
                if let Some(spv) =
                    load_splat_with_neg_cache(&mut self.failed_splat_paths, base_dir, pb_rel)
                {
                    self.phase_b_spv1 = Some(Arc::new(spv));
                    self.loaded_phase_b_rel = Some(pb_rel.clone());
                }
            }
        }

        let include_phase_b = want_phase_b && self.phase_b_spv1.is_some();
        let need_composed = !splat_ids.is_empty() || include_phase_b;
        let mut sig = Vec::with_capacity(splat_ids.len() + 3);
        sig.push(format!(
            "street_rev:{}:present:{}",
            self.street_rev
                .map_or_else(|| "none".to_string(), |r| r.to_string()),
            u8::from(self.street_spv1.is_some())
        ));
        for &id in &splat_ids {
            sig.push(format!("obj:{id}"));
        }
        sig.push(format!(
            "phase_b:{}:{}",
            u8::from(include_phase_b),
            self.loaded_phase_b_rel.as_deref().unwrap_or("")
        ));

        if sig == self.composed_signature {
            return;
        }

        if !need_composed {
            self.composed_splats.clear_scene();
            self.use_composed_splats = false;
            self.composed_signature = sig;
            return;
        }

        let mut layers: Vec<(&Spv1Scene, u32)> = Vec::new();
        if let Some(street) = &self.street_spv1 {
            layers.push((street.as_ref(), 0));
        }
        for &id in &splat_ids {
            if let Some(obj) = self.object_spv1_cache.get(id) {
                layers.push((obj.as_ref(), 1));
            }
        }
        if include_phase_b {
            if let Some(pb) = &self.phase_b_spv1 {
                layers.push((pb.as_ref(), 2));
            }
        }

        if layers.is_empty() {
            self.composed_splats.clear_scene();
            self.use_composed_splats = false;
        } else {
            let limits = device.limits();
            let effective_cap = compute_composed_splat_cap(
                limits.max_buffer_size,
                limits.max_storage_buffer_binding_size,
            );
            let total_input: usize = layers.iter().map(|(s, _)| s.count).sum();
            if total_input > effective_cap {
                eprintln!(
                    "[hybrid] composed splat count ({total_input}) exceeds cap ({effective_cap}); subsampling layers"
                );
            }
            let merged = merge_spv1_layers(&layers, effective_cap);
            self.composed_splats.upload_spv1(device, queue, &merged);
            self.use_composed_splats = true;
        }
        self.composed_signature = sig;
    }

    fn ensure_glb_loaded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        base_dir: &Path,
        rel: &str,
    ) -> Option<&GpuMesh> {
        if !self.mesh_cache.contains_key(rel) {
            let path = resolve_safe_rel(base_dir, rel)?;
            let loaded = load_glb_asset(&path)?;
            let gpu = upload_glb_mesh(device, queue, &mut self.sampler_cache, loaded);
            self.mesh_cache.insert(rel.to_string(), gpu);
        }
        self.mesh_cache.get(rel)
    }

    /// Ensure per-object splat `.ply` is cached when switching an item to `Splat` display mode.
    pub fn ensure_object_splat_loaded(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        id: &str,
    ) {
        self.ensure_object_splat_cached(id);
    }

    fn ensure_object_splat_cached(&mut self, id: &str) {
        if self.object_spv1_cache.contains_key(id) {
            return;
        }
        let Some(base_dir) = self.scene_dir.as_deref() else {
            return;
        };
        let Some(rel) = self
            .items
            .iter()
            .find(|it| it.id == id)
            .and_then(|it| it.splat_rel.as_deref())
        else {
            return;
        };
        if let Some(spv) = load_splat_with_neg_cache(&mut self.failed_splat_paths, base_dir, rel) {
            self.object_spv1_cache.insert(id.to_string(), Arc::new(spv));
        }
    }

    /// Return `true` when any visible `.glb` mesh or Hybrid FX (lights, water, mist) is active.
    pub fn has_active_mesh_or_fx(&self) -> bool {
        let has_visible_mesh = matches!(
            self.view_mode,
            HybridViewMode::Hybrid | HybridViewMode::Meshes
        ) && self
            .items
            .iter()
            .any(|it| it.display == ObjectDisplayMode::Mesh && it.has_mesh);
        let has_active_light = self
            .effects
            .lights
            .iter()
            .any(|l| l.enabled && l.intensity > 0.0);
        has_visible_mesh
            || has_active_light
            || self.effects.water.enabled
            || self.effects.mist.enabled
    }

    fn load_bookend_fused_spv1(&mut self) -> Option<Arc<Spv1Scene>> {
        if let Some(cached) = &self.bookend_fused_spv1_cache {
            return Some(Arc::clone(cached));
        }
        let (Some(base_dir), Some(rel)) =
            (self.scene_dir.as_deref(), self.fused_ply_rel.as_deref())
        else {
            return None;
        };
        let spv = load_splat_with_neg_cache(&mut self.failed_splat_paths, base_dir, rel)?;
        if spv.count == 0 {
            return None;
        }
        let arc = Arc::new(spv);
        self.bookend_fused_spv1_cache = Some(Arc::clone(&arc));
        Some(arc)
    }

    fn load_autosave_bookend_spv1(autosave_dir: Option<&Path>) -> Option<Arc<Spv1Scene>> {
        let dir = autosave_dir?;
        for name in ["scene.spv1", "scene.ply"] {
            let path = dir.join(name);
            if !path.is_file() {
                continue;
            }
            match import_scene_file(&path, DEFAULT_SPV1_LIMIT) {
                Ok(spv) if spv.count > 0 => return Some(Arc::new(spv)),
                Ok(_) => {}
                Err(e) => {
                    eprintln!(
                        "[hybrid] failed to load autosave bookend {}: {e}",
                        path.display()
                    );
                }
            }
        }
        None
    }

    fn merge_bookend_layers(&mut self, item_ids: &[String]) -> Option<Arc<Spv1Scene>> {
        for id in item_ids {
            self.ensure_object_splat_cached(id);
        }
        let mut sorted_ids: Vec<&str> = item_ids.iter().map(String::as_str).collect();
        sorted_ids.sort_unstable();
        sorted_ids.dedup();

        // Explicitly exclude `phase_b_spv1` so waterfall phase-B water splats never duplicate into bookends.
        let mut layers: Vec<(&Spv1Scene, u32)> = Vec::new();
        if let Some(street) = self.street_spv1.as_ref().filter(|s| s.count > 0) {
            layers.push((street.as_ref(), 0));
        }
        for id in &sorted_ids {
            if let Some(obj) = self.object_spv1_cache.get(*id).filter(|s| s.count > 0) {
                layers.push((obj.as_ref(), 1));
            }
        }

        match layers.len() {
            0 => None,
            1 => {
                if let Some(street) = self.street_spv1.as_ref().filter(|s| s.count > 0) {
                    Some(Arc::clone(street))
                } else {
                    sorted_ids
                        .iter()
                        .find_map(|id| self.object_spv1_cache.get(*id).filter(|s| s.count > 0))
                        .map(Arc::clone)
                }
            }
            _ => Some(Arc::new(merge_spv1_layers(&layers, MAX_COMPOSED_SPLATS))),
        }
    }

    /// Resolve the best full-3DGS `Spv1Scene` for Path 1 Hybrid intro/outro bookends.
    pub fn resolve_bookend_spv1(&mut self, autosave_dir: Option<&Path>) -> Option<Arc<Spv1Scene>> {
        let has_cutout_mesh = self
            .items
            .iter()
            .any(|it| it.display == ObjectDisplayMode::Mesh && it.cutout_applied);
        if has_cutout_mesh {
            let visible_ids: Vec<String> = self
                .items
                .iter()
                .filter(|it| it.display != ObjectDisplayMode::Off)
                .map(|it| it.id.clone())
                .collect();
            self.load_bookend_fused_spv1()
                .or_else(|| Self::load_autosave_bookend_spv1(autosave_dir))
                .or_else(|| self.merge_bookend_layers(&visible_ids))
        } else {
            let splat_ids: Vec<String> = self
                .items
                .iter()
                .filter(|it| it.display == ObjectDisplayMode::Splat)
                .map(|it| it.id.clone())
                .collect();
            self.merge_bookend_layers(&splat_ids)
                .or_else(|| self.load_bookend_fused_spv1())
                .or_else(|| Self::load_autosave_bookend_spv1(autosave_dir))
        }
    }

    /// Lazily load `fused_3dgs.ply` when switching to `HybridViewMode::Fused`.
    pub fn ensure_fused_loaded(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.fused_splats.is_some() {
            return;
        }
        let (Some(base_dir), Some(rel)) =
            (self.scene_dir.as_deref(), self.fused_ply_rel.as_deref())
        else {
            return;
        };
        if let Some(spv) = load_splat_with_neg_cache(&mut self.failed_splat_paths, base_dir, rel) {
            let mut r = SplatRenderer::new(device, self.target_format);
            r.set_sort_wake_callback(self.sort_wake_cb.clone());
            r.upload_spv1(device, queue, &spv);
            self.fused_splats = Some(r);
            self.loaded_flow_key = None;
            self.failed_flow_key = None;
        }
    }

    /// Return the number of street splats loaded in this Hybrid scene.
    pub fn street_splat_count(&self) -> u32 {
        self.street_splat_count_cached
    }

    /// Ensure the internal `Depth32Float` and color target textures match `(width, height)`.
    fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let size = (width.max(1), height.max(1));
        if self.depth_size != size || self.depth_view.is_none() {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("hybrid-depth"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            self.depth_view = Some(tex.create_view(&wgpu::TextureViewDescriptor::default()));
            self.depth_texture = Some(tex);
            self.depth_size = size;
        }
        if self.color_size != size || self.color_view.is_none() {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("hybrid-color-target"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            self.color_view = Some(tex.create_view(&wgpu::TextureViewDescriptor::default()));
            self.color_texture = Some(tex);
            self.color_size = size;
        }
    }

    /// Build a perspective-times-view matrix in OpenCV camera space (`+X` right, `+Y` down, `+Z` forward).
    pub fn view_proj_matrix(pose: &CameraPose, width: u32, height: u32) -> Mat4 {
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let fov_rad = pose.fov_deg.clamp(5.0, 140.0).to_radians();
        let f = 1.0 / (fov_rad * 0.5).tan().max(0.05);
        // Maps OpenCV +X right, +Y down -> NDC -Y down, +Z forward -> [0, 1] depth.
        let proj = Mat4::from_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, -f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, HYBRID_FAR / (HYBRID_FAR - HYBRID_NEAR), 1.0),
            Vec4::new(
                0.0,
                0.0,
                -(HYBRID_FAR * HYBRID_NEAR) / (HYBRID_FAR - HYBRID_NEAR),
                0.0,
            ),
        );
        let rot = crate::renderer::opencv_look_at_rot(pose.position, pose.target);
        let p = Vec3::from_array(pose.position);
        let t = -(rot * p);
        let view = Mat4::from_cols(
            rot.x_axis.extend(0.0),
            rot.y_axis.extend(0.0),
            rot.z_axis.extend(0.0),
            t.extend(1.0),
        );
        proj * view
    }

    /// Return the internal rendered color texture for zero-readback `egui_wgpu` display.
    pub fn color_texture(&self) -> Option<&wgpu::Texture> {
        self.color_texture.as_ref()
    }

    /// Return the target texture format used by this renderer.
    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    /// Render the complete Hybrid 3D scene into the internal GPU color texture (zero CPU readback).
    pub fn render_to_color_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pose: &CameraPose,
        size: (u32, u32),
        sync_sort: bool,
    ) -> Result<&wgpu::TextureView, RenderError> {
        let (width, height) = size;
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions { width, height });
        }
        self.ensure_targets(device, width, height);

        let view_dir = (Vec3::from_array(pose.target) - Vec3::from_array(pose.position))
            .normalize_or(Vec3::Z)
            .to_array();
        let orbit_dist = (Vec3::from_array(pose.target) - Vec3::from_array(pose.position))
            .length()
            .max(1.0);
        if self.view_mode == HybridViewMode::Hybrid {
            self.rebuild_composed_splats(device, queue);
        }
        self.sync_flow_map(device, queue);

        let vp = Self::view_proj_matrix(pose, width, height);
        let phase_rad = self.current_phase_rad();

        // Prepare splat FX lights and uniforms (matching lightFx.js + splatEffectsDyno.js).
        let fx_lights = build_fx_lights(&self.effects.lights, phase_rad, self.effects.light_boost);
        let fx_params = [0.0, 0.0, self.effects.light_boost, fx_lights.len() as f32];
        let water_mode = match self.effects.water.preset.as_str() {
            "calm_lake" => 0,
            "waterfall_cascade" => 2,
            _ => 1,
        };
        let water_uniforms = SplatWaterUniforms {
            enabled: self.effects.water.enabled,
            mode: water_mode,
            speed: self.effects.water.speed,
            amplitude: self.effects.water.amplitude,
            advection_blend: self.effects.water.advection_blend,
            shimmer: self.effects.water.shimmer,
            loop_duration_s: self.effects.loop_duration_s.max(0.5),
            time_s: self.anim_time_s,
            focal_px: self.focal_px,
            img_w: self.image_hw[1].max(1) as f32,
            img_h: self.image_hw[0].max(1) as f32,
        };
        let active_splats = match self.view_mode {
            HybridViewMode::Hybrid => Some(if self.use_composed_splats {
                &mut self.composed_splats
            } else {
                &mut self.street_splats
            }),
            HybridViewMode::Street => Some(&mut self.street_splats),
            HybridViewMode::Fused => Some(
                self.fused_splats
                    .as_mut()
                    .unwrap_or(&mut self.street_splats),
            ),
            HybridViewMode::Meshes => None,
        };
        if let Some(splats) = active_splats {
            if sync_sort {
                splats.sort_sync(device, queue, view_dir, pose.position);
            } else {
                splats.update_sort_async(device, queue, view_dir, pose.position, orbit_dist);
            }
            splats.upload_fx_lights(queue, &fx_lights);
            splats.set_water_uniforms(water_uniforms);
            splats.prepare_pose_uniforms(queue, pose, size, true, phase_rad, fx_params);
        }

        let target_is_srgb = if self.target_format.is_srgb() {
            1.0
        } else {
            0.0
        };
        // Prepare line overlays (selection/hover boxes, light ring, camera path) and additive FX geometry.
        let line_verts = self.build_overlay_lines(Some(pose));
        let fx_verts = self.build_fx_geometry(pose);
        if !line_verts.is_empty() || !fx_verts.is_empty() {
            queue.write_buffer(
                &self.line_uniform_buf,
                0,
                bytemuck::bytes_of(&LineUniforms {
                    view_proj: vp.to_cols_array_2d(),
                    camera_pos: [
                        pose.position[0],
                        pose.position[1],
                        pose.position[2],
                        target_is_srgb,
                    ],
                }),
            );
        }
        let line_buf = if !line_verts.is_empty() {
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("hybrid-line-verts"),
                    contents: bytemuck::cast_slice(&line_verts),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
            )
        } else {
            None
        };
        let fx_buf = if !fx_verts.is_empty() {
            Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("hybrid-fx-verts"),
                    contents: bytemuck::cast_slice(&fx_verts),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
            )
        } else {
            None
        };

        // Ensure per-item, per-primitive uniform buffers & update transforms so instanced `.glb` meshes never clobber each other.
        let lit_mode = if self.shading == HybridShading::Lit {
            1.0
        } else {
            0.0
        };
        let draw_mist = self.prepare_mist_uniforms(queue, &vp, target_is_srgb);
        let mut draw_list: Vec<(String, String)> = Vec::new();
        if matches!(
            self.view_mode,
            HybridViewMode::Hybrid | HybridViewMode::Meshes
        ) {
            for item in &self.items {
                if item.display != ObjectDisplayMode::Mesh {
                    continue;
                }
                let Some(rel) = item.glb_rel.as_deref() else {
                    continue;
                };
                let Some(mesh) = self.mesh_cache.get(rel) else {
                    continue;
                };
                let needs_slot = self
                    .item_uniforms
                    .get(&item.id)
                    .is_none_or(|s| s.glb_rel != rel || s.prims.len() != mesh.primitives.len());
                if needs_slot {
                    let mut prims = Vec::with_capacity(mesh.primitives.len());
                    for prim in &mesh.primitives {
                        let sampler = self
                            .sampler_cache
                            .entry(prim.sampler_key)
                            .or_insert_with(|| create_glb_sampler(device, prim.sampler_key));
                        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("hybrid-item-uniform"),
                            size: std::mem::size_of::<MeshUniforms>() as u64,
                            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hybrid-item-bg"),
                            layout: &self.mesh_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: uniform_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(&prim.tex_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::Sampler(sampler),
                                },
                            ],
                        });
                        prims.push(ItemPrimSlot {
                            uniform_buf,
                            bind_group,
                        });
                    }
                    self.item_uniforms.insert(
                        item.id.clone(),
                        ItemUniformSlot {
                            glb_rel: rel.to_string(),
                            prims,
                        },
                    );
                }
                let model = self.item_model_matrix(item, phase_rad);
                let normal_mat = inverse_transpose_3x3(model);
                let tint = item
                    .tint_rgb
                    .map(|c| {
                        [
                            srgb_ch_to_linear(c[0]),
                            srgb_ch_to_linear(c[1]),
                            srgb_ch_to_linear(c[2]),
                            1.0,
                        ]
                    })
                    .unwrap_or([1.0, 1.0, 1.0, 1.0]);
                let (w_lo, w_hi) = self.item_world_bounds(item);
                let item_center = Vec3::new(
                    0.5 * (w_lo[0] + w_hi[0]),
                    0.5 * (w_lo[1] + w_hi[1]),
                    0.5 * (w_lo[2] + w_hi[2]),
                );
                let (pt_count, pt_pos, pt_col) = select_item_point_lights(
                    &self.effects.lights,
                    item_center,
                    phase_rad,
                    self.effects.light_boost,
                );
                let is_light_prop = is_light_prop_type(
                    item.prompt
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or(&item.label),
                );
                let (item_brightness, lit_glow) = if is_light_prop {
                    let sway_phase = item.sway_phase.unwrap_or(0.0);
                    let wave = 0.55 * (phase_rad * 2.0 + sway_phase).sin()
                        + 0.30 * (phase_rad * 4.0 + sway_phase * 1.7).sin()
                        + 0.15 * (phase_rad * 6.0).cos();
                    let boost = self.effects.light_boost.clamp(0.1, 3.0).min(1.8);
                    let pulse = (1.0 + 0.34 * wave).max(0.75) * boost;
                    if self.shading == HybridShading::Lit {
                        let glow_amt = ((pulse - 0.65) * 0.55).max(0.0) * self.brightness;
                        (self.brightness, glow_amt)
                    } else {
                        (self.brightness * (0.95 + 0.25 * pulse), 0.0)
                    }
                } else {
                    (self.brightness, 0.0)
                };
                let slot = &self.item_uniforms[&item.id];
                for (prim, prim_slot) in mesh.primitives.iter().zip(slot.prims.iter()) {
                    let (alpha_cutoff, is_blend) = match prim.alpha_mode {
                        GlbAlphaMode::Opaque => (-1.0, 0.0),
                        GlbAlphaMode::Mask(c) => (c, 0.0),
                        GlbAlphaMode::Blend => (-1.0, 1.0),
                    };
                    let u = MeshUniforms {
                        view_proj: vp.to_cols_array_2d(),
                        model: model.to_cols_array_2d(),
                        params: [item_brightness, lit_mode, 1.0, pt_count as f32],
                        tint,
                        normal_mat_c0: normal_mat.x_axis.extend(0.0).to_array(),
                        normal_mat_c1: normal_mat.y_axis.extend(0.0).to_array(),
                        normal_mat_c2: normal_mat.z_axis.extend(0.0).to_array(),
                        base_color_factor: prim.base_color_factor,
                        shading_flags: [alpha_cutoff, target_is_srgb, is_blend, lit_glow],
                        point_lights_pos: pt_pos,
                        point_lights_col: pt_col,
                    };
                    queue.write_buffer(&prim_slot.uniform_buf, 0, bytemuck::bytes_of(&u));
                }
                draw_list.push((item.id.clone(), rel.to_string()));
            }
        }

        let color_view = self.color_view.as_ref().expect("color target ensured");
        let depth_view = self.depth_view.as_ref().expect("depth target ensured");
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hybrid-encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hybrid-main-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(self.clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // 1. Opaque & masked `.glb` primitives (skipped when wireframe mode replaces solid fill)
            if !self.wireframe && !draw_list.is_empty() {
                pass.set_pipeline(&self.mesh_pipeline);
                for (item_id, rel) in &draw_list {
                    if let (Some(mesh), Some(slot)) =
                        (self.mesh_cache.get(rel), self.item_uniforms.get(item_id))
                    {
                        for (prim, prim_slot) in mesh.primitives.iter().zip(slot.prims.iter()) {
                            if prim.alpha_mode != GlbAlphaMode::Blend && prim.index_count > 0 {
                                pass.set_bind_group(0, &prim_slot.bind_group, &[]);
                                pass.set_vertex_buffer(0, prim.vertex_buf.slice(..));
                                pass.set_index_buffer(
                                    prim.index_buf.slice(..),
                                    wgpu::IndexFormat::Uint32,
                                );
                                pass.draw_indexed(0..prim.index_count, 0, 0..1);
                            }
                        }
                    }
                }
            }

            // 2. Depth-tested Gaussian splats
            match self.view_mode {
                HybridViewMode::Fused => {
                    if let Some(fused) = &self.fused_splats {
                        fused.draw_depth_tested(&mut pass);
                    } else {
                        self.street_splats.draw_depth_tested(&mut pass);
                    }
                }
                HybridViewMode::Street => {
                    self.street_splats.draw_depth_tested(&mut pass);
                }
                HybridViewMode::Hybrid => {
                    if self.use_composed_splats {
                        self.composed_splats.draw_depth_tested(&mut pass);
                    } else {
                        self.street_splats.draw_depth_tested(&mut pass);
                    }
                }
                HybridViewMode::Meshes => {}
            }

            // 2b. Alpha-blended `.glb` primitives (depth-tested against opaque meshes, composited over splats)
            if !self.wireframe && !draw_list.is_empty() {
                pass.set_pipeline(&self.mesh_blend_pipeline);
                for (item_id, rel) in &draw_list {
                    if let (Some(mesh), Some(slot)) =
                        (self.mesh_cache.get(rel), self.item_uniforms.get(item_id))
                    {
                        for (prim, prim_slot) in mesh.primitives.iter().zip(slot.prims.iter()) {
                            if prim.alpha_mode == GlbAlphaMode::Blend && prim.index_count > 0 {
                                pass.set_bind_group(0, &prim_slot.bind_group, &[]);
                                pass.set_vertex_buffer(0, prim.vertex_buf.slice(..));
                                pass.set_index_buffer(
                                    prim.index_buf.slice(..),
                                    wgpu::IndexFormat::Uint32,
                                );
                                pass.draw_indexed(0..prim.index_count, 0, 0..1);
                            }
                        }
                    }
                }
            }

            // 2c. Drifting periodic FBM atmospheric mist planes (after splats & blended meshes, before overlays & additive light FX).
            if draw_mist {
                pass.set_pipeline(&self.mist_pipeline);
                pass.set_vertex_buffer(0, self.mist_quad_vb.slice(..));
                pass.set_index_buffer(self.mist_quad_ib.slice(..), wgpu::IndexFormat::Uint32);
                for bg in &self.mist_bind_groups {
                    pass.set_bind_group(0, bg, &[]);
                    pass.draw_indexed(0..MIST_QUAD_INDICES.len() as u32, 0, 0..1);
                }
            }

            // 3. Selection boxes, camera path overlays & transformed per-item wireframes
            if let Some(buf) = &line_buf {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_bind_group(0, &self.line_bind_group, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..line_verts.len() as u32, 0..1);
            }
            if self.wireframe && !draw_list.is_empty() {
                pass.set_pipeline(&self.wire_mesh_pipeline);
                for (item_id, rel) in &draw_list {
                    if let (Some(mesh), Some(slot)) =
                        (self.mesh_cache.get(rel), self.item_uniforms.get(item_id))
                    {
                        for (prim, prim_slot) in mesh.primitives.iter().zip(slot.prims.iter()) {
                            if prim.wire_count > 0 {
                                pass.set_bind_group(0, &prim_slot.bind_group, &[]);
                                pass.set_vertex_buffer(0, prim.vertex_buf.slice(..));
                                pass.set_index_buffer(
                                    prim.wire_buf.slice(..),
                                    wgpu::IndexFormat::Uint32,
                                );
                                pass.draw_indexed(0..prim.wire_count, 0, 0..1);
                            }
                        }
                    }
                }
            }

            // 4. Additive volumetric light halos, starbursts, ray cones & blades
            if let Some(buf) = &fx_buf {
                pass.set_pipeline(&self.fx_pipeline);
                pass.set_bind_group(0, &self.line_bind_group, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..fx_verts.len() as u32, 0..1);
            }
        }
        queue.submit(Some(encoder.finish()));
        Ok(self.color_view.as_ref().expect("color view ensured"))
    }

    /// Render the complete Hybrid 3D scene into an offscreen RGBA8 buffer (for MP4 export or tests).
    pub fn render_offscreen_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pose: &CameraPose,
        size: (u32, u32),
    ) -> Result<Vec<u8>, RenderError> {
        let (width, height) = size;
        let _ = self.render_to_color_view(device, queue, pose, size, true)?;
        let target_tex = self.color_texture.as_ref().expect("color texture ensured");

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hybrid-readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hybrid-readback-encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RenderError::BufferMap(e.to_string()))?;
        rx.recv()
            .map_err(|e| RenderError::BufferMap(e.to_string()))?
            .map_err(|e| RenderError::BufferMap(e.to_string()))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RenderError::BufferMap(e.to_string()))?;
        let mut rgba = Vec::with_capacity((unpadded * height) as usize);
        for row in 0..height as usize {
            let start = row * padded as usize;
            let end = start + unpadded as usize;
            rgba.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        staging.unmap();
        Ok(rgba)
    }

    fn item_model_matrix(&self, item: &HybridItemState, phase_rad: f32) -> Mat4 {
        let mut mat = Mat4::IDENTITY;
        if item.is_instance {
            let rot_y = Mat4::from_rotation_y(item.yaw_deg.to_radians());
            let scale = Mat4::from_scale(Vec3::new(
                item.base_scale[0].max(0.01),
                item.base_scale[1].max(0.01),
                item.base_scale[2].max(0.01),
            ));
            let trans = Mat4::from_translation(Vec3::from_array(item.base_pos));
            mat = trans * rot_y * scale;
        } else if (item.length_factor - 1.0).abs() > 1e-3 {
            // Front-anchored longitudinal stretch along axis_long about z_front.
            let axis = Vec3::from_array(item.axis_long).normalize_or(Vec3::Z);
            let k = item.length_factor - 1.0;
            let s = Mat3::IDENTITY
                + Mat3::from_cols(
                    axis * (axis.x * k),
                    axis * (axis.y * k),
                    axis * (axis.z * k),
                );
            let pivot = Vec3::new(0.0, 0.0, item.z_front);
            let m3 = Mat4::from_mat3(s);
            mat = Mat4::from_translation(pivot) * m3 * Mat4::from_translation(-pivot);
        }

        // Periodic dual-axis Z+X wind sway anchored at OpenCV top (bounds_min.y) for hanging props, bottom otherwise.
        let local_idx = self
            .items
            .iter()
            .filter(|it| it.is_instance == item.is_instance)
            .position(|it| it.id == item.id)
            .unwrap_or(0);
        if let Some((angle_z, angle_x)) = compute_item_sway_angles(
            item,
            local_idx,
            phase_rad,
            self.effects.wind_sway,
            self.effects.wind_object_types.as_deref(),
        ) {
            let pivot_y = if item.pivot.eq_ignore_ascii_case("top") {
                item.bounds_min[1]
            } else {
                item.bounds_max[1]
            };
            let cx = 0.5 * (item.bounds_min[0] + item.bounds_max[0]);
            let cz = 0.5 * (item.bounds_min[2] + item.bounds_max[2]);
            let pivot = Vec3::new(cx, pivot_y, cz);
            let sway = Mat4::from_translation(pivot)
                * Mat4::from_rotation_z(angle_z)
                * Mat4::from_rotation_x(angle_x)
                * Mat4::from_translation(-pivot);
            mat = sway * mat;
        }
        mat
    }

    /// Return `(angle_z, angle_x)` wind sway radians applied to `item_id` at `phase_rad`, or `(0.0, 0.0)` when disabled.
    pub fn item_sway_angles_at(&self, item_id: &str, phase_rad: f32) -> Option<(f32, f32)> {
        let item = self.items.iter().find(|it| it.id == item_id)?;
        let local_idx = self
            .items
            .iter()
            .filter(|it| it.is_instance == item.is_instance)
            .position(|it| it.id == item.id)
            .unwrap_or(0);
        Some(
            compute_item_sway_angles(
                item,
                local_idx,
                phase_rad,
                self.effects.wind_sway,
                self.effects.wind_object_types.as_deref(),
            )
            .unwrap_or((0.0, 0.0)),
        )
    }

    /// Return the live column-major 4×4 OpenCV model matrix for `item_id` at `phase_rad`.
    pub fn item_model_matrix_cols(&self, item_id: &str, phase_rad: f32) -> Option<[[f32; 4]; 4]> {
        let item = self.items.iter().find(|it| it.id == item_id)?;
        Some(self.item_model_matrix(item, phase_rad).to_cols_array_2d())
    }

    fn prepare_mist_uniforms(&self, queue: &wgpu::Queue, vp: &Mat4, target_is_srgb: f32) -> bool {
        let mist = &self.effects.mist;
        let base_density = if mist.density.is_finite() {
            mist.density.max(0.0)
        } else {
            0.35
        };
        if !mist.enabled || base_density <= 1e-6 {
            return false;
        }
        let z_near = if mist.depth_near_m.is_finite() && mist.depth_near_m > 0.0 {
            mist.depth_near_m.max(5.0)
        } else {
            15.0
        };
        let z_far = if mist.depth_far_m.is_finite() && mist.depth_far_m > 0.0 {
            mist.depth_far_m.max(z_near + 8.0)
        } else {
            (z_near + 8.0).max(90.0)
        };
        let y_off = if mist.height_offset_m.is_finite() {
            mist.height_offset_m
        } else {
            0.0
        };
        let fov_deg = if self.default_fov_deg.is_finite() && self.default_fov_deg > 1.0 {
            self.default_fov_deg.clamp(5.0, 140.0)
        } else {
            40.0
        };
        let fov_rad = fov_deg.to_radians();
        let aspect = if self.image_hw[0] > 0 && self.image_hw[1] > 0 {
            self.image_hw[1] as f32 / (self.image_hw[0].max(1) as f32)
        } else {
            1.77
        };
        let dur = self.effects.loop_duration_s.max(0.5);
        let cycles = if mist.speed.is_finite() && mist.speed > 0.0 {
            mist.speed.round().max(1.0)
        } else {
            1.0
        };
        let phase = (TAU * cycles * self.anim_time_s / dur).rem_euclid(TAU);
        let vp_arr = vp.to_cols_array_2d();
        let color = [mist.color_rgb[0], mist.color_rgb[1], mist.color_rgb[2], 1.0];
        for (i, buf) in self.mist_uniform_bufs.iter().enumerate() {
            let frac = (i as f32 + 0.35) / MIST_LAYER_COUNT as f32;
            let z = z_near + (z_far - z_near) * frac;
            let vis_h = 2.0 * z * (fov_rad * 0.5).tan();
            let vis_w = vis_h * aspect;
            // OpenCV (+Y down, +Z forward): glTF (0, y_off + vis_h * 0.04 * (i - 1), -z) -> cv (0, -y, z).
            let pos_cv = Vec3::new(0.0, -(y_off + vis_h * 0.04 * (i as f32 - 1.0)), z);
            let scale = Vec3::new(vis_w * 1.35, vis_h * 0.38, 1.0);
            let model = Mat4::from_translation(pos_cv) * Mat4::from_scale(scale);
            let layer_density = base_density * (0.45 + 0.25 * frac);
            let u = MistUniforms {
                view_proj: vp_arr,
                model: model.to_cols_array_2d(),
                params: [phase, layer_density, (i + 1) as f32, target_is_srgb],
                color,
            };
            queue.write_buffer(buf, 0, bytemuck::bytes_of(&u));
        }
        true
    }

    fn current_phase_rad(&self) -> f32 {
        let loop_dur = self.effects.loop_duration_s.max(0.5);
        TAU * (self.anim_time_s / loop_dur)
    }

    /// Return the live world-space OpenCV AABB for `item` after model transform, stretch, and sway.
    pub fn item_world_bounds(&self, item: &HybridItemState) -> ([f32; 3], [f32; 3]) {
        let mesh_bounds = item
            .glb_rel
            .as_deref()
            .and_then(|rel| self.mesh_cache.get(rel))
            .map(|m| (m.bounds_min, m.bounds_max));
        let (lo, hi) = match mesh_bounds {
            Some(b) => b,
            None if item.is_instance => return (item.bounds_min, item.bounds_max),
            None => (item.bounds_min, item.bounds_max),
        };
        let model = self.item_model_matrix(item, self.current_phase_rad());
        let mut w_lo = [f32::INFINITY; 3];
        let mut w_hi = [f32::NEG_INFINITY; 3];
        for x in [lo[0], hi[0]] {
            for y in [lo[1], hi[1]] {
                for z in [lo[2], hi[2]] {
                    let p = model.transform_point3(Vec3::new(x, y, z));
                    for axis in 0..3 {
                        w_lo[axis] = w_lo[axis].min(p[axis]);
                        w_hi[axis] = w_hi[axis].max(p[axis]);
                    }
                }
            }
        }
        (w_lo, w_hi)
    }

    /// Return the number of overlay line vertices (object AABBs, light ring, and camera path) for the current state.
    pub fn overlay_line_count(&self) -> usize {
        self.build_overlay_lines(None).len()
    }

    fn build_overlay_lines(&self, pose: Option<&CameraPose>) -> Vec<LineVertex> {
        let mut out = Vec::new();
        let acc = [
            self.accent_rgb[0],
            self.accent_rgb[1],
            self.accent_rgb[2],
            0.95,
        ];
        let hov = [
            self.accent_rgb[0],
            self.accent_rgb[1],
            self.accent_rgb[2],
            0.45,
        ];

        if matches!(
            self.view_mode,
            HybridViewMode::Hybrid | HybridViewMode::Meshes
        ) {
            if let Some(sel_id) = &self.selected_id {
                if let Some(item) = self
                    .items
                    .iter()
                    .find(|i| &i.id == sel_id && i.display == ObjectDisplayMode::Mesh)
                {
                    let (lo, hi) = self.item_world_bounds(item);
                    push_aabb_lines(&mut out, lo, hi, acc);
                }
            }
            if let Some(hov_id) = &self.hovered_id {
                if self.selected_id.as_deref() != Some(hov_id.as_str()) {
                    if let Some(item) = self
                        .items
                        .iter()
                        .find(|i| &i.id == hov_id && i.display == ObjectDisplayMode::Mesh)
                    {
                        let (lo, hi) = self.item_world_bounds(item);
                        push_aabb_lines(&mut out, lo, hi, hov);
                    }
                }
            }
        }

        // Circular selection ring around the selected light emitter (billboarded when pose is supplied).
        if let Some(sel_light_id) = &self.selected_light_id {
            if let Some(light) = self.effects.lights.iter().find(|l| &l.id == sel_light_id) {
                let base_pos = Vec3::from_array(light.position_cv);
                let radius_m = light.radius_m.max(0.25);
                let ring_r = (radius_m * 1.1).max(0.65) * 0.5;
                let (center, right, up) = if let Some(p) = pose {
                    let cam_pos = Vec3::from_array(p.position);
                    let to_cam = cam_pos - base_pos;
                    let dist = to_cam.length().max(0.1);
                    let cam_dir = to_cam / dist;
                    let halo_bias = (dist * 0.1).min((radius_m * 0.6).max(0.35));
                    let rot = crate::renderer::opencv_look_at_rot(p.position, p.target);
                    (base_pos + cam_dir * halo_bias, rot.row(0), -rot.row(1))
                } else {
                    (base_pos, Vec3::X, Vec3::NEG_Y)
                };
                push_ring_lines(&mut out, center, right, up, ring_r, acc);
            }
        }

        // Camera path spline preview overlay (converted from glTF Y-up back to OpenCV coords).
        if self.camera_path_points.len() >= 2 {
            for pair in self.camera_path_points.windows(2) {
                let a = gltf_to_cv_pos(pair[0]);
                let b = gltf_to_cv_pos(pair[1]);
                out.push(LineVertex { pos: a, color: acc });
                out.push(LineVertex { pos: b, color: acc });
            }
        }
        out
    }

    fn build_fx_geometry(&self, pose: &CameraPose) -> Vec<FxVertex> {
        build_fx_geometry_from_lights(
            &self.effects.lights,
            pose,
            self.effects.light_boost,
            self.effects.ray_speed,
            self.anim_time_s,
            self.effects.loop_duration_s,
        )
    }

    fn screen_ray(&self, pose: &CameraPose, size: (u32, u32), norm_xy: [f32; 2]) -> (Vec3, Vec3) {
        let vp = Self::view_proj_matrix(pose, size.0, size.1);
        let inv_vp = vp.inverse();
        let ndc_x = norm_xy[0] * 2.0 - 1.0;
        let ndc_y = 1.0 - norm_xy[1] * 2.0;
        let near4 = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far4 = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let orig = near4.truncate() / near4.w.max(1e-6);
        let far = far4.truncate() / far4.w.max(1e-6);
        let dir = (far - orig).normalize_or(Vec3::Z);
        (orig, dir)
    }

    fn pick_object_hit(
        &self,
        pose: &CameraPose,
        size: (u32, u32),
        norm_xy: [f32; 2],
    ) -> Option<(f32, String)> {
        if !matches!(
            self.view_mode,
            HybridViewMode::Hybrid | HybridViewMode::Meshes
        ) {
            return None;
        }
        let (orig, dir) = self.screen_ray(pose, size, norm_xy);
        let phase_rad = self.current_phase_rad();

        let mut best: Option<(f32, &str)> = None;
        for item in &self.items {
            if item.display != ObjectDisplayMode::Mesh {
                continue;
            }
            let (w_lo, w_hi) = self.item_world_bounds(item);
            let Some(aabb_t) = ray_aabb_intersect(orig, dir, w_lo, w_hi) else {
                continue;
            };
            if best.is_some_and(|(bt, _)| aabb_t >= bt) {
                continue;
            }
            let hit_t = if let Some(mesh) = item
                .glb_rel
                .as_deref()
                .and_then(|rel| self.mesh_cache.get(rel))
            {
                let model = self.item_model_matrix(item, phase_rad);
                let det = model.determinant();
                if !det.is_finite() || det.abs() <= 1e-8 {
                    continue;
                }
                let inv_model = model.inverse();
                let local_orig = inv_model.transform_point3(orig);
                let local_dir_raw = inv_model.transform_vector3(dir);
                let local_dir_len = local_dir_raw.length();
                if !local_dir_len.is_finite() || local_dir_len <= 1e-8 {
                    continue;
                }
                let local_dir = local_dir_raw / local_dir_len;
                let mut best_local: Option<f32> = None;
                for prim in &mesh.primitives {
                    for &tri in &prim.triangles {
                        if let Some(t) = ray_triangle_moller_trumbore(local_orig, local_dir, tri) {
                            if best_local.is_none_or(|bt| t < bt) {
                                best_local = Some(t);
                            }
                        }
                    }
                }
                best_local.map(|t| t / local_dir_len)
            } else {
                Some(aabb_t)
            };
            if let Some(t) = hit_t {
                if best.is_none_or(|(bt, _)| t < bt) {
                    best = Some((t, &item.id));
                }
            }
        }
        best.map(|(t, id)| (t, id.to_string()))
    }

    /// Live ray-AABB broad-phase + Möller–Trumbore triangle picking returning the closest hit item ID.
    pub fn pick_object(
        &self,
        pose: &CameraPose,
        size: (u32, u32),
        norm_xy: [f32; 2],
    ) -> Option<String> {
        self.pick_object_hit(pose, size, norm_xy).map(|(_, id)| id)
    }

    /// Raycast meshes via Möller–Trumbore picking, else intersect the `z = pivot_depth_m` OpenCV plane.
    pub fn pick_world_point(
        &self,
        pose: &CameraPose,
        size: (u32, u32),
        cursor_px: (f32, f32),
    ) -> Option<[f32; 3]> {
        if size.0 == 0 || size.1 == 0 || !cursor_px.0.is_finite() || !cursor_px.1.is_finite() {
            return None;
        }
        let norm_xy = [cursor_px.0 / size.0 as f32, cursor_px.1 / size.1 as f32];
        let (orig, dir) = self.screen_ray(pose, size, norm_xy);
        if let Some((hit_t, _)) = self.pick_object_hit(pose, size, norm_xy) {
            if hit_t.is_finite() && hit_t > 0.0 {
                return Some((orig + dir * hit_t).to_array());
            }
        }
        let plane_z = self.pivot_depth_m.max(0.5);
        let max_t = (plane_z * 4.0).clamp(40.0, 180.0);
        if dir.z.abs() > 1e-5 {
            let t = (plane_z - orig.z) / dir.z;
            if t.is_finite() && t > 0.0 && t <= max_t {
                return Some((orig + dir * t).to_array());
            }
        }
        let fallback_dist = plane_z.clamp(4.0, 180.0);
        Some((orig + dir * fallback_dist).to_array())
    }

    /// Project the active selected or hovered object's label anchor into viewport pixel coordinates.
    pub fn project_active_tag(&self, pose: &CameraPose, size: (u32, u32)) -> Option<ProjectedTag> {
        if !matches!(
            self.view_mode,
            HybridViewMode::Hybrid | HybridViewMode::Meshes
        ) {
            return None;
        }
        let (id, selected) = if let Some(sel) = &self.selected_id {
            (sel, true)
        } else if let Some(hov) = &self.hovered_id {
            (hov, false)
        } else {
            return None;
        };
        let item = self.items.iter().find(|i| &i.id == id)?;
        if item.display != ObjectDisplayMode::Mesh {
            return None;
        }
        let (lo, hi) = self.item_world_bounds(item);
        let anchor = Vec3::new(0.5 * (lo[0] + hi[0]), lo[1], 0.5 * (lo[2] + hi[2]));
        let vp = Self::view_proj_matrix(pose, size.0, size.1);
        let clip = vp * anchor.extend(1.0);
        if clip.w <= 0.01 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.x.abs() > 1.2 || ndc.y.abs() > 1.2 {
            return None;
        }
        Some(ProjectedTag {
            id: item.id.clone(),
            x: (ndc.x * 0.5 + 0.5) * size.0 as f32,
            y: (0.5 - ndc.y * 0.5) * size.1 as f32,
            depth_m: item.depth_m,
            selected,
        })
    }
}

fn build_fx_lights(lights: &[LightEmitter], phase_rad: f32, light_boost: f32) -> Vec<SplatFxLight> {
    let boost = light_boost.clamp(0.1, 3.0);
    let mut out = Vec::new();
    for l in lights {
        if !l.enabled {
            continue;
        }
        let speed = l.speed.max(1.0).round().max(1.0);
        let factor = eval_light_factor(l, phase_rad * speed + l.phase);
        if factor <= 0.001 {
            continue;
        }
        out.push(SplatFxLight {
            pos_and_radius: [
                l.position_cv[0],
                l.position_cv[1],
                l.position_cv[2],
                (l.radius_m.max(0.25) * 1.45).max(0.5),
            ],
            color_and_energy: [
                l.color_rgb[0],
                l.color_rgb[1],
                l.color_rgb[2],
                (factor * 0.62 * boost).max(0.05),
            ],
        });
        if out.len() >= 64 {
            break;
        }
    }
    out
}

fn eval_light_phase(light: &LightEmitter, time_s: f32, loop_dur_s: f32) -> f32 {
    let dur = loop_dur_s.max(0.5);
    let cycles = light.speed.max(1.0).round().max(1.0);
    TAU * cycles * time_s / dur + light.phase
}

fn eval_ray_phase(
    light: &LightEmitter,
    time_s: f32,
    loop_dur_s: f32,
    global_ray_speed: f32,
) -> f32 {
    let dur = loop_dur_s.max(0.5);
    let base_cycles = light.speed.max(1.0).round().max(1.0);
    let local_ray = if light.ray_speed.is_finite() {
        light.ray_speed.max(0.0)
    } else {
        1.0
    };
    TAU * base_cycles * local_ray * global_ray_speed.max(0.0) * time_s / dur + light.phase
}

fn eval_light_factor(light: &LightEmitter, phase: f32) -> f32 {
    if !light.enabled {
        return 0.0;
    }
    let p = light.phase;
    let amp = light.amplitude.max(0.0);
    let base = light.intensity.max(0.0);
    match light.preset.as_str() {
        "lantern_flicker" => {
            let wave = 0.5 * phase.sin()
                + 0.3 * (2.0 * phase + 0.7 * p).sin()
                + 0.2 * (3.0 * phase + 1.9 * p).sin();
            (base * (1.0 + amp * wave)).max(0.0)
        }
        "headlight_flare" => {
            let shimmer = 0.65 * phase.sin()
                + 0.25 * (2.0 * phase - p).cos()
                + 0.1 * (3.0 * phase + 0.5 * p).sin();
            (base * (1.0 + amp * shimmer)).max(0.0)
        }
        "taillight_glow" => {
            let pulse = 0.75 * phase.sin() + 0.25 * (2.0 * phase).sin();
            (base * (1.0 + amp * pulse)).max(0.0)
        }
        "streetlight_shimmer" => {
            let twinkle = 0.65 * phase.sin() + 0.35 * (3.0 * phase).sin();
            (base * (1.0 + amp * twinkle)).max(0.0)
        }
        "traffic_blink" => {
            let s = 0.5 + 0.5 * phase.sin();
            let pulse = s * s * (3.0 - 2.0 * s);
            (base * (1.0 - amp + amp * 1.45 * pulse)).max(0.0)
        }
        _ => base,
    }
}

/// Exact OpenCV conversion of `lightFx.js::computeBeamDirectionGltf`.
fn compute_beam_dir_cv(light: &LightEmitter) -> Vec3 {
    let is_headlight = light.kind == "headlight" || light.preset == "headlight_flare";
    let (dx, dy, dz) = if is_headlight {
        let yaw = light.cone_yaw_deg.to_radians();
        let pitch = (-10.0 + light.cone_pitch_deg)
            .clamp(-70.0, 70.0)
            .to_radians();
        let cp = pitch.cos();
        // glTF (sin(yaw)*cp, sin(p), cos(yaw)*cp) -> OpenCV (x, -y, -z)
        (yaw.sin() * cp, -pitch.sin(), -yaw.cos() * cp)
    } else {
        let yaw = light.cone_yaw_deg.clamp(-75.0, 75.0).to_radians();
        let pitch = light.cone_pitch_deg.clamp(-75.0, 75.0).to_radians();
        let cp = pitch.cos();
        // glTF (sin(yaw)*cp, -cp*cos(yaw), sin(p)) -> OpenCV (x, -y, -z)
        (yaw.sin() * cp, cp * yaw.cos(), -pitch.sin())
    };
    Vec3::new(dx, dy, dz).normalize_or(Vec3::new(0.0, 0.17, -0.98))
}

/// Return `(cone_vertex_count, blade_vertex_count)` emitted for `lights` at `pose`.
pub fn build_fx_geometry_for_test(
    lights: &[LightEmitter],
    pose: &CameraPose,
    light_boost: f32,
    ray_speed: f32,
    anim_time_s: f32,
    loop_duration_s: f32,
) -> (usize, usize) {
    let verts = build_fx_geometry_from_lights(
        lights,
        pose,
        light_boost,
        ray_speed,
        anim_time_s,
        loop_duration_s,
    );
    let cones = verts
        .iter()
        .filter(|v| (v.params[0] - 1.0).abs() < 0.25)
        .count();
    let blades = verts
        .iter()
        .filter(|v| (v.params[0] - 2.0).abs() < 0.25)
        .count();
    (cones, blades)
}

/// Return the unit beam direction in OpenCV space for `light` (unclamped `±180°` yaw for headlights).
pub fn beam_direction_cv(light: &LightEmitter) -> [f32; 3] {
    compute_beam_dir_cv(light).to_array()
}

fn build_fx_geometry_from_lights(
    lights: &[LightEmitter],
    pose: &CameraPose,
    light_boost: f32,
    global_ray_speed: f32,
    anim_time_s: f32,
    loop_duration_s: f32,
) -> Vec<FxVertex> {
    if lights.is_empty() {
        return Vec::new();
    }
    let rot = crate::renderer::opencv_look_at_rot(pose.position, pose.target);
    let cam_right = rot.row(0);
    let cam_up = -rot.row(1);
    let cam_pos = Vec3::from_array(pose.position);
    let loop_dur = loop_duration_s.max(0.5);
    let boost = light_boost.clamp(0.1, 3.0);
    let global_ray_spd = global_ray_speed.clamp(0.0, 4.0);
    let mut out = Vec::with_capacity(lights.len() * 64);

    for light in lights {
        if !light.enabled {
            continue;
        }
        let phase = eval_light_phase(light, anim_time_s, loop_dur);
        let ray_phase = eval_ray_phase(light, anim_time_s, loop_dur, global_ray_spd);
        let factor = eval_light_factor(light, phase);
        if factor <= 0.001 {
            continue;
        }
        let is_headlight = light.kind == "headlight" || light.preset == "headlight_flare";
        let is_taillight = light.kind == "taillight" || light.preset == "taillight_glow";
        let is_lantern = light.kind == "lantern" || light.preset == "lantern_flicker";
        let kind_mode = if is_headlight {
            1.0
        } else if is_lantern {
            2.0
        } else if is_taillight {
            3.0
        } else {
            0.0
        };

        let base_pos = Vec3::from_array(light.position_cv);
        let to_cam = cam_pos - base_pos;
        let dist = to_cam.length().max(0.1);
        let cam_dir = to_cam / dist;
        let radius_m = light.radius_m.max(0.25);
        let halo_size = light.halo_size.max(0.5);

        // 1. Camera-facing additive halo / starburst billboard pulled slightly toward camera.
        let halo_bias = (dist * 0.1).min((radius_m * 0.6).max(0.35));
        let h_center = base_pos + cam_dir * halo_bias;
        let base_scale = (radius_m * halo_size).max(0.55);
        let dist_floor = dist * 0.048 * halo_size.sqrt();
        let pulse_scale = 0.9 + 0.22 * factor.min(2.0);
        let boost_scale = 0.75 + 0.25 * boost.sqrt();
        let s = base_scale.max(dist_floor) * pulse_scale * boost_scale;
        let aspect_x = if is_headlight {
            1.55
        } else if is_taillight {
            1.25
        } else {
            1.0
        };
        let hw = 0.5 * s * aspect_x;
        let hh = 0.5 * s;
        let h_opacity = ((0.62 + 0.52 * factor) * boost).min(1.85);
        let h_phase = if is_headlight { ray_phase } else { phase }.rem_euclid(TAU);
        let h_col = [
            light.color_rgb[0],
            light.color_rgb[1],
            light.color_rgb[2],
            h_opacity,
        ];
        let h_params = [0.0, kind_mode, h_phase, factor];
        let p00 = (h_center - cam_right * hw - cam_up * hh).to_array();
        let p10 = (h_center + cam_right * hw - cam_up * hh).to_array();
        let p11 = (h_center + cam_right * hw + cam_up * hh).to_array();
        let p01 = (h_center - cam_right * hw + cam_up * hh).to_array();
        push_fx_quad(&mut out, p00, p10, p11, p01, h_col, h_params);

        // 2. Volumetric beam cones & headlight-only crossed axial ray blades.
        if light.cone && light.ray_intensity > 0.01 {
            let beam_bias = (dist * 0.06).min(0.35);
            let origin = base_pos + cam_dir * beam_bias;
            let fwd = compute_beam_dir_cv(light);
            let ref_up = if fwd.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
            let side = fwd.cross(ref_up).normalize_or(Vec3::X);
            let up = side.cross(fwd).normalize_or(Vec3::Y);
            let len = light.cone_length_m.max(1.0);
            let spread = len * light.cone_angle_rad.clamp(0.05, 1.2).tan();
            let kind_scale = if is_headlight { 1.0 } else { 0.62 };
            let power = factor * light.ray_intensity.max(0.0) * boost * kind_scale;
            let wrp = ray_phase.rem_euclid(TAU);

            // Outer volumetric cone (16 segments).
            let outer_col = [
                light.color_rgb[0],
                light.color_rgb[1],
                light.color_rgb[2],
                (0.26 * power).min(0.65),
            ];
            push_beam_cone(
                &mut out,
                origin,
                fwd,
                side,
                up,
                len,
                spread,
                outer_col,
                [1.0, 0.0, wrp, factor],
            );

            // Inner bright core cone matching lightFx.js (rad * 0.52, len * 0.92).
            let inner_col = [
                light.color_rgb[0],
                light.color_rgb[1],
                light.color_rgb[2],
                (0.44 * power).min(0.95),
            ];
            push_beam_cone(
                &mut out,
                origin,
                fwd,
                side,
                up,
                len * 0.92,
                spread * 0.52,
                inner_col,
                [1.0, 1.0, wrp, factor],
            );

            // Crossed tapered axial ray blades only for headlights (rad * 0.92, len * 0.98).
            if is_headlight {
                let blade_len = len * 0.98;
                let blade_spread = spread * 0.92;
                let blade_col = [
                    light.color_rgb[0],
                    light.color_rgb[1],
                    light.color_rgb[2],
                    (0.48 * power).min(1.0),
                ];
                let blade_params = [2.0, 0.0, wrp, factor];
                let apex_w = blade_spread * 0.07;
                for axis in [side, up] {
                    let b00 = (origin - axis * apex_w).to_array();
                    let b10 = (origin + axis * apex_w).to_array();
                    let tip = origin + fwd * blade_len;
                    let b11 = (tip + axis * blade_spread).to_array();
                    let b01 = (tip - axis * blade_spread).to_array();
                    push_fx_quad(&mut out, b00, b10, b11, b01, blade_col, blade_params);
                }
            }
        }
    }
    out
}

fn push_fx_quad(
    out: &mut Vec<FxVertex>,
    p00: [f32; 3],
    p10: [f32; 3],
    p11: [f32; 3],
    p01: [f32; 3],
    color_opacity: [f32; 4],
    params: [f32; 4],
) {
    let e1 = Vec3::from_array(p10) - Vec3::from_array(p00);
    let e2 = Vec3::from_array(p01) - Vec3::from_array(p00);
    let normal = e1.cross(e2).normalize_or(Vec3::NEG_Z).to_array();
    out.push(FxVertex {
        pos: p00,
        uv: [0.0, 0.0],
        color_opacity,
        params,
        normal,
    });
    out.push(FxVertex {
        pos: p10,
        uv: [1.0, 0.0],
        color_opacity,
        params,
        normal,
    });
    out.push(FxVertex {
        pos: p11,
        uv: [1.0, 1.0],
        color_opacity,
        params,
        normal,
    });
    out.push(FxVertex {
        pos: p00,
        uv: [0.0, 0.0],
        color_opacity,
        params,
        normal,
    });
    out.push(FxVertex {
        pos: p11,
        uv: [1.0, 1.0],
        color_opacity,
        params,
        normal,
    });
    out.push(FxVertex {
        pos: p01,
        uv: [0.0, 1.0],
        color_opacity,
        params,
        normal,
    });
}

#[allow(clippy::too_many_arguments)]
fn push_beam_cone(
    out: &mut Vec<FxVertex>,
    origin: Vec3,
    fwd: Vec3,
    side: Vec3,
    up: Vec3,
    len: f32,
    spread: f32,
    color_opacity: [f32; 4],
    params: [f32; 4],
) {
    const SEGS: usize = 16;
    let tip = origin + fwd * len;
    let apex_r = spread * 0.05;
    let slope = spread - apex_r;
    for i in 0..SEGS {
        let u0 = i as f32 / SEGS as f32;
        let u1 = (i + 1) as f32 / SEGS as f32;
        let a0 = u0 * TAU;
        let a1 = u1 * TAU;
        let d0 = side * a0.cos() + up * a0.sin();
        let d1 = side * a1.cos() + up * a1.sin();
        let n0 = (d0 * len - fwd * slope).normalize_or(d0).to_array();
        let n1 = (d1 * len - fwd * slope).normalize_or(d1).to_array();
        let p00 = (origin + d0 * apex_r).to_array();
        let p10 = (origin + d1 * apex_r).to_array();
        let p11 = (tip + d1 * spread).to_array();
        let p01 = (tip + d0 * spread).to_array();
        out.push(FxVertex {
            pos: p00,
            uv: [u0, 0.0],
            color_opacity,
            params,
            normal: n0,
        });
        out.push(FxVertex {
            pos: p10,
            uv: [u1, 0.0],
            color_opacity,
            params,
            normal: n1,
        });
        out.push(FxVertex {
            pos: p11,
            uv: [u1, 1.0],
            color_opacity,
            params,
            normal: n1,
        });
        out.push(FxVertex {
            pos: p00,
            uv: [u0, 0.0],
            color_opacity,
            params,
            normal: n0,
        });
        out.push(FxVertex {
            pos: p11,
            uv: [u1, 1.0],
            color_opacity,
            params,
            normal: n1,
        });
        out.push(FxVertex {
            pos: p01,
            uv: [u0, 1.0],
            color_opacity,
            params,
            normal: n0,
        });
    }
}

fn push_ring_lines(
    out: &mut Vec<LineVertex>,
    center: Vec3,
    right: Vec3,
    up: Vec3,
    radius: f32,
    color: [f32; 4],
) {
    const RING_SEGS: usize = 28;
    for i in 0..RING_SEGS {
        let a0 = (i as f32 / RING_SEGS as f32) * TAU;
        let a1 = ((i + 1) as f32 / RING_SEGS as f32) * TAU;
        let p0 = (center + (right * a0.cos() + up * a0.sin()) * radius).to_array();
        let p1 = (center + (right * a1.cos() + up * a1.sin()) * radius).to_array();
        out.push(LineVertex { pos: p0, color });
        out.push(LineVertex { pos: p1, color });
    }
}

fn push_aabb_lines(out: &mut Vec<LineVertex>, lo: [f32; 3], hi: [f32; 3], color: [f32; 4]) {
    let corners = [
        [lo[0], lo[1], lo[2]],
        [hi[0], lo[1], lo[2]],
        [hi[0], hi[1], lo[2]],
        [lo[0], hi[1], lo[2]],
        [lo[0], lo[1], hi[2]],
        [hi[0], lo[1], hi[2]],
        [hi[0], hi[1], hi[2]],
        [lo[0], hi[1], hi[2]],
    ];
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (a, b) in EDGES {
        out.push(LineVertex {
            pos: corners[a],
            color,
        });
        out.push(LineVertex {
            pos: corners[b],
            color,
        });
    }
}

fn ray_aabb_intersect(orig: Vec3, dir: Vec3, lo: [f32; 3], hi: [f32; 3]) -> Option<f32> {
    let mut tmin = 0.0_f32;
    let mut tmax = f32::INFINITY;
    for i in 0..3 {
        if dir[i].abs() <= 1e-6 {
            if orig[i] < lo[i] || orig[i] > hi[i] {
                return None;
            }
            continue;
        }
        let inv = 1.0 / dir[i];
        let mut t0 = (lo[i] - orig[i]) * inv;
        let mut t1 = (hi[i] - orig[i]) * inv;
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
        }
        tmin = tmin.max(t0);
        tmax = tmax.min(t1);
        if tmax < tmin {
            return None;
        }
    }
    Some(tmin)
}

fn ray_triangle_moller_trumbore(orig: Vec3, dir: Vec3, tri: [[f32; 3]; 3]) -> Option<f32> {
    const EPS: f32 = 1e-7;
    let v0 = Vec3::from_array(tri[0]);
    let v1 = Vec3::from_array(tri[1]);
    let v2 = Vec3::from_array(tri[2]);
    let edge1 = v1 - v0;
    let edge2 = v2 - v0;
    let h = dir.cross(edge2);
    let a = edge1.dot(h);
    if a.abs() < EPS {
        return None;
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(edge1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * edge2.dot(q);
    (t > EPS).then_some(t)
}

fn resolve_safe_rel(base_dir: &Path, rel: &str) -> Option<PathBuf> {
    if rel.contains("..") || rel.contains(':') || rel.starts_with('/') || rel.starts_with('\\') {
        return None;
    }
    let clean = rel.replace('\\', "/");
    Some(base_dir.join(clean))
}

fn load_splat_with_neg_cache(
    failed: &mut HashSet<String>,
    base_dir: &Path,
    rel: &str,
) -> Option<Spv1Scene> {
    if failed.contains(rel) {
        return None;
    }
    let Some(path) = resolve_safe_rel(base_dir, rel) else {
        failed.insert(rel.to_string());
        return None;
    };
    if !path.is_file() {
        failed.insert(rel.to_string());
        return None;
    }
    match import_scene_file(&path, DEFAULT_SPV1_LIMIT) {
        Ok(spv) => Some(spv),
        Err(e) => {
            eprintln!("[hybrid] failed to load splat {rel}: {e}");
            failed.insert(rel.to_string());
            None
        }
    }
}

fn item_from_object(o: &HybridObjectMeta, idx: usize) -> HybridItemState {
    let (_, def_phase) = default_sway_params(idx);
    HybridItemState {
        id: o.id.clone(),
        label: o.label.clone(),
        prompt: o.prompt.clone(),
        prompt_slug: o.prompt_slug.clone(),
        is_instance: false,
        depth_m: o.depth_m,
        display: resolve_initial_display(o.display.as_deref(), o.visible),
        has_mesh: o.glb.is_some(),
        has_splat: o.splat_ply.is_some(),
        cutout_applied: o.cutout_applied,
        length_factor: 1.0,
        pivot: resolve_item_pivot(o.pivot.as_deref(), o.prompt.as_deref(), &o.label),
        axis_long: o.axis_long.unwrap_or([0.0, 0.0, 1.0]),
        z_front: o.z_front.unwrap_or(o.depth_m),
        bounds_min: [-0.5, -0.5, o.depth_m - 0.5],
        bounds_max: [0.5, 0.5, o.depth_m + 0.5],
        base_pos: [0.0, 0.0, 0.0],
        base_scale: [1.0, 1.0, 1.0],
        yaw_deg: 0.0,
        tint_rgb: o.tint_rgb,
        sway_amp: o.sway_amp,
        sway_phase: o
            .sway_phase
            .filter(|p| p.is_finite() && *p != 0.0)
            .or(Some(def_phase)),
        glb_rel: o.glb.clone(),
        splat_rel: o.splat_ply.clone(),
    }
}

fn item_from_instance(i: &HybridInstanceMeta, idx: usize) -> HybridItemState {
    let (_, def_phase) = default_sway_params(idx);
    let p = i.position_gltf.map(gltf_to_cv_pos).unwrap_or(i.position_cv);
    let yaw_deg = if i.yaw_deg.abs() > 1e-4 {
        i.yaw_deg
    } else if let Some(ry) = i.rotation_y {
        -ry.to_degrees()
    } else {
        0.0
    };
    HybridItemState {
        id: i.id.clone(),
        label: i.label.clone(),
        prompt: i.prompt.clone(),
        prompt_slug: i.prompt_slug.clone(),
        is_instance: true,
        depth_m: i.depth_m,
        display: resolve_initial_display(i.display.as_deref(), i.visible),
        has_mesh: i.glb.is_some(),
        has_splat: i.splat_ply.is_some(),
        cutout_applied: i.cutout_applied,
        length_factor: 1.0,
        pivot: resolve_item_pivot(i.pivot.as_deref(), i.prompt.as_deref(), &i.label),
        axis_long: [0.0, 0.0, 1.0],
        z_front: i.depth_m,
        bounds_min: [p[0] - 0.3, p[1] - 0.3, p[2] - 0.3],
        bounds_max: [p[0] + 0.3, p[1] + 0.3, p[2] + 0.3],
        base_pos: p,
        base_scale: i.scale,
        yaw_deg,
        tint_rgb: i.tint_rgb,
        sway_amp: i.sway_amp,
        sway_phase: i
            .sway_phase
            .filter(|ph| ph.is_finite() && *ph != 0.0)
            .or(Some(def_phase)),
        glb_rel: i.glb.clone(),
        splat_rel: i.splat_ply.clone(),
    }
}

fn srgb_ch_to_linear(c: f32) -> f32 {
    let s = c.clamp(0.0, 1.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn inverse_transpose_3x3(model: Mat4) -> Mat3 {
    let m3 = Mat3::from_mat4(model);
    let det = m3.determinant();
    if det.is_finite() && det.abs() > 1e-8 {
        m3.inverse().transpose()
    } else {
        Mat3::IDENTITY
    }
}

fn select_item_point_lights(
    lights: &[LightEmitter],
    item_center: Vec3,
    phase_rad: f32,
    light_boost: f32,
) -> (usize, [[f32; 4]; 4], [[f32; 4]; 4]) {
    let boost = light_boost.clamp(0.1, 3.0);
    let mut active: Vec<(f32, [f32; 4], [f32; 4])> = Vec::new();
    for l in lights {
        if !l.enabled {
            continue;
        }
        let speed = l.speed.max(1.0).round().max(1.0);
        let factor = eval_light_factor(l, phase_rad * speed + l.phase);
        if factor <= 0.001 {
            continue;
        }
        let pos = Vec3::from_array(l.position_cv);
        let dist2 = (pos - item_center).length_squared();
        active.push((
            dist2,
            [
                l.position_cv[0],
                l.position_cv[1],
                l.position_cv[2],
                l.radius_m.max(0.25),
            ],
            [
                srgb_ch_to_linear(l.color_rgb[0]),
                srgb_ch_to_linear(l.color_rgb[1]),
                srgb_ch_to_linear(l.color_rgb[2]),
                factor * boost,
            ],
        ));
    }
    active.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut positions = [[0.0; 4]; 4];
    let mut colors = [[0.0; 4]; 4];
    let count = active.len().min(4);
    for (i, (_, p, c)) in active.into_iter().take(4).enumerate() {
        positions[i] = p;
        colors[i] = c;
    }
    (count, positions, colors)
}

fn gltf_sampler_key(sampler: &gltf::texture::Sampler<'_>) -> GlbSamplerKey {
    let map_wrap = |w: gltf::texture::WrappingMode| match w {
        gltf::texture::WrappingMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
        gltf::texture::WrappingMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
        gltf::texture::WrappingMode::Repeat => wgpu::AddressMode::Repeat,
    };
    let mag_filter = match sampler.mag_filter() {
        Some(gltf::texture::MagFilter::Nearest) => wgpu::FilterMode::Nearest,
        _ => wgpu::FilterMode::Linear,
    };
    let (min_filter, mipmap_filter) = match sampler.min_filter() {
        Some(gltf::texture::MinFilter::Nearest) => {
            (wgpu::FilterMode::Nearest, wgpu::MipmapFilterMode::Nearest)
        }
        Some(gltf::texture::MinFilter::Linear) => {
            (wgpu::FilterMode::Linear, wgpu::MipmapFilterMode::Nearest)
        }
        Some(gltf::texture::MinFilter::NearestMipmapNearest) => {
            (wgpu::FilterMode::Nearest, wgpu::MipmapFilterMode::Nearest)
        }
        Some(gltf::texture::MinFilter::LinearMipmapNearest) => {
            (wgpu::FilterMode::Linear, wgpu::MipmapFilterMode::Nearest)
        }
        Some(gltf::texture::MinFilter::NearestMipmapLinear) => {
            (wgpu::FilterMode::Nearest, wgpu::MipmapFilterMode::Linear)
        }
        _ => (wgpu::FilterMode::Linear, wgpu::MipmapFilterMode::Linear),
    };
    GlbSamplerKey {
        wrap_u: map_wrap(sampler.wrap_s()),
        wrap_v: map_wrap(sampler.wrap_t()),
        mag_filter,
        min_filter,
        mipmap_filter,
    }
}

fn create_glb_sampler(device: &wgpu::Device, key: GlbSamplerKey) -> wgpu::Sampler {
    let anisotropy_clamp = if key.mag_filter == wgpu::FilterMode::Linear
        && key.min_filter == wgpu::FilterMode::Linear
        && key.mipmap_filter == wgpu::MipmapFilterMode::Linear
    {
        4
    } else {
        1
    };
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("hybrid-albedo-sampler"),
        mag_filter: key.mag_filter,
        min_filter: key.min_filter,
        mipmap_filter: key.mipmap_filter,
        address_mode_u: key.wrap_u,
        address_mode_v: key.wrap_v,
        anisotropy_clamp,
        ..Default::default()
    })
}

fn generate_mip_chain(base_rgba: &[u8], w: u32, h: u32) -> Vec<(Vec<u8>, u32, u32)> {
    let mut levels = vec![(base_rgba.to_vec(), w, h)];
    let (mut cur_w, mut cur_h) = (w, h);
    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let prev = &levels.last().expect("at least base level").0;
        let mut next = vec![0u8; (next_w * next_h * 4) as usize];
        for y in 0..next_h {
            for x in 0..next_w {
                let sx0 = (x * 2).min(cur_w - 1);
                let sx1 = (sx0 + 1).min(cur_w - 1);
                let sy0 = (y * 2).min(cur_h - 1);
                let sy1 = (sy0 + 1).min(cur_h - 1);
                let samples = [
                    (sy0 * cur_w + sx0) as usize * 4,
                    (sy0 * cur_w + sx1) as usize * 4,
                    (sy1 * cur_w + sx0) as usize * 4,
                    (sy1 * cur_w + sx1) as usize * 4,
                ];
                let dst = (y * next_w + x) as usize * 4;
                for c in 0..4 {
                    let sum: u32 = samples.iter().map(|&off| u32::from(prev[off + c])).sum();
                    next[dst + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        levels.push((next, next_w, next_h));
        cur_w = next_w;
        cur_h = next_h;
    }
    levels
}

fn compute_composed_splat_cap(max_buffer_size: u64, max_storage_buffer_binding_size: u64) -> usize {
    let max_buf_bytes = max_buffer_size.min(max_storage_buffer_binding_size);
    let cap_from_buf = usize::try_from(max_buf_bytes / 16).unwrap_or(usize::MAX);
    MAX_COMPOSED_SPLATS.min(cap_from_buf).max(1)
}

fn validate_decoded_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Option<(Vec<u8>, u32, u32)> {
    if width == 0 || height == 0 {
        return None;
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4));
    (expected == Some(rgba.len())).then_some((rgba, width, height))
}

#[allow(clippy::too_many_arguments)]
fn append_gltf_mesh(
    mesh: &gltf::Mesh<'_>,
    world_gltf: Mat4,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    decoded_images: &mut HashMap<usize, (Vec<u8>, u32, u32)>,
    failed_images: &mut HashSet<usize>,
    out_primitives: &mut Vec<LoadedGlbPrimitive>,
    lo: &mut [f32; 3],
    hi: &mut [f32; 3],
) {
    let c = Mat4::from_diagonal(Vec4::new(1.0, -1.0, -1.0, 1.0));
    let world_cv = c * world_gltf * c;
    let normal_mat_cv = inverse_transpose_3x3(world_cv);

    for prim in mesh.primitives() {
        if prim.mode() != gltf::mesh::Mode::Triangles {
            continue;
        }
        let reader = prim.reader(|buffer| buffers.get(buffer.index()).map(|b| b.0.as_slice()));
        let Some(pos_iter) = reader.read_positions() else {
            continue;
        };
        let positions: Vec<[f32; 3]> = pos_iter.collect();
        if positions.is_empty() {
            continue;
        }
        let normals: Vec<[f32; 3]> = reader
            .read_normals()
            .map(|it| it.collect())
            .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
        let uvs: Vec<[f32; 2]> = reader
            .read_tex_coords(0)
            .map(|tc| tc.into_f32().collect())
            .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
        let colors: Vec<[f32; 4]> = reader
            .read_colors(0)
            .map(|col| col.into_rgba_f32().collect())
            .unwrap_or_else(|| vec![[1.0, 1.0, 1.0, 1.0]; positions.len()]);

        let mut vertices = Vec::with_capacity(positions.len());
        for (((p_gltf, n_gltf), uv), color) in
            positions.into_iter().zip(normals).zip(uvs).zip(colors)
        {
            // Convert glTF Y-up -> OpenCV (+X, -Y, -Z); world_cv = C * M_gltf * C with det(C) = +1.
            let p_cv_local = Vec3::from_array(gltf_to_cv_pos(p_gltf));
            let p_cv = world_cv.transform_point3(p_cv_local).to_array();
            let n_cv_local = Vec3::from_array(gltf_to_cv_pos(n_gltf));
            let n_cv = (normal_mat_cv * n_cv_local)
                .normalize_or(Vec3::NEG_Y)
                .to_array();
            vertices.push(MeshVertex {
                pos: p_cv,
                normal: n_cv,
                uv,
                color,
            });
        }

        let raw_indices: Vec<u32> = if let Some(ind_iter) = reader.read_indices() {
            ind_iter.into_u32().collect()
        } else {
            (0..vertices.len() as u32).collect()
        };
        let mut indices = Vec::with_capacity(raw_indices.len());
        let mut wire_indices = Vec::with_capacity(raw_indices.len() * 2);
        let mut triangles = Vec::with_capacity(raw_indices.len() / 3);
        for tri in raw_indices.as_chunks::<3>().0 {
            let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
            let (Some(v0), Some(v1), Some(v2)) = (
                vertices.get(i0 as usize),
                vertices.get(i1 as usize),
                vertices.get(i2 as usize),
            ) else {
                continue;
            };
            indices.extend_from_slice(&[i0, i1, i2]);
            wire_indices.extend_from_slice(&[i0, i1, i1, i2, i2, i0]);
            triangles.push([v0.pos, v1.pos, v2.pos]);
        }
        if indices.is_empty() {
            continue;
        }
        for &idx in &indices {
            let p_cv = vertices[idx as usize].pos;
            for axis in 0..3 {
                lo[axis] = lo[axis].min(p_cv[axis]);
                hi[axis] = hi[axis].max(p_cv[axis]);
            }
        }

        let mat = prim.material();
        let pbr = mat.pbr_metallic_roughness();
        let base_color_factor = pbr.base_color_factor();
        let alpha_mode = match mat.alpha_mode() {
            gltf::material::AlphaMode::Opaque => GlbAlphaMode::Opaque,
            gltf::material::AlphaMode::Mask => {
                GlbAlphaMode::Mask(mat.alpha_cutoff().unwrap_or(0.5))
            }
            gltf::material::AlphaMode::Blend => GlbAlphaMode::Blend,
        };
        let (albedo_image_idx, sampler_key, has_texture) =
            if let Some(info) = pbr.base_color_texture() {
                let tex = info.texture();
                let img_idx = tex.source().index();
                let s_key = gltf_sampler_key(&tex.sampler());
                if !decoded_images.contains_key(&img_idx) && !failed_images.contains(&img_idx) {
                    if let Some(img) = images.get(img_idx) {
                        let rgba = gltf_image_to_rgba(img);
                        if let Some(valid) = validate_decoded_rgba(img.width, img.height, rgba) {
                            decoded_images.insert(img_idx, valid);
                        } else {
                            failed_images.insert(img_idx);
                        }
                    } else {
                        failed_images.insert(img_idx);
                    }
                }
                let valid_idx = decoded_images.contains_key(&img_idx).then_some(img_idx);
                (valid_idx, s_key, valid_idx.is_some())
            } else {
                (None, GlbSamplerKey::default(), false)
            };

        out_primitives.push(LoadedGlbPrimitive {
            vertices,
            indices,
            wire_indices,
            triangles,
            albedo_image_idx,
            sampler_key,
            base_color_factor,
            alpha_mode,
            has_texture,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn walk_gltf_node(
    node: &gltf::Node<'_>,
    parent_gltf: Mat4,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    decoded_images: &mut HashMap<usize, (Vec<u8>, u32, u32)>,
    failed_images: &mut HashSet<usize>,
    out_primitives: &mut Vec<LoadedGlbPrimitive>,
    lo: &mut [f32; 3],
    hi: &mut [f32; 3],
) {
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world_gltf = parent_gltf * local;
    if let Some(mesh) = node.mesh() {
        append_gltf_mesh(
            &mesh,
            world_gltf,
            buffers,
            images,
            decoded_images,
            failed_images,
            out_primitives,
            lo,
            hi,
        );
    }
    for child in node.children() {
        walk_gltf_node(
            &child,
            world_gltf,
            buffers,
            images,
            decoded_images,
            failed_images,
            out_primitives,
            lo,
            hi,
        );
    }
}

fn load_glb_asset(path: &Path) -> Option<LoadedGlbAsset> {
    let (doc, buffers, images) = gltf::import(path).ok()?;
    let mut primitives = Vec::new();
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut decoded_images: HashMap<usize, (Vec<u8>, u32, u32)> = HashMap::new();
    let mut failed_images: HashSet<usize> = HashSet::new();

    let mut has_scene = false;
    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        has_scene = true;
        for node in scene.nodes() {
            walk_gltf_node(
                &node,
                Mat4::IDENTITY,
                &buffers,
                &images,
                &mut decoded_images,
                &mut failed_images,
                &mut primitives,
                &mut lo,
                &mut hi,
            );
        }
    }
    if !has_scene {
        for mesh in doc.meshes() {
            append_gltf_mesh(
                &mesh,
                Mat4::IDENTITY,
                &buffers,
                &images,
                &mut decoded_images,
                &mut failed_images,
                &mut primitives,
                &mut lo,
                &mut hi,
            );
        }
    }

    if primitives.is_empty() {
        return None;
    }
    Some(LoadedGlbAsset {
        primitives,
        images: decoded_images,
        bounds_min: lo,
        bounds_max: hi,
    })
}

fn gltf_image_to_rgba(img: &gltf::image::Data) -> Vec<u8> {
    match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => {
            let mut out = Vec::with_capacity((img.pixels.len() / 3) * 4);
            for rgb in img.pixels.as_chunks::<3>().0 {
                out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
            out
        }
        gltf::image::Format::R8 => {
            let mut out = Vec::with_capacity(img.pixels.len() * 4);
            for &g in &img.pixels {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        gltf::image::Format::R8G8 => {
            let mut out = Vec::with_capacity((img.pixels.len() / 2) * 4);
            for ga in img.pixels.as_chunks::<2>().0 {
                out.extend_from_slice(&[ga[0], ga[0], ga[0], ga[1]]);
            }
            out
        }
        gltf::image::Format::R16G16B16 => {
            let mut out = Vec::with_capacity((img.pixels.len() / 6) * 4);
            for px in img.pixels.as_chunks::<6>().0 {
                out.extend_from_slice(&[px[1], px[3], px[5], 255]);
            }
            out
        }
        gltf::image::Format::R16G16B16A16 => {
            let mut out = Vec::with_capacity((img.pixels.len() / 8) * 4);
            for px in img.pixels.as_chunks::<8>().0 {
                out.extend_from_slice(&[px[1], px[3], px[5], px[7]]);
            }
            out
        }
        _ => Vec::new(),
    }
}

fn upload_rgba_texture_view(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rgba: &[u8],
    w: u32,
    h: u32,
) -> wgpu::TextureView {
    // Always upload raw sRGB bytes as Rgba8Unorm; hybrid_mesh.wgsl decodes sRGB -> linear once.
    let mips = generate_mip_chain(rgba, w, h);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hybrid-albedo"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: mips.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (mip_level, (bytes, mw, mh)) in mips.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: mip_level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(mw * 4),
                rows_per_image: Some(*mh),
            },
            wgpu::Extent3d {
                width: *mw,
                height: *mh,
                depth_or_array_layers: 1,
            },
        );
    }
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn upload_glb_mesh(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sampler_cache: &mut HashMap<GlbSamplerKey, wgpu::Sampler>,
    asset: LoadedGlbAsset,
) -> GpuMesh {
    let mut uploaded_views: HashMap<usize, wgpu::TextureView> =
        HashMap::with_capacity(asset.images.len());
    for (img_idx, (rgba, w, h)) in asset.images {
        uploaded_views.insert(
            img_idx,
            upload_rgba_texture_view(device, queue, &rgba, w, h),
        );
    }
    let mut fallback_view: Option<wgpu::TextureView> = None;

    let mut primitives = Vec::with_capacity(asset.primitives.len());
    for prim in asset.primitives {
        sampler_cache
            .entry(prim.sampler_key)
            .or_insert_with(|| create_glb_sampler(device, prim.sampler_key));

        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hybrid-mesh-vb"),
            contents: bytemuck::cast_slice(&prim.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hybrid-mesh-ib"),
            contents: bytemuck::cast_slice(&prim.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let wire_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hybrid-mesh-wire-ib"),
            contents: if prim.wire_indices.is_empty() {
                bytemuck::cast_slice(&[0u32, 0u32])
            } else {
                bytemuck::cast_slice(&prim.wire_indices)
            },
            usage: wgpu::BufferUsages::INDEX,
        });
        let tex_view = prim
            .albedo_image_idx
            .and_then(|idx| uploaded_views.get(&idx))
            .cloned()
            .unwrap_or_else(|| {
                fallback_view
                    .get_or_insert_with(|| {
                        upload_rgba_texture_view(device, queue, &[255, 255, 255, 255], 1, 1)
                    })
                    .clone()
            });
        let first_normal_cv = prim.vertices.first().map_or([0.0, -1.0, 0.0], |v| v.normal);

        primitives.push(GpuPrimitive {
            vertex_buf,
            index_buf,
            index_count: prim.indices.len() as u32,
            wire_buf,
            wire_count: prim.wire_indices.len() as u32,
            tex_view,
            sampler_key: prim.sampler_key,
            base_color_factor: prim.base_color_factor,
            alpha_mode: prim.alpha_mode,
            has_texture: prim.has_texture,
            vertex_count: prim.vertices.len(),
            first_normal_cv,
            triangles: prim.triangles,
        });
    }

    GpuMesh {
        primitives,
        bounds_min: asset.bounds_min,
        bounds_max: asset.bounds_max,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::create_headless_device;

    fn linear_to_srgb_f32(v: f32) -> f32 {
        let c = v.clamp(0.0, 1.0);
        if c <= 0.0031308 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    }

    fn write_test_3dgs_ply(
        means: &[[f32; 3]],
        scales: &[[f32; 3]],
        colors_lin: &[[f32; 3]],
        opacities: &[f32],
        cam: (u32, u32, f32),
        path: &Path,
    ) {
        let (width, height, focal) = cam;
        let sx = f64::from(width.max(1)) / (2.0 * f64::from(focal.max(1.0)));
        let sy = f64::from(height.max(1)) / (2.0 * f64::from(focal.max(1.0)));
        let sh_c0 = (1.0_f64 / (4.0 * std::f64::consts::PI)).sqrt() as f32;
        let count = means.len();
        let header = format!(
            "ply\n\
             format binary_little_endian 1.0\n\
             element vertex {count}\n\
             property float x\n\
             property float y\n\
             property float z\n\
             property float f_dc_0\n\
             property float f_dc_1\n\
             property float f_dc_2\n\
             property float opacity\n\
             property float scale_0\n\
             property float scale_1\n\
             property float scale_2\n\
             property float rot_0\n\
             property float rot_1\n\
             property float rot_2\n\
             property float rot_3\n\
             end_header\n"
        );
        let mut bytes = Vec::with_capacity(header.len() + count * 14 * 4);
        bytes.extend_from_slice(header.as_bytes());
        for i in 0..count {
            let p = means[i];
            let s = scales[i];
            let c = colors_lin[i];
            let a = opacities[i].clamp(1e-5, 1.0 - 1e-4);
            let vals = [
                (f64::from(p[0]) * sx) as f32,
                (f64::from(p[1]) * sy) as f32,
                p[2],
                (linear_to_srgb_f32(c[0]) - 0.5) / sh_c0,
                (linear_to_srgb_f32(c[1]) - 0.5) / sh_c0,
                (linear_to_srgb_f32(c[2]) - 0.5) / sh_c0,
                (a / (1.0 - a)).ln(),
                (f64::from(s[0].max(1e-6)) * sx).ln() as f32,
                (f64::from(s[1].max(1e-6)) * sy).ln() as f32,
                s[2].max(1e-6).ln(),
                1.0,
                0.0,
                0.0,
                0.0,
            ];
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        fs::write(path, bytes).unwrap();
    }

    fn pack_glb(json: &str, mut bin: Vec<u8>) -> Vec<u8> {
        let mut jb = json.as_bytes().to_vec();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&jb);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn test_compute_composed_splat_cap_bounds_to_adapter_limits() {
        assert_eq!(
            compute_composed_splat_cap(u64::MAX, u64::MAX),
            MAX_COMPOSED_SPLATS
        );
        assert_eq!(compute_composed_splat_cap(1600, 1024), 64);
        assert_eq!(compute_composed_splat_cap(800, 4096), 50);
        assert_eq!(compute_composed_splat_cap(0, 0), 1);
    }

    #[test]
    fn test_validate_decoded_rgba_rejects_zero_overflow_and_length_mismatch() {
        assert!(validate_decoded_rgba(0, 4, vec![]).is_none());
        assert!(validate_decoded_rgba(4, 0, vec![]).is_none());
        assert!(validate_decoded_rgba(2, 2, vec![255; 12]).is_none());
        assert!(validate_decoded_rgba(2, 2, vec![255; 20]).is_none());
        assert!(validate_decoded_rgba(u32::MAX, 2, vec![]).is_none());
        let ok = validate_decoded_rgba(2, 2, vec![255; 16]).expect("valid 2x2 RGBA");
        assert_eq!((ok.1, ok.2, ok.0.len()), (2, 2, 16));
    }

    #[test]
    fn test_glb_texture_dedup_and_empty_index_bounds_guard() {
        let mut bin = Vec::new();
        let push_aligned = |b: &mut Vec<u8>, bytes: &[u8]| -> (usize, usize) {
            while !b.len().is_multiple_of(4) {
                b.push(0);
            }
            let off = b.len();
            b.extend_from_slice(bytes);
            (off, bytes.len())
        };
        let push_f32 = |b: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            push_aligned(b, &raw)
        };
        let push_u32 = |b: &mut Vec<u8>, vals: &[u32]| -> (usize, usize) {
            let mut raw = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            push_aligned(b, &raw)
        };

        // Primitive 0: valid triangle in [0, 1] x [0, 1] x [0, 0] + unreferenced far vertex [100, 100, 100]
        let (op0, lp0) = push_f32(
            &mut bin,
            &[
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 100.0, 100.0, 100.0,
            ],
        );
        let (oi0, li0) = push_u32(&mut bin, &[0, 1, 2]);
        // Primitive 1: empty-result out-of-bounds index referencing vertex 99 (skipped)
        let (op1, lp1) = push_f32(
            &mut bin,
            &[50.0, 50.0, 50.0, 60.0, 50.0, 50.0, 50.0, 60.0, 50.0],
        );
        let (oi1, li1) = push_u32(&mut bin, &[99, 100, 101]);
        // Valid 1x1 PNG shared by two textured primitives (output prim 0 and prim 1).
        let mut img = image::RgbaImage::new(1, 1);
        img.put_pixel(0, 0, image::Rgba([255, 0, 0, 255]));
        let mut png_cur = std::io::Cursor::new(Vec::new());
        img.write_to(&mut png_cur, image::ImageFormat::Png).unwrap();
        let (oimg, limg) = push_aligned(&mut bin, &png_cur.into_inner());

        let json = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "buffers": [{{"byteLength": {}}}],
                "bufferViews": [
                    {{"buffer": 0, "byteOffset": {op0}, "byteLength": {lp0}}},
                    {{"buffer": 0, "byteOffset": {oi0}, "byteLength": {li0}}},
                    {{"buffer": 0, "byteOffset": {op1}, "byteLength": {lp1}}},
                    {{"buffer": 0, "byteOffset": {oi1}, "byteLength": {li1}}},
                    {{"buffer": 0, "byteOffset": {oimg}, "byteLength": {limg}}}
                ],
                "accessors": [
                    {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0,0,0], "max": [100,100,100]}},
                    {{"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"}},
                    {{"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3", "min": [50,50,50], "max": [60,60,50]}},
                    {{"bufferView": 3, "componentType": 5125, "count": 3, "type": "SCALAR"}}
                ],
                "images": [{{"bufferView": 4, "mimeType": "image/png"}}],
                "textures": [{{"source": 0}}],
                "materials": [
                    {{"pbrMetallicRoughness": {{"baseColorTexture": {{"index": 0}}}}}},
                    {{"pbrMetallicRoughness": {{"baseColorFactor": [1, 1, 1, 1]}}}}
                ],
                "meshes": [{{
                    "primitives": [
                        {{"attributes": {{"POSITION": 0}}, "indices": 1, "material": 0}},
                        {{"attributes": {{"POSITION": 2}}, "indices": 3, "material": 0}},
                        {{"attributes": {{"POSITION": 0}}, "indices": 1, "material": 0}},
                        {{"attributes": {{"POSITION": 0}}, "indices": 1, "material": 1}},
                        {{"attributes": {{"POSITION": 0}}, "indices": 1, "material": 1}}
                    ]
                }}],
                "nodes": [{{"mesh": 0}}],
                "scenes": [{{"nodes": [0]}}],
                "scene": 0
            }}"#,
            bin.len()
        );
        let tmp_path = std::env::temp_dir().join("splat_render_dedup_bounds_unit.glb");
        fs::write(&tmp_path, pack_glb(&json, bin)).unwrap();
        let asset = load_glb_asset(&tmp_path).expect("load glb");
        let _ = fs::remove_file(&tmp_path);

        assert_eq!(asset.images.len(), 1);
        assert_eq!(asset.primitives.len(), 4);
        assert_eq!(asset.primitives[0].albedo_image_idx, Some(0));
        assert_eq!(asset.primitives[1].albedo_image_idx, Some(0));
        assert_eq!(asset.primitives[2].albedo_image_idx, None);
        assert_eq!(asset.primitives[3].albedo_image_idx, None);
        // Bounds must exclude both skipped prim 1 ([50..60]) and unreferenced vertex [100, 100, 100].
        assert_eq!(asset.bounds_min, [0.0, -1.0, 0.0]);
        assert_eq!(asset.bounds_max, [1.0, 0.0, 0.0]);

        let (device, queue) = create_headless_device().expect("headless device");
        let mut samplers = HashMap::new();
        let gpu = upload_glb_mesh(&device, &queue, &mut samplers, asset);
        assert_eq!(gpu.primitives[0].tex_view, gpu.primitives[1].tex_view);
        assert_eq!(gpu.primitives[2].tex_view, gpu.primitives[3].tex_view);
        assert_ne!(gpu.primitives[0].tex_view, gpu.primitives[2].tex_view);
    }

    #[test]
    fn test_hybrid_avoids_duplicating_street_splats_when_no_extra_layers() {
        let tmp_dir = std::env::temp_dir().join("splat_render_no_dup_street_test");
        let obj_dir = tmp_dir.join("objects");
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&obj_dir).unwrap();

        write_test_3dgs_ply(
            &[[0.0, 0.0, 4.0]],
            &[[2.0, 2.0, 0.1]],
            &[[0.0, 1.0, 0.0]],
            &[0.99],
            (128, 128, 128.0),
            &tmp_dir.join("street.ply"),
        );
        write_test_3dgs_ply(
            &[[0.0, 0.0, 6.0]],
            &[[1.0, 1.0, 0.1]],
            &[[1.0, 0.0, 0.0]],
            &[0.99],
            (128, 128, 128.0),
            &obj_dir.join("obj.ply"),
        );

        let manifest_path = tmp_dir.join("scene.json");
        fs::write(
            &manifest_path,
            r#"{
                "schema_version": 1,
                "street_rev": 1,
                "street_ply": "street.ply",
                "objects": [{
                    "id": "obj_0",
                    "label": "prop",
                    "splat_file": "objects/obj.ply",
                    "depth_m": 6.0,
                    "display": "mesh"
                }]
            }"#,
        )
        .unwrap();

        let (device, queue) = create_headless_device().expect("headless device");
        let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        hybrid.clear_color = wgpu::Color::BLACK;
        hybrid.view_mode = HybridViewMode::Hybrid;
        hybrid
            .load_scene_json(&device, &queue, &manifest_path)
            .expect("load scene");

        assert!(!hybrid.use_composed_splats);
        assert_eq!(hybrid.street_splats.splat_count(), 1);
        assert_eq!(hybrid.composed_splats.splat_count(), 0);

        // Rendering in Hybrid mode must draw street_splats directly when no extra layers are active.
        let pose = CameraPose {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, 4.0],
            fov_deg: 45.0,
        };
        let rgba = hybrid
            .render_offscreen_rgba(&device, &queue, &pose, (64, 64))
            .expect("render hybrid via street_splats");
        let c = (32 * 64 + 32) * 4;
        assert!(
            rgba[c + 1] > 180,
            "expected green street splat, got {:?}",
            &rgba[c..c + 4]
        );

        // Enabling an object splat activates composed_splats.
        hybrid.items[0].display = ObjectDisplayMode::Splat;
        hybrid.ensure_object_splat_loaded(&device, &queue, "obj_0");
        hybrid.rebuild_composed_splats(&device, &queue);
        assert!(hybrid.use_composed_splats);
        assert_eq!(hybrid.composed_splats.splat_count(), 2);

        // Switching back clears composed_splats and routes back to street_splats.
        hybrid.items[0].display = ObjectDisplayMode::Off;
        hybrid.rebuild_composed_splats(&device, &queue);
        assert!(!hybrid.use_composed_splats);
        assert_eq!(hybrid.composed_splats.splat_count(), 0);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    fn make_test_item(
        id: &str,
        display: ObjectDisplayMode,
        has_mesh: bool,
        cutout_applied: bool,
    ) -> HybridItemState {
        HybridItemState {
            id: id.to_string(),
            label: id.to_string(),
            prompt: None,
            prompt_slug: None,
            is_instance: false,
            depth_m: 5.0,
            display,
            has_mesh,
            has_splat: false,
            cutout_applied,
            length_factor: 1.0,
            pivot: "bottom".to_string(),
            axis_long: [0.0, 0.0, 1.0],
            z_front: 5.0,
            bounds_min: [-0.5, -0.5, 4.5],
            bounds_max: [0.5, 0.5, 5.5],
            base_pos: [0.0, 0.0, 5.0],
            base_scale: [1.0, 1.0, 1.0],
            yaw_deg: 0.0,
            tint_rgb: None,
            sway_amp: None,
            sway_phase: None,
            glb_rel: has_mesh.then(|| format!("objects/{id}.glb")),
            splat_rel: None,
        }
    }

    fn write_test_spv1(count: usize, z_base: f32, path: &Path) {
        let tmp_ply = path.with_extension("tmp.ply");
        let means: Vec<[f32; 3]> = (0..count)
            .map(|i| [i as f32 * 0.1, 0.0, z_base + i as f32 * 0.01])
            .collect();
        let scales = vec![[0.1, 0.1, 0.1]; count];
        let colors = vec![[0.2, 0.6, 0.8]; count];
        let opacities = vec![0.9; count];
        write_test_3dgs_ply(
            &means,
            &scales,
            &colors,
            &opacities,
            (64, 64, 64.0),
            &tmp_ply,
        );
        let spv = import_scene_file(&tmp_ply, DEFAULT_SPV1_LIMIT).expect("import tmp ply");
        let _ = fs::remove_file(&tmp_ply);
        let bytes = splat_core::serialize_spv1_bytes(&spv);
        fs::write(path, bytes).expect("write spv1");
    }

    fn write_test_ply_count(count: usize, z_base: f32, path: &Path) {
        let means: Vec<[f32; 3]> = (0..count)
            .map(|i| [i as f32 * 0.1, 0.0, z_base + i as f32 * 0.01])
            .collect();
        let scales = vec![[0.1, 0.1, 0.1]; count];
        let colors = vec![[0.8, 0.3, 0.2]; count];
        let opacities = vec![0.9; count];
        write_test_3dgs_ply(&means, &scales, &colors, &opacities, (64, 64, 64.0), path);
    }

    #[test]
    fn test_has_active_mesh_or_fx_detects_meshes_lights_water_and_mist() {
        let (device, _queue) = create_headless_device().expect("headless device");
        let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);

        assert!(!hybrid.has_active_mesh_or_fx());

        // Non-mesh / off / disabled / zero-intensity items must stay false.
        hybrid.items.push(make_test_item(
            "splat_only",
            ObjectDisplayMode::Splat,
            true,
            false,
        ));
        hybrid.items.push(make_test_item(
            "hidden_mesh",
            ObjectDisplayMode::Off,
            true,
            false,
        ));
        hybrid.items.push(make_test_item(
            "no_glb",
            ObjectDisplayMode::Mesh,
            false,
            false,
        ));
        hybrid.effects.lights.push(LightEmitter {
            id: "disabled_light".to_string(),
            kind: "lantern".to_string(),
            preset: "lantern_flicker".to_string(),
            position_cv: [0.0, 0.0, 5.0],
            color_rgb: [1.0, 0.5, 0.2],
            radius_m: 1.0,
            intensity: 1.0,
            amplitude: 0.2,
            speed: 1.0,
            phase: 0.0,
            halo_size: 2.0,
            cone: false,
            cone_length_m: 6.0,
            cone_angle_rad: 0.35,
            cone_yaw_deg: 0.0,
            cone_pitch_deg: 0.0,
            ray_intensity: 1.0,
            ray_speed: 1.0,
            enabled: false,
            source_label: "manual".to_string(),
        });
        hybrid.effects.lights.push(LightEmitter {
            id: "zero_intensity_light".to_string(),
            enabled: true,
            intensity: 0.0,
            ..hybrid.effects.lights[0].clone()
        });
        assert!(!hybrid.has_active_mesh_or_fx());

        // 1. Visible Mesh item triggers true in Hybrid/Meshes modes.
        hybrid.items.push(make_test_item(
            "visible_mesh",
            ObjectDisplayMode::Mesh,
            true,
            false,
        ));
        assert!(hybrid.has_active_mesh_or_fx());
        hybrid.view_mode = HybridViewMode::Street;
        assert!(!hybrid.has_active_mesh_or_fx());
        hybrid.view_mode = HybridViewMode::Hybrid;
        hybrid.items.pop();
        assert!(!hybrid.has_active_mesh_or_fx());

        // 2. Enabled light with intensity > 0 triggers true.
        hybrid.effects.lights[0].enabled = true;
        assert!(hybrid.has_active_mesh_or_fx());
        hybrid.effects.lights[0].enabled = false;
        assert!(!hybrid.has_active_mesh_or_fx());

        // 3. Water enabled triggers true.
        hybrid.effects.water.enabled = true;
        assert!(hybrid.has_active_mesh_or_fx());
        hybrid.effects.water.enabled = false;
        assert!(!hybrid.has_active_mesh_or_fx());

        // 4. Mist enabled triggers true.
        hybrid.effects.mist.enabled = true;
        assert!(hybrid.has_active_mesh_or_fx());
    }

    #[test]
    fn test_resolve_bookend_spv1_prefers_fused_when_cutout_mesh_active() {
        let tmp_dir = std::env::temp_dir().join("splat_render_bookend_cutout_test");
        let obj_dir = tmp_dir.join("objects");
        let autosave_dir = tmp_dir.join("autosave");
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&obj_dir).unwrap();
        fs::create_dir_all(&autosave_dir).unwrap();

        write_test_spv1(2, 4.0, &tmp_dir.join("street.spv1"));
        write_test_ply_count(5, 4.0, &tmp_dir.join("fused.ply"));
        write_test_ply_count(3, 6.0, &obj_dir.join("hero.ply"));
        write_test_spv1(4, 4.0, &autosave_dir.join("scene.spv1"));

        let manifest_path = tmp_dir.join("scene.json");
        fs::write(
            &manifest_path,
            r#"{
                "schema_version": 1,
                "street_rev": 1,
                "street_ply": "street.spv1",
                "fused_ply": "fused.ply",
                "objects": [{
                    "id": "hero_0",
                    "label": "hero",
                    "splat_file": "objects/hero.ply",
                    "depth_m": 6.0,
                    "display": "mesh",
                    "cutout_applied": true
                }]
            }"#,
        )
        .unwrap();

        let (device, queue) = create_headless_device().expect("headless device");
        let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        hybrid
            .load_scene_json(&device, &queue, &manifest_path)
            .expect("load cutout scene");

        // Cutout mesh active -> prefers fused.ply (5 splats) over holed street.spv1 (2 splats).
        let resolved = hybrid
            .resolve_bookend_spv1(Some(&autosave_dir))
            .expect("resolve cutout bookend");
        assert_eq!(resolved.count, 5);
        assert!(hybrid.bookend_fused_spv1_cache.is_some());

        // Cached fused splats continue serving without re-reading disk until scene reload / cache clear.
        let _ = fs::remove_file(tmp_dir.join("fused.ply"));
        let cached = hybrid
            .resolve_bookend_spv1(Some(&autosave_dir))
            .expect("cached cutout bookend");
        assert_eq!(cached.count, 5);

        // When fused.ply cache is cleared and file is unavailable, falls back to autosave_dir/scene.spv1 (4 splats).
        hybrid.bookend_fused_spv1_cache = None;
        let fallback_autosave = hybrid
            .resolve_bookend_spv1(Some(&autosave_dir))
            .expect("fallback to autosave");
        assert_eq!(fallback_autosave.count, 4);

        // Without autosave_dir or fused.ply, lazily loads visible item splats and merges with street.spv1 (2 + 3 = 5).
        let fallback_merged = hybrid
            .resolve_bookend_spv1(None)
            .expect("fallback to street + visible object splats");
        assert_eq!(fallback_merged.count, 5);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_resolve_bookend_spv1_merges_street_and_splat_items_excluding_phase_b() {
        let tmp_dir = std::env::temp_dir().join("splat_render_bookend_merge_test");
        let obj_dir = tmp_dir.join("objects");
        let autosave_dir = tmp_dir.join("autosave");
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&obj_dir).unwrap();
        fs::create_dir_all(&autosave_dir).unwrap();

        write_test_ply_count(2, 4.0, &tmp_dir.join("street.ply"));
        write_test_ply_count(3, 5.0, &obj_dir.join("obj_splat.ply"));
        write_test_ply_count(7, 6.0, &obj_dir.join("obj_mesh.ply"));
        write_test_ply_count(6, 4.5, &tmp_dir.join("phase_b.ply"));
        write_test_spv1(4, 4.0, &autosave_dir.join("scene.spv1"));

        fs::write(
            tmp_dir.join("effects.json"),
            r#"{
                "water": {
                    "enabled": true,
                    "preset": "waterfall_cascade",
                    "phase_b_ply": "phase_b.ply"
                }
            }"#,
        )
        .unwrap();

        let manifest_path = tmp_dir.join("scene.json");
        fs::write(
            &manifest_path,
            r#"{
                "schema_version": 1,
                "street_rev": 1,
                "street_ply": "street.ply",
                "objects": [
                    {
                        "id": "obj_splat",
                        "label": "tree",
                        "splat_file": "objects/obj_splat.ply",
                        "depth_m": 5.0,
                        "display": "splat"
                    },
                    {
                        "id": "obj_mesh",
                        "label": "sign",
                        "splat_file": "objects/obj_mesh.ply",
                        "depth_m": 6.0,
                        "display": "mesh",
                        "cutout_applied": false
                    }
                ]
            }"#,
        )
        .unwrap();

        let (device, queue) = create_headless_device().expect("headless device");
        let mut hybrid = HybridRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        hybrid
            .load_scene_json(&device, &queue, &manifest_path)
            .expect("load normal merge scene");

        assert!(hybrid.has_phase_b_loaded());

        // Normal scene merges street (2) + ObjectDisplayMode::Splat item (3) = 5,
        // excluding obj_mesh (Mesh mode) and phase_b_spv1 (6 splats).
        let merged = hybrid
            .resolve_bookend_spv1(Some(&autosave_dir))
            .expect("resolve merged bookend");
        assert_eq!(merged.count, 5);

        // When street_spv1, splat items, and fused.ply are absent, falls back to autosave_dir/scene.spv1 (4).
        let empty_manifest_path = tmp_dir.join("empty_scene.json");
        fs::write(&empty_manifest_path, r#"{"schema_version": 1}"#).unwrap();
        hybrid
            .load_scene_json(&device, &queue, &empty_manifest_path)
            .expect("load empty scene");
        assert!(hybrid.resolve_bookend_spv1(None).is_none());
        let autosave_fallback = hybrid
            .resolve_bookend_spv1(Some(&autosave_dir))
            .expect("fallback to autosave scene.spv1");
        assert_eq!(autosave_fallback.count, 4);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
