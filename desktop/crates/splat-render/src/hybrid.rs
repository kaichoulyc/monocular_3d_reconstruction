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
use crate::renderer::{RenderError, SplatFxLight, SplatRenderer};

const HYBRID_NEAR: f32 = 0.1;
const HYBRID_FAR: f32 = 5000.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FxVertex {
    pos: [f32; 3],
    uv: [f32; 2],
    color_opacity: [f32; 4],
    params: [f32; 4], // x=effect_type (0=halo,1=cone,2=blade), y=kind_mode/core, z=phase, w=factor
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshUniforms {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    params: [f32; 4], // x=brightness, y=lit_mode, z=alpha, w=0
    tint: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineUniforms {
    view_proj: [[f32; 4]; 4],
}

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

struct GpuMesh {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    wire_buf: wgpu::Buffer,
    wire_count: u32,
    tex_view: wgpu::TextureView,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

struct ItemUniformSlot {
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    glb_rel: String,
}

/// Loaded CPU data for a `.glb` mesh prior to GPU upload.
struct LoadedGlbAsset {
    vertices: Vec<MeshVertex>,
    indices: Vec<u32>,
    wire_indices: Vec<u32>,
    albedo_rgba: Vec<u8>,
    albedo_w: u32,
    albedo_h: u32,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
}

/// Multi-pass native `wgpu` Hybrid 3D renderer.
pub struct HybridRenderer {
    target_format: wgpu::TextureFormat,
    mesh_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    fx_pipeline: wgpu::RenderPipeline,
    mesh_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    line_uniform_buf: wgpu::Buffer,
    line_bind_group: wgpu::BindGroup,
    depth_texture: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    depth_size: (u32, u32),
    color_texture: Option<wgpu::Texture>,
    color_view: Option<wgpu::TextureView>,
    color_size: (u32, u32),
    street_splats: SplatRenderer,
    composed_splats: SplatRenderer,
    composed_signature: Vec<String>,
    fused_splats: Option<SplatRenderer>,
    street_spv1: Option<Arc<Spv1Scene>>,
    object_spv1_cache: HashMap<String, Arc<Spv1Scene>>,
    phase_b_spv1: Option<Arc<Spv1Scene>>,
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
    pub hovered_id: Option<String>,
    pub effects: SceneEffects,
    pub anim_time_s: f32,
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
                    attributes: &[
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
                visibility: wgpu::ShaderStages::VERTEX,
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

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hybrid-albedo-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        Self {
            target_format,
            mesh_pipeline,
            line_pipeline,
            fx_pipeline,
            mesh_bgl,
            sampler,
            line_uniform_buf,
            line_bind_group,
            depth_texture: None,
            depth_view: None,
            depth_size: (0, 0),
            color_texture: None,
            color_view: None,
            color_size: (0, 0),
            street_splats: SplatRenderer::new(device, target_format),
            composed_splats: SplatRenderer::new(device, target_format),
            composed_signature: Vec::new(),
            fused_splats: None,
            street_spv1: None,
            object_spv1_cache: HashMap::new(),
            phase_b_spv1: None,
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
            hovered_id: None,
            effects: SceneEffects::default(),
            anim_time_s: 0.0,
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
        self.street_spv1 = None;
        self.phase_b_spv1 = None;
        self.object_spv1_cache.clear();
        self.failed_splat_paths.clear();
        self.composed_signature.clear();
        self.street_splat_count_cached = 0;
        self.street_splats.clear_scene();
        self.composed_splats.clear_scene();
        self.mesh_cache.clear();
        self.item_uniforms.clear();
        self.items.clear();
        self.selected_id = None;
        self.hovered_id = None;

        // Load optional effects.json (and waterfall phase-B splats when referenced).
        let fx_path = base_dir.join("effects.json");
        if fx_path.is_file() {
            if let Ok(fx_text) = fs::read_to_string(&fx_path) {
                if let Ok(fx) = serde_json::from_str::<SceneEffects>(&fx_text) {
                    if let Some(pb_rel) = fx.water.phase_b_ply.as_deref() {
                        if let Some(spv) = load_splat_with_neg_cache(
                            &mut self.failed_splat_paths,
                            &base_dir,
                            pb_rel,
                        ) {
                            self.phase_b_spv1 = Some(Arc::new(spv));
                        }
                    }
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

        for obj in &manifest.objects {
            let mut item = item_from_object(obj);
            if let Some(glb_rel) = &obj.glb {
                if let Some(mesh) = self.ensure_glb_loaded(device, queue, &base_dir, glb_rel) {
                    item.bounds_min = mesh.bounds_min;
                    item.bounds_max = mesh.bounds_max;
                }
            }
            self.items.push(item);
        }

        for inst in &manifest.instances {
            let mut item = item_from_instance(inst);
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

    /// Return the number of unique `.glb` meshes currently uploaded to the GPU.
    pub fn loaded_mesh_count(&self) -> usize {
        self.mesh_cache.len()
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

        let include_phase_b = self.effects.water.enabled && self.phase_b_spv1.is_some();
        let mut sig = Vec::with_capacity(splat_ids.len() + 2);
        sig.push(format!(
            "street_rev:{}:present:{}",
            self.street_rev
                .map_or_else(|| "none".to_string(), |r| r.to_string()),
            u8::from(self.street_spv1.is_some())
        ));
        for &id in &splat_ids {
            sig.push(format!("obj:{id}"));
        }
        sig.push(format!("phase_b:{}", u8::from(include_phase_b)));

        if sig == self.composed_signature {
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
        } else {
            let merged = merge_spv1_layers(&layers, MAX_COMPOSED_SPLATS);
            self.composed_splats.upload_spv1(device, queue, &merged);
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
            let gpu = upload_glb_mesh(device, queue, self.target_format, &loaded);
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

        let vp = Self::view_proj_matrix(pose, width, height);
        let loop_dur = self.effects.loop_duration_s.max(0.5);
        let phase_rad = TAU * (self.anim_time_s / loop_dur);

        // Prepare splat FX lights and uniforms (matching lightFx.js + splatEffectsDyno.js).
        let fx_lights = build_fx_lights(&self.effects.lights, phase_rad, self.effects.light_boost);
        let fx_params = [
            if self.effects.water.enabled {
                self.effects.water.amplitude
            } else {
                0.0
            },
            self.effects.water.speed.max(0.1).round().max(1.0),
            self.effects.light_boost,
            fx_lights.len() as f32,
        ];
        let active_splats = match self.view_mode {
            HybridViewMode::Hybrid => Some(&mut self.composed_splats),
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
            splats.prepare_pose_uniforms(queue, pose, size, true, phase_rad, fx_params);
        }

        // Prepare line overlays (selection/hover boxes, camera path) and additive FX geometry.
        let line_verts = self.build_overlay_lines();
        let fx_verts = self.build_fx_geometry(pose);
        if !line_verts.is_empty() || !fx_verts.is_empty() {
            queue.write_buffer(
                &self.line_uniform_buf,
                0,
                bytemuck::bytes_of(&LineUniforms {
                    view_proj: vp.to_cols_array_2d(),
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

        // Ensure per-item uniform buffers & update transforms so instanced `.glb` meshes never clobber each other.
        let lit_mode = if self.shading == HybridShading::Lit {
            1.0
        } else {
            0.0
        };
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
                if !self.mesh_cache.contains_key(rel) {
                    continue;
                }
                let needs_slot = self
                    .item_uniforms
                    .get(&item.id)
                    .is_none_or(|s| s.glb_rel != rel);
                if needs_slot {
                    let mesh = &self.mesh_cache[rel];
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
                                resource: wgpu::BindingResource::TextureView(&mesh.tex_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&self.sampler),
                            },
                        ],
                    });
                    self.item_uniforms.insert(
                        item.id.clone(),
                        ItemUniformSlot {
                            uniform_buf,
                            bind_group,
                            glb_rel: rel.to_string(),
                        },
                    );
                }
                let model = self.item_model_matrix(item, phase_rad);
                let u = MeshUniforms {
                    view_proj: vp.to_cols_array_2d(),
                    model: model.to_cols_array_2d(),
                    params: [self.brightness, lit_mode, 1.0, 0.0],
                    tint: [1.0, 1.0, 1.0, 1.0],
                };
                queue.write_buffer(
                    &self.item_uniforms[&item.id].uniform_buf,
                    0,
                    bytemuck::bytes_of(&u),
                );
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

            // 1. Opaque `.glb` meshes (each instance uses its own uniform buffer & bind group)
            if !draw_list.is_empty() {
                pass.set_pipeline(&self.mesh_pipeline);
                for (item_id, rel) in &draw_list {
                    if let (Some(mesh), Some(slot)) =
                        (self.mesh_cache.get(rel), self.item_uniforms.get(item_id))
                    {
                        pass.set_bind_group(0, &slot.bind_group, &[]);
                        pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                        pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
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
                    self.composed_splats.draw_depth_tested(&mut pass);
                }
                HybridViewMode::Meshes => {}
            }

            // 3. Wireframe, selection boxes, camera path, light rays & halos
            if let Some(buf) = &line_buf {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_bind_group(0, &self.line_bind_group, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..line_verts.len() as u32, 0..1);
            }
            if self.wireframe && !draw_list.is_empty() {
                pass.set_pipeline(&self.line_pipeline);
                pass.set_bind_group(0, &self.line_bind_group, &[]);
                for (_, rel) in &draw_list {
                    if let Some(mesh) = self.mesh_cache.get(rel) {
                        if mesh.wire_count > 0 {
                            pass.set_vertex_buffer(0, mesh.wire_buf.slice(..));
                            pass.draw(0..mesh.wire_count, 0..1);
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

        // Periodic wind sway (pivot-anchored top for hanging lanterns/flags, bottom otherwise).
        if self.effects.wind_sway > 0.001 && self.item_wind_enabled(item) {
            let sway_angle = (phase_rad.sin() * 0.06 * self.effects.wind_sway).clamp(-0.35, 0.35);
            let pivot_y = if item.pivot == "top" {
                item.bounds_min[1]
            } else {
                item.bounds_max[1]
            };
            let cx = 0.5 * (item.bounds_min[0] + item.bounds_max[0]);
            let cz = 0.5 * (item.bounds_min[2] + item.bounds_max[2]);
            let pivot = Vec3::new(cx, pivot_y, cz);
            let sway = Mat4::from_translation(pivot)
                * Mat4::from_rotation_z(sway_angle)
                * Mat4::from_translation(-pivot);
            mat = sway * mat;
        }
        mat
    }

    fn item_wind_enabled(&self, item: &HybridItemState) -> bool {
        let label = item.label.to_ascii_lowercase();
        if let Some(allowed) = &self.effects.wind_object_types {
            return allowed.iter().any(|t| t == &label);
        }
        label.contains("lantern")
            || label.contains("banner")
            || label.contains("flag")
            || label.contains("plant")
            || label.contains("tree")
            || label.contains("hanging")
    }

    fn build_overlay_lines(&self) -> Vec<LineVertex> {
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

        if let Some(sel_id) = &self.selected_id {
            if let Some(item) = self.items.iter().find(|i| &i.id == sel_id) {
                push_aabb_lines(&mut out, item.bounds_min, item.bounds_max, acc);
            }
        }
        if let Some(hov_id) = &self.hovered_id {
            if self.selected_id.as_deref() != Some(hov_id.as_str()) {
                if let Some(item) = self.items.iter().find(|i| &i.id == hov_id) {
                    push_aabb_lines(&mut out, item.bounds_min, item.bounds_max, hov);
                }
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
        if self.effects.lights.is_empty() {
            return Vec::new();
        }
        let rot = crate::renderer::opencv_look_at_rot(pose.position, pose.target);
        let cam_right = rot.row(0);
        let cam_up = -rot.row(1);
        let cam_pos = Vec3::from_array(pose.position);
        let loop_dur = self.effects.loop_duration_s.max(0.5);
        let boost = self.effects.light_boost.clamp(0.1, 3.0);
        let global_ray_spd = self.effects.ray_speed.clamp(0.0, 4.0);
        let mut out = Vec::with_capacity(self.effects.lights.len() * 64);

        for light in &self.effects.lights {
            if !light.enabled {
                continue;
            }
            let phase = eval_light_phase(light, self.anim_time_s, loop_dur);
            let ray_phase = eval_ray_phase(light, self.anim_time_s, loop_dur, global_ray_spd);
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

            // 2. Volumetric beam cones & crossed axial ray blades.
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

                // Inner bright core cone.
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
                    len * 0.78,
                    spread * 0.48,
                    inner_col,
                    [1.0, 1.0, wrp, factor],
                );

                // Two orthogonal tapered axial ray blades.
                let blade_col = [
                    light.color_rgb[0],
                    light.color_rgb[1],
                    light.color_rgb[2],
                    (0.48 * power).min(1.0),
                ];
                let blade_params = [2.0, 0.0, wrp, factor];
                let apex_w = spread * 0.07;
                for axis in [side, up] {
                    let b00 = (origin - axis * apex_w).to_array();
                    let b10 = (origin + axis * apex_w).to_array();
                    let tip = origin + fwd * len;
                    let b11 = (tip + axis * spread).to_array();
                    let b01 = (tip - axis * spread).to_array();
                    push_fx_quad(&mut out, b00, b10, b11, b01, blade_col, blade_params);
                }
            }
        }
        out
    }

    /// CPU ray-AABB picking returning the closest hit item ID.
    pub fn pick_object(
        &self,
        pose: &CameraPose,
        size: (u32, u32),
        norm_xy: [f32; 2],
    ) -> Option<String> {
        let vp = Self::view_proj_matrix(pose, size.0, size.1);
        let inv_vp = vp.inverse();
        let ndc_x = norm_xy[0] * 2.0 - 1.0;
        let ndc_y = 1.0 - norm_xy[1] * 2.0;
        let near4 = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far4 = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let orig = near4.truncate() / near4.w.max(1e-6);
        let far = far4.truncate() / far4.w.max(1e-6);
        let dir = (far - orig).normalize_or(Vec3::Z);

        let mut best: Option<(f32, &str)> = None;
        for item in &self.items {
            if item.display == ObjectDisplayMode::Off {
                continue;
            }
            if let Some(t) = ray_aabb_intersect(orig, dir, item.bounds_min, item.bounds_max) {
                if best.is_none_or(|(bt, _)| t < bt) {
                    best = Some((t, &item.id));
                }
            }
        }
        best.map(|(_, id)| id.to_string())
    }

    /// Project the active selected or hovered object's label anchor into viewport pixel coordinates.
    pub fn project_active_tag(&self, pose: &CameraPose, size: (u32, u32)) -> Option<ProjectedTag> {
        let (id, selected) = if let Some(sel) = &self.selected_id {
            (sel, true)
        } else if let Some(hov) = &self.hovered_id {
            (hov, false)
        } else {
            return None;
        };
        let item = self.items.iter().find(|i| &i.id == id)?;
        let anchor = Vec3::new(
            0.5 * (item.bounds_min[0] + item.bounds_max[0]),
            item.bounds_min[1],
            0.5 * (item.bounds_min[2] + item.bounds_max[2]),
        );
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

fn push_fx_quad(
    out: &mut Vec<FxVertex>,
    p00: [f32; 3],
    p10: [f32; 3],
    p11: [f32; 3],
    p01: [f32; 3],
    color_opacity: [f32; 4],
    params: [f32; 4],
) {
    out.push(FxVertex {
        pos: p00,
        uv: [0.0, 0.0],
        color_opacity,
        params,
    });
    out.push(FxVertex {
        pos: p10,
        uv: [1.0, 0.0],
        color_opacity,
        params,
    });
    out.push(FxVertex {
        pos: p11,
        uv: [1.0, 1.0],
        color_opacity,
        params,
    });
    out.push(FxVertex {
        pos: p00,
        uv: [0.0, 0.0],
        color_opacity,
        params,
    });
    out.push(FxVertex {
        pos: p11,
        uv: [1.0, 1.0],
        color_opacity,
        params,
    });
    out.push(FxVertex {
        pos: p01,
        uv: [0.0, 1.0],
        color_opacity,
        params,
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
    for i in 0..SEGS {
        let u0 = i as f32 / SEGS as f32;
        let u1 = (i + 1) as f32 / SEGS as f32;
        let a0 = u0 * TAU;
        let a1 = u1 * TAU;
        let d0 = side * a0.cos() + up * a0.sin();
        let d1 = side * a1.cos() + up * a1.sin();
        let p00 = (origin + d0 * apex_r).to_array();
        let p10 = (origin + d1 * apex_r).to_array();
        let p11 = (tip + d1 * spread).to_array();
        let p01 = (tip + d0 * spread).to_array();
        out.push(FxVertex {
            pos: p00,
            uv: [u0, 0.0],
            color_opacity,
            params,
        });
        out.push(FxVertex {
            pos: p10,
            uv: [u1, 0.0],
            color_opacity,
            params,
        });
        out.push(FxVertex {
            pos: p11,
            uv: [u1, 1.0],
            color_opacity,
            params,
        });
        out.push(FxVertex {
            pos: p00,
            uv: [u0, 0.0],
            color_opacity,
            params,
        });
        out.push(FxVertex {
            pos: p11,
            uv: [u1, 1.0],
            color_opacity,
            params,
        });
        out.push(FxVertex {
            pos: p01,
            uv: [u0, 1.0],
            color_opacity,
            params,
        });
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
        Err(_) => {
            failed.insert(rel.to_string());
            None
        }
    }
}

fn item_from_object(o: &HybridObjectMeta) -> HybridItemState {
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
        pivot: o.pivot.clone().unwrap_or_else(|| "bottom".to_string()),
        axis_long: o.axis_long.unwrap_or([0.0, 0.0, 1.0]),
        z_front: o.z_front.unwrap_or(o.depth_m),
        bounds_min: [-0.5, -0.5, o.depth_m - 0.5],
        bounds_max: [0.5, 0.5, o.depth_m + 0.5],
        base_pos: [0.0, 0.0, 0.0],
        base_scale: [1.0, 1.0, 1.0],
        yaw_deg: 0.0,
        tint_rgb: o.tint_rgb,
        sway_amp: o.sway_amp,
        sway_phase: o.sway_phase,
        glb_rel: o.glb.clone(),
        splat_rel: o.splat_ply.clone(),
    }
}

fn item_from_instance(i: &HybridInstanceMeta) -> HybridItemState {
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
        pivot: i.pivot.clone().unwrap_or_else(|| "top".to_string()),
        axis_long: [0.0, 0.0, 1.0],
        z_front: i.depth_m,
        bounds_min: [p[0] - 0.3, p[1] - 0.3, p[2] - 0.3],
        bounds_max: [p[0] + 0.3, p[1] + 0.3, p[2] + 0.3],
        base_pos: p,
        base_scale: i.scale,
        yaw_deg,
        tint_rgb: i.tint_rgb,
        sway_amp: i.sway_amp,
        sway_phase: i.sway_phase,
        glb_rel: i.glb.clone(),
        splat_rel: i.splat_ply.clone(),
    }
}

fn load_glb_asset(path: &Path) -> Option<LoadedGlbAsset> {
    let (doc, buffers, images) = gltf::import(path).ok()?;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut wire_indices = Vec::new();
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut albedo_rgba = vec![220u8, 220u8, 220u8, 255u8];
    let mut albedo_w = 1u32;
    let mut albedo_h = 1u32;

    if let Some(img) = images.first() {
        let rgba = gltf_image_to_rgba(img);
        if !rgba.is_empty() && img.width > 0 && img.height > 0 {
            albedo_rgba = rgba;
            albedo_w = img.width;
            albedo_h = img.height;
        }
    }

    for mesh in doc.meshes() {
        for prim in mesh.primitives() {
            let reader = prim.reader(|buffer| Some(&buffers[buffer.index()]));
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let base = vertices.len() as u32;
            let positions: Vec<[f32; 3]> = pos_iter.collect();
            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0, -1.0, 0.0]; positions.len()]);
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|c| c.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

            for ((p_gltf, n_gltf), uv) in positions.into_iter().zip(normals).zip(uvs) {
                // Convert glTF Y-up (+X, +Y, -Z) to OpenCV (+X, -Y, +Z); det=+1 preserves winding.
                let p = gltf_to_cv_pos(p_gltf);
                let n = gltf_to_cv_pos(n_gltf);
                for c in 0..3 {
                    lo[c] = lo[c].min(p[c]);
                    hi[c] = hi[c].max(p[c]);
                }
                vertices.push(MeshVertex {
                    pos: p,
                    normal: n,
                    uv,
                });
            }
            if let Some(ind_iter) = reader.read_indices() {
                let raw: Vec<u32> = ind_iter.into_u32().map(|i| base + i).collect();
                for tri in raw.as_chunks::<3>().0 {
                    indices.extend_from_slice(tri);
                    wire_indices
                        .extend_from_slice(&[tri[0], tri[1], tri[1], tri[2], tri[2], tri[0]]);
                }
            }
        }
    }

    if vertices.is_empty() || indices.is_empty() {
        return None;
    }
    Some(LoadedGlbAsset {
        vertices,
        indices,
        wire_indices,
        albedo_rgba,
        albedo_w,
        albedo_h,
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

fn upload_glb_mesh(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target_format: wgpu::TextureFormat,
    asset: &LoadedGlbAsset,
) -> GpuMesh {
    let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid-mesh-vb"),
        contents: bytemuck::cast_slice(&asset.vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid-mesh-ib"),
        contents: bytemuck::cast_slice(&asset.indices),
        usage: wgpu::BufferUsages::INDEX,
    });

    // Expand wireframe edges into LineVertex list (avoids needing POLYGON_MODE_LINE).
    let wire_verts: Vec<LineVertex> = asset
        .wire_indices
        .iter()
        .take(60_000)
        .filter_map(|&idx| {
            asset.vertices.get(idx as usize).map(|v| LineVertex {
                pos: v.pos,
                color: [1.0, 1.0, 1.0, 0.35],
            })
        })
        .collect();
    let wire_count = wire_verts.len() as u32;
    let wire_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hybrid-mesh-wire"),
        contents: if wire_verts.is_empty() {
            bytemuck::bytes_of(&LineVertex {
                pos: [0.0; 3],
                color: [0.0; 4],
            })
        } else {
            bytemuck::cast_slice(&wire_verts)
        },
        usage: wgpu::BufferUsages::VERTEX,
    });

    // Match target sRGB-ness so unlit `.glb` textures render at full photo brightness on Bgra8Unorm.
    let albedo_format = if target_format.is_srgb() {
        wgpu::TextureFormat::Rgba8UnormSrgb
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("hybrid-albedo"),
        size: wgpu::Extent3d {
            width: asset.albedo_w,
            height: asset.albedo_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: albedo_format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &asset.albedo_rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(asset.albedo_w * 4),
            rows_per_image: Some(asset.albedo_h),
        },
        wgpu::Extent3d {
            width: asset.albedo_w,
            height: asset.albedo_h,
            depth_or_array_layers: 1,
        },
    );
    let tex_view = tex.create_view(&wgpu::TextureViewDescriptor::default());

    GpuMesh {
        vertex_buf,
        index_buf,
        index_count: asset.indices.len() as u32,
        wire_buf,
        wire_count,
        tex_view,
        bounds_min: asset.bounds_min,
        bounds_max: asset.bounds_max,
    }
}
