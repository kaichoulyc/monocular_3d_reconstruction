//! SuperSplat-parity `wgpu` 3D Gaussian splat renderer supporting `SPV1`, SH0–SH3,
//! dynamic depth sorting, `Framed | Free 3D`, explicit `CameraPose`, and Hybrid 3D depth compositing.

use std::sync::{mpsc, Arc};

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Vec3};
use splat_core::Spv1Scene;
use thiserror::Error;

use crate::camera::{
    clamp_dpr, fit_scale, framed_camera_pose, free_orbit_camera_pose, CameraPose, CameraState,
    FreeCameraState, BG_CLEAR_COLOR,
};
use crate::sort::{
    camera_pos_changed, sort_splats_depth, view_dir_changed, AsyncSplatSorter, SortScratch,
};

const NEAR_PLANE: f32 = 0.01;
const HYBRID_NEAR: f32 = 0.1;
const HYBRID_FAR: f32 = 5000.0;
const MAX_DYN_LIGHTS: usize = 64;
const DEFAULT_FLOW_RGBA: [u8; 4] = [128, 128, 0, 0];

/// Image-UV water shader parameters matching `splatEffectsDyno.js`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplatWaterUniforms {
    pub enabled: bool,
    /// `0 = calm_lake`, `1 = rippling_river`, `2 = waterfall_cascade`.
    pub mode: u32,
    pub speed: f32,
    pub amplitude: f32,
    pub advection_blend: f32,
    pub shimmer: f32,
    pub loop_duration_s: f32,
    pub time_s: f32,
    pub focal_px: f32,
    pub img_w: f32,
    pub img_h: f32,
}

impl Default for SplatWaterUniforms {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: 1,
            speed: 1.0,
            amplitude: 0.5,
            advection_blend: 0.75,
            shimmer: 0.35,
            loop_duration_s: 4.0,
            time_s: 0.0,
            focal_px: 1000.0,
            img_w: 1024.0,
            img_h: 1024.0,
        }
    }
}

impl SplatWaterUniforms {
    fn to_gpu_arrays(self) -> ([f32; 4], [f32; 4], [f32; 4]) {
        (
            [
                if self.enabled { 1.0 } else { 0.0 },
                self.mode as f32,
                self.speed,
                self.amplitude,
            ],
            [
                self.advection_blend,
                self.shimmer,
                self.loop_duration_s.max(0.5),
                self.time_s,
            ],
            [
                self.focal_px.max(1.0),
                self.img_w.max(1.0),
                self.img_h.max(1.0),
                0.0,
            ],
        )
    }
}

/// Errors produced during headless adapter creation or offscreen rendering.
#[derive(Debug, Error)]
pub enum RenderError {
    #[error("invalid render target dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("no suitable wgpu adapter found")]
    AdapterNotFound,
    #[error("failed to request wgpu device: {0}")]
    DeviceRequest(String),
    #[error("failed to map GPU readback buffer: {0}")]
    BufferMap(String),
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SplatFxLight {
    pub pos_and_radius: [f32; 4],
    pub color_and_energy: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SplatUniforms {
    world_to_camera_c0: [f32; 4],
    world_to_camera_c1: [f32; 4],
    world_to_camera_c2: [f32; 4],
    camera_pos_and_focal: [f32; 4],
    frame_and_pan: [f32; 4],
    params: [f32; 4],     // x=ewa_filter, y=use_mip_comp, z=near_plane, w=sh_degree
    sh_scales: [f32; 4],  // xyz=sh_scales, w=time_rad
    fx_params: [f32; 4],  // x=unused, y=unused, z=light_boost, w=light_count
    depth_proj: [f32; 4], // x=far/(far-near), y=-(far*near)/(far-near), z=use_proj_z, w=target_is_srgb
    water_params: [f32; 4], // x=enabled, y=mode, z=speed, w=amp
    water_extra: [f32; 4], // x=advection_blend, y=shimmer, z=loop_duration_s, w=time_s
    water_cam: [f32; 4],  // x=focal_px, y=img_w, z=img_h, w=0
}

// Keep Rust `SplatUniforms` byte layout identical to WGSL `Uniforms` (12 * vec4<f32>).
const _: () = assert!(std::mem::size_of::<SplatUniforms>() == 192);

#[derive(Debug, Clone, Copy)]
struct SceneMeta {
    width: u32,
    height: u32,
    focal: f32,
    focus_center: [f32; 3],
    orbit_distance: f32,
    sh_degree: u8,
    sh_scales: [f32; 3],
    ewa_filter: f32,
    antialiased: bool,
    default_free_camera: bool,
}

/// Request a headless `wgpu` device/queue, preferring hardware and falling back to software.
pub fn create_headless_device() -> Result<(wgpu::Device, wgpu::Queue), RenderError> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .or_else(|_| {
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
    })
    .map_err(|_| RenderError::AdapterNotFound)?;

    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("splat-render-headless"),
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .map_err(|e| RenderError::DeviceRequest(e.to_string()))
}

fn storage_buf<T: Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> wgpu::Buffer {
    let bytes = if data.is_empty() {
        &[0u8; 16][..]
    } else {
        bytemuck::cast_slice(data)
    };
    let size = (bytes.len() as u64).max(16);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    buffer
        .slice(..bytes.len() as u64)
        .get_mapped_range_mut()
        .expect("mapped_at_creation buffer range")
        .copy_from_slice(bytes);
    buffer.unmap();
    buffer
}

fn create_flow_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("splat-flow-map-texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_flow_texture(queue, &tex, rgba, width, height);
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn write_flow_texture(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    rgba: &[u8],
    width: u32,
    height: u32,
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn create_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    pos_buf: &wgpu::Buffer,
    geom_buf: &wgpu::Buffer,
    sh0_buf: &wgpu::Buffer,
    sh1_buf: &wgpu::Buffer,
    sh2_buf: &wgpu::Buffer,
    lights_buf: &wgpu::Buffer,
    layer_flags_buf: &wgpu::Buffer,
    flow_view: &wgpu::TextureView,
    flow_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("splat-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: pos_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: geom_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sh0_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: sh1_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: sh2_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: lights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: layer_flags_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(flow_view),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::Sampler(flow_sampler),
            },
        ],
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    depth_test: bool,
) -> wgpu::RenderPipeline {
    let depth_stencil = depth_test.then_some(wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::LessEqual),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(if depth_test {
            "splat-pipeline-depth"
        } else {
            "splat-pipeline"
        }),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<u32>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &[wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Uint32,
                }],
            })],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// SuperSplat-parity `wgpu` 3D Gaussian splat renderer.
pub struct SplatRenderer {
    target_format: wgpu::TextureFormat,
    shader: wgpu::ShaderModule,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: wgpu::RenderPipeline,
    depth_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    lights_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pos_buffer: wgpu::Buffer,
    geom_buffer: wgpu::Buffer,
    sh0_buffer: wgpu::Buffer,
    sh1_buffer: wgpu::Buffer,
    sh2_buffer: wgpu::Buffer,
    layer_flags_buffer: wgpu::Buffer,
    flow_texture: wgpu::Texture,
    flow_view: wgpu::TextureView,
    flow_sampler: wgpu::Sampler,
    flow_tex_size: (u32, u32),
    has_custom_flow_map: bool,
    water_uniforms: SplatWaterUniforms,
    sort_index_buffer: Option<wgpu::Buffer>,
    sort_index_capacity: u64,
    positions_cpu: Arc<Vec<[f32; 3]>>,
    sort_scratch: SortScratch,
    sort_out: Vec<u32>,
    async_sorter: AsyncSplatSorter,
    pending_sort: Option<([f32; 3], [f32; 3])>,
    scene_generation: u64,
    splat_count: u32,
    visible_count: u32,
    last_sort_dir: [f32; 3],
    last_sort_pos: [f32; 3],
    scene_meta: Option<SceneMeta>,
    clear_color: wgpu::Color,
}

impl SplatRenderer {
    /// Create a renderer targeting `target_format`.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat-render-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat-bind-group-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<SplatUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                storage_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
                storage_entry(6),
                storage_entry(7),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat-uniform-buffer"),
            size: std::mem::size_of::<SplatUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dummy_u32: &[[u32; 4]] = &[[0x8080_8080; 4]];
        let dummy_f32: &[[f32; 4]] = &[[0.0; 4]];
        let dummy_flag: &[u32] = &[0u32];
        let pos_buffer = storage_buf(device, "splat-pos-dummy", dummy_f32);
        let geom_buffer = storage_buf(device, "splat-geom-dummy", dummy_u32);
        let sh0_buffer = storage_buf(device, "splat-sh0-dummy", dummy_u32);
        let sh1_buffer = storage_buf(device, "splat-sh1-dummy", dummy_u32);
        let sh2_buffer = storage_buf(device, "splat-sh2-dummy", dummy_u32);
        let layer_flags_buffer = storage_buf(device, "splat-layer-flags-dummy", dummy_flag);
        let lights_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat-lights-buffer"),
            size: (MAX_DYN_LIGHTS * std::mem::size_of::<SplatFxLight>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let flow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("splat-flow-map-default"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let flow_view = flow_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let flow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("splat-flow-map-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let bind_group = create_bind_group(
            device,
            &bind_group_layout,
            &uniform_buffer,
            &pos_buffer,
            &geom_buffer,
            &sh0_buffer,
            &sh1_buffer,
            &sh2_buffer,
            &lights_buffer,
            &layer_flags_buffer,
            &flow_view,
            &flow_sampler,
        );

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splat-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = make_pipeline(device, &pipeline_layout, &shader, target_format, false);
        let depth_pipeline = make_pipeline(device, &pipeline_layout, &shader, target_format, true);

        Self {
            target_format,
            shader,
            bind_group_layout,
            pipeline_layout,
            pipeline,
            depth_pipeline,
            uniform_buffer,
            lights_buffer,
            bind_group,
            pos_buffer,
            geom_buffer,
            sh0_buffer,
            sh1_buffer,
            sh2_buffer,
            layer_flags_buffer,
            flow_texture,
            flow_view,
            flow_sampler,
            flow_tex_size: (1, 1),
            has_custom_flow_map: false,
            water_uniforms: SplatWaterUniforms::default(),
            sort_index_buffer: None,
            sort_index_capacity: 0,
            positions_cpu: Arc::new(Vec::new()),
            sort_scratch: SortScratch::default(),
            sort_out: Vec::new(),
            async_sorter: AsyncSplatSorter::spawn(),
            pending_sort: None,
            scene_generation: 0,
            splat_count: 0,
            visible_count: 0,
            last_sort_dir: [0.0, 0.0, 1.0],
            last_sort_pos: [0.0, 0.0, 0.0],
            scene_meta: None,
            clear_color: BG_CLEAR_COLOR,
        }
    }

    /// Return the default solid dark clear color matching `#0b0d12`.
    pub fn clear_color() -> wgpu::Color {
        BG_CLEAR_COLOR
    }

    /// Set the clear color used by offscreen renders (supports Optical Darkroom Dark/Light themes).
    pub fn set_clear_color(&mut self, color: wgpu::Color) {
        self.clear_color = color;
    }

    /// Register a wake callback invoked when an async background depth sort completes.
    pub fn set_sort_wake_callback(&self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
        self.async_sorter.set_wake_callback(cb);
    }

    /// Return the total number of splats currently uploaded to the GPU.
    pub fn splat_count(&self) -> u32 {
        self.splat_count
    }

    /// Return `true` if the uploaded scene defaults to `Free 3D` navigation (e.g. negative-Z `.ply`).
    pub fn prefers_free_camera(&self) -> bool {
        self.scene_meta.is_some_and(|m| m.default_free_camera)
    }

    /// Upload a GPU-ready [`Spv1Scene`] (SH0–SH3) and perform an initial back-to-front depth sort.
    pub fn upload_spv1(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Spv1Scene) {
        self.upload_spv1_with_mode(device, queue, scene, None);
    }

    /// Upload a GPU-ready [`Spv1Scene`] applying lifted-scene AA/EWA overrides for `mode_hint`.
    pub fn upload_spv1_with_mode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Spv1Scene,
        mode_hint: Option<&str>,
    ) {
        let count = scene.count.min(scene.pos_alpha.len()).min(scene.geom.len());
        if count == 0 {
            self.clear_scene();
            return;
        }

        self.scene_generation = self.scene_generation.wrapping_add(1);
        let dummy_u32: &[[u32; 4]] = &[[0x8080_8080; 4]];
        self.pos_buffer = storage_buf(device, "splat-pos-buf", &scene.pos_alpha[..count]);
        self.geom_buffer = storage_buf(device, "splat-geom-buf", &scene.geom[..count]);
        self.sh0_buffer = storage_buf(
            device,
            "splat-sh0-buf",
            scene
                .sh_bands
                .first()
                .map(|b| &b[..count.min(b.len())])
                .unwrap_or(dummy_u32),
        );
        self.sh1_buffer = storage_buf(
            device,
            "splat-sh1-buf",
            scene
                .sh_bands
                .get(1)
                .map(|b| &b[..count.min(b.len())])
                .unwrap_or(dummy_u32),
        );
        self.sh2_buffer = storage_buf(
            device,
            "splat-sh2-buf",
            scene
                .sh_bands
                .get(2)
                .map(|b| &b[..count.min(b.len())])
                .unwrap_or(dummy_u32),
        );
        let dummy_flag: &[u32] = &[0u32];
        let layer_flags_slice = if scene.layer_flags.len() >= count {
            &scene.layer_flags[..count]
        } else {
            dummy_flag
        };
        self.layer_flags_buffer = storage_buf(device, "splat-layer-flags-buf", layer_flags_slice);
        self.bind_group = create_bind_group(
            device,
            &self.bind_group_layout,
            &self.uniform_buffer,
            &self.pos_buffer,
            &self.geom_buffer,
            &self.sh0_buffer,
            &self.sh1_buffer,
            &self.sh2_buffer,
            &self.lights_buffer,
            &self.layer_flags_buffer,
            &self.flow_view,
            &self.flow_sampler,
        );

        let positions: Vec<[f32; 3]> = scene.pos_alpha[..count]
            .iter()
            .map(|p| [p[0], p[1], p[2]])
            .collect();
        let initial_dir = [0.0, 0.0, 1.0];
        let initial_pos = [0.0, 0.0, 0.0];
        let vis = sort_splats_depth(
            &positions,
            initial_dir,
            initial_pos,
            &mut self.sort_scratch,
            &mut self.sort_out,
        );
        let vis_buf = self.sort_out[..vis].to_vec();
        let pos_arc = Arc::new(positions);
        self.async_sorter
            .set_positions(self.scene_generation, Arc::clone(&pos_arc));
        self.positions_cpu = pos_arc;
        self.splat_count = count as u32;
        self.upload_sort_indices(device, queue, count, &vis_buf);
        self.last_sort_dir = initial_dir;
        self.last_sort_pos = initial_pos;
        self.pending_sort = None;

        let (ewa_filter, antialiased) = scene.effective_ewa_and_aa(mode_hint);
        let fallback_depth = scene.center_depth.max(0.05);
        let focus_center = scene
            .focus_center
            .filter(|c| c.iter().all(|v| v.is_finite()))
            .unwrap_or([0.0, 0.0, fallback_depth]);
        let orbit_distance = scene
            .orbit_distance
            .filter(|d| d.is_finite() && *d > 0.05)
            .unwrap_or(fallback_depth);

        self.scene_meta = Some(SceneMeta {
            width: scene.width.max(1),
            height: scene.height.max(1),
            focal: scene.focal.max(1.0),
            focus_center,
            orbit_distance,
            sh_degree: scene.sh_degree.min(3),
            sh_scales: scene.sh_scales,
            ewa_filter: ewa_filter.max(0.01),
            antialiased,
            default_free_camera: scene.default_free_camera,
        });
    }

    pub(crate) fn clear_scene(&mut self) {
        self.scene_generation = self.scene_generation.wrapping_add(1);
        self.splat_count = 0;
        self.visible_count = 0;
        self.scene_meta = None;
        self.pending_sort = None;
        let empty = Arc::new(Vec::new());
        self.async_sorter
            .set_positions(self.scene_generation, Arc::clone(&empty));
        self.positions_cpu = empty;
    }

    fn upload_sort_indices(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        capacity_count: usize,
        visible: &[u32],
    ) {
        let cap_bytes = (capacity_count.max(1) * std::mem::size_of::<u32>()) as u64;
        if self.sort_index_buffer.is_none() || self.sort_index_capacity < cap_bytes {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("splat-sort-index-buffer"),
                size: cap_bytes,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.sort_index_buffer = Some(buf);
            self.sort_index_capacity = cap_bytes;
        }
        if !visible.is_empty() {
            if let Some(buf) = &self.sort_index_buffer {
                queue.write_buffer(buf, 0, bytemuck::cast_slice(visible));
            }
        }
        self.visible_count = visible.len() as u32;
    }

    /// Poll for completed async depth sort results and schedule a new sort when view moves.
    pub fn update_sort_async(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view_dir: [f32; 3],
        camera_pos: [f32; 3],
        orbit_distance: f32,
    ) {
        if self.splat_count == 0 {
            return;
        }
        if let Some(done) = self.async_sorter.try_take_result(self.scene_generation) {
            let count = self.splat_count as usize;
            let vis = done.visible_count.min(done.indices.len());
            self.upload_sort_indices(device, queue, count, &done.indices[..vis]);
            self.last_sort_dir = done.view_dir;
            self.last_sort_pos = done.camera_pos;
        }
        let eff_orbit = if orbit_distance.is_finite() && orbit_distance > 0.0 {
            orbit_distance
        } else {
            self.scene_meta.map_or(1.0, |m| m.orbit_distance)
        };
        let need_sort = view_dir_changed(view_dir, self.last_sort_dir)
            || camera_pos_changed(camera_pos, self.last_sort_pos, eff_orbit);
        if self.async_sorter.is_in_flight() {
            self.pending_sort = need_sort.then_some((view_dir, camera_pos));
            return;
        }
        self.pending_sort = None;
        if need_sort {
            self.async_sorter
                .request_sort(self.scene_generation, view_dir, camera_pos);
        }
    }

    /// Synchronously sort splats for deterministic offscreen video frames.
    pub fn sort_sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view_dir: [f32; 3],
        camera_pos: [f32; 3],
    ) {
        if self.splat_count == 0 {
            return;
        }
        self.pending_sort = None;
        let vis = sort_splats_depth(
            &self.positions_cpu,
            view_dir,
            camera_pos,
            &mut self.sort_scratch,
            &mut self.sort_out,
        );
        let buf = self.sort_out[..vis].to_vec();
        self.upload_sort_indices(device, queue, self.splat_count as usize, &buf);
        self.last_sort_dir = view_dir;
        self.last_sort_pos = camera_pos;
    }

    /// Upload dynamic light emitter states for Hybrid 3D emissive glow shading.
    pub fn upload_fx_lights(&self, queue: &wgpu::Queue, lights: &[SplatFxLight]) {
        if !lights.is_empty() {
            let n = lights.len().min(MAX_DYN_LIGHTS);
            queue.write_buffer(&self.lights_buffer, 0, bytemuck::cast_slice(&lights[..n]));
        }
    }

    /// Configure image-UV water animation uniforms used during Hybrid / pose rendering.
    pub fn set_water_uniforms(&mut self, water: SplatWaterUniforms) {
        self.water_uniforms = water;
    }

    /// Upload an RGBA8 `flow_map.png` (`R=vx, G=vy, B=turbulence, A=water_mask`) to `@binding(8)`.
    pub fn upload_flow_map_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) {
        let Some(expected) = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
        else {
            return;
        };
        if width == 0 || height == 0 || rgba.len() != expected {
            return;
        }
        if self.flow_tex_size == (width, height) {
            write_flow_texture(queue, &self.flow_texture, rgba, width, height);
        } else {
            let (tex, view) = create_flow_texture(device, queue, rgba, width, height);
            self.flow_texture = tex;
            self.flow_view = view;
            self.flow_tex_size = (width, height);
            self.bind_group = create_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buffer,
                &self.pos_buffer,
                &self.geom_buffer,
                &self.sh0_buffer,
                &self.sh1_buffer,
                &self.sh2_buffer,
                &self.lights_buffer,
                &self.layer_flags_buffer,
                &self.flow_view,
                &self.flow_sampler,
            );
        }
        self.has_custom_flow_map = true;
    }

    /// Reset the flow map texture to the default 1×1 transparent `[128, 128, 0, 0]` texel.
    pub fn clear_flow_map(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.has_custom_flow_map && self.flow_tex_size == (1, 1) {
            return;
        }
        if self.flow_tex_size == (1, 1) {
            write_flow_texture(queue, &self.flow_texture, &DEFAULT_FLOW_RGBA, 1, 1);
        } else {
            let (tex, view) = create_flow_texture(device, queue, &DEFAULT_FLOW_RGBA, 1, 1);
            self.flow_texture = tex;
            self.flow_view = view;
            self.flow_tex_size = (1, 1);
            self.bind_group = create_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buffer,
                &self.pos_buffer,
                &self.geom_buffer,
                &self.sh0_buffer,
                &self.sh1_buffer,
                &self.sh2_buffer,
                &self.lights_buffer,
                &self.layer_flags_buffer,
                &self.flow_view,
                &self.flow_sampler,
            );
        }
        self.has_custom_flow_map = false;
    }

    /// Update uniforms for `Framed` [`CameraState`].
    pub fn prepare_uniforms(
        &self,
        queue: &wgpu::Queue,
        camera: &CameraState,
        viewport_px: (u32, u32),
        dpr: f32,
    ) {
        self.prepare_uniforms_with_srgb(
            queue,
            camera,
            viewport_px,
            dpr,
            self.target_format.is_srgb(),
        );
    }

    fn prepare_uniforms_with_srgb(
        &self,
        queue: &wgpu::Queue,
        camera: &CameraState,
        viewport_px: (u32, u32),
        dpr: f32,
        target_is_srgb: bool,
    ) {
        let Some(meta) = self.scene_meta else {
            return;
        };
        let _ = clamp_dpr(dpr);
        let (rot, cam_pos, _view_dir) =
            framed_camera_pose(meta.focus_center, camera.yaw, camera.pitch);
        let vw = viewport_px.0.max(1) as f32;
        let vh = viewport_px.1.max(1) as f32;
        let fit = fit_scale(meta.width, meta.height, viewport_px.0, viewport_px.1);
        let focal = meta.focal * fit * camera.zoom;
        self.write_uniforms(
            queue,
            &meta,
            rot,
            cam_pos,
            focal,
            (vw, vh),
            [camera.pan[0] * vw, camera.pan[1] * vh],
            [0.0; 4],
            false,
            target_is_srgb,
        );
    }

    /// Update uniforms for `Free 3D` [`FreeCameraState`].
    pub fn prepare_free_uniforms(
        &self,
        queue: &wgpu::Queue,
        camera: &FreeCameraState,
        viewport_px: (u32, u32),
        dpr: f32,
    ) {
        let Some(meta) = self.scene_meta else {
            return;
        };
        let _ = clamp_dpr(dpr);
        let (rot, cam_pos, _view_dir) = free_orbit_camera_pose(camera);
        let vw = viewport_px.0.max(1) as f32;
        let vh = viewport_px.1.max(1) as f32;
        let fit = fit_scale(meta.width, meta.height, viewport_px.0, viewport_px.1);
        let base_half_tan = (0.5 * meta.height.max(1) as f32) / meta.focal.max(1.0);
        let free_half_tan = (0.5 * camera.fov_deg.clamp(5.0, 140.0).to_radians())
            .tan()
            .max(1e-4);
        let focal = meta.focal * fit * (base_half_tan / free_half_tan);
        self.write_uniforms(
            queue,
            &meta,
            rot,
            cam_pos,
            focal,
            (vw, vh),
            [0.0, 0.0],
            [0.0; 4],
            false,
            self.target_format.is_srgb(),
        );
    }

    /// Update uniforms for an explicit world-space [`CameraPose`] (Hybrid 3D & C2 camera paths).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_pose_uniforms(
        &self,
        queue: &wgpu::Queue,
        pose: &CameraPose,
        viewport_px: (u32, u32),
        use_depth_proj: bool,
        time_rad: f32,
        fx_params: [f32; 4],
    ) {
        self.prepare_pose_uniforms_with_srgb(
            queue,
            pose,
            viewport_px,
            use_depth_proj,
            time_rad,
            fx_params,
            self.target_format.is_srgb(),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_pose_uniforms_with_srgb(
        &self,
        queue: &wgpu::Queue,
        pose: &CameraPose,
        viewport_px: (u32, u32),
        use_depth_proj: bool,
        time_rad: f32,
        fx_params: [f32; 4],
        target_is_srgb: bool,
    ) {
        let Some(meta) = self.scene_meta else {
            return;
        };
        let rot = opencv_look_at_rot(pose.position, pose.target);
        let vw = viewport_px.0.max(1) as f32;
        let vh = viewport_px.1.max(1) as f32;
        let half_fov = (pose.fov_deg.clamp(5.0, 140.0) * 0.5).to_radians();
        let focal = (0.5 * vh) / half_fov.tan().max(0.05);
        let srgb_flag = if target_is_srgb { 1.0 } else { 0.0 };
        let (water_params, water_extra, water_cam) = self.water_uniforms.to_gpu_arrays();
        let uniforms = SplatUniforms {
            world_to_camera_c0: [rot.x_axis.x, rot.x_axis.y, rot.x_axis.z, 0.0],
            world_to_camera_c1: [rot.y_axis.x, rot.y_axis.y, rot.y_axis.z, 0.0],
            world_to_camera_c2: [rot.z_axis.x, rot.z_axis.y, rot.z_axis.z, 0.0],
            camera_pos_and_focal: [pose.position[0], pose.position[1], pose.position[2], focal],
            frame_and_pan: [vw, vh, 0.0, 0.0],
            params: [
                meta.ewa_filter,
                if meta.antialiased { 1.0 } else { 0.0 },
                if use_depth_proj {
                    HYBRID_NEAR
                } else {
                    NEAR_PLANE
                },
                f32::from(meta.sh_degree),
            ],
            sh_scales: [
                meta.sh_scales[0],
                meta.sh_scales[1],
                meta.sh_scales[2],
                time_rad,
            ],
            fx_params,
            depth_proj: if use_depth_proj {
                [
                    HYBRID_FAR / (HYBRID_FAR - HYBRID_NEAR),
                    -(HYBRID_FAR * HYBRID_NEAR) / (HYBRID_FAR - HYBRID_NEAR),
                    1.0,
                    srgb_flag,
                ]
            } else {
                [0.0, 0.0, 0.0, srgb_flag]
            },
            water_params,
            water_extra,
            water_cam,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    #[allow(clippy::too_many_arguments)]
    fn write_uniforms(
        &self,
        queue: &wgpu::Queue,
        meta: &SceneMeta,
        rot: Mat3,
        cam_pos: [f32; 3],
        focal: f32,
        frame: (f32, f32),
        pan: [f32; 2],
        fx_params: [f32; 4],
        use_depth_proj: bool,
        target_is_srgb: bool,
    ) {
        let srgb_flag = if target_is_srgb { 1.0 } else { 0.0 };
        let uniforms = SplatUniforms {
            world_to_camera_c0: [rot.x_axis.x, rot.x_axis.y, rot.x_axis.z, 0.0],
            world_to_camera_c1: [rot.y_axis.x, rot.y_axis.y, rot.y_axis.z, 0.0],
            world_to_camera_c2: [rot.z_axis.x, rot.z_axis.y, rot.z_axis.z, 0.0],
            camera_pos_and_focal: [cam_pos[0], cam_pos[1], cam_pos[2], focal],
            frame_and_pan: [frame.0, frame.1, pan[0], pan[1]],
            params: [
                meta.ewa_filter,
                if meta.antialiased { 1.0 } else { 0.0 },
                if use_depth_proj {
                    HYBRID_NEAR
                } else {
                    NEAR_PLANE
                },
                f32::from(meta.sh_degree),
            ],
            sh_scales: [meta.sh_scales[0], meta.sh_scales[1], meta.sh_scales[2], 0.0],
            fx_params,
            depth_proj: [0.0, 0.0, 0.0, srgb_flag],
            water_params: [0.0; 4],
            water_extra: [0.0; 4],
            water_cam: [0.0; 4],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Issue draw commands into `pass` using previously prepared uniforms.
    pub fn draw_pass(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_with_pipeline(pass, &self.pipeline);
    }

    /// Issue depth-tested draw commands into a Hybrid 3D render pass (`Depth32Float`).
    pub fn draw_depth_tested(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.draw_with_pipeline(pass, &self.depth_pipeline);
    }

    /// Prepare uniforms and render the uploaded scene into `pass`.
    pub fn render_to_pass(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        queue: &wgpu::Queue,
        camera: &CameraState,
        viewport_px: (u32, u32),
        dpr: f32,
    ) {
        self.prepare_uniforms(queue, camera, viewport_px, dpr);
        self.draw_pass(pass);
    }

    /// Render the scene offscreen into an RGBA8 buffer using `Framed` [`CameraState`].
    pub fn render_offscreen_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &CameraState,
        size: (u32, u32),
    ) -> Result<Vec<u8>, RenderError> {
        let (width, height) = size;
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions { width, height });
        }
        self.prepare_uniforms_with_srgb(queue, camera, (width, height), 1.0, false);
        self.render_offscreen_current(device, queue, size)
    }

    /// Render the scene offscreen into an RGBA8 buffer using an explicit world-space [`CameraPose`].
    pub fn render_offscreen_pose_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pose: &CameraPose,
        size: (u32, u32),
    ) -> Result<Vec<u8>, RenderError> {
        let (width, height) = size;
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions { width, height });
        }
        let view_dir = Vec3::from_array(pose.target) - Vec3::from_array(pose.position);
        let dir = view_dir.normalize_or(Vec3::Z);
        self.sort_sync(device, queue, dir.to_array(), pose.position);
        self.prepare_pose_uniforms_with_srgb(queue, pose, size, false, 0.0, [0.0; 4], false);
        self.render_offscreen_current(device, queue, size)
    }

    fn render_offscreen_current(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: (u32, u32),
    ) -> Result<Vec<u8>, RenderError> {
        let (width, height) = size;
        let offscreen_format = wgpu::TextureFormat::Rgba8Unorm;
        let offscreen_pipeline;
        let pipeline = if self.target_format == offscreen_format {
            &self.pipeline
        } else {
            offscreen_pipeline = make_pipeline(
                device,
                &self.pipeline_layout,
                &self.shader,
                offscreen_format,
                false,
            );
            &offscreen_pipeline
        };

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("splat-offscreen-texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: offscreen_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let buffer_size = u64::from(padded_bytes_per_row) * u64::from(height);

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat-offscreen-readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("splat-offscreen-encoder"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splat-offscreen-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(self.clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.draw_with_pipeline(&mut pass, pipeline);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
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
        let mut rgba = Vec::with_capacity((unpadded_bytes_per_row * height) as usize);
        for row in 0..height as usize {
            let start = row * padded_bytes_per_row as usize;
            let end = start + unpadded_bytes_per_row as usize;
            rgba.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        staging.unmap();
        Ok(rgba)
    }

    fn draw_with_pipeline(&self, pass: &mut wgpu::RenderPass<'_>, pipeline: &wgpu::RenderPipeline) {
        if self.visible_count == 0 || self.scene_meta.is_none() {
            return;
        }
        let Some(buf) = &self.sort_index_buffer else {
            return;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, buf.slice(..));
        pass.draw(0..4, 0..self.visible_count);
    }
}

/// Build an OpenCV camera-space (`+X` right, `+Y` down, `+Z` forward) world-to-camera rotation matrix.
pub fn opencv_look_at_rot(position: [f32; 3], target: [f32; 3]) -> Mat3 {
    let forward = (Vec3::from_array(target) - Vec3::from_array(position)).normalize_or(Vec3::Z);
    let world_down = if forward.y.abs() > 0.9999 {
        if forward.y > 0.0 {
            -Vec3::Z
        } else {
            Vec3::Z
        }
    } else {
        Vec3::Y
    };
    let right = world_down.cross(forward).normalize_or(Vec3::X);
    let down = forward.cross(right).normalize_or(Vec3::Y);
    // Rows of world_to_camera are [right, down, forward]; Mat3::from_cols_array stores columns.
    Mat3::from_cols_array(&[
        right.x, down.x, forward.x, right.y, down.y, forward.y, right.z, down.z, forward.z,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::framed_to_free;

    fn linear_to_srgb_f32(v: f32) -> f32 {
        let c = v.clamp(0.0, 1.0);
        if c <= 0.0031308 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    }

    fn make_test_spv1(
        means: &[[f32; 3]],
        scales: &[[f32; 3]],
        quats: &[[f32; 4]],
        colors_lin: &[[f32; 3]],
        opacities: &[f32],
        cam: (u32, u32, f32),
    ) -> Spv1Scene {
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
            let q = quats[i];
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
                q[0],
                q[1],
                q[2],
                q[3],
            ];
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut spv =
            splat_core::import_ply_bytes_to_spv1(&bytes, 1024).expect("import test 3dgs ply");
        spv.apply_camera_metadata(Some(width), Some(height), Some(focal), None);
        spv.center_depth = splat_core::center_depth_metric(&spv.pos_alpha, spv.count, 1.0);
        spv
    }

    #[test]
    fn test_framed_and_free_render_match_on_portrait_400x900_at_zoom_2() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let spv = make_test_spv1(
            &[[0.0, 0.0, 4.0]],
            &[[0.35, 0.35, 0.05]],
            &[[1.0, 0.0, 0.0, 0.0]],
            &[[0.9, 0.25, 0.2]],
            &[0.98],
            (1280, 720, 720.0),
        );
        renderer.upload_spv1(&device, &queue, &spv);

        let cam = CameraState {
            yaw: 0.0,
            pitch: 0.0,
            zoom: 2.0,
            pan: [0.0, 0.0],
        };
        let free = framed_to_free(&cam, [0.0, 0.0, 4.0], 720, 720.0);
        let size = (400u32, 900u32);
        let framed_px = renderer
            .render_offscreen_rgba(&device, &queue, &cam, size)
            .expect("framed render");
        renderer.prepare_free_uniforms(&queue, &free, size, 1.0);
        let free_px = renderer
            .render_offscreen_current(&device, &queue, size)
            .expect("free render");

        let count_lit = |buf: &[u8]| {
            buf.as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 40)
                .count() as i64
        };
        let framed_lit = count_lit(&framed_px);
        let free_lit = count_lit(&free_px);
        assert!(framed_lit > 100, "framed splat too small: {framed_lit}");
        assert!(
            (framed_lit - free_lit).abs() * 20 <= framed_lit,
            "zoom jump on 400x900 portrait: framed_lit={framed_lit} free_lit={free_lit}"
        );
    }

    #[test]
    fn test_update_sort_async_clears_pending_sort_when_not_needed() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let spv = make_test_spv1(
            &[[0.0, 0.0, 4.0], [0.5, 0.0, 6.0]],
            &[[0.1, 0.1, 0.1]; 2],
            &[[1.0, 0.0, 0.0, 0.0]; 2],
            &[[0.8, 0.2, 0.2]; 2],
            &[0.9; 2],
            (64, 64, 64.0),
        );
        renderer.upload_spv1(&device, &queue, &spv);
        assert!(!renderer.async_sorter.is_in_flight());

        // Seed a stale queued sort pose from an earlier frame while camera is back at initial pose.
        let initial_dir = renderer.last_sort_dir;
        let initial_pos = renderer.last_sort_pos;
        renderer.pending_sort = Some(([1.0, 0.0, 0.0], [10.0, 0.0, 0.0]));

        renderer.update_sort_async(&device, &queue, initial_dir, initial_pos, 1.0);

        assert!(
            renderer.pending_sort.is_none(),
            "stale pending_sort should be cleared when !is_in_flight && !need_sort"
        );
        assert!(
            !renderer.async_sorter.is_in_flight(),
            "stale pending_sort must not trigger a sort when camera no longer needs one"
        );
    }

    #[test]
    fn test_clear_scene_bumps_generation_and_drops_sorter_positions() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let mut renderer = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let spv = make_test_spv1(
            &[[0.0, 0.0, 4.0], [0.5, 0.0, 6.0]],
            &[[0.1, 0.1, 0.1]; 2],
            &[[1.0, 0.0, 0.0, 0.0]; 2],
            &[[0.8, 0.2, 0.2]; 2],
            &[0.9; 2],
            (64, 64, 64.0),
        );
        renderer.upload_spv1(&device, &queue, &spv);
        let gen_before = renderer.scene_generation;
        let weak_old = Arc::downgrade(&renderer.positions_cpu);
        assert!(weak_old.strong_count() >= 2);

        renderer.clear_scene();

        assert_eq!(renderer.scene_generation, gen_before.wrapping_add(1));
        assert!(renderer.positions_cpu.is_empty());
        assert_eq!(
            weak_old.strong_count(),
            0,
            "clear_scene must drop old positions from both renderer and async_sorter"
        );
        assert!(!renderer.async_sorter.is_in_flight());
        assert!(renderer.async_sorter.try_take_result(gen_before).is_none());
    }
}
