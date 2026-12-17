//! `wgpu` 3D Gaussian splat renderer supporting interactive render passes and offscreen RGBA readback.

use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use splat_core::PackedScene;
use thiserror::Error;

use crate::camera::{
    center_depth, clamp_dpr, fit_scale, world_to_camera_matrix, CameraState, BG_CLEAR_COLOR,
};

const SPLAT_STRIDE_BYTES: usize = 32;

const SPLAT_ATTRIBUTES: [wgpu::VertexAttribute; 4] = [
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
        format: wgpu::VertexFormat::Unorm8x4,
    },
    wgpu::VertexAttribute {
        offset: 28,
        shader_location: 3,
        format: wgpu::VertexFormat::Unorm8x4,
    },
];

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
struct SplatUniforms {
    world_to_camera_c0: [f32; 4],
    world_to_camera_c1: [f32; 4],
    world_to_camera_c2: [f32; 4],
    ndc_to_camera_and_focus: [f32; 4],
    frame_and_pan: [f32; 4],
    focal_and_pad: [f32; 4],
}

#[derive(Debug, Clone, Copy)]
struct SceneMeta {
    width: u32,
    height: u32,
    focal: f32,
    focus_depth: f32,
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
        ..Default::default()
    }))
    .map_err(|e| RenderError::DeviceRequest(e.to_string()))
}

/// `wgpu` 3D Gaussian splat renderer matching `web/viewer.js` projection and blending.
pub struct SplatRenderer {
    target_format: wgpu::TextureFormat,
    shader: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    splat_buffer: Option<wgpu::Buffer>,
    splat_buffer_capacity: u64,
    splat_count: u32,
    scene_meta: Option<SceneMeta>,
}

impl SplatRenderer {
    /// Create a renderer targeting `target_format`.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat-render-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat-uniform-bind-group-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(
                        std::mem::size_of::<SplatUniforms>() as u64,
                    ),
                },
                count: None,
            }],
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat-uniform-buffer"),
            size: std::mem::size_of::<SplatUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splat-uniform-bind-group"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splat-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = create_pipeline(device, &pipeline_layout, &shader, target_format);

        Self {
            target_format,
            shader,
            pipeline_layout,
            pipeline,
            uniform_buffer,
            uniform_bind_group,
            splat_buffer: None,
            splat_buffer_capacity: 0,
            splat_count: 0,
            scene_meta: None,
        }
    }

    /// Return the solid dark clear color matching `#0b0d12`.
    pub fn clear_color() -> wgpu::Color {
        BG_CLEAR_COLOR
    }

    /// Return the number of splats currently uploaded to the GPU.
    pub fn splat_count(&self) -> u32 {
        self.splat_count
    }

    /// Upload a packed 32-byte-per-splat scene to the GPU instance buffer.
    pub fn upload_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &PackedScene,
    ) {
        let valid_count = scene
            .splat_count
            .min(scene.splat_bytes.len() / SPLAT_STRIDE_BYTES)
            .min(u32::MAX as usize);

        if valid_count == 0 {
            self.splat_count = 0;
            self.scene_meta = None;
            return;
        }

        let byte_len = (valid_count * SPLAT_STRIDE_BYTES) as u64;
        let bytes = &scene.splat_bytes[..byte_len as usize];

        let needs_alloc = self.splat_buffer.is_none() || self.splat_buffer_capacity < byte_len;
        if needs_alloc {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("splat-instance-buffer"),
                size: byte_len,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, bytes);
            self.splat_buffer = Some(buffer);
            self.splat_buffer_capacity = byte_len;
        } else if let Some(buffer) = &self.splat_buffer {
            queue.write_buffer(buffer, 0, bytes);
        }

        let focus_depth = if scene.center_depth.is_finite() && scene.center_depth > 0.0 {
            scene.center_depth
        } else {
            center_depth(bytes, 1.0).max(0.01)
        };

        self.splat_count = valid_count as u32;
        self.scene_meta = if scene.width > 0
            && scene.height > 0
            && scene.focal.is_finite()
            && scene.focal > 0.0
        {
            Some(SceneMeta {
                width: scene.width,
                height: scene.height,
                focal: scene.focal,
                focus_depth,
            })
        } else {
            None
        };
    }

    /// Update GPU uniform buffer for `camera`, physical `viewport_px`, and clamped `dpr`.
    pub fn prepare_uniforms(
        &self,
        queue: &wgpu::Queue,
        camera: &CameraState,
        viewport_px: (u32, u32),
        dpr: f32,
    ) {
        let Some(meta) = self.scene_meta else {
            return;
        };
        let _effective_dpr = clamp_dpr(dpr);
        let vw = viewport_px.0.max(1) as f32;
        let vh = viewport_px.1.max(1) as f32;
        let fit = fit_scale(meta.width, meta.height, viewport_px.0, viewport_px.1);
        let rot = world_to_camera_matrix(camera.yaw, camera.pitch);

        let uniforms = SplatUniforms {
            world_to_camera_c0: [rot.x_axis.x, rot.x_axis.y, rot.x_axis.z, 0.0],
            world_to_camera_c1: [rot.y_axis.x, rot.y_axis.y, rot.y_axis.z, 0.0],
            world_to_camera_c2: [rot.z_axis.x, rot.z_axis.y, rot.z_axis.z, 0.0],
            ndc_to_camera_and_focus: [
                meta.width as f32 / (2.0 * meta.focal),
                meta.height as f32 / (2.0 * meta.focal),
                1.0,
                meta.focus_depth,
            ],
            frame_and_pan: [vw, vh, camera.pan[0] * vw, camera.pan[1] * vh],
            focal_and_pad: [meta.focal * fit * camera.zoom, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Issue draw commands into `pass` using previously prepared uniforms.
    /// Useful in `egui_wgpu::CallbackTrait::paint` where `queue` is unavailable.
    pub fn draw_pass<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        self.draw_with_pipeline(pass, &self.pipeline);
    }

    /// Prepare uniforms and render the uploaded scene into `pass`.
    pub fn render_to_pass<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        queue: &wgpu::Queue,
        camera: &CameraState,
        viewport_px: (u32, u32),
        dpr: f32,
    ) {
        self.prepare_uniforms(queue, camera, viewport_px, dpr);
        self.draw_pass(pass);
    }

    /// Render the scene offscreen into an RGBA8 buffer (`size.0 * size.1 * 4` bytes).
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

        let offscreen_format = wgpu::TextureFormat::Rgba8Unorm;
        let offscreen_pipeline;
        let pipeline = if self.target_format == offscreen_format {
            &self.pipeline
        } else {
            offscreen_pipeline = create_pipeline(
                device,
                &self.pipeline_layout,
                &self.shader,
                offscreen_format,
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

        self.prepare_uniforms(queue, camera, (width, height), 1.0);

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
                        load: wgpu::LoadOp::Clear(Self::clear_color()),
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

    fn draw_with_pipeline<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        pipeline: &'a wgpu::RenderPipeline,
    ) {
        if self.splat_count == 0 || self.scene_meta.is_none() {
            return;
        }
        let Some(buffer) = &self.splat_buffer else {
            return;
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.uniform_bind_group, &[]);
        pass.set_vertex_buffer(0, buffer.slice(..));
        pass.draw(0..4, 0..self.splat_count);
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("splat-render-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: SPLAT_STRIDE_BYTES as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &SPLAT_ATTRIBUTES,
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
        depth_stencil: None,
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
