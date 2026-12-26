//! Dedicated native `wgpu` point-cloud renderer supporting Weighted Blended OIT
//! (`SoftSolid`), `AdditiveGlow`, and an ordered 8-slot WGSL modifier stack.

use std::num::NonZeroU64;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use splat_core::PairedPointClouds;

use crate::camera::CameraPose;
use crate::point_cloud_types::{
    ModifierSlot, MotionEnvelope, PointCloudBlendMode, PointCloudModifierKind, PointCloudPreset,
    StaggerMode, MAX_MODIFIER_SLOTS,
};
use crate::renderer::{opencv_look_at_rot, RenderError};

#[cfg(test)]
const OP_NONE: u32 = 0;
const OP_DECIMATE: u32 = 1;
const OP_MORPH: u32 = 2;
const OP_LEAK: u32 = 3;
const OP_NOISE: u32 = 4;
const OP_WIND: u32 = 5;

const WBOIT_ACCUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const WBOIT_REVEAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

const RESOLVE_WGSL: &str = r#"
struct ResolveUniforms {
    // Only bg_rgb / target_is_srgb are read here; layout mirrors PointCloudUniforms.
    pad0: vec4<f32>,
    pad1: vec4<f32>,
    pad2: vec4<f32>,
    pad3: vec4<f32>,
    frame_and_flags: vec4<f32>,
    pad5: vec4<f32>,
    pad6: vec4<f32>,
    style_1: vec4<f32>,
};

@group(0) @binding(0) var accum_tex: texture_2d<f32>;
@group(0) @binding(1) var reveal_tex: texture_2d<f32>;
@group(0) @binding(2) var<uniform> resolve_u: ResolveUniforms;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let s = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = s / 12.92;
    let high = pow(max((s + vec3<f32>(0.055)) / 1.055, vec3<f32>(1e-6)), vec3<f32>(2.4));
    return select(high, low, s <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let l = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = l * 12.92;
    let high = 1.055 * pow(max(l, vec3<f32>(1e-6)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, l <= vec3<f32>(0.0031308));
}

fn safe_accum_channel(x: f32) -> f32 {
    return select(select(0.0, 65000.0, x > 65000.0), x, (x >= 0.0) && (x <= 65000.0));
}

fn safe_accum_rgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        safe_accum_channel(rgb.r),
        safe_accum_channel(rgb.g),
        safe_accum_channel(rgb.b),
    );
}

@vertex
fn vs_resolve(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(pos.xy);
    let accum = textureLoad(accum_tex, coord, 0);
    let reveal = clamp(textureLoad(reveal_tex, coord, 0).r, 0.0, 1.0);
    let bg_lin = srgb_to_linear(resolve_u.style_1.xyz);
    let a_finite = (accum.a >= 0.0) && (accum.a <= 65000.0);
    let a_overflow = accum.a > 65000.0;
    let safe_a = select(65000.0, max(accum.a, 1e-5), a_finite);
    let avg_lin = clamp(safe_accum_rgb(accum.rgb) / safe_a, vec3<f32>(0.0), vec3<f32>(1.0));
    let has_sample = (a_finite && (accum.a > 1e-5)) || a_overflow;
    let coverage = select(0.0, clamp(1.0 - reveal, 0.0, 1.0), has_sample);
    let out_lin = clamp(mix(bg_lin, avg_lin, coverage), vec3<f32>(0.0), vec3<f32>(1.0));
    let out_rgb = select(
        linear_to_srgb(out_lin),
        out_lin,
        resolve_u.frame_and_flags.z > 0.5,
    );
    return vec4<f32>(out_rgb, 1.0);
}

@fragment
fn fs_resolve_additive(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(pos.xy);
    let accum = textureLoad(accum_tex, coord, 0);
    let bg_lin = srgb_to_linear(resolve_u.style_1.xyz);
    let out_lin = clamp(bg_lin + safe_accum_rgb(accum.rgb), vec3<f32>(0.0), vec3<f32>(1.0));
    let out_rgb = select(
        linear_to_srgb(out_lin),
        out_lin,
        resolve_u.frame_and_flags.z > 0.5,
    );
    return vec4<f32>(out_rgb, 1.0);
}
"#;

/// Per-frame timing and endpoint-lock overrides for [`PointCloudRenderer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointCloudFrameParams {
    pub progress: f32,
    pub time_s: f32,
    pub loop_duration_s: f32,
    pub endpoint_lock_override: Option<bool>,
}

impl Default for PointCloudFrameParams {
    fn default() -> Self {
        Self {
            progress: 0.0,
            time_s: 0.0,
            loop_duration_s: 4.0,
            endpoint_lock_override: None,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct ModifierSlotUniform {
    pub header: [u32; 4],
    pub params_0: [f32; 4],
    pub params_1: [f32; 4],
    pub params_2: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ModifierSlotUniform>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PointCloudUniforms {
    world_to_camera_c0: [f32; 4],
    world_to_camera_c1: [f32; 4],
    world_to_camera_c2: [f32; 4],
    camera_pos_and_focal: [f32; 4],
    frame_and_flags: [f32; 4],
    timing: [f32; 4],
    style_0: [f32; 4],
    style_1: [f32; 4],
    modifiers: [ModifierSlotUniform; MAX_MODIFIER_SLOTS],
}

const _: () = assert!(std::mem::size_of::<PointCloudUniforms>() == 640);

fn stagger_mode_code(mode: StaggerMode) -> u32 {
    match mode {
        StaggerMode::Uniform => 0,
        StaggerMode::DepthNearToFar => 1,
        StaggerMode::DepthFarToNear => 2,
        StaggerMode::RadialOut => 3,
        StaggerMode::Luminance => 4,
        StaggerMode::Noise => 5,
    }
}

fn finite_or(val: f32, fallback: f32) -> f32 {
    if val.is_finite() {
        val
    } else {
        fallback
    }
}

fn normalized_dir(dir: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let v = Vec3::new(
        finite_or(dir[0], 0.0),
        finite_or(dir[1], 0.0),
        finite_or(dir[2], 0.0),
    );
    v.try_normalize()
        .unwrap_or_else(|| Vec3::from_array(fallback))
        .to_array()
}

fn pack_single_modifier(slot: &ModifierSlot) -> ModifierSlotUniform {
    match &slot.kind {
        PointCloudModifierKind::Decimate(p) => ModifierSlotUniform {
            header: [OP_DECIMATE, 0, 0, 0],
            params_0: [
                finite_or(p.density, 1.0).clamp(0.0, 1.0),
                finite_or(p.edge_preserve, 0.0).clamp(0.0, 1.0),
                0.0,
                0.0,
            ],
            ..ModifierSlotUniform::default()
        },
        PointCloudModifierKind::Morph(p) => ModifierSlotUniform {
            header: [OP_MORPH, stagger_mode_code(p.stagger_mode), 0, 0],
            params_0: [
                finite_or(p.stagger_amount, 0.0).clamp(0.0, 0.7),
                finite_or(p.z_arc, 0.0),
                finite_or(p.swirl_rad, 0.0),
                finite_or(p.mid_desaturation, 0.0).clamp(0.0, 1.0),
            ],
            params_1: [
                finite_or(p.mid_tint_rgb[0], 1.0).max(0.0),
                finite_or(p.mid_tint_rgb[1], 1.0).max(0.0),
                finite_or(p.mid_tint_rgb[2], 1.0).max(0.0),
                finite_or(p.mid_brightness, 1.0).max(0.0),
            ],
            params_2: [
                finite_or(p.color_return_start, 0.65).clamp(0.05, 0.99),
                0.0,
                0.0,
                0.0,
            ],
        },
        PointCloudModifierKind::Leak(p) => {
            let dir = normalized_dir(p.direction_cv, [0.0, -1.0, 0.0]);
            ModifierSlotUniform {
                header: [OP_LEAK, u32::from(p.endpoint_lock), 0, 0],
                params_0: [
                    finite_or(p.fraction, 0.0).clamp(0.0, 1.0),
                    finite_or(p.edge_bias, 0.0).clamp(0.0, 1.0),
                    finite_or(p.distance, 0.0).max(0.0),
                    finite_or(p.speed, 0.0).max(0.0),
                ],
                params_1: [
                    dir[0],
                    dir[1],
                    dir[2],
                    finite_or(p.curl_strength, 0.0).max(0.0),
                ],
                params_2: [finite_or(p.fade_out, 0.0).clamp(0.0, 1.0), 0.0, 0.0, 0.0],
            }
        }
        PointCloudModifierKind::Noise(p) => ModifierSlotUniform {
            header: [
                OP_NOISE,
                u32::from(p.motion_envelope == MotionEnvelope::MidTransitionBell),
                0,
                0,
            ],
            params_0: [
                finite_or(p.amplitude, 0.0),
                finite_or(p.frequency, 0.75).max(0.01),
                finite_or(p.speed, 0.0),
                0.0,
            ],
            ..ModifierSlotUniform::default()
        },
        PointCloudModifierKind::Wind(p) => {
            let dir = normalized_dir(p.direction_cv, [1.0, 0.0, 0.0]);
            ModifierSlotUniform {
                header: [
                    OP_WIND,
                    u32::from(p.motion_envelope == MotionEnvelope::MidTransitionBell),
                    0,
                    0,
                ],
                params_0: [dir[0], dir[1], dir[2], finite_or(p.strength, 0.0)],
                params_1: [finite_or(p.turbulence, 0.0).max(0.0), 0.0, 0.0, 0.0],
                ..ModifierSlotUniform::default()
            }
        }
    }
}

pub(crate) fn pack_modifier_uniforms(
    modifiers: &[ModifierSlot],
) -> ([ModifierSlotUniform; MAX_MODIFIER_SLOTS], u32) {
    let mut slots = [ModifierSlotUniform::default(); MAX_MODIFIER_SLOTS];
    let mut count = 0usize;
    for slot in modifiers {
        if !slot.enabled {
            continue;
        }
        if count >= MAX_MODIFIER_SLOTS {
            break;
        }
        slots[count] = pack_single_modifier(slot);
        count += 1;
    }
    (slots, count as u32)
}

fn srgb_to_linear_f64(c: f32) -> f64 {
    let s = f64::from(finite_or(c, 0.0).clamp(0.0, 1.0));
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn bg_clear_color(bg_rgb: [f32; 3], target_is_srgb: bool) -> wgpu::Color {
    let conv = |c: f32| {
        if target_is_srgb {
            srgb_to_linear_f64(c)
        } else {
            f64::from(finite_or(c, 0.0).clamp(0.0, 1.0))
        }
    };
    wgpu::Color {
        r: conv(bg_rgb[0]),
        g: conv(bg_rgb[1]),
        b: conv(bg_rgb[2]),
        a: 1.0,
    }
}

fn build_uniforms(
    pose: &CameraPose,
    size: (u32, u32),
    preset: &PointCloudPreset,
    frame: &PointCloudFrameParams,
    target_is_srgb: bool,
) -> PointCloudUniforms {
    let rot = opencv_look_at_rot(pose.position, pose.target);
    let vw = size.0.max(1) as f32;
    let vh = size.1.max(1) as f32;
    let half_fov = (finite_or(pose.fov_deg, 45.0).clamp(5.0, 140.0) * 0.5).to_radians();
    let focal = (0.5 * vh) / half_fov.tan().max(0.05);
    let lock_override = match frame.endpoint_lock_override {
        None => -1.0,
        Some(false) => 0.0,
        Some(true) => 1.0,
    };
    let (modifiers, mod_count) = pack_modifier_uniforms(&preset.modifiers);
    let style = &preset.style;

    PointCloudUniforms {
        world_to_camera_c0: [rot.x_axis.x, rot.x_axis.y, rot.x_axis.z, 0.0],
        world_to_camera_c1: [rot.y_axis.x, rot.y_axis.y, rot.y_axis.z, 0.0],
        world_to_camera_c2: [rot.z_axis.x, rot.z_axis.y, rot.z_axis.z, 0.0],
        camera_pos_and_focal: [pose.position[0], pose.position[1], pose.position[2], focal],
        frame_and_flags: [
            vw,
            vh,
            if target_is_srgb { 1.0 } else { 0.0 },
            lock_override,
        ],
        timing: [
            finite_or(frame.progress, 0.0).clamp(0.0, 1.0),
            finite_or(frame.time_s, 0.0),
            finite_or(frame.loop_duration_s, 4.0).max(0.5),
            mod_count as f32,
        ],
        style_0: [
            finite_or(style.size_px, 2.2).max(0.1),
            finite_or(style.motion_size_scale, 1.0).max(0.1),
            finite_or(style.softness, 0.45).clamp(0.0, 1.0),
            finite_or(style.bokeh_near_boost, 0.0).max(0.0),
        ],
        style_1: [
            finite_or(style.bg_rgb[0], 0.0).clamp(0.0, 1.0),
            finite_or(style.bg_rgb[1], 0.0).clamp(0.0, 1.0),
            finite_or(style.bg_rgb[2], 0.0).clamp(0.0, 1.0),
            finite_or(style.glow_boost, 1.0).max(0.0),
        ],
        modifiers,
    }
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

fn storage_layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

fn create_point_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    buffers: &[wgpu::Buffer; 4],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("point-cloud-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buffers[0].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buffers[1].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: buffers[2].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: buffers[3].as_entire_binding(),
            },
        ],
    })
}

fn create_wboit_accum_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    let additive = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    };
    let reveal_blend = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::OneMinusSrc,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("point-cloud-wboit-accum-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_wboit_accum"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: WBOIT_ACCUM_FORMAT,
                    blend: Some(additive),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: WBOIT_REVEAL_FORMAT,
                    blend: Some(reveal_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_additive_accum_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    let additive = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("point-cloud-additive-accum-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_additive"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: WBOIT_ACCUM_FORMAT,
                blend: Some(additive),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_resolve_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    entry_point: &str,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_resolve"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

struct WboitTargets {
    size: (u32, u32),
    _accum_tex: wgpu::Texture,
    accum_view: wgpu::TextureView,
    _reveal_tex: wgpu::Texture,
    reveal_view: wgpu::TextureView,
    resolve_bind_group: wgpu::BindGroup,
}

fn create_wboit_targets(
    device: &wgpu::Device,
    resolve_layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    size: (u32, u32),
) -> WboitTargets {
    let extent = wgpu::Extent3d {
        width: size.0,
        height: size.1,
        depth_or_array_layers: 1,
    };
    let accum_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("point-cloud-wboit-accum"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: WBOIT_ACCUM_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let accum_view = accum_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let reveal_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("point-cloud-wboit-reveal"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: WBOIT_REVEAL_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let reveal_view = reveal_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let resolve_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("point-cloud-wboit-resolve-bg"),
        layout: resolve_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&accum_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&reveal_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniform_buffer.as_entire_binding(),
            },
        ],
    });
    WboitTargets {
        size,
        _accum_tex: accum_tex,
        accum_view,
        _reveal_tex: reveal_tex,
        reveal_view,
        resolve_bind_group,
    }
}

/// Dedicated `wgpu` point-cloud renderer shared by Path 1 bookends and Path 2 transitions.
pub struct PointCloudRenderer {
    target_format: wgpu::TextureFormat,
    resolve_shader: wgpu::ShaderModule,
    point_bg_layout: wgpu::BindGroupLayout,
    resolve_bg_layout: wgpu::BindGroupLayout,
    resolve_pipeline_layout: wgpu::PipelineLayout,
    wboit_accum_pipeline: wgpu::RenderPipeline,
    additive_accum_pipeline: wgpu::RenderPipeline,
    resolve_pipeline: wgpu::RenderPipeline,
    additive_resolve_pipeline: wgpu::RenderPipeline,
    offscreen_resolve_pipeline: Option<wgpu::RenderPipeline>,
    offscreen_additive_resolve_pipeline: Option<wgpu::RenderPipeline>,
    uniform_buffer: wgpu::Buffer,
    cloud_buffers: Option<[wgpu::Buffer; 4]>,
    point_bind_group: Option<wgpu::BindGroup>,
    wboit_targets: Option<WboitTargets>,
    point_count: u32,
}

impl PointCloudRenderer {
    /// Construct a new renderer targeting `target_format`.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("point-cloud-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("point_cloud.wgsl").into()),
        });
        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("point-cloud-resolve-shader"),
            source: wgpu::ShaderSource::Wgsl(RESOLVE_WGSL.into()),
        });
        let uniform_size = NonZeroU64::new(std::mem::size_of::<PointCloudUniforms>() as u64);
        let point_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("point-cloud-bg-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
                storage_layout_entry(1),
                storage_layout_entry(2),
                storage_layout_entry(3),
                storage_layout_entry(4),
            ],
        });
        let resolve_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("point-cloud-resolve-bg-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
            ],
        });
        let point_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("point-cloud-pipeline-layout"),
                bind_group_layouts: &[Some(&point_bg_layout)],
                immediate_size: 0,
            });
        let resolve_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("point-cloud-resolve-pipeline-layout"),
                bind_group_layouts: &[Some(&resolve_bg_layout)],
                immediate_size: 0,
            });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("point-cloud-uniform-buffer"),
            size: std::mem::size_of::<PointCloudUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let wboit_accum_pipeline =
            create_wboit_accum_pipeline(device, &point_pipeline_layout, &shader);
        let additive_accum_pipeline =
            create_additive_accum_pipeline(device, &point_pipeline_layout, &shader);
        let resolve_pipeline = create_resolve_pipeline(
            device,
            &resolve_pipeline_layout,
            &resolve_shader,
            target_format,
            "fs_resolve",
            "point-cloud-wboit-resolve-pipeline",
        );
        let additive_resolve_pipeline = create_resolve_pipeline(
            device,
            &resolve_pipeline_layout,
            &resolve_shader,
            target_format,
            "fs_resolve_additive",
            "point-cloud-additive-resolve-pipeline",
        );

        Self {
            target_format,
            resolve_shader,
            point_bg_layout,
            resolve_bg_layout,
            resolve_pipeline_layout,
            wboit_accum_pipeline,
            additive_accum_pipeline,
            resolve_pipeline,
            additive_resolve_pipeline,
            offscreen_resolve_pipeline: None,
            offscreen_additive_resolve_pipeline: None,
            uniform_buffer,
            cloud_buffers: None,
            point_bind_group: None,
            wboit_targets: None,
            point_count: 0,
        }
    }

    /// Upload a paired point cloud using split 16-byte storage buffers.
    pub fn upload_pair(
        &mut self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        pair: &PairedPointClouds,
    ) {
        let count = pair
            .count
            .min(pair.a_pos_edge.len())
            .min(pair.a_col_seed.len())
            .min(pair.b_pos_edge.len())
            .min(pair.b_col_seed.len());
        if count == 0 {
            self.clear();
            return;
        }
        let buffers = [
            storage_buf(device, "point-cloud-a-pos", &pair.a_pos_edge[..count]),
            storage_buf(device, "point-cloud-a-col", &pair.a_col_seed[..count]),
            storage_buf(device, "point-cloud-b-pos", &pair.b_pos_edge[..count]),
            storage_buf(device, "point-cloud-b-col", &pair.b_col_seed[..count]),
        ];
        self.point_bind_group = Some(create_point_bind_group(
            device,
            &self.point_bg_layout,
            &self.uniform_buffer,
            &buffers,
        ));
        self.cloud_buffers = Some(buffers);
        self.point_count = count.min(u32::MAX as usize) as u32;
    }

    /// Clear uploaded point-cloud buffers and reset point count to zero.
    pub fn clear(&mut self) {
        self.cloud_buffers = None;
        self.point_bind_group = None;
        self.point_count = 0;
    }

    /// Number of currently uploaded point instances.
    pub fn point_count(&self) -> u32 {
        self.point_count
    }

    fn ensure_wboit_targets(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.wboit_targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        self.wboit_targets = Some(create_wboit_targets(
            device,
            &self.resolve_bg_layout,
            &self.uniform_buffer,
            size,
        ));
    }

    fn ensure_offscreen_pipelines(&mut self, device: &wgpu::Device) {
        if self.target_format == OFFSCREEN_FORMAT {
            return;
        }
        if self.offscreen_resolve_pipeline.is_none() {
            self.offscreen_resolve_pipeline = Some(create_resolve_pipeline(
                device,
                &self.resolve_pipeline_layout,
                &self.resolve_shader,
                OFFSCREEN_FORMAT,
                "fs_resolve",
                "point-cloud-offscreen-wboit-resolve-pipeline",
            ));
        }
        if self.offscreen_additive_resolve_pipeline.is_none() {
            self.offscreen_additive_resolve_pipeline = Some(create_resolve_pipeline(
                device,
                &self.resolve_pipeline_layout,
                &self.resolve_shader,
                OFFSCREEN_FORMAT,
                "fs_resolve_additive",
                "point-cloud-offscreen-additive-resolve-pipeline",
            ));
        }
    }

    fn encode_clear_only(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        clear_color: wgpu::Color,
    ) {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("point-cloud-clear-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        size: (u32, u32),
        pose: &CameraPose,
        preset: &PointCloudPreset,
        frame: &PointCloudFrameParams,
        use_offscreen_format: bool,
    ) {
        let target_is_srgb = !use_offscreen_format && self.target_format.is_srgb();
        let clear = bg_clear_color(preset.style.bg_rgb, target_is_srgb);
        let uniforms = build_uniforms(pose, size, preset, frame, target_is_srgb);
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        if self.point_count == 0 || self.point_bind_group.is_none() {
            self.encode_clear_only(encoder, target_view, clear);
            return;
        }

        if use_offscreen_format {
            self.ensure_offscreen_pipelines(device);
        }
        self.ensure_wboit_targets(device, size);

        let use_alt_offscreen = use_offscreen_format && self.target_format != OFFSCREEN_FORMAT;
        let resolve_pipe = if use_alt_offscreen {
            self.offscreen_resolve_pipeline
                .as_ref()
                .expect("offscreen resolve pipeline initialized")
        } else {
            &self.resolve_pipeline
        };
        let additive_resolve_pipe = if use_alt_offscreen {
            self.offscreen_additive_resolve_pipeline
                .as_ref()
                .expect("offscreen additive resolve pipeline initialized")
        } else {
            &self.additive_resolve_pipeline
        };

        let point_bg = self.point_bind_group.as_ref().expect("point bind group");
        let wboit = self.wboit_targets.as_ref().expect("wboit targets");

        match preset.style.blend_mode {
            PointCloudBlendMode::AdditiveGlow => {
                {
                    let mut accum_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("point-cloud-additive-accum-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &wboit.accum_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    accum_pass.set_pipeline(&self.additive_accum_pipeline);
                    accum_pass.set_bind_group(0, point_bg, &[]);
                    accum_pass.draw(0..6, 0..self.point_count);
                }
                {
                    let mut resolve_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("point-cloud-additive-resolve-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: target_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(clear),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    resolve_pass.set_pipeline(additive_resolve_pipe);
                    resolve_pass.set_bind_group(0, &wboit.resolve_bind_group, &[]);
                    resolve_pass.draw(0..3, 0..1);
                }
            }
            PointCloudBlendMode::SoftSolid => {
                {
                    let mut accum_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("point-cloud-wboit-accum-pass"),
                        color_attachments: &[
                            Some(wgpu::RenderPassColorAttachment {
                                view: &wboit.accum_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                            Some(wgpu::RenderPassColorAttachment {
                                view: &wboit.reveal_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                                    store: wgpu::StoreOp::Store,
                                },
                            }),
                        ],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    accum_pass.set_pipeline(&self.wboit_accum_pipeline);
                    accum_pass.set_bind_group(0, point_bg, &[]);
                    accum_pass.draw(0..6, 0..self.point_count);
                }
                {
                    let mut resolve_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("point-cloud-wboit-resolve-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: target_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(clear),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    resolve_pass.set_pipeline(resolve_pipe);
                    resolve_pass.set_bind_group(0, &wboit.resolve_bind_group, &[]);
                    resolve_pass.draw(0..3, 0..1);
                }
            }
        }
    }

    /// Render the uploaded point cloud into `target_view` at `size`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_color_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        size: (u32, u32),
        pose: &CameraPose,
        preset: &PointCloudPreset,
        frame: &PointCloudFrameParams,
    ) -> Result<(), RenderError> {
        let (width, height) = size;
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions { width, height });
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("point-cloud-encoder"),
        });
        self.encode_render(
            device,
            queue,
            &mut encoder,
            target_view,
            size,
            pose,
            preset,
            frame,
            false,
        );
        queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Render the uploaded point cloud offscreen and return packed RGBA8 pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn render_offscreen_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pose: &CameraPose,
        size: (u32, u32),
        preset: &PointCloudPreset,
        frame: &PointCloudFrameParams,
    ) -> Result<Vec<u8>, RenderError> {
        let (width, height) = size;
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions { width, height });
        }

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("point-cloud-offscreen-texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OFFSCREEN_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let buffer_size = u64::from(padded_bytes_per_row) * u64::from(height);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("point-cloud-offscreen-readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("point-cloud-offscreen-encoder"),
        });
        self.encode_render(
            device,
            queue,
            &mut encoder,
            &view,
            size,
            pose,
            preset,
            frame,
            true,
        );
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::point_cloud_types::{
        builtin_point_cloud_presets, LeakParams, MorphParams, MotionEnvelope, NoiseParams,
        PointCloudBlendMode, PointCloudModifierKind, PointStyleConfig, StaggerMode, WindParams,
    };
    use crate::renderer::create_headless_device;

    fn synthetic_paired_cloud(grid: usize) -> PairedPointClouds {
        let count = grid * grid;
        let mut a_pos_edge = Vec::with_capacity(count);
        let mut a_col_seed = Vec::with_capacity(count);
        let mut b_pos_edge = Vec::with_capacity(count);
        let mut b_col_seed = Vec::with_capacity(count);

        for y in 0..grid {
            for x in 0..grid {
                let i = (y * grid + x) as f32;
                let u = (x as f32 / (grid.saturating_sub(1).max(1)) as f32) * 2.0 - 1.0;
                let v = (y as f32 / (grid.saturating_sub(1).max(1)) as f32) * 2.0 - 1.0;
                let edge = if x == 0 || y == 0 || x + 1 == grid || y + 1 == grid {
                    1.0
                } else {
                    0.15
                };
                let seed_a = (i * 0.618_034).fract();
                let seed_b = (i * 0.754_877 + 0.17).fract();
                a_pos_edge.push([u * 0.9, v * 0.9, 3.0 + 0.4 * u, edge]);
                a_col_seed.push([
                    0.25 + 0.7 * (u * 0.5 + 0.5),
                    0.35 + 0.55 * (v * 0.5 + 0.5),
                    0.85,
                    seed_a,
                ]);
                b_pos_edge.push([-u * 0.8, v * 0.85, 3.3 - 0.5 * v, edge]);
                b_col_seed.push([
                    0.9,
                    0.45 + 0.45 * (u * 0.5 + 0.5),
                    0.25 + 0.65 * (v * 0.5 + 0.5),
                    seed_b,
                ]);
            }
        }

        PairedPointClouds {
            count,
            width_a: 256,
            height_a: 256,
            focal_a: 256.0,
            width_b: 256,
            height_b: 256,
            focal_b: 256.0,
            a_pos_edge,
            a_col_seed,
            b_pos_edge,
            b_col_seed,
        }
    }

    fn count_lit_rgb_pixels(rgba: &[u8]) -> usize {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 4 || px[1] > 4 || px[2] > 4)
            .count()
    }

    #[test]
    fn test_pack_modifier_uniforms_preserves_user_slot_order() {
        let noise = ModifierSlot {
            enabled: true,
            kind: PointCloudModifierKind::Noise(NoiseParams::default()),
        };
        let wind = ModifierSlot {
            enabled: true,
            kind: PointCloudModifierKind::Wind(WindParams::default()),
        };
        let disabled_leak = ModifierSlot {
            enabled: false,
            kind: PointCloudModifierKind::Leak(LeakParams::default()),
        };

        let (nw_slots, nw_count) =
            pack_modifier_uniforms(&[disabled_leak.clone(), noise.clone(), wind.clone()]);
        let (wn_slots, wn_count) = pack_modifier_uniforms(&[wind, noise, disabled_leak]);

        assert_eq!(nw_count, 2);
        assert_eq!(wn_count, 2);
        assert_eq!(nw_slots[0].header[0], OP_NOISE);
        assert_eq!(nw_slots[1].header[0], OP_WIND);
        assert_eq!(nw_slots[2].header[0], OP_NONE);
        assert_eq!(wn_slots[0].header[0], OP_WIND);
        assert_eq!(wn_slots[1].header[0], OP_NOISE);
        assert_eq!(wn_slots[2].header[0], OP_NONE);
    }

    #[test]
    fn test_point_cloud_renderer_soft_solid_and_additive_offscreen_smoke() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let pair = synthetic_paired_cloud(48);
        renderer.upload_pair(&device, &queue, &pair);
        assert_eq!(renderer.point_count(), (48 * 48) as u32);

        let pose = CameraPose {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, 3.0],
            fov_deg: 50.0,
        };
        let base_preset = builtin_point_cloud_presets()
            .into_iter()
            .next()
            .expect("default preset");

        for mode in [
            PointCloudBlendMode::SoftSolid,
            PointCloudBlendMode::AdditiveGlow,
        ] {
            let mut preset = base_preset.clone();
            preset.style.blend_mode = mode;
            preset.style.size_px = 4.0;
            preset.modifiers = vec![
                ModifierSlot {
                    enabled: true,
                    kind: PointCloudModifierKind::Morph(MorphParams {
                        stagger_mode: StaggerMode::DepthNearToFar,
                        stagger_amount: 0.35,
                        z_arc: 0.45,
                        swirl_rad: 0.25,
                        mid_desaturation: 0.78,
                        mid_tint_rgb: [0.95, 0.97, 1.0],
                        mid_brightness: 1.2,
                        color_return_start: 0.65,
                    }),
                },
                ModifierSlot {
                    enabled: true,
                    kind: PointCloudModifierKind::Noise(NoiseParams::default()),
                },
            ];

            let mut first_t0 = None;
            let mut mid_t05 = None;
            for progress in [0.0_f32, 0.5_f32, 1.0_f32] {
                let frame = PointCloudFrameParams {
                    progress,
                    time_s: progress * 4.0,
                    loop_duration_s: 4.0,
                    endpoint_lock_override: None,
                };
                let rgba = renderer
                    .render_offscreen_rgba(&device, &queue, &pose, (256, 256), &preset, &frame)
                    .expect("offscreen render");
                assert_eq!(rgba.len(), 256 * 256 * 4);
                let lit = count_lit_rgb_pixels(&rgba);
                assert!(
                    lit > 50,
                    "expected lit pixels for mode={mode:?} progress={progress}, got {lit}"
                );
                assert!(
                    rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255),
                    "expected opaque alpha channel over solid bg for mode={mode:?}"
                );
                if progress == 0.0 {
                    first_t0 = Some(rgba);
                } else if progress == 0.5 {
                    mid_t05 = Some(rgba);
                }
            }
            assert_ne!(
                first_t0.as_deref(),
                mid_t05.as_deref(),
                "morph at t=0.5 must differ from t=0.0 for mode={mode:?}"
            );

            let repeat_t0 = renderer
                .render_offscreen_rgba(
                    &device,
                    &queue,
                    &pose,
                    (256, 256),
                    &preset,
                    &PointCloudFrameParams {
                        progress: 0.0,
                        time_s: 0.0,
                        loop_duration_s: 4.0,
                        endpoint_lock_override: None,
                    },
                )
                .expect("repeat offscreen render");
            assert_eq!(
                first_t0.as_deref(),
                Some(repeat_t0.as_slice()),
                "t=0.0 render must be deterministic for mode={mode:?}"
            );
        }
    }

    #[test]
    fn test_endpoint_lock_zeroes_displacement_at_boundaries() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        renderer.upload_pair(&device, &queue, &synthetic_paired_cloud(40));

        let pose = CameraPose {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, 3.0],
            fov_deg: 50.0,
        };
        let style = PointStyleConfig {
            size_px: 4.5,
            blend_mode: PointCloudBlendMode::SoftSolid,
            ..PointStyleConfig::default()
        };

        let locked_preset = PointCloudPreset {
            name: "Locked".to_string(),
            style: style.clone(),
            modifiers: vec![
                ModifierSlot {
                    enabled: true,
                    kind: PointCloudModifierKind::Leak(LeakParams {
                        fraction: 0.65,
                        edge_bias: 0.2,
                        distance: 1.5,
                        speed: 0.8,
                        curl_strength: 0.6,
                        fade_out: 0.9,
                        endpoint_lock: true,
                        ..LeakParams::default()
                    }),
                },
                ModifierSlot {
                    enabled: true,
                    kind: PointCloudModifierKind::Noise(NoiseParams {
                        amplitude: 0.45,
                        frequency: 1.1,
                        speed: 0.7,
                        motion_envelope: MotionEnvelope::MidTransitionBell,
                    }),
                },
                ModifierSlot {
                    enabled: true,
                    kind: PointCloudModifierKind::Wind(WindParams {
                        direction_cv: [1.0, -0.3, 0.2],
                        strength: 0.9,
                        turbulence: 0.6,
                        motion_envelope: MotionEnvelope::MidTransitionBell,
                    }),
                },
            ],
            ..PointCloudPreset::default()
        };
        let disabled_preset = PointCloudPreset {
            name: "Disabled".to_string(),
            style: style.clone(),
            modifiers: vec![
                ModifierSlot {
                    enabled: false,
                    kind: PointCloudModifierKind::Leak(LeakParams::default()),
                },
                ModifierSlot {
                    enabled: false,
                    kind: PointCloudModifierKind::Noise(NoiseParams::default()),
                },
                ModifierSlot {
                    enabled: false,
                    kind: PointCloudModifierKind::Wind(WindParams::default()),
                },
            ],
            ..PointCloudPreset::default()
        };
        let unlocked_preset = PointCloudPreset {
            name: "Unlocked".to_string(),
            style,
            modifiers: vec![
                ModifierSlot {
                    enabled: true,
                    kind: PointCloudModifierKind::Leak(LeakParams {
                        fraction: 0.65,
                        edge_bias: 0.2,
                        distance: 1.5,
                        speed: 0.8,
                        curl_strength: 0.6,
                        fade_out: 0.9,
                        endpoint_lock: false,
                        ..LeakParams::default()
                    }),
                },
                ModifierSlot {
                    enabled: true,
                    kind: PointCloudModifierKind::Noise(NoiseParams {
                        amplitude: 0.45,
                        frequency: 1.1,
                        speed: 0.7,
                        motion_envelope: MotionEnvelope::Always,
                    }),
                },
                ModifierSlot {
                    enabled: true,
                    kind: PointCloudModifierKind::Wind(WindParams {
                        direction_cv: [1.0, -0.3, 0.2],
                        strength: 0.9,
                        turbulence: 0.6,
                        motion_envelope: MotionEnvelope::Always,
                    }),
                },
            ],
            ..PointCloudPreset::default()
        };

        for progress in [0.0_f32, 1.0_f32] {
            let frame_boundary = PointCloudFrameParams {
                progress,
                time_s: 1.37 + progress * 2.0,
                loop_duration_s: 4.0,
                endpoint_lock_override: None,
            };
            let locked_rgba = renderer
                .render_offscreen_rgba(
                    &device,
                    &queue,
                    &pose,
                    (256, 256),
                    &locked_preset,
                    &frame_boundary,
                )
                .expect("locked boundary render");
            let disabled_rgba = renderer
                .render_offscreen_rgba(
                    &device,
                    &queue,
                    &pose,
                    (256, 256),
                    &disabled_preset,
                    &frame_boundary,
                )
                .expect("disabled boundary render");
            let unlocked_rgba = renderer
                .render_offscreen_rgba(
                    &device,
                    &queue,
                    &pose,
                    (256, 256),
                    &unlocked_preset,
                    &frame_boundary,
                )
                .expect("unlocked boundary render");
            let overridden_rgba = renderer
                .render_offscreen_rgba(
                    &device,
                    &queue,
                    &pose,
                    (256, 256),
                    &unlocked_preset,
                    &PointCloudFrameParams {
                        endpoint_lock_override: Some(true),
                        ..frame_boundary
                    },
                )
                .expect("override-locked boundary render");

            assert_eq!(locked_rgba, disabled_rgba, "progress={progress}");
            assert_eq!(overridden_rgba, disabled_rgba, "progress={progress}");
            assert_ne!(unlocked_rgba, disabled_rgba, "progress={progress}");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn read_back_color_view_rgba(
        renderer: &mut PointCloudRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        pose: &CameraPose,
        preset: &PointCloudPreset,
        frame: &PointCloudFrameParams,
    ) -> Vec<u8> {
        let (width, height) = size;
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("point-cloud-test-color-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        renderer
            .render_to_color_view(device, queue, &view, size, pose, preset, frame)
            .expect("render_to_color_view");

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("point-cloud-test-staging"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("point-cloud-test-copy"),
        });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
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
        queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        rx.recv().expect("recv").expect("map");
        let mapped = slice.get_mapped_range().expect("mapped range");
        let mut out = Vec::with_capacity((unpadded * height) as usize);
        let is_bgra = matches!(
            format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        for row in 0..height as usize {
            let start = row * padded as usize;
            let row_bytes = &mapped[start..start + unpadded as usize];
            if is_bgra {
                for px in row_bytes.as_chunks::<4>().0 {
                    out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
            } else {
                out.extend_from_slice(row_bytes);
            }
        }
        drop(mapped);
        staging.unmap();
        out
    }

    #[test]
    fn test_bgra_srgb_render_to_color_view_offscreen_and_clear() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Bgra8UnormSrgb);
        renderer.upload_pair(&device, &queue, &synthetic_paired_cloud(40));

        let pose = CameraPose {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, 3.0],
            fov_deg: 50.0,
        };
        let frame = PointCloudFrameParams::default();

        for mode in [
            PointCloudBlendMode::SoftSolid,
            PointCloudBlendMode::AdditiveGlow,
        ] {
            let preset = PointCloudPreset {
                name: "SrgbCheck".to_string(),
                style: PointStyleConfig {
                    size_px: 4.0,
                    blend_mode: mode,
                    ..PointStyleConfig::default()
                },
                modifiers: vec![],
                ..PointCloudPreset::default()
            };
            let srgb_rgba = read_back_color_view_rgba(
                &mut renderer,
                &device,
                &queue,
                wgpu::TextureFormat::Bgra8UnormSrgb,
                (160, 160),
                &pose,
                &preset,
                &frame,
            );
            let offscreen_rgba = renderer
                .render_offscreen_rgba(&device, &queue, &pose, (160, 160), &preset, &frame)
                .expect("offscreen render from Bgra8UnormSrgb renderer");

            assert!(count_lit_rgb_pixels(&srgb_rgba) > 50, "mode={mode:?}");
            assert!(count_lit_rgb_pixels(&offscreen_rgba) > 50, "mode={mode:?}");
        }

        renderer.clear();
        assert_eq!(renderer.point_count(), 0);
        let cleared_preset = PointCloudPreset {
            name: "Cleared".to_string(),
            style: PointStyleConfig {
                bg_rgb: [0.0, 0.0, 0.0],
                ..PointStyleConfig::default()
            },
            modifiers: vec![],
            ..PointCloudPreset::default()
        };
        let cleared = read_back_color_view_rgba(
            &mut renderer,
            &device,
            &queue,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            (64, 64),
            &pose,
            &cleared_preset,
            &frame,
        );
        assert!(
            cleared
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| *px == [0, 0, 0, 255]),
            "cleared target must be opaque black"
        );
    }

    #[test]
    fn test_additive_glow_srgb_and_unorm_parity() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let mut srgb_renderer =
            PointCloudRenderer::new(&device, wgpu::TextureFormat::Bgra8UnormSrgb);
        let pair = synthetic_paired_cloud(48);
        srgb_renderer.upload_pair(&device, &queue, &pair);

        let pose = CameraPose {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, 3.0],
            fov_deg: 50.0,
        };
        let preset = PointCloudPreset {
            name: "AdditiveParity".to_string(),
            style: PointStyleConfig {
                size_px: 5.5,
                glow_boost: 1.5,
                softness: 0.65,
                blend_mode: PointCloudBlendMode::AdditiveGlow,
                bg_rgb: [0.04, 0.03, 0.05],
                ..PointStyleConfig::default()
            },
            modifiers: vec![],
            ..PointCloudPreset::default()
        };
        let frame = PointCloudFrameParams::default();

        let srgb_rgba = read_back_color_view_rgba(
            &mut srgb_renderer,
            &device,
            &queue,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            (192, 192),
            &pose,
            &preset,
            &frame,
        );
        let unorm_rgba = srgb_renderer
            .render_offscreen_rgba(&device, &queue, &pose, (192, 192), &preset, &frame)
            .expect("offscreen unorm render");

        assert!(count_lit_rgb_pixels(&srgb_rgba) > 100);
        let max_diff = srgb_rgba
            .iter()
            .zip(unorm_rgba.iter())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 1,
            "AdditiveGlow Bgra8UnormSrgb vs Rgba8Unorm max channel diff={max_diff} (expected <= 1)"
        );
    }

    #[test]
    fn test_wboit_dense_overlap_no_black_or_nan_dropouts() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let mut renderer = PointCloudRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);

        // Stack 25,000 near-camera points on the center pixel (old weight=10.0 overflowed f16).
        let count = 25_000usize;
        let pair = PairedPointClouds {
            count,
            width_a: 64,
            height_a: 64,
            focal_a: 64.0,
            width_b: 64,
            height_b: 64,
            focal_b: 64.0,
            a_pos_edge: vec![[0.0, 0.0, 0.55, 1.0]; count],
            a_col_seed: vec![[0.95, 0.6, 0.3, 0.5]; count],
            b_pos_edge: vec![[0.0, 0.0, 0.55, 1.0]; count],
            b_col_seed: vec![[0.95, 0.6, 0.3, 0.5]; count],
        };
        renderer.upload_pair(&device, &queue, &pair);

        let pose = CameraPose {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, 1.0],
            fov_deg: 50.0,
        };
        let preset = PointCloudPreset {
            name: "DenseWboit".to_string(),
            style: PointStyleConfig {
                size_px: 120.0,
                softness: 0.4,
                glow_boost: 2.0,
                blend_mode: PointCloudBlendMode::SoftSolid,
                bg_rgb: [0.0, 0.0, 0.0],
                ..PointStyleConfig::default()
            },
            modifiers: vec![],
            ..PointCloudPreset::default()
        };
        let rgba = renderer
            .render_offscreen_rgba(
                &device,
                &queue,
                &pose,
                (64, 64),
                &preset,
                &PointCloudFrameParams::default(),
            )
            .expect("dense overlap WBOIT render");
        let center_idx = (32 * 64 + 32) * 4;
        let center = &rgba[center_idx..center_idx + 4];
        assert!(
            center[0] > 180 && center[1] > 100 && center[3] == 255,
            "dense WBOIT center pixel dropped out or went dark: {center:?}"
        );
    }
}
