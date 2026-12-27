//! Unified `wgpu` 3D Gaussian splat morph renderer with razor-sharp resting parity
//! against [`SplatRenderer`](crate::SplatRenderer), per-splat bokeh breakup, and async morph sorting.

use std::f32::consts::PI;
use std::num::NonZeroU64;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use splat_core::PairedSplatScenes;

use crate::camera::CameraPose;
use crate::point_cloud::{pack_modifier_uniforms, ModifierSlotUniform};
use crate::point_cloud_types::{
    PointCloudBlendMode, PointCloudModifierKind, PointCloudPreset, StaggerMode, MAX_MODIFIER_SLOTS,
};
use crate::renderer::{opencv_look_at_rot, RenderError};
use crate::sort::{camera_pos_changed, sort_splats_depth, view_dir_changed, SortScratch};

const NEAR_PLANE: f32 = 0.01;
const HDR_ACCUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const NEUTRAL_SH_WORD4: [u32; 4] = [0x8080_8080; 4];

const RESOLVE_HDR_WGSL: &str = r#"
struct ResolveUniforms {
    pad0: vec4<f32>,
    pad1: vec4<f32>,
    pad2: vec4<f32>,
    pad3: vec4<f32>,
    frame_and_flags: vec4<f32>,
    pad5: vec4<f32>,
    pad6: vec4<f32>,
    pad7: vec4<f32>,
    pad8: vec4<f32>,
    style_1: vec4<f32>,
};

@group(0) @binding(0) var accum_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> resolve_u: ResolveUniforms;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let s = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = s / 12.92;
    let high = pow(max((s + vec3<f32>(0.055)) / 1.055, vec3<f32>(1e-6)), vec3<f32>(2.4));
    return select(high, low, s <= vec3<f32>(0.04045));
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

fn shoulder_channel(c: f32) -> f32 {
    return select(c, 1.0 + (c - 1.0) / (1.0 + (c - 1.0)), c > 1.0);
}

@vertex
fn vs_resolve(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_resolve_hdr(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(pos.xy);
    let accum = textureLoad(accum_tex, coord, 0);
    let bg = select(
        resolve_u.style_1.xyz,
        srgb_to_linear(resolve_u.style_1.xyz),
        resolve_u.frame_and_flags.z > 0.5,
    );
    let a = clamp(safe_accum_channel(accum.a), 0.0, 1.0);
    let raw = safe_accum_rgb(accum.rgb) + bg * (1.0 - a);
    return vec4<f32>(
        shoulder_channel(raw.r),
        shoulder_channel(raw.g),
        shoulder_channel(raw.b),
        1.0,
    );
}
"#;

/// Live preview splat-count cap (exports always ignore this and render full count).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PreviewBudgetCap {
    Fast500k,
    #[default]
    Balanced1M,
    Full,
}

impl PreviewBudgetCap {
    /// Maximum splats rendered during live preview, or `None` for uncapped full detail.
    pub fn max_splats(self) -> Option<usize> {
        match self {
            Self::Fast500k => Some(500_000),
            Self::Balanced1M => Some(1_000_000),
            Self::Full => None,
        }
    }

    /// Human-readable label for UI selectors.
    pub fn label(self) -> &'static str {
        match self {
            Self::Fast500k => "Fast (500k)",
            Self::Balanced1M => "Balanced (1M)",
            Self::Full => "Full",
        }
    }
}

/// Per-frame timing, endpoint-lock, and bookend-intensity controls for [`SplatMorphRenderer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplatMorphFrameParams {
    pub progress: f32,
    pub time_s: f32,
    pub loop_duration_s: f32,
    pub endpoint_lock_override: Option<bool>,
    pub bookend_intensity: f32,
}

impl Default for SplatMorphFrameParams {
    fn default() -> Self {
        Self {
            progress: 0.0,
            time_s: 0.0,
            loop_duration_s: 4.0,
            endpoint_lock_override: None,
            bookend_intensity: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SplatMorphUniforms {
    world_to_camera_c0: [f32; 4],
    world_to_camera_c1: [f32; 4],
    world_to_camera_c2: [f32; 4],
    camera_pos_and_focal: [f32; 4],
    frame_and_flags: [f32; 4],
    timing: [f32; 4],
    timing_extra: [f32; 4],
    style_0: [f32; 4],
    style_0_extra: [f32; 4],
    style_1: [f32; 4],
    scene_a: [f32; 4],
    scene_b: [f32; 4],
    meta: [u32; 4],
    modifiers: [ModifierSlotUniform; MAX_MODIFIER_SLOTS],
}

const _: () = assert!(std::mem::size_of::<SplatMorphUniforms>() == 720);

#[derive(Debug, Clone, Copy)]
struct PairGpuMeta {
    sh_degree: u8,
    sh_stride: u32,
    sh_scales_a: [f32; 3],
    sh_scales_b: [f32; 3],
    ewa_filter_a: f32,
    ewa_filter_b: f32,
    antialiased_a: bool,
    antialiased_b: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct MorphSortSlot {
    stagger_mode: StaggerMode,
    stagger_amount: f32,
    z_arc: f32,
    swirl_rad: f32,
}

struct MorphSceneCpu {
    count: usize,
    a_pos: Vec<[f32; 3]>,
    b_pos: Vec<[f32; 3]>,
    a_dc: Vec<[f32; 3]>,
    seeds: Vec<f32>,
}

fn finite_or(val: f32, fallback: f32) -> f32 {
    if val.is_finite() {
        val
    } else {
        fallback
    }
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

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        let f_exp = (exp + 112) << 23;
        sign | f_exp | (mant << 13)
    };
    f32::from_bits(out_bits)
}

fn unpack_dc_from_geom(geom: [u32; 4]) -> [f32; 3] {
    let r = f16_to_f32((geom[1] >> 16) as u16);
    let g = f16_to_f32((geom[2] & 0xFFFF) as u16);
    let b = f16_to_f32((geom[2] >> 16) as u16);
    [finite_or(r, 0.0), finite_or(g, 0.0), finite_or(b, 0.0)]
}

fn extract_morph_slots(preset: &PointCloudPreset) -> Vec<MorphSortSlot> {
    preset
        .modifiers
        .iter()
        .filter(|s| s.enabled)
        .take(MAX_MODIFIER_SLOTS)
        .filter_map(|slot| match &slot.kind {
            PointCloudModifierKind::Morph(p) => Some(MorphSortSlot {
                stagger_mode: p.stagger_mode,
                stagger_amount: finite_or(p.stagger_amount, 0.0).clamp(0.0, 0.7),
                z_arc: finite_or(p.z_arc, 0.0),
                swirl_rad: finite_or(p.swirl_rad, 0.0),
            }),
            _ => None,
        })
        .collect()
}

fn morph_stagger_01(mode: StaggerMode, pos_a: [f32; 3], col_a: [f32; 3], seed: f32) -> f32 {
    match mode {
        StaggerMode::Uniform => 0.0,
        StaggerMode::DepthNearToFar => ((pos_a[2] - 1.0) / 5.0).clamp(0.0, 1.0),
        StaggerMode::DepthFarToNear => 1.0 - ((pos_a[2] - 1.0) / 5.0).clamp(0.0, 1.0),
        StaggerMode::RadialOut => {
            let denom = pos_a[2].max(0.1);
            ((pos_a[0] / denom).hypot(pos_a[1] / denom) * 1.25).clamp(0.0, 1.0)
        }
        StaggerMode::Luminance => {
            (0.299 * col_a[0] + 0.587 * col_a[1] + 0.114 * col_a[2]).clamp(0.0, 1.0)
        }
        StaggerMode::Noise => seed.clamp(0.0, 1.0),
    }
}

fn morph_single_pos(
    a_pos: [f32; 3],
    b_pos: [f32; 3],
    a_dc: [f32; 3],
    seed: f32,
    slots: &[MorphSortSlot],
    progress: f32,
) -> [f32; 3] {
    let mut pos = a_pos;
    for slot in slots {
        let s01 = morph_stagger_01(slot.stagger_mode, a_pos, a_dc, seed);
        let delay = s01 * slot.stagger_amount;
        let span = (1.0 - slot.stagger_amount).max(0.05);
        let t_lin = ((progress - delay) / span).clamp(0.0, 1.0);
        let t_local = t_lin * t_lin * t_lin * (t_lin * (t_lin * 6.0 - 15.0) + 10.0);
        let arc_bell = if t_local <= 0.0 || t_local >= 1.0 {
            0.0
        } else {
            (t_local * PI).sin().max(0.0)
        };
        pos[0] += (b_pos[0] - pos[0]) * t_local;
        pos[1] += (b_pos[1] - pos[1]) * t_local;
        pos[2] += (b_pos[2] - pos[2]) * t_local + slot.z_arc * arc_bell;
        let ang = slot.swirl_rad * arc_bell;
        if ang.abs() > 0.0 {
            let (sa, ca) = ang.sin_cos();
            let nx = pos[0] * ca - pos[1] * sa;
            let ny = pos[0] * sa + pos[1] * ca;
            pos[0] = nx;
            pos[1] = ny;
        }
    }
    pos
}

fn fill_subset_morph_positions(
    scene: &MorphSceneCpu,
    slots: &[MorphSortSlot],
    progress: f32,
    cap_max: Option<usize>,
    subset_indices: &mut Vec<u32>,
    out_positions: &mut Vec<[f32; 3]>,
) {
    let total = scene.count;
    let target_n = cap_max.map_or(total, |cap| cap.min(total));
    let capped = target_n < total;
    subset_indices.clear();
    out_positions.clear();
    out_positions.reserve(target_n);
    if capped {
        subset_indices.reserve(target_n);
    }
    let p = finite_or(progress, 0.0).clamp(0.0, 1.0);
    let active_morph = !slots.is_empty() && p > 0.0;

    for k in 0..target_n {
        let src = if capped {
            ((k as u64 * total as u64) / target_n as u64) as usize
        } else {
            k
        };
        if capped {
            subset_indices.push(src as u32);
        }
        let pos = if active_morph {
            morph_single_pos(
                scene.a_pos[src],
                scene.b_pos[src],
                scene.a_dc[src],
                scene.seeds[src],
                slots,
                p,
            )
        } else {
            scene.a_pos[src]
        };
        out_positions.push(pos);
    }
}

fn remap_subset_indices(subset_indices: &[u32], sorted: &mut [u32], vis: usize) {
    if subset_indices.is_empty() {
        return;
    }
    for idx in &mut sorted[..vis] {
        *idx = subset_indices[*idx as usize];
    }
}

struct MorphSortRequest {
    generation: u64,
    cap_max: Option<usize>,
    morph_slots: Vec<MorphSortSlot>,
    progress: f32,
    view_dir: [f32; 3],
    camera_pos: [f32; 3],
}

struct MorphSortResult {
    generation: u64,
    cap_max: Option<usize>,
    visible_count: usize,
    indices: Vec<u32>,
    progress: f32,
    morph_slots: Vec<MorphSortSlot>,
    view_dir: [f32; 3],
    camera_pos: [f32; 3],
}

type WakeCallback = Arc<dyn Fn() + Send + Sync>;

#[derive(Clone)]
struct MorphSortReqKey {
    generation: u64,
    cap_max: Option<usize>,
    morph_slots: Vec<MorphSortSlot>,
    progress: f32,
    view_dir: [f32; 3],
    camera_pos: [f32; 3],
}

impl MorphSortReqKey {
    fn from_req(req: &MorphSortRequest) -> Self {
        Self {
            generation: req.generation,
            cap_max: req.cap_max,
            morph_slots: req.morph_slots.clone(),
            progress: req.progress,
            view_dir: req.view_dir,
            camera_pos: req.camera_pos,
        }
    }

    fn matches(&self, req: &MorphSortRequest) -> bool {
        let orbit_ref = (Vec3::from_array(req.camera_pos) - Vec3::from_array(self.camera_pos))
            .length()
            .max(1.0);
        self.generation == req.generation
            && self.cap_max == req.cap_max
            && self.morph_slots == req.morph_slots
            && (self.progress - req.progress).abs() <= 0.002
            && !view_dir_changed(req.view_dir, self.view_dir)
            && !camera_pos_changed(req.camera_pos, self.camera_pos, orbit_ref)
    }
}

struct SharedMorphSortState {
    scene: Arc<MorphSceneCpu>,
    generation: u64,
    pending: Option<MorphSortRequest>,
    in_flight: bool,
    in_flight_req: Option<MorphSortReqKey>,
    result: Option<MorphSortResult>,
    wake_callback: Option<WakeCallback>,
    shutdown: bool,
}

struct AsyncMorphSorter {
    shared: Arc<(Mutex<SharedMorphSortState>, Condvar)>,
    join_handle: Option<JoinHandle<()>>,
}

impl AsyncMorphSorter {
    fn spawn() -> Self {
        let empty = Arc::new(MorphSceneCpu {
            count: 0,
            a_pos: Vec::new(),
            b_pos: Vec::new(),
            a_dc: Vec::new(),
            seeds: Vec::new(),
        });
        let shared = Arc::new((
            Mutex::new(SharedMorphSortState {
                scene: empty,
                generation: 0,
                pending: None,
                in_flight: false,
                in_flight_req: None,
                result: None,
                wake_callback: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let bg = Arc::clone(&shared);
        let join_handle = thread::Builder::new()
            .name("splat-morph-sort".to_string())
            .spawn(move || {
                let mut scratch = SortScratch::default();
                let mut subset_indices = Vec::new();
                let mut positions = Vec::new();
                let mut cached_key: Option<(u64, Option<usize>, Vec<MorphSortSlot>, u32)> = None;
                let (lock, cvar) = &*bg;
                loop {
                    let (req, scene) = {
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.pending.is_none() && !guard.shutdown {
                            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        if guard.shutdown {
                            break;
                        }
                        let req = guard.pending.take().expect("pending checked");
                        guard.in_flight = true;
                        guard.in_flight_req = Some(MorphSortReqKey::from_req(&req));
                        (req, Arc::clone(&guard.scene))
                    };
                    let key = (
                        req.generation,
                        req.cap_max,
                        req.morph_slots.clone(),
                        req.progress.to_bits(),
                    );
                    if cached_key.as_ref() != Some(&key) {
                        fill_subset_morph_positions(
                            &scene,
                            &req.morph_slots,
                            req.progress,
                            req.cap_max,
                            &mut subset_indices,
                            &mut positions,
                        );
                        cached_key = Some(key);
                    }
                    let mut out = Vec::with_capacity(positions.len());
                    let vis = sort_splats_depth(
                        &positions,
                        req.view_dir,
                        req.camera_pos,
                        &mut scratch,
                        &mut out,
                    );
                    remap_subset_indices(&subset_indices, &mut out, vis);
                    let wake_cb = {
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        guard.in_flight = false;
                        guard.in_flight_req = None;
                        if guard.generation == req.generation {
                            guard.result = Some(MorphSortResult {
                                generation: req.generation,
                                cap_max: req.cap_max,
                                visible_count: vis,
                                indices: out,
                                progress: req.progress,
                                morph_slots: req.morph_slots,
                                view_dir: req.view_dir,
                                camera_pos: req.camera_pos,
                            });
                            guard.wake_callback.clone()
                        } else {
                            None
                        }
                    };
                    if let Some(cb) = wake_cb {
                        cb();
                    }
                }
            })
            .expect("spawn splat-morph-sort thread");
        Self {
            shared,
            join_handle: Some(join_handle),
        }
    }

    fn set_wake_callback(&self, cb: Option<WakeCallback>) {
        let (lock, _) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.wake_callback = cb;
    }

    fn set_scene(&self, generation: u64, scene: Arc<MorphSceneCpu>) {
        let (lock, _) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.generation = generation;
        guard.scene = scene;
        guard.pending = None;
        guard.result = None;
    }

    fn request_sort(&self, req: MorphSortRequest) {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.generation != req.generation {
            return;
        }
        if guard
            .pending
            .as_ref()
            .is_some_and(|p| MorphSortReqKey::from_req(p).matches(&req))
        {
            return;
        }
        if guard.pending.is_none()
            && guard.in_flight
            && guard
                .in_flight_req
                .as_ref()
                .is_some_and(|f| f.matches(&req))
        {
            return;
        }
        guard.pending = Some(req);
        cvar.notify_one();
    }

    fn try_take_result(&self, generation: u64) -> Option<MorphSortResult> {
        let (lock, _) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard
            .result
            .as_ref()
            .is_some_and(|r| r.generation == generation)
        {
            guard.result.take()
        } else {
            None
        }
    }
}

impl Drop for AsyncMorphSorter {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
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

fn pack_sh_bands_buf(
    device: &wgpu::Device,
    label: &str,
    bands: &[Vec<[u32; 4]>],
    sh_degree: usize,
    count: usize,
) -> wgpu::Buffer {
    if sh_degree == 0 || count == 0 {
        return storage_buf(device, label, &[NEUTRAL_SH_WORD4]);
    }
    let total_words = sh_degree * count;
    let total_bytes = (total_words * std::mem::size_of::<[u32; 4]>()) as u64;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: total_bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    for band_idx in 0..sh_degree {
        let band_byte_offset = (band_idx * count * std::mem::size_of::<[u32; 4]>()) as u64;
        let copy_n = bands
            .get(band_idx)
            .map_or(0, |src_band| count.min(src_band.len()));
        if copy_n > 0 {
            let bytes: &[u8] = bytemuck::cast_slice(&bands[band_idx][..copy_n]);
            buffer
                .slice(band_byte_offset..band_byte_offset + bytes.len() as u64)
                .get_mapped_range_mut()
                .expect("mapped_at_creation SH band range")
                .copy_from_slice(bytes);
        }
        if copy_n < count {
            let pad_offset = band_byte_offset + (copy_n * std::mem::size_of::<[u32; 4]>()) as u64;
            let pad_len = ((count - copy_n) * std::mem::size_of::<[u32; 4]>()) as u64;
            let mut view = buffer
                .slice(pad_offset..pad_offset + pad_len)
                .get_mapped_range_mut()
                .expect("mapped_at_creation SH pad range");
            const PAD_CHUNK_WORDS: usize = 256;
            let pad_chunk = [NEUTRAL_SH_WORD4; PAD_CHUNK_WORDS];
            let pad_chunk_bytes: &[u8] = bytemuck::cast_slice(&pad_chunk);
            let mut dst_off = 0usize;
            let mut remaining = pad_len as usize;
            while remaining > 0 {
                let n = remaining.min(pad_chunk_bytes.len());
                view.slice(dst_off..dst_off + n)
                    .copy_from_slice(&pad_chunk_bytes[..n]);
                dst_off += n;
                remaining -= n;
            }
        }
    }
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

#[allow(clippy::too_many_arguments)]
fn create_morph_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    a_pos: &wgpu::Buffer,
    a_geom: &wgpu::Buffer,
    b_pos: &wgpu::Buffer,
    b_geom: &wgpu::Buffer,
    pair_meta: &wgpu::Buffer,
    a_sh: &wgpu::Buffer,
    b_sh: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("splat-morph-bind-group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: a_pos.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: a_geom.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: b_pos.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: b_geom.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: pair_meta.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: a_sh.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: b_sh.as_entire_binding(),
            },
        ],
    })
}

fn create_splat_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    entry_point: &str,
    blend: wgpu::BlendState,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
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
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(blend),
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
            entry_point: Some("fs_resolve_hdr"),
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

struct HdrTargets {
    size: (u32, u32),
    _accum_tex: wgpu::Texture,
    accum_view: wgpu::TextureView,
    resolve_bind_group: wgpu::BindGroup,
}

fn create_hdr_targets(
    device: &wgpu::Device,
    resolve_layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    size: (u32, u32),
) -> HdrTargets {
    let extent = wgpu::Extent3d {
        width: size.0,
        height: size.1,
        depth_or_array_layers: 1,
    };
    let accum_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("splat-morph-hdr-accum"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_ACCUM_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let accum_view = accum_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let resolve_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("splat-morph-hdr-resolve-bg"),
        layout: resolve_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&accum_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform_buffer.as_entire_binding(),
            },
        ],
    });
    HdrTargets {
        size,
        _accum_tex: accum_tex,
        accum_view,
        resolve_bind_group,
    }
}

fn build_uniforms(
    pose: &CameraPose,
    size: (u32, u32),
    preset: &PointCloudPreset,
    frame: &SplatMorphFrameParams,
    meta: &PairGpuMeta,
    splat_count: u32,
    target_is_srgb: bool,
) -> SplatMorphUniforms {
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
    let blend_mode_f = match style.blend_mode {
        PointCloudBlendMode::SoftSolid => 0.0,
        PointCloudBlendMode::AdditiveGlow => 1.0,
    };

    SplatMorphUniforms {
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
        timing_extra: [
            finite_or(frame.bookend_intensity, 1.0).clamp(0.0, 1.0),
            NEAR_PLANE,
            0.0,
            0.0,
        ],
        style_0: [
            finite_or(style.size_px, 2.2).max(0.1),
            finite_or(style.motion_size_scale, 1.0).max(0.0),
            finite_or(style.softness, 0.45).clamp(0.0, 1.0),
            finite_or(style.bokeh_near_boost, 0.0).max(0.0),
        ],
        style_0_extra: [
            finite_or(style.bokeh_blend, 1.0).clamp(0.0, 1.0),
            if meta.antialiased_a { 1.0 } else { 0.0 },
            if meta.antialiased_b { 1.0 } else { 0.0 },
            blend_mode_f,
        ],
        style_1: [
            finite_or(style.bg_rgb[0], 0.0).clamp(0.0, 1.0),
            finite_or(style.bg_rgb[1], 0.0).clamp(0.0, 1.0),
            finite_or(style.bg_rgb[2], 0.0).clamp(0.0, 1.0),
            finite_or(style.glow_boost, 1.0).max(0.0),
        ],
        scene_a: [
            meta.sh_scales_a[0],
            meta.sh_scales_a[1],
            meta.sh_scales_a[2],
            meta.ewa_filter_a,
        ],
        scene_b: [
            meta.sh_scales_b[0],
            meta.sh_scales_b[1],
            meta.sh_scales_b[2],
            meta.ewa_filter_b,
        ],
        meta: [u32::from(meta.sh_degree), meta.sh_stride, splat_count, 0],
        modifiers,
    }
}

/// Unified 3D Gaussian splat morph renderer shared by Path 1 Hybrid bookends and Path 2 transitions.
pub struct SplatMorphRenderer {
    target_format: wgpu::TextureFormat,
    splat_shader: wgpu::ShaderModule,
    resolve_shader: wgpu::ShaderModule,
    bind_group_layout: wgpu::BindGroupLayout,
    resolve_bg_layout: wgpu::BindGroupLayout,
    splat_pipeline_layout: wgpu::PipelineLayout,
    resolve_pipeline_layout: wgpu::PipelineLayout,
    solid_direct_pipeline: wgpu::RenderPipeline,
    offscreen_solid_direct_pipeline: Option<wgpu::RenderPipeline>,
    solid_pass_pipeline: wgpu::RenderPipeline,
    additive_pass_pipeline: wgpu::RenderPipeline,
    resolve_hdr_pipeline: wgpu::RenderPipeline,
    offscreen_resolve_hdr_pipeline: Option<wgpu::RenderPipeline>,
    uniform_buffer: wgpu::Buffer,
    pair_bind_group: Option<wgpu::BindGroup>,
    _pair_buffers: Option<[wgpu::Buffer; 7]>,
    hdr_targets: Option<HdrTargets>,
    sort_index_buffer: Option<wgpu::Buffer>,
    sort_index_capacity: u64,
    cpu_scene: Arc<MorphSceneCpu>,
    sort_scratch: SortScratch,
    subset_indices: Vec<u32>,
    morph_positions: Vec<[f32; 3]>,
    sort_out: Vec<u32>,
    async_sorter: AsyncMorphSorter,
    pair_meta: Option<PairGpuMeta>,
    scene_generation: u64,
    splat_count: u32,
    visible_count: u32,
    preview_cap: PreviewBudgetCap,
    last_sort_dir: [f32; 3],
    last_sort_pos: [f32; 3],
    last_sort_progress: f32,
    last_sort_morph_slots: Vec<MorphSortSlot>,
    last_sort_cap: Option<usize>,
    preview_sort_dirty: bool,
}

impl SplatMorphRenderer {
    /// Construct a renderer targeting `target_format`.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let splat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat-morph-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("splat_morph.wgsl").into()),
        });
        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat-morph-resolve-shader"),
            source: wgpu::ShaderSource::Wgsl(RESOLVE_HDR_WGSL.into()),
        });
        let uniform_size = NonZeroU64::new(std::mem::size_of::<SplatMorphUniforms>() as u64);
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat-morph-bg-layout"),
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
                storage_layout_entry(5),
                storage_layout_entry(6),
                storage_layout_entry(7),
            ],
        });
        let resolve_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat-morph-resolve-bg-layout"),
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
            ],
        });
        let splat_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("splat-morph-pipeline-layout"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
        let resolve_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("splat-morph-resolve-pipeline-layout"),
                bind_group_layouts: &[Some(&resolve_bg_layout)],
                immediate_size: 0,
            });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat-morph-uniform-buffer"),
            size: std::mem::size_of::<SplatMorphUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let additive_blend = wgpu::BlendState {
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
        let solid_direct_pipeline = create_splat_pipeline(
            device,
            &splat_pipeline_layout,
            &splat_shader,
            target_format,
            "fs_solid_direct",
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            "splat-morph-solid-direct",
        );
        let solid_pass_pipeline = create_splat_pipeline(
            device,
            &splat_pipeline_layout,
            &splat_shader,
            HDR_ACCUM_FORMAT,
            "fs_solid_pass",
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            "splat-morph-solid-pass",
        );
        let additive_pass_pipeline = create_splat_pipeline(
            device,
            &splat_pipeline_layout,
            &splat_shader,
            HDR_ACCUM_FORMAT,
            "fs_additive_pass",
            additive_blend,
            "splat-morph-additive-pass",
        );
        let resolve_hdr_pipeline = create_resolve_pipeline(
            device,
            &resolve_pipeline_layout,
            &resolve_shader,
            target_format,
            "splat-morph-resolve-hdr",
        );

        let empty_scene = Arc::new(MorphSceneCpu {
            count: 0,
            a_pos: Vec::new(),
            b_pos: Vec::new(),
            a_dc: Vec::new(),
            seeds: Vec::new(),
        });

        Self {
            target_format,
            splat_shader,
            resolve_shader,
            bind_group_layout,
            resolve_bg_layout,
            splat_pipeline_layout,
            resolve_pipeline_layout,
            solid_direct_pipeline,
            offscreen_solid_direct_pipeline: None,
            solid_pass_pipeline,
            additive_pass_pipeline,
            resolve_hdr_pipeline,
            offscreen_resolve_hdr_pipeline: None,
            uniform_buffer,
            pair_bind_group: None,
            _pair_buffers: None,
            hdr_targets: None,
            sort_index_buffer: None,
            sort_index_capacity: 0,
            cpu_scene: empty_scene,
            sort_scratch: SortScratch::default(),
            subset_indices: Vec::new(),
            morph_positions: Vec::new(),
            sort_out: Vec::new(),
            async_sorter: AsyncMorphSorter::spawn(),
            pair_meta: None,
            scene_generation: 0,
            splat_count: 0,
            visible_count: 0,
            preview_cap: PreviewBudgetCap::default(),
            last_sort_dir: [0.0, 0.0, 1.0],
            last_sort_pos: [0.0, 0.0, 0.0],
            last_sort_progress: 0.0,
            last_sort_morph_slots: Vec::new(),
            last_sort_cap: None,
            preview_sort_dirty: false,
        }
    }

    /// Register a wake callback invoked when an async preview morph sort completes.
    pub fn set_wake_callback(&self, cb: Option<Arc<dyn Fn() + Send + Sync>>) {
        self.async_sorter.set_wake_callback(cb);
    }

    /// Upload a paired [`PairedSplatScenes`] buffer and run an initial synchronous depth sort.
    pub fn upload_pair(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pair: &PairedSplatScenes,
    ) {
        let count = pair
            .count
            .min(pair.a_pos_alpha.len())
            .min(pair.a_geom.len())
            .min(pair.b_pos_alpha.len())
            .min(pair.b_geom.len())
            .min(pair.pair_meta.len());
        if count == 0 {
            self.clear();
            return;
        }

        self.scene_generation = self.scene_generation.wrapping_add(1);
        let sh_degree = usize::from(pair.sh_degree.min(3));
        let a_pos_buf = storage_buf(device, "splat-morph-a-pos", &pair.a_pos_alpha[..count]);
        let a_geom_buf = storage_buf(device, "splat-morph-a-geom", &pair.a_geom[..count]);
        let b_pos_buf = storage_buf(device, "splat-morph-b-pos", &pair.b_pos_alpha[..count]);
        let b_geom_buf = storage_buf(device, "splat-morph-b-geom", &pair.b_geom[..count]);
        let pair_meta_buf = storage_buf(device, "splat-morph-meta", &pair.pair_meta[..count]);
        let a_sh_buf = pack_sh_bands_buf(
            device,
            "splat-morph-a-sh",
            &pair.a_sh_bands,
            sh_degree,
            count,
        );
        let b_sh_buf = pack_sh_bands_buf(
            device,
            "splat-morph-b-sh",
            &pair.b_sh_bands,
            sh_degree,
            count,
        );

        let bind_group = create_morph_bind_group(
            device,
            &self.bind_group_layout,
            &self.uniform_buffer,
            &a_pos_buf,
            &a_geom_buf,
            &b_pos_buf,
            &b_geom_buf,
            &pair_meta_buf,
            &a_sh_buf,
            &b_sh_buf,
        );
        self.pair_bind_group = Some(bind_group);
        self._pair_buffers = Some([
            a_pos_buf,
            a_geom_buf,
            b_pos_buf,
            b_geom_buf,
            pair_meta_buf,
            a_sh_buf,
            b_sh_buf,
        ]);

        let cap_bytes = (count * std::mem::size_of::<u32>()) as u64;
        if self.sort_index_buffer.is_none() || self.sort_index_capacity < cap_bytes {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("splat-morph-sort-index-buf"),
                size: cap_bytes,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.sort_index_buffer = Some(buf);
            self.sort_index_capacity = cap_bytes;
        }

        let mut a_pos = Vec::with_capacity(count);
        let mut b_pos = Vec::with_capacity(count);
        let mut a_dc = Vec::with_capacity(count);
        let mut seeds = Vec::with_capacity(count);
        for i in 0..count {
            let pa = pair.a_pos_alpha[i];
            let pb = pair.b_pos_alpha[i];
            a_pos.push([pa[0], pa[1], pa[2]]);
            b_pos.push([pb[0], pb[1], pb[2]]);
            a_dc.push(unpack_dc_from_geom(pair.a_geom[i]));
            seeds.push(finite_or(pair.pair_meta[i][2], 0.0).clamp(0.0, 1.0));
        }
        let cpu_scene = Arc::new(MorphSceneCpu {
            count,
            a_pos,
            b_pos,
            a_dc,
            seeds,
        });
        self.async_sorter
            .set_scene(self.scene_generation, Arc::clone(&cpu_scene));
        self.cpu_scene = cpu_scene;
        self.splat_count = count.min(u32::MAX as usize) as u32;
        self.pair_meta = Some(PairGpuMeta {
            sh_degree: sh_degree as u8,
            sh_stride: count as u32,
            sh_scales_a: [
                finite_or(pair.sh_scales_a[0], 0.0),
                finite_or(pair.sh_scales_a[1], 0.0),
                finite_or(pair.sh_scales_a[2], 0.0),
            ],
            sh_scales_b: [
                finite_or(pair.sh_scales_b[0], 0.0),
                finite_or(pair.sh_scales_b[1], 0.0),
                finite_or(pair.sh_scales_b[2], 0.0),
            ],
            ewa_filter_a: finite_or(pair.ewa_filter_a, 0.3).max(0.01),
            ewa_filter_b: finite_or(pair.ewa_filter_b, 0.3).max(0.01),
            antialiased_a: pair.antialiased_a,
            antialiased_b: pair.antialiased_b,
        });

        let initial_dir = [0.0, 0.0, 1.0];
        let initial_pos = [0.0, 0.0, 0.0];
        let cap_max = self.preview_cap.max_splats();
        fill_subset_morph_positions(
            &self.cpu_scene,
            &[],
            0.0,
            cap_max,
            &mut self.subset_indices,
            &mut self.morph_positions,
        );
        let vis = sort_splats_depth(
            &self.morph_positions,
            initial_dir,
            initial_pos,
            &mut self.sort_scratch,
            &mut self.sort_out,
        );
        remap_subset_indices(&self.subset_indices, &mut self.sort_out, vis);
        self.write_sort_indices(queue, vis);
        self.last_sort_dir = initial_dir;
        self.last_sort_pos = initial_pos;
        self.last_sort_progress = 0.0;
        self.last_sort_morph_slots.clear();
        self.last_sort_cap = cap_max;
        self.preview_sort_dirty = false;
    }

    /// Clear uploaded pair buffers and reset splat counts to zero.
    pub fn clear(&mut self) {
        self.scene_generation = self.scene_generation.wrapping_add(1);
        self.pair_bind_group = None;
        self._pair_buffers = None;
        self.pair_meta = None;
        self.splat_count = 0;
        self.visible_count = 0;
        let empty = Arc::new(MorphSceneCpu {
            count: 0,
            a_pos: Vec::new(),
            b_pos: Vec::new(),
            a_dc: Vec::new(),
            seeds: Vec::new(),
        });
        self.async_sorter
            .set_scene(self.scene_generation, Arc::clone(&empty));
        self.cpu_scene = empty;
        self.last_sort_morph_slots.clear();
        self.last_sort_cap = None;
        self.preview_sort_dirty = false;
    }

    /// Total splats uploaded in the current paired scene.
    pub fn splat_count(&self) -> u32 {
        self.splat_count
    }

    /// Configure the live-preview splat cap (`render_offscreen_rgba` always renders full count).
    pub fn set_preview_cap(&mut self, cap: PreviewBudgetCap) {
        if self.preview_cap != cap {
            self.preview_cap = cap;
            self.preview_sort_dirty = true;
        }
    }

    /// Poll for a completed background preview morph sort and upload its indices.
    pub fn poll_async_sort(&mut self, queue: &wgpu::Queue) -> bool {
        if self.splat_count == 0 {
            return false;
        }
        let Some(done) = self.async_sorter.try_take_result(self.scene_generation) else {
            return false;
        };
        let vis = done.visible_count.min(done.indices.len());
        if vis > 0 {
            if let Some(buf) = &self.sort_index_buffer {
                queue.write_buffer(buf, 0, bytemuck::cast_slice(&done.indices[..vis]));
            }
        }
        self.visible_count = vis as u32;
        self.last_sort_dir = done.view_dir;
        self.last_sort_pos = done.camera_pos;
        self.last_sort_progress = done.progress;
        self.last_sort_morph_slots = done.morph_slots;
        self.last_sort_cap = done.cap_max;
        if done.cap_max == self.preview_cap.max_splats() {
            self.preview_sort_dirty = false;
        }
        true
    }

    fn write_sort_indices(&mut self, queue: &wgpu::Queue, vis: usize) {
        if vis > 0 {
            if let Some(buf) = &self.sort_index_buffer {
                queue.write_buffer(buf, 0, bytemuck::cast_slice(&self.sort_out[..vis]));
            }
        }
        self.visible_count = vis as u32;
    }

    fn schedule_preview_sort(
        &mut self,
        queue: &wgpu::Queue,
        pose: &CameraPose,
        preset: &PointCloudPreset,
        progress: f32,
    ) {
        let _ = self.poll_async_sort(queue);
        if self.splat_count == 0 {
            return;
        }
        let view_dir = (Vec3::from_array(pose.target) - Vec3::from_array(pose.position))
            .normalize_or(Vec3::Z)
            .to_array();
        let cap_max = self.preview_cap.max_splats();
        let morph_slots = extract_morph_slots(preset);
        let orbit_ref = (Vec3::from_array(pose.target) - Vec3::from_array(pose.position))
            .length()
            .max(1.0);
        let p = finite_or(progress, 0.0).clamp(0.0, 1.0);
        let need_sort = self.preview_sort_dirty
            || self.last_sort_cap != cap_max
            || self.last_sort_morph_slots != morph_slots
            || (p - self.last_sort_progress).abs() > 0.002
            || view_dir_changed(view_dir, self.last_sort_dir)
            || camera_pos_changed(pose.position, self.last_sort_pos, orbit_ref);
        if need_sort {
            self.async_sorter.request_sort(MorphSortRequest {
                generation: self.scene_generation,
                cap_max,
                morph_slots,
                progress: p,
                view_dir,
                camera_pos: pose.position,
            });
        }
    }

    fn sort_full_sync(
        &mut self,
        queue: &wgpu::Queue,
        pose: &CameraPose,
        preset: &PointCloudPreset,
        progress: f32,
    ) {
        if self.splat_count == 0 {
            return;
        }
        let view_dir = (Vec3::from_array(pose.target) - Vec3::from_array(pose.position))
            .normalize_or(Vec3::Z)
            .to_array();
        let morph_slots = extract_morph_slots(preset);
        let p = finite_or(progress, 0.0).clamp(0.0, 1.0);
        fill_subset_morph_positions(
            &self.cpu_scene,
            &morph_slots,
            p,
            None,
            &mut self.subset_indices,
            &mut self.morph_positions,
        );
        let vis = sort_splats_depth(
            &self.morph_positions,
            view_dir,
            pose.position,
            &mut self.sort_scratch,
            &mut self.sort_out,
        );
        self.write_sort_indices(queue, vis);
        self.last_sort_dir = view_dir;
        self.last_sort_pos = pose.position;
        self.last_sort_progress = p;
        self.last_sort_morph_slots = morph_slots;
        self.last_sort_cap = None;
        self.preview_sort_dirty = self.preview_cap.max_splats().is_some();
    }

    fn ensure_hdr_targets(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.hdr_targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        self.hdr_targets = Some(create_hdr_targets(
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
        if self.offscreen_solid_direct_pipeline.is_none() {
            self.offscreen_solid_direct_pipeline = Some(create_splat_pipeline(
                device,
                &self.splat_pipeline_layout,
                &self.splat_shader,
                OFFSCREEN_FORMAT,
                "fs_solid_direct",
                wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
                "splat-morph-offscreen-solid-direct",
            ));
        }
        if self.offscreen_resolve_hdr_pipeline.is_none() {
            self.offscreen_resolve_hdr_pipeline = Some(create_resolve_pipeline(
                device,
                &self.resolve_pipeline_layout,
                &self.resolve_shader,
                OFFSCREEN_FORMAT,
                "splat-morph-offscreen-resolve-hdr",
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
            label: Some("splat-morph-clear-pass"),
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
        frame: &SplatMorphFrameParams,
        use_offscreen_format: bool,
    ) {
        let target_is_srgb = !use_offscreen_format && self.target_format.is_srgb();
        let clear = bg_clear_color(preset.style.bg_rgb, target_is_srgb);
        let Some(meta) = self.pair_meta else {
            self.encode_clear_only(encoder, target_view, clear);
            return;
        };
        if self.visible_count == 0
            || self.pair_bind_group.is_none()
            || self.sort_index_buffer.is_none()
        {
            self.encode_clear_only(encoder, target_view, clear);
            return;
        }

        let uniforms = build_uniforms(
            pose,
            size,
            preset,
            frame,
            &meta,
            self.splat_count,
            target_is_srgb,
        );
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        if use_offscreen_format {
            self.ensure_offscreen_pipelines(device);
        }
        if preset.style.blend_mode == PointCloudBlendMode::AdditiveGlow {
            self.ensure_hdr_targets(device, size);
        }
        let use_alt_offscreen = use_offscreen_format && self.target_format != OFFSCREEN_FORMAT;
        let pair_bg = self.pair_bind_group.as_ref().expect("pair bind group");
        let sort_buf = self.sort_index_buffer.as_ref().expect("sort index buffer");

        match preset.style.blend_mode {
            PointCloudBlendMode::SoftSolid => {
                let pipe = if use_alt_offscreen {
                    self.offscreen_solid_direct_pipeline
                        .as_ref()
                        .expect("offscreen solid direct pipeline")
                } else {
                    &self.solid_direct_pipeline
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("splat-morph-solid-direct-pass"),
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
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, pair_bg, &[]);
                pass.set_vertex_buffer(0, sort_buf.slice(..));
                pass.draw(0..4, 0..self.visible_count);
            }
            PointCloudBlendMode::AdditiveGlow => {
                let hdr = self.hdr_targets.as_ref().expect("hdr targets");
                let resolve_pipe = if use_alt_offscreen {
                    self.offscreen_resolve_hdr_pipeline
                        .as_ref()
                        .expect("offscreen resolve hdr pipeline")
                } else {
                    &self.resolve_hdr_pipeline
                };
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("splat-morph-hdr-solid-add-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &hdr.accum_view,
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
                    pass.set_bind_group(0, pair_bg, &[]);
                    pass.set_vertex_buffer(0, sort_buf.slice(..));
                    pass.set_pipeline(&self.solid_pass_pipeline);
                    pass.draw(0..4, 0..self.visible_count);
                    pass.set_pipeline(&self.additive_pass_pipeline);
                    pass.draw(0..4, 0..self.visible_count);
                }
                {
                    let mut resolve_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("splat-morph-hdr-resolve-pass"),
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
                    resolve_pass.set_bind_group(0, &hdr.resolve_bind_group, &[]);
                    resolve_pass.draw(0..3, 0..1);
                }
            }
        }
    }

    /// Render the paired splat scene into `target_view` using non-blocking async morph sorting.
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_color_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        size: (u32, u32),
        pose: &CameraPose,
        preset: &PointCloudPreset,
        frame: &SplatMorphFrameParams,
    ) -> Result<(), RenderError> {
        let (width, height) = size;
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions { width, height });
        }
        self.schedule_preview_sort(queue, pose, preset, frame.progress);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("splat-morph-encoder"),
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

    /// Render the paired splat scene offscreen at full detail with synchronous morph depth sorting.
    #[allow(clippy::too_many_arguments)]
    pub fn render_offscreen_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pose: &CameraPose,
        size: (u32, u32),
        preset: &PointCloudPreset,
        frame: &SplatMorphFrameParams,
    ) -> Result<Vec<u8>, RenderError> {
        let (width, height) = size;
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions { width, height });
        }
        self.sort_full_sync(queue, pose, preset, frame.progress);

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("splat-morph-offscreen-texture"),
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
            label: Some("splat-morph-offscreen-readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("splat-morph-offscreen-encoder"),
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
    use crate::camera::{CameraPose, BG_CLEAR_RGBA};
    use crate::point_cloud_types::{
        builtin_point_cloud_presets, PointCloudBlendMode, PointCloudPreset, PointStyleConfig,
    };
    use crate::renderer::{create_headless_device, SplatRenderer};
    use splat_core::{
        normalize_spv1_for_morph, pair_spv1_scenes, PairedSplatScenes, PairingStrategy,
        SplatMorphTarget, Spv1Scene, DEFAULT_SPLAT_MORPH_BUDGET,
    };

    fn linear_to_srgb_f32(v: f32) -> f32 {
        let c = v.clamp(0.0, 1.0);
        if c <= 0.0031308 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    }

    fn make_synthetic_spv1_with_sh1(
        means: &[[f32; 3]],
        scales: &[[f32; 3]],
        quats: &[[f32; 4]],
        colors_lin: &[[f32; 3]],
        opacities: &[f32],
        sh1_coeffs: &[[f32; 9]],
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
             property float f_rest_0\n\
             property float f_rest_1\n\
             property float f_rest_2\n\
             property float f_rest_3\n\
             property float f_rest_4\n\
             property float f_rest_5\n\
             property float f_rest_6\n\
             property float f_rest_7\n\
             property float f_rest_8\n\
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
        let mut bytes = Vec::with_capacity(header.len() + count * 23 * 4);
        bytes.extend_from_slice(header.as_bytes());
        for i in 0..count {
            let p = means[i];
            let s = scales[i];
            let q = quats[i];
            let c = colors_lin[i];
            let sh1 = sh1_coeffs[i];
            let a = opacities[i].clamp(1e-5, 1.0 - 1e-4);
            let mut vals = Vec::with_capacity(23);
            vals.extend_from_slice(&[
                (f64::from(p[0]) * sx) as f32,
                (f64::from(p[1]) * sy) as f32,
                p[2],
                (linear_to_srgb_f32(c[0]) - 0.5) / sh_c0,
                (linear_to_srgb_f32(c[1]) - 0.5) / sh_c0,
                (linear_to_srgb_f32(c[2]) - 0.5) / sh_c0,
            ]);
            vals.extend_from_slice(&sh1);
            vals.extend_from_slice(&[
                (a / (1.0 - a)).ln(),
                (f64::from(s[0].max(1e-6)) * sx).ln() as f32,
                (f64::from(s[1].max(1e-6)) * sy).ln() as f32,
                s[2].max(1e-6).ln(),
                q[0],
                q[1],
                q[2],
                q[3],
            ]);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut spv =
            splat_core::import_ply_bytes_to_spv1(&bytes, 4096).expect("import test 3dgs ply");
        spv.apply_camera_metadata(Some(width), Some(height), Some(focal), None);
        spv.center_depth = splat_core::center_depth_metric(&spv.pos_alpha, spv.count, 1.0);
        spv
    }

    fn max_diff_and_psnr(a: &[u8], b: &[u8]) -> (u8, f64) {
        assert_eq!(a.len(), b.len());
        let mut max_diff = 0u8;
        let mut sq_sum = 0.0_f64;
        let mut channels = 0usize;
        for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
            for c in 0..3 {
                let d = pa[c].abs_diff(pb[c]);
                max_diff = max_diff.max(d);
                let df = f64::from(d);
                sq_sum += df * df;
                channels += 1;
            }
        }
        let mse = sq_sum / channels.max(1) as f64;
        let psnr = if mse <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
        };
        (max_diff, psnr)
    }

    fn bg_rgb_srgb() -> [f32; 3] {
        [
            BG_CLEAR_RGBA[0] as f32,
            BG_CLEAR_RGBA[1] as f32,
            BG_CLEAR_RGBA[2] as f32,
        ]
    }

    #[test]
    fn test_splat_morph_rest_parity_matches_splat_renderer_in_both_blend_modes() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let ang = 0.6_f32;
        let q_rot = [(ang * 0.5).cos(), 0.0, 0.0, (ang * 0.5).sin()];
        let q_tilt = [0.9238795, 0.2, -0.3, 0.1];
        let spv = make_synthetic_spv1_with_sh1(
            &[
                [0.0, 0.0, 4.0],
                [-0.25, 0.15, 3.2],
                [0.3, -0.2, 5.1],
                [0.05, 0.05, 3.8],
            ],
            &[
                [0.45, 0.14, 0.06],
                [0.25, 0.42, 0.08],
                [0.55, 0.20, 0.09],
                [0.30, 0.12, 0.05],
            ],
            &[[1.0, 0.0, 0.0, 0.0], q_rot, q_tilt, q_rot],
            &[
                [0.85, 0.22, 0.18],
                [0.15, 0.72, 0.88],
                [0.75, 0.65, 0.20],
                [0.45, 0.25, 0.80],
            ],
            &[0.95, 0.72, 0.85, 0.58],
            &[
                [0.12, -0.05, 0.08, 0.03, 0.09, -0.04, 0.02, -0.07, 0.06],
                [-0.08, 0.11, -0.02, 0.06, -0.05, 0.08, -0.03, 0.04, -0.09],
                [0.05, 0.03, -0.10, -0.04, 0.07, 0.02, 0.09, -0.02, 0.05],
                [0.10, -0.06, 0.04, 0.02, -0.08, 0.05, -0.04, 0.09, -0.03],
            ],
            (160, 120, 140.0),
        );

        let pose = CameraPose {
            position: [0.15, -0.1, 0.0],
            target: [0.0, 0.0, 4.0],
            fov_deg: 46.0,
        };
        let size = (160, 120);

        let mut splat = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        splat.upload_spv1(&device, &queue, &spv);
        let ref_rgba = splat
            .render_offscreen_pose_rgba(&device, &queue, &pose, size)
            .expect("reference splat render");

        let pair = PairedSplatScenes::from_native_single(&spv, DEFAULT_SPLAT_MORPH_BUDGET)
            .expect("pair single native scene");
        let mut morph = SplatMorphRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        morph.upload_pair(&device, &queue, &pair);

        let frame = SplatMorphFrameParams {
            progress: 0.0,
            time_s: 0.75,
            loop_duration_s: 4.0,
            endpoint_lock_override: None,
            bookend_intensity: 0.0,
        };

        for blend_mode in [
            PointCloudBlendMode::SoftSolid,
            PointCloudBlendMode::AdditiveGlow,
        ] {
            let mut preset = PointCloudPreset::default();
            preset.style.blend_mode = blend_mode;
            preset.style.bg_rgb = bg_rgb_srgb();
            let got_rgba = morph
                .render_offscreen_rgba(&device, &queue, &pose, size, &preset, &frame)
                .expect("morph render");
            let (max_diff, psnr) = max_diff_and_psnr(&ref_rgba, &got_rgba);
            assert!(
                max_diff <= 3 && psnr > 45.0,
                "mode={blend_mode:?}: max_diff={max_diff} (<=3), psnr={psnr:.2} (>45 dB)"
            );
        }
    }

    #[test]
    fn test_splat_morph_bokeh_morphing_and_bokeh_blend_zero() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let spv_a = make_synthetic_spv1_with_sh1(
            &[[-0.25, 0.0, 4.0], [0.25, 0.1, 4.5]],
            &[[0.85, 0.07, 0.05], [0.75, 0.08, 0.05]],
            &[[1.0, 0.0, 0.0, 0.0], [0.9238795, 0.0, 0.0, 0.3826834]],
            &[[0.95, 0.35, 0.2], [0.2, 0.65, 0.95]],
            &[0.95, 0.95],
            &[[0.0; 9]; 2],
            (160, 120, 140.0),
        );
        let spv_b = make_synthetic_spv1_with_sh1(
            &[[0.25, -0.05, 4.0], [-0.25, 0.05, 4.5]],
            &[[0.85, 0.07, 0.05], [0.75, 0.08, 0.05]],
            &[[0.9238795, 0.0, 0.0, -0.3826834], [1.0, 0.0, 0.0, 0.0]],
            &[[0.25, 0.85, 0.55], [0.95, 0.75, 0.2]],
            &[0.95, 0.95],
            &[[0.0; 9]; 2],
            (160, 120, 140.0),
        );

        let norm_a = normalize_spv1_for_morph(&spv_a).expect("norm a");
        let norm_b = normalize_spv1_for_morph(&spv_b).expect("norm b");
        let pair = pair_spv1_scenes(
            &norm_a,
            &SplatMorphTarget::Scene(norm_b),
            PairingStrategy::SpatialGrid,
            1024,
        )
        .expect("pair a->b");

        let mut morph = SplatMorphRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        morph.upload_pair(&device, &queue, &pair);
        let pose = CameraPose {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, 3.0],
            fov_deg: 45.0,
        };
        let frame = SplatMorphFrameParams {
            progress: 0.5,
            time_s: 1.0,
            loop_duration_s: 4.0,
            endpoint_lock_override: None,
            bookend_intensity: 1.0,
        };

        let mut preset_bokeh = PointCloudPreset {
            style: PointStyleConfig {
                size_px: 48.0,
                motion_size_scale: 1.0,
                softness: 0.45,
                bokeh_near_boost: 0.2,
                glow_boost: 1.2,
                bokeh_blend: 1.0,
                blend_mode: PointCloudBlendMode::AdditiveGlow,
                bg_rgb: [0.0, 0.0, 0.0],
            },
            ..Default::default()
        };
        let img_bokeh = morph
            .render_offscreen_rgba(&device, &queue, &pose, (160, 120), &preset_bokeh, &frame)
            .expect("bokeh=1 render");

        preset_bokeh.style.bokeh_blend = 0.0;
        let img_sharp = morph
            .render_offscreen_rgba(&device, &queue, &pose, (160, 120), &preset_bokeh, &frame)
            .expect("bokeh=0 render");

        let non_black = |img: &[u8]| {
            img.as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
                .count()
        };
        assert!(non_black(&img_bokeh) > 50);
        assert!(non_black(&img_sharp) > 50);

        let diff_pixels = img_bokeh
            .as_chunks::<4>()
            .0
            .iter()
            .zip(img_sharp.as_chunks::<4>().0.iter())
            .filter(|(a, b)| {
                a[0].abs_diff(b[0]) > 10 || a[1].abs_diff(b[1]) > 10 || a[2].abs_diff(b[2]) > 10
            })
            .count();
        assert!(
            diff_pixels > 50,
            "expected bokeh_blend=1 vs 0 to visibly differ, got {diff_pixels} differing pixels"
        );
    }

    #[test]
    fn test_splat_morph_bookend_intensity_scales_leak_from_zero_to_full() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let mut means = Vec::new();
        let mut scales = Vec::new();
        let mut quats = Vec::new();
        let mut colors = Vec::new();
        let mut opacities = Vec::new();
        for gy in 0..6 {
            for gx in 0..6 {
                let x = (gx as f32 - 2.5) * 0.35;
                let y = (gy as f32 - 2.5) * 0.35;
                let z = if gx == 0 || gx == 5 || gy == 0 || gy == 5 {
                    3.2
                } else {
                    4.2
                };
                means.push([x, y, z]);
                scales.push([0.14, 0.14, 0.08]);
                quats.push([1.0, 0.0, 0.0, 0.0]);
                colors.push(if gx == 0 || gx == 5 || gy == 0 || gy == 5 {
                    [0.95, 0.72, 0.35]
                } else {
                    [0.25, 0.55, 0.85]
                });
                opacities.push(0.95);
            }
        }
        let spv = make_synthetic_spv1_with_sh1(
            &means,
            &scales,
            &quats,
            &colors,
            &opacities,
            &vec![[0.0; 9]; means.len()],
            (160, 120, 140.0),
        );

        let pose = CameraPose {
            position: [0.0, 0.0, 0.0],
            target: [0.0, 0.0, 4.0],
            fov_deg: 46.0,
        };
        let size = (160, 120);

        let mut splat = SplatRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        splat.upload_spv1(&device, &queue, &spv);
        let ref_rgba = splat
            .render_offscreen_pose_rgba(&device, &queue, &pose, size)
            .expect("reference splat render");

        let mut heritage = builtin_point_cloud_presets()
            .into_iter()
            .find(|p| p.name == "Heritage Leak")
            .expect("Heritage Leak builtin");
        heritage.style.bg_rgb = bg_rgb_srgb();

        let pair = PairedSplatScenes::from_native_single(&spv, DEFAULT_SPLAT_MORPH_BUDGET)
            .expect("single native pair");
        let mut morph = SplatMorphRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        morph.upload_pair(&device, &queue, &pair);

        let rest_frame = SplatMorphFrameParams {
            progress: 0.0,
            time_s: 1.25,
            loop_duration_s: 4.0,
            endpoint_lock_override: Some(false),
            bookend_intensity: 0.0,
        };
        let rest_rgba = morph
            .render_offscreen_rgba(&device, &queue, &pose, size, &heritage, &rest_frame)
            .expect("rest render");
        let (rest_diff, rest_psnr) = max_diff_and_psnr(&ref_rgba, &rest_rgba);
        assert!(
            rest_diff <= 3 && rest_psnr > 45.0,
            "bookend_intensity=0 must match SplatRenderer: diff={rest_diff}, psnr={rest_psnr:.2}"
        );

        let leak_frame = SplatMorphFrameParams {
            bookend_intensity: 1.0,
            ..rest_frame
        };
        let leak_rgba = morph
            .render_offscreen_rgba(&device, &queue, &pose, size, &heritage, &leak_frame)
            .expect("leak render");

        let changed_pixels = rest_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(leak_rgba.as_chunks::<4>().0.iter())
            .filter(|(a, b)| {
                a[0].abs_diff(b[0]) > 15 || a[1].abs_diff(b[1]) > 15 || a[2].abs_diff(b[2]) > 15
            })
            .count();
        assert!(
            changed_pixels > 40,
            "bookend_intensity=1 must show displaced glowing embers, changed_pixels={changed_pixels}"
        );

        let mut core_lit = 0usize;
        for y in 45..75 {
            for x in 65..95 {
                let idx = (y * size.0 as usize + x) * 4;
                if leak_rgba[idx + 2] > 60 {
                    core_lit += 1;
                }
            }
        }
        assert!(
            core_lit > 100,
            "stationary core pixels must remain intact during leak, core_lit={core_lit}"
        );
    }

    #[test]
    fn test_splat_morph_srgb_target_parity_in_both_blend_modes() {
        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let spv = make_synthetic_spv1_with_sh1(
            &[[0.0, 0.0, 4.0], [-0.25, 0.15, 3.2], [0.25, -0.15, 4.8]],
            &[[0.4, 0.16, 0.06], [0.22, 0.36, 0.07], [0.35, 0.2, 0.07]],
            &[
                [1.0, 0.0, 0.0, 0.0],
                [0.9238795, 0.0, 0.0, 0.3826834],
                [0.9238795, 0.2, -0.3, 0.1],
            ],
            &[[0.85, 0.22, 0.18], [0.15, 0.72, 0.88], [0.75, 0.65, 0.2]],
            &[0.92, 0.68, 0.8],
            &[[0.08, -0.05, 0.04, 0.02, 0.07, -0.03, 0.01, -0.06, 0.05]; 3],
            (128, 96, 120.0),
        );
        let pose = CameraPose {
            position: [0.1, -0.05, 0.0],
            target: [0.0, 0.0, 4.0],
            fov_deg: 46.0,
        };
        let size = (128u32, 96u32);
        let srgb_fmt = wgpu::TextureFormat::Rgba8UnormSrgb;

        let render_readback =
            |device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture| -> Vec<u8> {
                let unpadded = size.0 * 4;
                let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                let padded = unpadded.div_ceil(align) * align;
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("srgb-parity-readback"),
                    size: u64::from(padded) * u64::from(size.1),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("srgb-parity-copy"),
                });
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(padded),
                            rows_per_image: Some(size.1),
                        },
                    },
                    wgpu::Extent3d {
                        width: size.0,
                        height: size.1,
                        depth_or_array_layers: 1,
                    },
                );
                queue.submit(Some(enc.finish()));
                let slice = staging.slice(..);
                let (tx, rx) = mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("poll");
                rx.recv().expect("recv").expect("map");
                let mapped = slice.get_mapped_range().expect("range");
                let mut out = Vec::with_capacity((unpadded * size.1) as usize);
                for row in 0..size.1 as usize {
                    let start = row * padded as usize;
                    out.extend_from_slice(&mapped[start..start + unpadded as usize]);
                }
                drop(mapped);
                staging.unmap();
                out
            };

        let make_tex = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: srgb_fmt,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };

        let bg = bg_rgb_srgb();
        let bg_lin = bg_clear_color(bg, true);
        let mut splat = SplatRenderer::new(&device, srgb_fmt);
        splat.upload_spv1(&device, &queue, &spv);
        let dir = (Vec3::from_array(pose.target) - Vec3::from_array(pose.position))
            .normalize_or(Vec3::Z)
            .to_array();
        splat.sort_sync(&device, &queue, dir, pose.position);
        splat.prepare_pose_uniforms(&queue, &pose, size, false, 0.0, [0.0; 4]);
        let ref_tex = make_tex("srgb-ref");
        let ref_view = ref_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("srgb-ref-enc"),
        });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("srgb-ref-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &ref_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(bg_lin),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            splat.draw_pass(&mut pass);
        }
        queue.submit(Some(enc.finish()));
        let ref_px = render_readback(&device, &queue, &ref_tex);

        let pair = PairedSplatScenes::from_native_single(&spv, DEFAULT_SPLAT_MORPH_BUDGET)
            .expect("single native pair");
        let mut morph = SplatMorphRenderer::new(&device, srgb_fmt);
        morph.upload_pair(&device, &queue, &pair);
        let frame = SplatMorphFrameParams {
            progress: 0.0,
            time_s: 0.5,
            loop_duration_s: 4.0,
            endpoint_lock_override: None,
            bookend_intensity: 0.0,
        };
        for blend_mode in [
            PointCloudBlendMode::SoftSolid,
            PointCloudBlendMode::AdditiveGlow,
        ] {
            let mut preset = PointCloudPreset::default();
            preset.style.blend_mode = blend_mode;
            preset.style.bg_rgb = bg;
            let got_tex = make_tex("srgb-got");
            let got_view = got_tex.create_view(&wgpu::TextureViewDescriptor::default());
            morph
                .render_to_color_view(&device, &queue, &got_view, size, &pose, &preset, &frame)
                .expect("srgb render_to_color_view");
            let got_px = render_readback(&device, &queue, &got_tex);
            let (max_diff, psnr) = max_diff_and_psnr(&ref_px, &got_px);
            assert!(
                max_diff <= 3 && psnr > 45.0,
                "sRGB mode={blend_mode:?}: max_diff={max_diff} (<=3), psnr={psnr:.2} (>45 dB)"
            );
        }
    }

    #[test]
    fn test_preview_budget_cap_helpers_and_async_sort_poll() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};

        assert_eq!(PreviewBudgetCap::default(), PreviewBudgetCap::Balanced1M);
        assert_eq!(PreviewBudgetCap::Fast500k.max_splats(), Some(500_000));
        assert_eq!(PreviewBudgetCap::Balanced1M.max_splats(), Some(1_000_000));
        assert_eq!(PreviewBudgetCap::Full.max_splats(), None);
        assert!(!PreviewBudgetCap::Fast500k.label().is_empty());
        assert!(!PreviewBudgetCap::Balanced1M.label().is_empty());
        assert!(!PreviewBudgetCap::Full.label().is_empty());
        assert_eq!(SplatMorphFrameParams::default().bookend_intensity, 1.0);

        let (device, queue) = create_headless_device().expect("headless wgpu device");
        let spv = make_synthetic_spv1_with_sh1(
            &[[-0.25, 0.0, 3.0], [0.25, 0.1, 4.5], [0.0, -0.2, 6.0]],
            &[[0.5, 0.5, 0.5]; 3],
            &[[1.0, 0.0, 0.0, 0.0]; 3],
            &[[0.9, 0.2, 0.2], [0.2, 0.9, 0.2], [0.2, 0.2, 0.9]],
            &[0.95, 0.95, 0.95],
            &[[0.0; 9]; 3],
            (64, 64, 60.0),
        );
        let pair = PairedSplatScenes::from_native_single(&spv, 1024).expect("native single pair");
        let woke = Arc::new(AtomicBool::new(false));
        let woke_cb = Arc::clone(&woke);

        let mut morph = SplatMorphRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        morph.set_wake_callback(Some(Arc::new(move || {
            woke_cb.store(true, Ordering::SeqCst);
        })));
        morph.upload_pair(&device, &queue, &pair);

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("async-sort-test-tex"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let preset = PointCloudPreset::default();
        let moved_pose = CameraPose {
            position: [1.5, -0.5, 0.2],
            target: [0.0, 0.0, 4.0],
            fov_deg: 45.0,
        };
        let frame = SplatMorphFrameParams {
            progress: 0.45,
            time_s: 0.5,
            loop_duration_s: 4.0,
            endpoint_lock_override: None,
            bookend_intensity: 1.0,
        };

        // First render schedules an async sort for the changed pose/progress.
        morph
            .render_to_color_view(
                &device,
                &queue,
                &view,
                (64, 64),
                &moved_pose,
                &preset,
                &frame,
            )
            .expect("render triggers async sort");

        // Duplicate identical request while in flight should not starve completion.
        let req = MorphSortRequest {
            generation: morph.scene_generation,
            cap_max: morph.preview_cap.max_splats(),
            morph_slots: extract_morph_slots(&preset),
            progress: frame.progress,
            view_dir: (Vec3::from_array(moved_pose.target) - Vec3::from_array(moved_pose.position))
                .normalize_or(Vec3::Z)
                .to_array(),
            camera_pos: moved_pose.position,
        };
        morph.async_sorter.request_sort(req);

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut applied = false;
        while Instant::now() < deadline {
            if morph.poll_async_sort(&queue) {
                applied = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(applied, "async morph sort must complete and upload indices");
        assert!(
            woke.load(Ordering::SeqCst),
            "wake callback must fire when async sort finishes"
        );
        assert_eq!(morph.visible_count, 3);
    }
}
