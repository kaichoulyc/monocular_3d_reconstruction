//! Full-bleed central Optical Darkroom viewport stage hosting Photo, 2D Mask/SAM 3 editor,
//! 3D Splat (`egui_wgpu::CallbackTrait`), zero-readback Hybrid 3D (`render_to_color_view`),
//! viewfinder corner ticks, optical telemetry pill, Axis Gizmo, bottom glass HUD, and drag-and-drop overlay.

use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use egui::{
    Align, Color32, ColorImage, CursorIcon, Frame as EguiFrame, Layout, PointerButton, Pos2, Rect,
    RichText, Sense, Stroke, TextureHandle, TextureOptions, Vec2,
};
use splat_core::{
    lookup_cached_mgp1, pair_point_clouds, point_cloud_cache_hash, MorphTarget, PairedPointClouds,
    PairingStrategy, PointCloudData, Spv1Scene, CANONICAL_STAGE_DEPTH_M,
};
use splat_render::{
    apply_axis_preset, clamp_dpr, clamp_pan, clamp_scene_tilt, clamp_zoom, compute_fly_to_pose,
    fit_scale, framed_to_free, free_orbit_camera_pose, free_to_framed, pan_free_camera,
    world_to_camera_matrix, wrap_angle_delta, zoom_around_point, AxisPreset, CameraMode,
    CameraPose, CameraState, FreeCameraState, HybridRenderer, IntroTransitionMode,
    OutroTransitionMode, PointCloudFrameParams, PointCloudPreset, PointCloudRenderer,
    SplatRenderer, MAX_FREE_PITCH, MAX_ZOOM, MIN_ZOOM,
};
use splat_video::{
    evaluate_bookend_weights, evaluate_transition_camera_pose, CameraMotionSampler,
    PointCloudAspectMode, PointCloudExportOptions,
};

use crate::mask_canvas::{MaskInteractionMode, MaskTool, MaskView};
use crate::state::{
    is_supported_image_path, ActiveTask, AppState, StageView, ViewTab, WorkerCommand,
    DEFAULT_POINT_CLOUD_EXTRACT_EDGE,
};
use crate::theme::{
    accent_button, glass_pill_frame, paint_viewfinder_ticks, stroke_inside, StudioPalette,
};
use crate::ui::model_setup::render_model_setup;
use crate::ui::point_cloud_panel::{
    paired_fovs, point_cloud_model_badge, reset_point_cloud_camera_to_home,
};
use crate::ui::telemetry_bar::{format_splat_count, hybrid_telemetry_parts};
use crate::worker::{point_cloud_cache_dir, resolve_autosave_source_from_scene_json, WorkerHandle};

/// Project the 6 OpenCV cardinal axis directions into camera space, sorted by ascending `z`
/// (`-Z` faces the viewer in OpenCV, so draw in reverse for painter's order).
pub fn project_axis_gizmo_axes(yaw: f32, pitch: f32) -> [(AxisPreset, [f32; 3]); 6] {
    let cols = world_to_camera_matrix(yaw, pitch).to_cols_array_2d();
    let mut axes = [
        (AxisPreset::Right, [1.0_f32, 0.0, 0.0]),
        (AxisPreset::Left, [-1.0, 0.0, 0.0]),
        (AxisPreset::Bottom, [0.0, 1.0, 0.0]),
        (AxisPreset::Top, [0.0, -1.0, 0.0]),
        (AxisPreset::Front, [0.0, 0.0, -1.0]),
        (AxisPreset::Back, [0.0, 0.0, 1.0]),
    ];
    for (_, dir) in &mut axes {
        let [x, y, z] = *dir;
        *dir = [
            cols[0][0] * x + cols[1][0] * y + cols[2][0] * z,
            cols[0][1] * x + cols[1][1] * y + cols[2][1] * z,
            cols[0][2] * x + cols[1][2] * y + cols[2][2] * z,
        ];
    }
    axes.sort_by(|a, b| a.1[2].total_cmp(&b.1[2]));
    axes
}

fn project_cv_point(
    p: [f32; 3],
    cam_rot: [[f32; 3]; 3],
    cam_pos: [f32; 3],
    focal_px: f32,
    draw_rect: Rect,
) -> Option<Pos2> {
    if !focal_px.is_finite() || focal_px <= 0.0 {
        return None;
    }
    let dx = p[0] - cam_pos[0];
    let dy = p[1] - cam_pos[1];
    let dz = p[2] - cam_pos[2];
    let cx = cam_rot[0][0] * dx + cam_rot[1][0] * dy + cam_rot[2][0] * dz;
    let cy = cam_rot[0][1] * dx + cam_rot[1][1] * dy + cam_rot[2][1] * dz;
    let cz = cam_rot[0][2] * dx + cam_rot[1][2] * dy + cam_rot[2][2] * dz;
    if !cx.is_finite() || !cy.is_finite() || !cz.is_finite() || cz <= 0.05 {
        return None;
    }
    let inv_z = 1.0 / cz;
    let center = draw_rect.center();
    Some(Pos2::new(
        center.x + cx * inv_z * focal_px,
        center.y + cy * inv_z * focal_px,
    ))
}

/// Project OpenCV world-space points (`+X` right, `+Y` down, `+Z` forward) onto `draw_rect`,
/// skipping points behind the camera (`z <= 0.05`).
///
/// `cam_rot` is the column-major world-to-camera matrix (`Mat3::to_cols_array_2d()`).
pub fn project_splat_path_overlay(
    points_cv: &[[f32; 3]],
    cam_rot: [[f32; 3]; 3],
    cam_pos: [f32; 3],
    focal_px: f32,
    draw_rect: egui::Rect,
) -> Vec<egui::Pos2> {
    points_cv
        .iter()
        .filter_map(|&p| project_cv_point(p, cam_rot, cam_pos, focal_px, draw_rect))
        .collect()
}

fn render_splat_path_overlay(
    painter: &egui::Painter,
    pal: &StudioPalette,
    state: &AppState,
    focus_center: [f32; 3],
    scene_dims: (u32, u32, f32),
    draw_rect: Rect,
) {
    let motion = &state.hybrid_ui.effects.camera_motion;
    if !state.show_path_overlay || motion.mode != "custom_path" || motion.keyframes.len() < 2 {
        return;
    }
    let (sw, sh, focal) = scene_dims;
    let fit = fit_scale(
        sw,
        sh,
        draw_rect.width().max(1.0) as u32,
        draw_rect.height().max(1.0) as u32,
    );
    let (rot, cam_pos, focal_px, proj_rect) = match state.camera_mode {
        CameraMode::Framed => {
            let (r, pos, _) = splat_render::framed_camera_pose(
                focus_center,
                state.camera.yaw,
                state.camera.pitch,
            );
            let f_px = focal.max(1.0) * fit * state.camera.zoom;
            let shifted = draw_rect.translate(Vec2::new(
                state.camera.pan[0] * draw_rect.width(),
                state.camera.pan[1] * draw_rect.height(),
            ));
            (r, pos, f_px, shifted)
        }
        CameraMode::Free3D => {
            let (r, pos, _) = free_orbit_camera_pose(&state.free_camera);
            let base_half_tan = (0.5 * sh.max(1) as f32) / focal.max(1.0);
            let free_half_tan = (0.5 * state.free_camera.fov_deg.clamp(5.0, 140.0).to_radians())
                .tan()
                .max(1e-4);
            let f_px = focal.max(1.0) * fit * (base_half_tan / free_half_tan);
            (r, pos, f_px, draw_rect)
        }
    };
    let cam_rot = rot.to_cols_array_2d();
    let home_cv = crate::ui::video_panel::home_camera_pose_cv(state, false);
    let home_gltf = CameraPose {
        position: splat_render::cv_to_gltf_pos(home_cv.position),
        target: splat_render::cv_to_gltf_pos(home_cv.target),
        fov_deg: home_cv.fov_deg,
    };
    let clipped = painter.with_clip_rect(draw_rect);
    let line_stroke = Stroke::new(2.0, pal.accent.gamma_multiply(0.9));
    let samples_gltf = splat_video::sample_camera_path_positions(motion, &home_gltf, 64);
    let mut run = Vec::with_capacity(samples_gltf.len());
    for pt_gltf in samples_gltf {
        let pt_cv = splat_render::gltf_to_cv_pos(pt_gltf);
        if let Some(pos) = project_cv_point(pt_cv, cam_rot, cam_pos, focal_px, proj_rect) {
            run.push(pos);
        } else if run.len() >= 2 {
            clipped.add(egui::Shape::line(std::mem::take(&mut run), line_stroke));
        } else {
            run.clear();
        }
    }
    if run.len() >= 2 {
        clipped.add(egui::Shape::line(run, line_stroke));
    }

    for (idx, kf) in motion.keyframes.iter().enumerate() {
        let kf_cv = splat_render::gltf_to_cv_pos(kf.position);
        if let Some(pos) = project_cv_point(kf_cv, cam_rot, cam_pos, focal_px, proj_rect) {
            clipped.circle_filled(pos, 7.5, pal.panel.gamma_multiply(0.92));
            clipped.circle_stroke(pos, 7.5, Stroke::new(1.5, pal.accent));
            clipped.text(
                pos,
                egui::Align2::CENTER_CENTER,
                format!("{}", idx + 1),
                egui::FontId::monospace(8.5),
                pal.text,
            );
        }
    }
}

/// Contain-fit a `(scene_w, scene_h)` frame centered inside `viewport`.
pub fn framed_photo_rect(viewport: Rect, scene_w: u32, scene_h: u32) -> Rect {
    let sw = scene_w.max(1) as f32;
    let sh = scene_h.max(1) as f32;
    let vw = viewport.width().max(1.0);
    let vh = viewport.height().max(1.0);
    let scale = (vw / sw).min(vh / sh);
    Rect::from_center_size(viewport.center(), Vec2::new(sw * scale, sh * scale))
}

/// Compute the photo compare overlay rect aligned to the active viewport projection.
pub fn compare_overlay_rect(
    viewport: Rect,
    photo_w: u32,
    photo_h: u32,
    mode: CameraMode,
    cam: &CameraState,
    is_hybrid: bool,
) -> Rect {
    if is_hybrid {
        let vh = viewport.height().max(1.0);
        let aspect = photo_w.max(1) as f32 / photo_h.max(1) as f32;
        return Rect::from_center_size(viewport.center(), Vec2::new(vh * aspect, vh));
    }
    let base = framed_photo_rect(viewport, photo_w, photo_h);
    if mode == CameraMode::Framed {
        let zoom = clamp_zoom(cam.zoom);
        let center =
            base.center() + Vec2::new(cam.pan[0] * base.width(), cam.pan[1] * base.height());
        return Rect::from_center_size(center, base.size() * zoom);
    }
    base
}

pub struct SplatGpuResource {
    pub renderer: SplatRenderer,
    pub uploaded_scene_id: Option<u64>,
    pub sort_wake_cb: Option<Arc<dyn Fn() + Send + Sync>>,
}

struct SplatViewportCallback {
    rect: Rect,
    camera_mode: CameraMode,
    camera: CameraState,
    free_camera: FreeCameraState,
    spv1: Option<Arc<Spv1Scene>>,
    scene_id: u64,
    target_format: wgpu::TextureFormat,
    clear_color: wgpu::Color,
    sort_wake_cb: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl egui_wgpu::CallbackTrait for SplatViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if callback_resources.get::<SplatGpuResource>().is_none() {
            callback_resources.insert(SplatGpuResource {
                renderer: SplatRenderer::new(device, self.target_format),
                uploaded_scene_id: None,
                sort_wake_cb: None,
            });
        }
        if let Some(resource) = callback_resources.get_mut::<SplatGpuResource>() {
            if let Some(cb) = &self.sort_wake_cb {
                let needs_set = resource
                    .sort_wake_cb
                    .as_ref()
                    .is_none_or(|cur| !Arc::ptr_eq(cur, cb));
                if needs_set {
                    resource
                        .renderer
                        .set_sort_wake_callback(Some(Arc::clone(cb)));
                    resource.sort_wake_cb = Some(Arc::clone(cb));
                }
            }
            resource.renderer.set_clear_color(self.clear_color);
            if let Some(spv) = &self.spv1 {
                if resource.uploaded_scene_id != Some(self.scene_id) {
                    resource.renderer.upload_spv1(device, queue, spv);
                    resource.uploaded_scene_id = Some(self.scene_id);
                }
                let info = egui::epaint::PaintCallbackInfo {
                    viewport: self.rect,
                    clip_rect: self.rect,
                    pixels_per_point: screen_descriptor.pixels_per_point,
                    screen_size_px: screen_descriptor.size_in_pixels,
                };
                let vp = info.viewport_in_pixels();
                let dpr = clamp_dpr(screen_descriptor.pixels_per_point);
                let size = (vp.width_px.max(1) as u32, vp.height_px.max(1) as u32);
                match self.camera_mode {
                    CameraMode::Framed => {
                        let focus_center = spv
                            .focus_center
                            .filter(|c| c.iter().all(|v| v.is_finite()))
                            .unwrap_or([0.0, 0.0, spv.center_depth.max(0.05)]);
                        let orbit_distance = spv
                            .orbit_distance
                            .filter(|d| d.is_finite() && *d > 0.05)
                            .unwrap_or(spv.center_depth.max(1.0));
                        let (_, pos, dir) = splat_render::framed_camera_pose(
                            focus_center,
                            self.camera.yaw,
                            self.camera.pitch,
                        );
                        resource.renderer.update_sort_async(
                            device,
                            queue,
                            dir,
                            pos,
                            orbit_distance,
                        );
                        resource
                            .renderer
                            .prepare_uniforms(queue, &self.camera, size, dpr);
                    }
                    CameraMode::Free3D => {
                        let (_, pos, dir) = free_orbit_camera_pose(&self.free_camera);
                        resource.renderer.update_sort_async(
                            device,
                            queue,
                            dir,
                            pos,
                            self.free_camera.distance.max(1.0),
                        );
                        resource.renderer.prepare_free_uniforms(
                            queue,
                            &self.free_camera,
                            size,
                            dpr,
                        );
                    }
                }
            }
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::epaint::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(resource) = callback_resources.get::<SplatGpuResource>() {
            resource.renderer.draw_pass(render_pass);
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum ViewportDrag {
    Tilt {
        origin_pos: Pos2,
        start_yaw: f32,
        start_pitch: f32,
    },
    OrbitFree {
        origin_pos: Pos2,
        start_yaw: f32,
        start_pitch: f32,
    },
    PanFramed {
        origin_pos: Pos2,
        start_pan: [f32; 2],
    },
    PanFree {
        origin_pos: Pos2,
        start_target: [f32; 3],
    },
}

/// Zero-readback `egui-wgpu` wrapper hosting a [`PointCloudRenderer`] and native texture.
pub struct PointCloudGpuResource {
    pub renderer: PointCloudRenderer,
    pub uploaded_pair_revision: u64,
    pub tex_id: Option<egui::TextureId>,
    pub tex_size: (u32, u32),
    pub color_tex: Option<wgpu::Texture>,
    pub color_view: Option<wgpu::TextureView>,
}

impl PointCloudGpuResource {
    /// Construct a new resource targeting `target_format`.
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        Self {
            renderer: PointCloudRenderer::new(device, target_format),
            uploaded_pair_revision: u64::MAX,
            tex_id: None,
            tex_size: (0, 0),
            color_tex: None,
            color_view: None,
        }
    }

    fn ensure_color_target(
        &mut self,
        rs: &egui_wgpu::RenderState,
        size: (u32, u32),
    ) -> egui::TextureId {
        let needs_recreate =
            self.tex_size != size || self.color_view.is_none() || self.tex_id.is_none();
        if needs_recreate {
            let tex = rs.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("point-cloud-ui-color"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: rs.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let id = match self.tex_id {
                Some(existing) => {
                    rs.renderer.write().update_egui_texture_from_wgpu_texture(
                        &rs.device,
                        &view,
                        wgpu::FilterMode::Linear,
                        existing,
                    );
                    existing
                }
                None => rs.renderer.write().register_native_texture(
                    &rs.device,
                    &view,
                    wgpu::FilterMode::Linear,
                ),
            };
            self.color_tex = Some(tex);
            self.color_view = Some(view);
            self.tex_id = Some(id);
            self.tex_size = size;
        }
        self.tex_id.expect("point-cloud egui texture registered")
    }

    /// Render the currently uploaded point cloud into the native texture and return its `TextureId`.
    pub fn render_to_texture_id(
        &mut self,
        rs: &egui_wgpu::RenderState,
        size: (u32, u32),
        pose: &CameraPose,
        preset: &PointCloudPreset,
        frame: &PointCloudFrameParams,
    ) -> Result<egui::TextureId, splat_render::RenderError> {
        let tex_id = self.ensure_color_target(rs, size);
        let view = self
            .color_view
            .as_ref()
            .expect("point-cloud color view initialized");
        self.renderer
            .render_to_color_view(&rs.device, &rs.queue, view, size, pose, preset, frame)?;
        Ok(tex_id)
    }
}

/// Persistent GPU + texture state owned by `SplatStudioApp` for the viewport stage.
pub struct ViewportResources {
    pub target_format: wgpu::TextureFormat,
    pub preview_texture: Option<TextureHandle>,
    pub preview_tex_revision: u64,
    pub mask_texture: Option<TextureHandle>,
    pub mask_tex_revision: u64,
    pub drag: Option<ViewportDrag>,
    pub hybrid: Option<HybridRenderer>,
    pub hybrid_tex_id: Option<egui::TextureId>,
    pub hybrid_tex_size: (u32, u32),
    pub point_cloud_gpu: Option<PointCloudGpuResource>,
    pub hybrid_bookend_gpu: Option<PointCloudGpuResource>,
    hybrid_bookend_probe_path: Option<PathBuf>,
    hybrid_bookend_disk_cloud: Option<Arc<PointCloudData>>,
    hybrid_bookend_pair_key: Option<(PathBuf, PairingStrategy, usize, Option<u32>)>,
    hybrid_bookend_pair: Option<Arc<PairedPointClouds>>,
    hybrid_bookend_was_exporting: bool,
    hybrid_bookend_was_previewing: bool,
    pub fly_anim: Option<(FreeCameraState, f64)>,
    pub egui_ctx: Option<egui::Context>,
    pub sort_wake_cb: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl ViewportResources {
    pub fn new(target_format: wgpu::TextureFormat) -> Self {
        Self {
            target_format,
            preview_texture: None,
            preview_tex_revision: 0,
            mask_texture: None,
            mask_tex_revision: 0,
            drag: None,
            hybrid: None,
            hybrid_tex_id: None,
            hybrid_tex_size: (0, 0),
            point_cloud_gpu: None,
            hybrid_bookend_gpu: None,
            hybrid_bookend_probe_path: None,
            hybrid_bookend_disk_cloud: None,
            hybrid_bookend_pair_key: None,
            hybrid_bookend_pair: None,
            hybrid_bookend_was_exporting: false,
            hybrid_bookend_was_previewing: false,
            fly_anim: None,
            egui_ctx: None,
            sort_wake_cb: None,
        }
    }

    pub(crate) fn refresh_hybrid_bookend_probe(&mut self, is_exporting: bool, is_previewing: bool) {
        let export_just_finished = self.hybrid_bookend_was_exporting && !is_exporting;
        self.hybrid_bookend_was_exporting = is_exporting;
        let preview_just_started = is_previewing && !self.hybrid_bookend_was_previewing;
        self.hybrid_bookend_was_previewing = is_previewing;
        if (export_just_finished || preview_just_started)
            && self
                .hybrid_bookend_disk_cloud
                .as_ref()
                .is_none_or(|c| c.model_tag != 3)
        {
            self.hybrid_bookend_probe_path = None;
        }
    }

    fn resolve_hybrid_bookend_pair(
        &mut self,
        data_dir: &Path,
        state: &AppState,
        preset: &PointCloudPreset,
    ) -> Option<Arc<PairedPointClouds>> {
        let photo_path = resolve_hybrid_bookend_source_path(state)?;
        let slot_a_match = state.point_cloud_ui.slot_a.source_path.as_deref()
            == Some(photo_path.as_path())
            && state.point_cloud_ui.slot_a.cloud.is_some();
        let (cloud, model_tag) = if slot_a_match {
            let c = state.point_cloud_ui.slot_a.cloud.as_ref()?;
            (Arc::clone(c), state.point_cloud_ui.slot_a.model_tag)
        } else {
            if self.hybrid_bookend_probe_path.as_deref() != Some(photo_path.as_path()) {
                self.hybrid_bookend_probe_path = Some(photo_path.clone());
                self.hybrid_bookend_disk_cloud = std::fs::read(&photo_path)
                    .ok()
                    .and_then(|bytes| {
                        let hash16 = point_cloud_cache_hash(&bytes);
                        let cache_dir = point_cloud_cache_dir(data_dir);
                        lookup_cached_mgp1(&cache_dir, &hash16, DEFAULT_POINT_CLOUD_EXTRACT_EDGE)
                    })
                    .map(Arc::new);
                self.hybrid_bookend_pair_key = None;
                self.hybrid_bookend_pair = None;
            }
            let c = self.hybrid_bookend_disk_cloud.as_ref()?;
            (Arc::clone(c), Some(c.model_tag))
        };

        let key = (
            photo_path.clone(),
            preset.pairing,
            preset.point_budget,
            model_tag,
        );
        if self.hybrid_bookend_pair_key.as_ref() != Some(&key) {
            let norm = if (cloud.center_depth_m - CANONICAL_STAGE_DEPTH_M).abs() <= 1e-4 {
                (*cloud).clone()
            } else {
                splat_core::normalize_point_cloud(&cloud).ok()?
            };
            let paired = pair_point_clouds(
                &norm,
                &MorphTarget::Cloud(norm.clone()),
                preset.pairing,
                preset.point_budget,
            )
            .ok()?;
            self.hybrid_bookend_pair = Some(Arc::new(paired));
            self.hybrid_bookend_pair_key = Some(key);
            if let Some(gpu) = &mut self.hybrid_bookend_gpu {
                gpu.uploaded_pair_revision = u64::MAX;
            }
        }
        self.hybrid_bookend_pair.as_ref().map(Arc::clone)
    }

    pub fn set_egui_ctx(&mut self, ctx: &egui::Context) {
        if self.egui_ctx.is_none() {
            self.egui_ctx = Some(ctx.clone());
            let wake_ctx = ctx.clone();
            let cb: Arc<dyn Fn() + Send + Sync> = Arc::new(move || wake_ctx.request_repaint());
            self.sort_wake_cb = Some(Arc::clone(&cb));
            if let Some(hyb) = &mut self.hybrid {
                hyb.set_sort_wake_callback(Some(cb));
            }
        }
    }

    fn sort_wake_callback(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        self.sort_wake_cb.as_ref().map(Arc::clone)
    }

    pub fn sync_preview_texture(&mut self, ctx: &egui::Context, state: &AppState) {
        if state.preview_revision == self.preview_tex_revision && self.preview_texture.is_some() {
            return;
        }
        let Some(rgb) = &state.preview_photo else {
            self.preview_texture = None;
            self.preview_tex_revision = state.preview_revision;
            return;
        };
        let img = crate::ui::build_rgb_color_image(rgb);
        if let Some(tex) = &mut self.preview_texture {
            tex.set(img, TextureOptions::LINEAR);
        } else {
            self.preview_texture =
                Some(ctx.load_texture("photo_preview_tex", img, TextureOptions::LINEAR));
        }
        self.preview_tex_revision = state.preview_revision;
    }

    pub fn sync_mask_texture(&mut self, ctx: &egui::Context, state: &mut AppState) {
        let Some(editor) = state.mask_editor.as_mut() else {
            self.mask_texture = None;
            self.mask_tex_revision = 0;
            return;
        };
        if editor.preview_revision() == self.mask_tex_revision && self.mask_texture.is_some() {
            return;
        }
        let (pw, ph) = editor.preview_dims();
        let rgba = editor.render_preview_rgba();
        let img = ColorImage::from_rgba_unmultiplied([pw as usize, ph as usize], rgba);
        if let Some(tex) = &mut self.mask_texture {
            tex.set(img, TextureOptions::LINEAR);
        } else {
            self.mask_texture =
                Some(ctx.load_texture("mask_preview_tex", img, TextureOptions::LINEAR));
        }
        self.mask_tex_revision = editor.preview_revision();
    }

    pub fn fly_to_item(&mut self, state: &AppState, item_id: &str) {
        let Some(hyb) = &self.hybrid else {
            return;
        };
        let Some(item) = hyb.items.iter().find(|i| i.id == item_id) else {
            return;
        };
        let (_, cur_pos, _) = free_orbit_camera_pose(&state.free_camera);
        let (bounds_min, bounds_max) = hyb.item_world_bounds(item);
        let pose = compute_fly_to_pose(bounds_min, bounds_max, cur_pos, state.free_camera.fov_deg);
        let dx = pose.target[0] - pose.position[0];
        let dy = pose.target[1] - pose.position[1];
        let dz = pose.target[2] - pose.position[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.2);
        let target_state = FreeCameraState {
            target: pose.target,
            distance: dist,
            yaw: dx.atan2(dz),
            pitch: (dy / dist).clamp(-0.98, 0.98).asin(),
            fov_deg: pose.fov_deg,
        };
        self.fly_anim = Some((target_state, 0.0));
    }

    pub fn sync_hybrid_from_state(
        &mut self,
        wgpu_rs: Option<&egui_wgpu::RenderState>,
        pal: &StudioPalette,
        state: &mut AppState,
    ) {
        let Some(rs) = wgpu_rs else {
            return;
        };
        if state.hybrid_ui.needs_reload {
            if let Some(path) = state.hybrid_ui.scene_json_path.clone() {
                let mut hyb = HybridRenderer::new(&rs.device, rs.target_format);
                hyb.set_sort_wake_callback(self.sort_wake_callback());
                if hyb.load_scene_json(&rs.device, &rs.queue, &path).is_ok() {
                    let prev_scene_dir = self
                        .hybrid
                        .as_ref()
                        .and_then(|cur| cur.scene_dir.as_deref());
                    apply_hybrid_scene_reload_reset(
                        &mut state.hybrid_ui,
                        prev_scene_dir,
                        hyb.scene_dir.as_deref(),
                    );
                    state.hybrid_ui.items = hyb.items.clone();
                    state.hybrid_ui.effects = hyb.effects.clone();
                    state.hybrid_ui.effects_dirty = false;
                    state.hybrid_ui.street_has_backup = hyb.street_has_backup;
                    state.hybrid_ui.has_fused_ply = hyb.fused_ply_rel.is_some();
                    if !state.hybrid_ui.has_fused_ply
                        && state.hybrid_ui.view_mode == splat_render::HybridViewMode::Fused
                    {
                        state.hybrid_ui.view_mode = splat_render::HybridViewMode::Hybrid;
                    }
                    state.hybrid_ui.home_fov_deg = hyb.default_fov_deg;
                    state.hybrid_ui.home_pivot_depth_m = hyb.pivot_depth_m;
                    state.free_camera = hyb.home_free_camera();
                    self.hybrid = Some(hyb);
                    self.hybrid_tex_size = (0, 0);
                } else {
                    state.error_banner = Some("Failed to load hybrid/scene.json.".to_string());
                }
            }
            state.hybrid_ui.needs_reload = false;
        }
        if let Some(hyb) = &mut self.hybrid {
            hyb.view_mode = state.hybrid_ui.view_mode;
            hyb.shading = state.hybrid_ui.shading;
            hyb.wireframe = state.hybrid_ui.wireframe;
            hyb.brightness = state.hybrid_ui.brightness;
            hyb.accent_rgb = pal.accent_rgb_f32();
            hyb.clear_color = pal.wgpu_clear_color(rs.target_format.is_srgb());
            hyb.selected_id = state.hybrid_ui.selected_id.clone();
            hyb.selected_light_id = state.hybrid_ui.selected_light_id.clone();
            hyb.hovered_id = state.hybrid_ui.hovered_id.clone();
            hyb.effects = state.hybrid_ui.effects.clone();
            hyb.flow_map_rev = state.hybrid_ui.flow_map_rev;
            let mut need_splat_load = Vec::new();
            for st_item in &state.hybrid_ui.items {
                if let Some(h_item) = hyb.items.iter_mut().find(|i| i.id == st_item.id) {
                    h_item.display = st_item.display;
                    h_item.length_factor = st_item.length_factor;
                    if h_item.display == splat_render::ObjectDisplayMode::Splat && h_item.has_splat
                    {
                        need_splat_load.push(h_item.id.clone());
                    }
                }
            }
            for id in need_splat_load {
                hyb.ensure_object_splat_loaded(&rs.device, &rs.queue, &id);
            }
            if state.hybrid_ui.view_mode == splat_render::HybridViewMode::Fused {
                hyb.ensure_fused_loaded(&rs.device, &rs.queue);
            }
        }
    }
}

/// User actions requested from the central viewport stage.
#[derive(Debug, Default)]
pub struct ViewportStageActions {
    pub open_photo_req: bool,
    pub open_pc_photo_a_req: bool,
    pub load_sample_req: bool,
}

/// Render the central viewport stage.
pub fn render_viewport_stage(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
    res: &mut ViewportResources,
    wgpu_rs: Option<&egui_wgpu::RenderState>,
) -> ViewportStageActions {
    let mut actions = ViewportStageActions::default();
    res.set_egui_ctx(ui.ctx());
    // Advance smooth fly-to animation if active.
    if let Some((goal, _)) = res.fly_anim {
        let dt = ui.input(|i| i.stable_dt);
        if step_fly_anim(&mut state.free_camera, goal, dt) {
            ui.ctx().request_repaint();
        } else {
            res.fly_anim = None;
        }
    }

    egui::CentralPanel::default()
        .frame(EguiFrame::new().fill(pal.bg))
        .show(ui, |ui| {
            let stage_rect = ui.max_rect();
            if state.stage == StageView::ModelSetup {
                ui.add_space(20.0);
                render_model_setup(ui, pal, state, worker);
                return;
            }

            // Corner viewfinder ticks
            paint_viewfinder_ticks(ui.painter(), stage_rect, pal.tick);

            match state.view_tab {
                ViewTab::Photo => {
                    render_photo_stage(
                        ui,
                        pal,
                        state,
                        res,
                        &mut actions.open_photo_req,
                        &mut actions.load_sample_req,
                    );
                }
                ViewTab::Mask => {
                    render_mask_stage(ui, pal, state, worker, res);
                }
                ViewTab::Scene => {
                    render_splat_stage(ui, pal, state, res);
                }
                ViewTab::Hybrid => {
                    render_hybrid_stage(ui, pal, state, worker, res, wgpu_rs);
                }
                ViewTab::PointCloud => {
                    render_point_cloud_stage(
                        ui,
                        pal,
                        state,
                        res,
                        wgpu_rs,
                        &mut actions.open_pc_photo_a_req,
                    );
                }
            }

            // Top-left frosted optical telemetry pill
            render_telemetry_pill(ui, pal, stage_rect, state, res);

            // Top-right 3D Axis Gizmo for Free 3D / Hybrid
            if state.view_tab == ViewTab::Hybrid
                || (state.view_tab == ViewTab::Scene && state.camera_mode == CameraMode::Free3D)
            {
                render_axis_gizmo_3d(ui, pal, stage_rect, state, res);
            }

            // Bottom floating glass HUD pill
            if state.has_photo()
                || state.has_scene()
                || state.has_hybrid()
                || state.view_tab == ViewTab::PointCloud
            {
                render_bottom_hud(ui, pal, stage_rect, state, worker, res);
            }

            // Accented drag-and-drop overlay
            let hovering_files = !ui.ctx().input(|i| i.raw.hovered_files.is_empty());
            if hovering_files {
                let inner = stage_rect.shrink(16.0);
                ui.painter().rect_filled(inner, 10.0, pal.accent_soft);
                stroke_inside(ui.painter(), inner, 10.0, Stroke::new(2.0, pal.accent));
                let drop_hint = if state.view_tab == ViewTab::PointCloud {
                    "Drop Photo for Slot A (or Slot B if A is filled)"
                } else {
                    "Drop Photo or .ply / .splat / .spv1 to Open"
                };
                ui.painter().text(
                    inner.center(),
                    egui::Align2::CENTER_CENTER,
                    drop_hint,
                    egui::FontId::proportional(18.0),
                    pal.text,
                );
            }
        });
    actions
}

fn render_photo_stage(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    res: &mut ViewportResources,
    open_photo_req: &mut bool,
    load_sample_req: &mut bool,
) {
    res.sync_preview_texture(ui.ctx(), state);
    if let Some(tex) = &res.preview_texture {
        let avail = ui.available_rect_before_wrap().shrink(24.0);
        let size = tex.resolution_vec2();
        let fit = fit_scale(
            size.x as u32,
            size.y as u32,
            avail.width().max(1.0) as u32,
            avail.height().max(1.0) as u32,
        );
        let draw_size = size * fit;
        let draw_rect = Rect::from_center_size(avail.center(), draw_size);
        ui.painter().image(
            tex.id(),
            draw_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
        stroke_inside(
            ui.painter(),
            draw_rect,
            2.0,
            Stroke::new(1.0, pal.border_strong),
        );
        return;
    }

    // Empty-state optical dropzone
    let avail = ui.available_rect_before_wrap();
    let card_size = Vec2::new(420.0, 210.0);
    let card_rect = Rect::from_center_size(avail.center(), card_size);
    ui.painter().rect_filled(card_rect, 12.0, pal.panel);
    stroke_inside(
        ui.painter(),
        card_rect,
        12.0,
        Stroke::new(1.0, pal.border_strong),
    );

    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(card_rect.shrink(24.0)));
    child.vertical_centered(|ui| {
        ui.add_space(14.0);
        ui.label(
            RichText::new("Optical Darkroom")
                .size(20.0)
                .strong()
                .color(pal.text),
        );
        ui.add_space(6.0);
        ui.label(
            RichText::new("Drop a photo, or import a .ply / .splat / .spv1 file.")
                .size(12.0)
                .color(pal.muted),
        );
        ui.add_space(18.0);
        ui.horizontal(|ui| {
            ui.add_space(44.0);
            if crate::theme::accent_button(ui, pal, "Open Photo", true, false).clicked() {
                *open_photo_req = true;
            }
            ui.add_space(8.0);
            if ui.button("Try Sample").clicked() {
                *load_sample_req = true;
            }
        });
        ui.add_space(12.0);
        ui.label(
            RichText::new("Standalone Rust · Zero Python/CUDA required")
                .size(10.0)
                .color(pal.muted),
        );
    });
}

fn render_mask_stage(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
    res: &mut ViewportResources,
) {
    res.sync_mask_texture(ui.ctx(), state);
    let Some(tex) = &res.mask_texture else {
        return;
    };
    let avail = ui.available_rect_before_wrap().shrink(20.0);
    let tex_size = tex.resolution_vec2();
    let fit = fit_scale(
        tex_size.x as u32,
        tex_size.y as u32,
        avail.width().max(1.0) as u32,
        avail.height().max(1.0) as u32,
    );
    let draw_rect = Rect::from_center_size(avail.center(), tex_size * fit);
    let resp = ui.allocate_rect(draw_rect, Sense::click_and_drag());
    ui.painter().image(
        tex.id(),
        draw_rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
    stroke_inside(
        ui.painter(),
        draw_rect,
        2.0,
        Stroke::new(1.0, pal.border_strong),
    );

    let Some(editor) = state.mask_editor.as_mut() else {
        return;
    };
    let img_w = editor.width().max(1) as f32;
    let img_h = editor.height().max(1) as f32;
    let to_img = |p: Pos2| -> (f32, f32) {
        let u = ((p.x - draw_rect.left()) / draw_rect.width().max(1.0)).clamp(0.0, 1.0);
        let v = ((p.y - draw_rect.top()) / draw_rect.height().max(1.0)).clamp(0.0, 1.0);
        (u * img_w, v * img_h)
    };
    let to_screen = |x: f32, y: f32| -> Pos2 {
        Pos2::new(
            draw_rect.left() + (x / img_w) * draw_rect.width(),
            draw_rect.top() + (y / img_h) * draw_rect.height(),
        )
    };

    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
    }

    let mut stroke_ended = false;
    if editor.interaction_mode() == MaskInteractionMode::Brush {
        if resp.drag_started_by(PointerButton::Primary) {
            if let Some(p) = resp.interact_pointer_pos() {
                let (x, y) = to_img(p);
                editor.begin_stroke(x, y);
            }
        } else if resp.dragged_by(PointerButton::Primary) {
            if let Some(p) = resp.interact_pointer_pos() {
                let (x, y) = to_img(p);
                editor.stroke_to(x, y);
            }
        } else if resp.drag_stopped() {
            editor.end_stroke();
            stroke_ended = true;
        } else if resp.clicked_by(PointerButton::Primary) {
            if let Some(p) = resp.interact_pointer_pos() {
                let (x, y) = to_img(p);
                editor.apply_stroke_segment((x, y), (x, y));
                stroke_ended = true;
            }
        }
        if let Some(p) = resp.hover_pos() {
            let r_px = (editor.brush_size() * 0.5) * (draw_rect.width() / img_w);
            let col = match editor.tool() {
                MaskTool::Add => pal.accent,
                MaskTool::Erase => pal.signal_err,
            };
            ui.painter()
                .circle_stroke(p, r_px.max(2.0), Stroke::new(1.5, col));
        }
    } else {
        // SAM 3 point-click prompting (left-click pin/toggle-remove, right-click trim).
        let hit_radius_img = 10.0 * (img_w / draw_rect.width().max(1.0));
        let mut pins_changed = false;
        if resp.clicked_by(PointerButton::Primary) {
            if let Some(p) = resp.interact_pointer_pos() {
                let (x, y) = to_img(p);
                if let Some(idx) = editor.find_sam_point_near(x, y, hit_radius_img) {
                    pins_changed = editor.remove_sam_point(idx);
                } else {
                    editor.add_sam_point(x, y, editor.sam_click_label());
                    pins_changed = true;
                }
            }
        }
        if resp.clicked_by(PointerButton::Secondary) {
            if let Some(p) = resp.interact_pointer_pos() {
                let (x, y) = to_img(p);
                editor.add_sam_point(x, y, 0);
                pins_changed = true;
            }
        }
        if pins_changed {
            if editor.sam_points().is_empty() {
                editor.clear_sam();
            } else if let Some(job_id) = state.bridge_job_id.clone() {
                let points: Vec<(f32, f32, i32)> = editor
                    .sam_points()
                    .iter()
                    .map(|sp| (sp.x, sp.y, sp.label))
                    .collect();
                state.sam_busy = true;
                worker.send(WorkerCommand::BridgeSamPoints {
                    url: state.bridge_url.clone(),
                    job_id,
                    points,
                });
            }
        }
        for sp in editor.sam_points() {
            let c = to_screen(sp.x, sp.y);
            let (col, glyph) = if sp.label == 1 {
                (pal.signal_ok, "+")
            } else {
                (pal.signal_err, "−")
            };
            ui.painter().circle_filled(c, 7.0, col);
            ui.painter()
                .circle_stroke(c, 7.0, Stroke::new(1.5, Color32::WHITE));
            ui.painter().text(
                c,
                egui::Align2::CENTER_CENTER,
                glyph,
                egui::FontId::proportional(11.0),
                Color32::WHITE,
            );
        }
    }
    if stroke_ended {
        state.update_no_subject_from_editor();
    }
}

pub(crate) fn apply_hybrid_scene_reload_reset(
    hybrid_ui: &mut crate::state::HybridUiState,
    prev_scene_dir: Option<&Path>,
    next_scene_dir: Option<&Path>,
) {
    if prev_scene_dir != next_scene_dir {
        hybrid_ui.class_filter = "all".into();
        hybrid_ui.selected_id = None;
        hybrid_ui.selected_light_id = None;
        hybrid_ui.placing_light = false;
        hybrid_ui.hovered_id = None;
        hybrid_ui.effects_dirty = false;
    }
}

pub(crate) fn step_fly_anim(fc: &mut FreeCameraState, goal: FreeCameraState, dt: f32) -> bool {
    let dt = dt.clamp(0.001, 0.1);
    let alpha = (dt * 7.5).clamp(0.0, 1.0);
    for k in 0..3 {
        fc.target[k] += (goal.target[k] - fc.target[k]) * alpha;
    }
    fc.distance += (goal.distance - fc.distance) * alpha;
    let yaw_delta = wrap_angle_delta(fc.yaw, goal.yaw);
    fc.yaw += yaw_delta * alpha;
    fc.pitch += (goal.pitch - fc.pitch) * alpha;
    fc.fov_deg += (goal.fov_deg - fc.fov_deg) * alpha;
    let target_err = ((goal.target[0] - fc.target[0]).powi(2)
        + (goal.target[1] - fc.target[1]).powi(2)
        + (goal.target[2] - fc.target[2]).powi(2))
    .sqrt();
    let rem_yaw = wrap_angle_delta(fc.yaw, goal.yaw).abs();
    let err = target_err
        + (goal.distance - fc.distance).abs()
        + rem_yaw
        + (goal.pitch - fc.pitch).abs()
        + (goal.fov_deg - fc.fov_deg).abs();
    if err < 0.005 {
        *fc = goal;
        false
    } else {
        true
    }
}

pub(crate) fn is_hybrid_fly_input(modifiers: egui::Modifiers, secondary_down: bool) -> bool {
    (modifiers.shift || secondary_down) && !modifiers.ctrl && !modifiers.command && !modifiers.alt
}

pub(crate) fn apply_free_fly_delta(
    free: &mut FreeCameraState,
    res: &mut ViewportResources,
    fwd: f32,
    right: f32,
    up: f32,
    dt: f32,
) -> bool {
    if fwd == 0.0 && right == 0.0 && up == 0.0 {
        return false;
    }
    res.fly_anim = None;
    let prev_target = free.target;
    splat_render::fly_move_free_camera(free, fwd, right, up, dt);
    let delta = [
        free.target[0] - prev_target[0],
        free.target[1] - prev_target[1],
        free.target[2] - prev_target[2],
    ];
    if let Some(ViewportDrag::PanFree { start_target, .. }) = &mut res.drag {
        for k in 0..3 {
            start_target[k] += delta[k];
        }
    }
    true
}

fn handle_free_fly_keys(
    ui: &egui::Ui,
    free: &mut FreeCameraState,
    res: &mut ViewportResources,
    require_fly_gate: bool,
) -> bool {
    if ui.ctx().egui_wants_keyboard_input() {
        return false;
    }
    let (fwd, right, up, dt) = ui.input(|i| {
        if require_fly_gate && !is_hybrid_fly_input(i.modifiers, i.pointer.secondary_down()) {
            return (0.0_f32, 0.0_f32, 0.0_f32, i.stable_dt);
        }
        let mut fwd = 0.0_f32;
        let mut right = 0.0_f32;
        let mut up = 0.0_f32;
        if i.key_down(egui::Key::W) {
            fwd += 1.0;
        }
        if i.key_down(egui::Key::S) {
            fwd -= 1.0;
        }
        if i.key_down(egui::Key::D) {
            right += 1.0;
        }
        if i.key_down(egui::Key::A) {
            right -= 1.0;
        }
        if i.key_down(egui::Key::E) {
            up += 1.0;
        }
        if i.key_down(egui::Key::Q) {
            up -= 1.0;
        }
        (fwd, right, up, i.stable_dt)
    });
    let moved = apply_free_fly_delta(free, res, fwd, right, up, dt);
    if moved {
        ui.ctx().request_repaint();
    }
    moved
}

fn handle_splat_keyboard(
    ui: &egui::Ui,
    state: &mut AppState,
    res: &mut ViewportResources,
    scene_dims: (u32, u32, f32, Option<f32>),
) {
    if ui.ctx().egui_wants_keyboard_input() {
        return;
    }
    let (sw, sh, focal, max_tilt_deg) = scene_dims;
    let step = PI / 90.0;
    let (dyaw, dpitch, zoom_factor, reset_home) = ui.input(|i| {
        let mut dyaw = 0.0_f32;
        let mut dpitch = 0.0_f32;
        if i.key_pressed(egui::Key::ArrowLeft) {
            dyaw -= step;
        }
        if i.key_pressed(egui::Key::ArrowRight) {
            dyaw += step;
        }
        if i.key_pressed(egui::Key::ArrowUp) {
            dpitch -= step;
        }
        if i.key_pressed(egui::Key::ArrowDown) {
            dpitch += step;
        }
        let mut zoom = 1.0_f32;
        if i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals) {
            zoom *= 1.1;
        }
        if i.key_pressed(egui::Key::Minus) {
            zoom /= 1.1;
        }
        (dyaw, dpitch, zoom, i.key_pressed(egui::Key::Home))
    });
    if reset_home {
        state.stop_camera_preview(false);
        state.camera = CameraState::default();
        state.free_camera = state.home_free_camera();
        res.fly_anim = None;
        return;
    }
    if dyaw != 0.0 || dpitch != 0.0 {
        state.stop_camera_preview(false);
        res.fly_anim = None;
        match state.camera_mode {
            CameraMode::Framed => {
                let (y, p) = clamp_scene_tilt(
                    state.camera.yaw + dyaw,
                    state.camera.pitch + dpitch,
                    sw,
                    sh,
                    focal,
                    max_tilt_deg,
                );
                state.camera.yaw = y;
                state.camera.pitch = p;
            }
            CameraMode::Free3D => {
                state.free_camera.yaw += dyaw;
                state.free_camera.pitch =
                    (state.free_camera.pitch + dpitch).clamp(-MAX_FREE_PITCH, MAX_FREE_PITCH);
            }
        }
    }
    if (zoom_factor - 1.0).abs() > 1e-4 {
        state.stop_camera_preview(false);
        res.fly_anim = None;
        match state.camera_mode {
            CameraMode::Framed => {
                let (z, p) =
                    zoom_around_point(state.camera.pan, state.camera.zoom, zoom_factor, [0.0, 0.0]);
                state.camera.zoom = z.clamp(MIN_ZOOM, MAX_ZOOM);
                state.camera.pan = p;
            }
            CameraMode::Free3D => {
                state.free_camera.distance =
                    (state.free_camera.distance / zoom_factor).clamp(0.05, 2000.0);
            }
        }
    }
    if state.camera_mode == CameraMode::Free3D
        && handle_free_fly_keys(ui, &mut state.free_camera, res, false)
    {
        state.stop_camera_preview(false);
    }
}

fn render_splat_stage(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    res: &mut ViewportResources,
) {
    let rect = ui.available_rect_before_wrap();
    let resp = ui.allocate_rect(rect, Sense::click_and_drag());
    let spv = state.active_spv1();
    let (sw, sh, focal, max_tilt_deg) = spv
        .as_ref()
        .map(|s| (s.width, s.height, s.focal, s.max_tilt_deg))
        .unwrap_or((1280, 720, 1000.0, None));
    let draw_rect = match state.camera_mode {
        CameraMode::Framed => framed_photo_rect(rect, sw, sh),
        CameraMode::Free3D => rect,
    };

    if resp.double_clicked_by(PointerButton::Primary) {
        state.stop_camera_preview(false);
        match state.camera_mode {
            CameraMode::Framed => state.camera = CameraState::default(),
            CameraMode::Free3D => {
                res.fly_anim = Some((state.home_free_camera(), 0.0));
                ui.ctx().request_repaint();
            }
        }
    }

    // Pointer interactions
    if resp.drag_started_by(PointerButton::Primary) {
        if let Some(origin) = resp.interact_pointer_pos() {
            state.stop_camera_preview(false);
            res.fly_anim = None;
            let shift = ui.input(|i| i.modifiers.shift);
            res.drag = Some(match (state.camera_mode, shift) {
                (CameraMode::Framed, false) => ViewportDrag::Tilt {
                    origin_pos: origin,
                    start_yaw: state.camera.yaw,
                    start_pitch: state.camera.pitch,
                },
                (CameraMode::Framed, true) => ViewportDrag::PanFramed {
                    origin_pos: origin,
                    start_pan: state.camera.pan,
                },
                (CameraMode::Free3D, false) => ViewportDrag::OrbitFree {
                    origin_pos: origin,
                    start_yaw: state.free_camera.yaw,
                    start_pitch: state.free_camera.pitch,
                },
                (CameraMode::Free3D, true) => ViewportDrag::PanFree {
                    origin_pos: origin,
                    start_target: state.free_camera.target,
                },
            });
        }
    } else if resp.drag_started_by(PointerButton::Secondary)
        || resp.drag_started_by(PointerButton::Middle)
    {
        if let Some(origin) = resp.interact_pointer_pos() {
            state.stop_camera_preview(false);
            res.fly_anim = None;
            res.drag = Some(match state.camera_mode {
                CameraMode::Framed => ViewportDrag::PanFramed {
                    origin_pos: origin,
                    start_pan: state.camera.pan,
                },
                CameraMode::Free3D => ViewportDrag::PanFree {
                    origin_pos: origin,
                    start_target: state.free_camera.target,
                },
            });
        }
    }
    if let (Some(drag), Some(pos)) = (res.drag, resp.interact_pointer_pos()) {
        if resp.dragged() {
            match drag {
                ViewportDrag::Tilt {
                    origin_pos,
                    start_yaw,
                    start_pitch,
                } => {
                    let dx = pos.x - origin_pos.x;
                    let dy = pos.y - origin_pos.y;
                    let fit = fit_scale(
                        sw,
                        sh,
                        draw_rect.width().max(1.0) as u32,
                        draw_rect.height().max(1.0) as u32,
                    );
                    let eff_focal = (focal.max(1.0) * fit * state.camera.zoom).max(1.0);
                    let raw_yaw = start_yaw - dx.atan2(eff_focal);
                    let raw_pitch = start_pitch - dy.atan2(eff_focal);
                    let (y, p) = clamp_scene_tilt(raw_yaw, raw_pitch, sw, sh, focal, max_tilt_deg);
                    state.camera.yaw = y;
                    state.camera.pitch = p;
                }
                ViewportDrag::OrbitFree {
                    origin_pos,
                    start_yaw,
                    start_pitch,
                } => {
                    let dx = pos.x - origin_pos.x;
                    let dy = pos.y - origin_pos.y;
                    state.free_camera.yaw = start_yaw - dx * 0.0055;
                    state.free_camera.pitch =
                        (start_pitch - dy * 0.0055).clamp(-MAX_FREE_PITCH, MAX_FREE_PITCH);
                }
                ViewportDrag::PanFramed {
                    origin_pos,
                    start_pan,
                } => {
                    let dx = (pos.x - origin_pos.x) / draw_rect.width().max(1.0);
                    let dy = (pos.y - origin_pos.y) / draw_rect.height().max(1.0);
                    state.camera.pan =
                        clamp_pan([start_pan[0] + dx, start_pan[1] + dy], state.camera.zoom);
                }
                ViewportDrag::PanFree {
                    origin_pos,
                    start_target,
                } => {
                    let fit = fit_scale(
                        sw,
                        sh,
                        draw_rect.width().max(1.0) as u32,
                        draw_rect.height().max(1.0) as u32,
                    );
                    let base_half_tan = (0.5 * sh.max(1) as f32) / focal.max(1.0);
                    let free_half_tan = (0.5 * state.free_camera.fov_deg.clamp(5.0, 140.0))
                        .to_radians()
                        .tan()
                        .max(1e-4);
                    let focal_px = focal.max(1.0) * fit * (base_half_tan / free_half_tan);
                    state.free_camera.target = start_target;
                    pan_free_camera(
                        &mut state.free_camera,
                        pos.x - origin_pos.x,
                        pos.y - origin_pos.y,
                        focal_px,
                    );
                }
            }
        }
    }
    if resp.drag_stopped() {
        res.drag = None;
    }

    if resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll.abs() > 0.1 {
            state.stop_camera_preview(false);
            res.fly_anim = None;
            let factor = (scroll * 0.002).exp();
            match state.camera_mode {
                CameraMode::Framed => {
                    let anchor = resp
                        .hover_pos()
                        .map(|p| {
                            [
                                ((p.x - draw_rect.left()) / draw_rect.width().max(1.0)) - 0.5,
                                ((p.y - draw_rect.top()) / draw_rect.height().max(1.0)) - 0.5,
                            ]
                        })
                        .unwrap_or([0.0, 0.0]);
                    let (z, p) =
                        zoom_around_point(state.camera.pan, state.camera.zoom, factor, anchor);
                    state.camera.zoom = z.clamp(MIN_ZOOM, MAX_ZOOM);
                    state.camera.pan = p;
                }
                CameraMode::Free3D => {
                    state.free_camera.distance =
                        (state.free_camera.distance / factor).clamp(0.05, 2000.0);
                }
            }
        }
    }

    handle_splat_keyboard(ui, state, res, (sw, sh, focal, max_tilt_deg));

    let focus_center = spv
        .as_ref()
        .and_then(|s| s.focus_center.filter(|c| c.iter().all(|v| v.is_finite())))
        .unwrap_or([
            0.0,
            0.0,
            spv.as_ref()
                .map(|s| s.center_depth.max(0.05))
                .unwrap_or(2.0),
        ]);

    let cb = SplatViewportCallback {
        rect: draw_rect,
        camera_mode: state.camera_mode,
        camera: state.camera,
        free_camera: state.free_camera,
        spv1: spv,
        scene_id: state.scene_id,
        target_format: res.target_format,
        clear_color: pal.wgpu_clear_color(res.target_format.is_srgb()),
        sort_wake_cb: res.sort_wake_callback(),
    };
    ui.painter().add(egui::PaintCallback {
        rect: draw_rect,
        callback: Arc::new(cb),
    });

    // C2 custom camera path spline overlay + numbered keyframe markers
    render_splat_path_overlay(
        ui.painter(),
        pal,
        state,
        focus_center,
        (sw, sh, focal),
        draw_rect,
    );

    // Original photo compare overlay (C shortcut or slider)
    if state.compare_opacity > 0.01 {
        res.sync_preview_texture(ui.ctx(), state);
        if let Some(tex) = &res.preview_texture {
            let tint = Color32::from_rgba_unmultiplied(
                255,
                255,
                255,
                (state.compare_opacity.clamp(0.0, 1.0) * 255.0) as u8,
            );
            let ts = tex.resolution_vec2();
            let dr = compare_overlay_rect(
                draw_rect,
                ts.x as u32,
                ts.y as u32,
                state.camera_mode,
                &state.camera,
                false,
            );
            ui.painter().with_clip_rect(draw_rect).image(
                tex.id(),
                dr,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                tint,
            );
        }
    }
}

fn render_hybrid_stage(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &WorkerHandle,
    res: &mut ViewportResources,
    wgpu_rs: Option<&egui_wgpu::RenderState>,
) {
    res.sync_hybrid_from_state(wgpu_rs, pal, state);
    let rect = ui.available_rect_before_wrap();
    let resp = ui.allocate_rect(rect, Sense::click_and_drag());
    let Some(rs) = wgpu_rs else {
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "wgpu backend required for Hybrid 3D viewer",
            egui::FontId::proportional(14.0),
            pal.muted,
        );
        return;
    };

    // Orbit / pan / zoom controls
    if resp.drag_started_by(PointerButton::Primary) {
        if let Some(origin) = resp.interact_pointer_pos() {
            state.stop_camera_preview(false);
            res.fly_anim = None;
            res.drag = Some(if ui.input(|i| i.modifiers.shift) {
                ViewportDrag::PanFree {
                    origin_pos: origin,
                    start_target: state.free_camera.target,
                }
            } else {
                ViewportDrag::OrbitFree {
                    origin_pos: origin,
                    start_yaw: state.free_camera.yaw,
                    start_pitch: state.free_camera.pitch,
                }
            });
        }
    } else if resp.drag_started_by(PointerButton::Secondary)
        || resp.drag_started_by(PointerButton::Middle)
    {
        if let Some(origin) = resp.interact_pointer_pos() {
            state.stop_camera_preview(false);
            res.fly_anim = None;
            res.drag = Some(ViewportDrag::PanFree {
                origin_pos: origin,
                start_target: state.free_camera.target,
            });
        }
    }
    if let (Some(drag), Some(pos)) = (res.drag, resp.interact_pointer_pos()) {
        if resp.dragged() {
            match drag {
                ViewportDrag::OrbitFree {
                    origin_pos,
                    start_yaw,
                    start_pitch,
                } => {
                    state.free_camera.yaw = start_yaw - (pos.x - origin_pos.x) * 0.0055;
                    state.free_camera.pitch = (start_pitch - (pos.y - origin_pos.y) * 0.0055)
                        .clamp(-MAX_FREE_PITCH, MAX_FREE_PITCH);
                }
                ViewportDrag::PanFree {
                    origin_pos,
                    start_target,
                } => {
                    let half_fov = (0.5 * state.free_camera.fov_deg.clamp(5.0, 140.0)).to_radians();
                    let focal_px = (0.5 * rect.height().max(1.0)) / half_fov.tan().max(1e-4);
                    state.free_camera.target = start_target;
                    pan_free_camera(
                        &mut state.free_camera,
                        pos.x - origin_pos.x,
                        pos.y - origin_pos.y,
                        focal_px,
                    );
                }
                _ => {}
            }
        }
    }
    if resp.drag_stopped() {
        res.drag = None;
    }
    if resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll.abs() > 0.1 {
            state.stop_camera_preview(false);
            res.fly_anim = None;
            let factor = (scroll * 0.002).exp();
            state.free_camera.distance = (state.free_camera.distance / factor).clamp(0.05, 2000.0);
        }
    }
    if handle_free_fly_keys(ui, &mut state.free_camera, res, true) {
        state.stop_camera_preview(false);
    }

    let dpr = clamp_dpr(ui.ctx().pixels_per_point());
    let px_w = ((rect.width() * dpr).round() as u32).max(16);
    let px_h = ((rect.height() * dpr).round() as u32).max(16);
    let (_, pos, _) = free_orbit_camera_pose(&state.free_camera);
    let pose = CameraPose {
        position: pos,
        target: state.free_camera.target,
        fov_deg: state.free_camera.fov_deg,
    };

    if let Some(hyb) = &mut res.hybrid {
        if let Some(t) = state
            .camera_preview_active
            .then_some(state.camera_preview_time_s)
            .flatten()
        {
            hyb.anim_time_s = t;
            ui.ctx().request_repaint();
        } else if state.hybrid_ui.playing {
            let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);
            hyb.anim_time_s += dt;
            ui.ctx().request_repaint();
        }
        if state.show_path_overlay {
            let home_cv = hyb.home_camera_pose();
            let home_gltf = CameraPose {
                position: splat_render::cv_to_gltf_pos(home_cv.position),
                target: splat_render::cv_to_gltf_pos(home_cv.target),
                fov_deg: home_cv.fov_deg,
            };
            hyb.camera_path_points = splat_video::sample_camera_path_positions(
                &state.hybrid_ui.effects.camera_motion,
                &home_gltf,
                64,
            );
        } else {
            hyb.camera_path_points.clear();
        }

        // Hover & click raycast picking (or 3D click-to-place light when placing_light is armed).
        if state.hybrid_ui.placing_light && resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
            state.hybrid_ui.hovered_id = None;
            hyb.hovered_id = None;
            if resp.clicked_by(PointerButton::Primary) {
                if let Some(cp) = resp.interact_pointer_pos().or_else(|| resp.hover_pos()) {
                    let cursor_px = ((cp.x - rect.left()) * dpr, (cp.y - rect.top()) * dpr);
                    if let Some(pos_cv) = hyb.pick_world_point(&pose, (px_w, px_h), cursor_px) {
                        let id = crate::ui::effects_panel::next_light_id(
                            &state.hybrid_ui.effects.lights,
                        );
                        let light = crate::ui::effects_panel::make_default_light(
                            id.clone(),
                            &state.hybrid_ui.place_light_kind,
                            pos_cv,
                        );
                        state.hybrid_ui.effects.lights.push(light);
                        state.hybrid_ui.selected_light_id = Some(id.clone());
                        hyb.selected_light_id = Some(id);
                        hyb.effects = state.hybrid_ui.effects.clone();
                        state.hybrid_ui.placing_light = false;
                    }
                }
            }
        } else if let Some(hp) = resp.hover_pos().filter(|_| resp.hovered()) {
            let nxy = [
                (hp.x - rect.left()) / rect.width().max(1.0),
                (hp.y - rect.top()) / rect.height().max(1.0),
            ];
            let hit = hyb.pick_object(&pose, (px_w, px_h), nxy);
            state.hybrid_ui.hovered_id = hit.clone();
            hyb.hovered_id = hit;
            if resp.clicked_by(PointerButton::Primary) {
                state.hybrid_ui.selected_id = hyb.hovered_id.clone();
                hyb.selected_id = state.hybrid_ui.selected_id.clone();
            }
        } else {
            state.hybrid_ui.hovered_id = None;
            hyb.hovered_id = None;
        }

        if let Ok(view) =
            hyb.render_to_color_view(&rs.device, &rs.queue, &pose, (px_w, px_h), false)
        {
            let dt = ui.input(|i| i.stable_dt);
            if dt.is_finite() && dt > 1e-4 {
                let inst_fps = (1.0 / dt).clamp(0.0, 1000.0);
                state.hybrid_ui.fps =
                    if state.hybrid_ui.fps > 0.0 && state.hybrid_ui.fps.is_finite() {
                        0.85 * state.hybrid_ui.fps + 0.15 * inst_fps
                    } else {
                        inst_fps
                    };
            }
            match (res.hybrid_tex_id, res.hybrid_tex_size == (px_w, px_h)) {
                (Some(id), true) => {
                    ui.painter().image(
                        id,
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
                (Some(id), false) => {
                    rs.renderer.write().update_egui_texture_from_wgpu_texture(
                        &rs.device,
                        view,
                        wgpu::FilterMode::Linear,
                        id,
                    );
                    res.hybrid_tex_size = (px_w, px_h);
                    ui.painter().image(
                        id,
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
                (None, _) => {
                    let id = rs.renderer.write().register_native_texture(
                        &rs.device,
                        view,
                        wgpu::FilterMode::Linear,
                    );
                    res.hybrid_tex_id = Some(id);
                    res.hybrid_tex_size = (px_w, px_h);
                    ui.painter().image(
                        id,
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
            }
        }

        // Projected active object tag pill
        if let Some(tag) =
            hyb.project_active_tag(&pose, (rect.width() as u32, rect.height() as u32))
        {
            let p = Pos2::new(rect.left() + tag.x, rect.top() + tag.y - 16.0);
            let txt = format!("{} · {:.1}m", tag.id, tag.depth_m);
            let col = if tag.selected { pal.accent } else { pal.text };
            ui.painter().text(
                p,
                egui::Align2::CENTER_CENTER,
                txt,
                egui::FontId::monospace(10.5),
                col,
            );
        }
    }

    // Live Hybrid Point Cloud bookend overlay preview during Preview Motion.
    let hyb_fov_deg = res
        .hybrid
        .as_ref()
        .map(|h| h.default_fov_deg)
        .unwrap_or(state.hybrid_ui.home_fov_deg);
    render_hybrid_bookend_overlay(
        ui,
        pal,
        state,
        worker,
        res,
        rs,
        rect,
        (px_w, px_h),
        hyb_fov_deg,
    );

    // Photo compare / transition fade overlay over Hybrid 3D.
    if state.compare_opacity > 0.01 {
        res.sync_preview_texture(ui.ctx(), state);
        if let Some(tex) = &res.preview_texture {
            let tint = Color32::from_rgba_unmultiplied(
                255,
                255,
                255,
                (state.compare_opacity.clamp(0.0, 1.0) * 255.0) as u8,
            );
            let ts = tex.resolution_vec2();
            let dr = compare_overlay_rect(
                rect,
                ts.x as u32,
                ts.y as u32,
                state.camera_mode,
                &state.camera,
                true,
            );
            ui.painter().with_clip_rect(rect).image(
                tex.id(),
                dr,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                tint,
            );
        }
    }
}

fn resolve_hybrid_bookend_source_path(state: &AppState) -> Option<PathBuf> {
    if let Some(path) = state
        .active_photo_path
        .as_deref()
        .filter(|p| p.is_file() && is_supported_image_path(p))
    {
        return Some(path.to_path_buf());
    }
    let scene_json = state.hybrid_ui.scene_json_path.as_deref()?;
    resolve_autosave_source_from_scene_json(scene_json)
}

fn should_skip_hybrid_bookend_pc(has_photo: bool, photo_alpha: f32, pc_alpha: f32) -> bool {
    pc_alpha <= 1e-4 || (has_photo && photo_alpha >= 1.0 - 1e-4)
}

fn hybrid_bookend_pc_overlay_alpha(has_photo: bool, photo_alpha: f32, pc_alpha: f32) -> f32 {
    if has_photo {
        let denom = (1.0 - photo_alpha).max(1e-4);
        (pc_alpha / denom).clamp(0.0, 1.0)
    } else {
        pc_alpha.clamp(0.0, 1.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn render_hybrid_bookend_overlay(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &AppState,
    worker: &WorkerHandle,
    res: &mut ViewportResources,
    rs: &egui_wgpu::RenderState,
    rect: Rect,
    px_size: (u32, u32),
    hyb_fov_deg: f32,
) {
    res.refresh_hybrid_bookend_probe(
        state.busy_task == Some(ActiveTask::ExportingMp4),
        state.camera_preview_active,
    );
    let Some(t) = state
        .camera_preview_active
        .then_some(state.camera_preview_time_s)
        .flatten()
    else {
        return;
    };
    let ov = &state.hybrid_ui.effects.camera_motion.overlay_transition;
    let uses_pc = matches!(
        ov.effective_intro_mode(),
        IntroTransitionMode::PointCloud | IntroTransitionMode::PhotoToPointCloud
    ) || ov.effective_outro_mode() == OutroTransitionMode::PointCloud;
    if !uses_pc {
        return;
    }
    let home_cv = crate::ui::video_panel::home_camera_pose_cv(state, true);
    let home_gltf = CameraPose {
        position: splat_render::cv_to_gltf_pos(home_cv.position),
        target: splat_render::cv_to_gltf_pos(home_cv.target),
        fov_deg: home_cv.fov_deg,
    };
    let sampler = CameraMotionSampler::new(
        state.hybrid_ui.effects.camera_motion.clone(),
        home_gltf,
        state.video_options.duration_sec.max(1) as f32,
    );
    let weights =
        evaluate_bookend_weights(t, &sampler.timeline, &state.hybrid_ui.effects.camera_motion);
    let has_photo = state.preview_photo.is_some();
    if should_skip_hybrid_bookend_pc(has_photo, weights.photo_alpha, weights.point_cloud_alpha) {
        return;
    }
    let preset = state
        .point_cloud_ui
        .resolve_preset_by_name(&ov.point_cloud_preset);
    let Some(pair) = res.resolve_hybrid_bookend_pair(worker.data_dir(), state, &preset) else {
        egui::Area::new(egui::Id::unique("hybrid_bookend_cache_notice"))
            .constrain_to(rect)
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -56.0))
            .show(ui.ctx(), |ui| {
                glass_pill_frame(pal, 10, 10, 4).show(ui, |ui| {
                    ui.label(
                        RichText::new(
                            "Point cloud not cached yet — assign this photo in Slot A or export MP4 once for live preview.",
                        )
                        .size(10.0)
                        .color(pal.signal_warn),
                    );
                });
            });
        return;
    };
    let gpu = res
        .hybrid_bookend_gpu
        .get_or_insert_with(|| PointCloudGpuResource::new(&rs.device, rs.target_format));
    if gpu.uploaded_pair_revision != 0 {
        gpu.renderer.upload_pair(&rs.device, &rs.queue, &pair);
        gpu.uploaded_pair_revision = 0;
    }
    let pc_pose = CameraPose {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, CANONICAL_STAGE_DEPTH_M],
        fov_deg: hyb_fov_deg.clamp(5.0, 140.0),
    };
    let frame = PointCloudFrameParams {
        progress: 0.0,
        time_s: t,
        loop_duration_s: sampler.timeline.total_duration_s.max(0.5),
        endpoint_lock_override: Some(!ov.point_cloud_continuous_leak),
    };
    if let Ok(tex_id) = gpu.render_to_texture_id(rs, px_size, &pc_pose, &preset, &frame) {
        let alpha_pc = hybrid_bookend_pc_overlay_alpha(
            has_photo,
            weights.photo_alpha,
            weights.point_cloud_alpha,
        );
        let tint = Color32::from_rgba_unmultiplied(255, 255, 255, (alpha_pc * 255.0) as u8);
        ui.painter().with_clip_rect(rect).image(
            tex_id,
            rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            tint,
        );
    }
}

fn remap_pc_hold_progress(time_s: f32, start_hold_s: f32, duration_s: f32) -> f32 {
    if time_s <= start_hold_s {
        0.0
    } else if time_s >= start_hold_s + duration_s {
        1.0
    } else {
        (time_s - start_hold_s) / duration_s.max(0.1)
    }
}

fn pose_to_free_camera(pose: CameraPose) -> FreeCameraState {
    let dx = pose.target[0] - pose.position[0];
    let dy = pose.target[1] - pose.position[1];
    let dz = pose.target[2] - pose.position[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.05);
    FreeCameraState {
        target: pose.target,
        distance: dist,
        yaw: dx.atan2(dz),
        pitch: (dy / dist).clamp(-0.99, 0.99).asin(),
        fov_deg: pose.fov_deg.clamp(5.0, 140.0),
    }
}

fn seed_pc_camera_override_from_pose(pc: &mut crate::state::PointCloudUiState, pose: CameraPose) {
    pc.camera = pose_to_free_camera(pose);
    pc.camera_override = true;
}

fn render_point_cloud_stage(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    res: &mut ViewportResources,
    wgpu_rs: Option<&egui_wgpu::RenderState>,
    open_pc_photo_a_req: &mut bool,
) {
    let rect = ui.available_rect_before_wrap();
    let Some(rs) = wgpu_rs else {
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "wgpu backend required for Point Cloud Studio",
            egui::FontId::proportional(14.0),
            pal.muted,
        );
        return;
    };

    // Advance 60 FPS live playback timer when playing.
    let pc = &mut state.point_cloud_ui;
    let total_s = (pc.start_hold_s + pc.duration_s.max(0.5) + pc.end_hold_s).max(0.5);
    if pc.playing {
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.1);
        pc.time_s = (pc.time_s + dt).rem_euclid(total_s);
        pc.progress = remap_pc_hold_progress(pc.time_s, pc.start_hold_s, pc.duration_s.max(0.5));
        ui.ctx().request_repaint();
    }

    {
        let gpu = res
            .point_cloud_gpu
            .get_or_insert_with(|| PointCloudGpuResource::new(&rs.device, rs.target_format));
        if gpu.uploaded_pair_revision != pc.pair_revision {
            if let Some(pair) = pc.paired.as_deref() {
                gpu.renderer.upload_pair(&rs.device, &rs.queue, pair);
            } else {
                gpu.renderer.clear();
            }
            gpu.uploaded_pair_revision = pc.pair_revision;
        }
    }

    if pc.paired.is_none() {
        let card_size = Vec2::new(420.0, 196.0);
        let card_rect = Rect::from_center_size(rect.center(), card_size);
        ui.painter().rect_filled(card_rect, 12.0, pal.panel);
        stroke_inside(
            ui.painter(),
            card_rect,
            12.0,
            Stroke::new(1.0, pal.border_strong),
        );
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(card_rect.shrink(24.0)));
        child.vertical_centered(|ui| {
            ui.add_space(10.0);
            ui.label(
                RichText::new("Point Cloud Studio")
                    .size(20.0)
                    .strong()
                    .color(pal.text),
            );
            ui.add_space(6.0);
            let msg = if pc.slot_a.loading {
                "Extracting MoGe point cloud for Photo A…"
            } else {
                "Drop Photo A (and optional Photo B), or click A / B in Sources."
            };
            ui.label(RichText::new(msg).size(12.0).color(pal.muted));
            ui.add_space(16.0);
            if accent_button(ui, pal, "Open Photo A", !pc.slot_a.loading, false).clicked() {
                *open_pc_photo_a_req = true;
            }
            ui.add_space(10.0);
            ui.label(
                RichText::new("Space: Play / Pause · Drag: Free 3D Orbit · R: Reset to Home")
                    .size(10.0)
                    .color(pal.muted),
            );
        });
        return;
    }

    let resp = ui.allocate_rect(rect, Sense::click_and_drag());
    let (fov_a, fov_b) = paired_fovs(pc);
    let anim_pose =
        evaluate_transition_camera_pose(pc.progress, fov_a, fov_b, pc.preset.camera_arc_deg);

    if resp.double_clicked_by(PointerButton::Primary) {
        reset_point_cloud_camera_to_home(pc);
        res.drag = None;
    }
    if resp.drag_started_by(PointerButton::Primary) {
        if let Some(origin) = resp.interact_pointer_pos() {
            if !pc.camera_override {
                seed_pc_camera_override_from_pose(pc, anim_pose);
            }
            res.drag = Some(if ui.input(|i| i.modifiers.shift) {
                ViewportDrag::PanFree {
                    origin_pos: origin,
                    start_target: pc.camera.target,
                }
            } else {
                ViewportDrag::OrbitFree {
                    origin_pos: origin,
                    start_yaw: pc.camera.yaw,
                    start_pitch: pc.camera.pitch,
                }
            });
        }
    } else if resp.drag_started_by(PointerButton::Secondary)
        || resp.drag_started_by(PointerButton::Middle)
    {
        if let Some(origin) = resp.interact_pointer_pos() {
            if !pc.camera_override {
                seed_pc_camera_override_from_pose(pc, anim_pose);
            }
            res.drag = Some(ViewportDrag::PanFree {
                origin_pos: origin,
                start_target: pc.camera.target,
            });
        }
    }
    if let (Some(drag), Some(pos)) = (res.drag, resp.interact_pointer_pos()) {
        if resp.dragged() {
            match drag {
                ViewportDrag::OrbitFree {
                    origin_pos,
                    start_yaw,
                    start_pitch,
                } => {
                    pc.camera.yaw = start_yaw - (pos.x - origin_pos.x) * 0.0055;
                    pc.camera.pitch = (start_pitch - (pos.y - origin_pos.y) * 0.0055)
                        .clamp(-MAX_FREE_PITCH, MAX_FREE_PITCH);
                }
                ViewportDrag::PanFree {
                    origin_pos,
                    start_target,
                } => {
                    let half_fov = (0.5 * pc.camera.fov_deg.clamp(5.0, 140.0)).to_radians();
                    let focal_px = (0.5 * rect.height().max(1.0)) / half_fov.tan().max(1e-4);
                    pc.camera.target = start_target;
                    pan_free_camera(
                        &mut pc.camera,
                        pos.x - origin_pos.x,
                        pos.y - origin_pos.y,
                        focal_px,
                    );
                }
                _ => {}
            }
        }
    }
    if resp.drag_stopped() {
        res.drag = None;
    }
    if resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll.abs() > 0.1 {
            if !pc.camera_override {
                seed_pc_camera_override_from_pose(pc, anim_pose);
            }
            let factor = (scroll * 0.002).exp();
            pc.camera.distance = (pc.camera.distance / factor).clamp(0.05, 2000.0);
        }
    }
    let mut fly_cam = if pc.camera_override {
        pc.camera
    } else {
        pose_to_free_camera(anim_pose)
    };
    if handle_free_fly_keys(ui, &mut fly_cam, res, false) {
        pc.camera = fly_cam;
        pc.camera_override = true;
    }

    let pose = if pc.camera_override {
        let (_, pos, _) = free_orbit_camera_pose(&pc.camera);
        CameraPose {
            position: pos,
            target: pc.camera.target,
            fov_deg: pc.camera.fov_deg,
        }
    } else {
        anim_pose
    };
    let dpr = clamp_dpr(ui.ctx().pixels_per_point());
    let px_w = ((rect.width() * dpr).round() as u32).max(16);
    let px_h = ((rect.height() * dpr).round() as u32).max(16);
    let frame = PointCloudFrameParams {
        progress: pc.progress,
        time_s: pc.time_s,
        loop_duration_s: total_s,
        endpoint_lock_override: None,
    };
    if let Some(gpu) = res.point_cloud_gpu.as_mut() {
        if let Ok(tex_id) = gpu.render_to_texture_id(rs, (px_w, px_h), &pose, &pc.preset, &frame) {
            ui.painter().image(
                tex_id,
                rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
    }
}

fn render_telemetry_pill(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    stage_rect: Rect,
    state: &AppState,
    res: &ViewportResources,
) {
    let view_lbl = match state.view_tab {
        ViewTab::Photo => "PHOTO",
        ViewTab::Mask => match state.mask_editor.as_ref().map(|m| m.view()) {
            Some(MaskView::Cutout) => "MASK · CUTOUT",
            Some(MaskView::Defocus) => "MASK · DEFOCUS",
            _ => "MASK · OVERLAY",
        },
        ViewTab::Scene => match state.camera_mode {
            CameraMode::Framed => "3D SPLAT · FRAMED",
            CameraMode::Free3D => "3D SPLAT · FREE 3D",
        },
        ViewTab::Hybrid => "HYBRID 3D",
        ViewTab::PointCloud => "POINT CLOUD",
    };
    egui::Area::new(egui::Id::unique("stage_telemetry_pill"))
        .constrain_to(stage_rect)
        .anchor(egui::Align2::LEFT_TOP, egui::vec2(18.0, 18.0))
        .show(ui.ctx(), |ui| {
            glass_pill_frame(pal, 14, 10, 4).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(view_lbl)
                            .monospace()
                            .size(10.0)
                            .strong()
                            .color(pal.accent),
                    );
                    if state.view_tab == ViewTab::Hybrid {
                        let splat_count = res
                            .hybrid
                            .as_ref()
                            .map(|h| h.street_splat_count())
                            .unwrap_or(0);
                        for seg in hybrid_telemetry_parts(
                            state.free_camera.fov_deg,
                            splat_count,
                            state.hybrid_ui.items.len(),
                            state.hybrid_ui.fps,
                        ) {
                            ui.label(RichText::new("·").size(10.0).color(pal.border_strong));
                            ui.label(RichText::new(seg).monospace().size(10.0).color(pal.muted));
                        }
                    } else if state.view_tab == ViewTab::PointCloud {
                        let pc = &state.point_cloud_ui;
                        if let Some(pair) = pc.paired.as_deref() {
                            ui.label(RichText::new("·").size(10.0).color(pal.border_strong));
                            ui.label(
                                RichText::new(format_splat_count(pair.count as u32))
                                    .monospace()
                                    .size(10.0)
                                    .color(pal.muted),
                            );
                        }
                        let (dot, badge_lbl, _) =
                            point_cloud_model_badge(pal, pc.slot_a.model_tag, pc.slot_a.loading);
                        ui.label(RichText::new("·").size(10.0).color(pal.border_strong));
                        ui.label(RichText::new(badge_lbl).monospace().size(10.0).color(dot));
                        let cam_lbl = if pc.camera_override {
                            "FREE 3D"
                        } else {
                            "HOME"
                        };
                        ui.label(RichText::new("·").size(10.0).color(pal.border_strong));
                        ui.label(
                            RichText::new(cam_lbl)
                                .monospace()
                                .size(10.0)
                                .color(pal.muted),
                        );
                    } else {
                        if let Some((w, h)) = state.active_photo_dims {
                            ui.label(
                                RichText::new(format!("{w}×{h}"))
                                    .monospace()
                                    .size(10.0)
                                    .color(pal.muted),
                            );
                        }
                        if let Some(spv) = state.active_spv1() {
                            ui.label(
                                RichText::new(format_splat_count(spv.count as u32))
                                    .monospace()
                                    .size(10.0)
                                    .color(pal.muted),
                            );
                        }
                    }
                });
            });
        });
}

fn axis_preset_style(preset: AxisPreset) -> (Color32, &'static str, &'static str, bool) {
    match preset {
        AxisPreset::Right => (Color32::from_rgb(239, 68, 68), "X", "Right (+X)", true),
        AxisPreset::Left => (Color32::from_rgb(239, 68, 68), "-X", "Left (-X)", false),
        AxisPreset::Top => (Color32::from_rgb(34, 197, 94), "Y", "Top (-Y up)", true),
        AxisPreset::Bottom => (
            Color32::from_rgb(34, 197, 94),
            "-Y",
            "Bottom (+Y down)",
            false,
        ),
        AxisPreset::Front => (Color32::from_rgb(59, 130, 246), "Z", "Front (-Z)", true),
        AxisPreset::Back => (Color32::from_rgb(59, 130, 246), "-Z", "Back (+Z)", false),
        AxisPreset::Home => (Color32::WHITE, "H", "Home", true),
    }
}

fn render_axis_gizmo_3d(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    stage_rect: Rect,
    state: &mut AppState,
    res: &mut ViewportResources,
) {
    let axes = project_axis_gizmo_axes(state.free_camera.yaw, state.free_camera.pitch);
    egui::Area::new(egui::Id::unique("stage_axis_gizmo"))
        .constrain_to(stage_rect)
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-16.0, 16.0))
        .show(ui.ctx(), |ui| {
            glass_pill_frame(pal, 10, 6, 6).show(ui, |ui| {
                let side = 64.0;
                let radius = 21.0;
                let (gizmo_rect, resp) = ui.allocate_exact_size(Vec2::splat(side), Sense::click());
                let center = gizmo_rect.center();
                let cap_pos = |dir: [f32; 3]| {
                    Pos2::new(center.x + dir[0] * radius, center.y + dir[1] * radius)
                };

                // Hit-test front-to-back (ascending OpenCV z: smallest z is closest to viewer).
                let hit_preset = |pt: Pos2| -> Option<AxisPreset> {
                    axes.iter().find_map(|&(preset, dir)| {
                        let (_, _, _, primary) = axis_preset_style(preset);
                        let cap_r = if primary { 6.5 } else { 5.0 };
                        (pt.distance(cap_pos(dir)) <= cap_r + 3.0).then_some(preset)
                    })
                };
                let hovered = resp.hover_pos().and_then(hit_preset);
                if hovered.is_some() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }

                // Draw back-to-front (descending OpenCV z: farthest away drawn first).
                let painter = ui.painter();
                for &(preset, dir) in axes.iter().rev() {
                    let (base_col, label, _, primary) = axis_preset_style(preset);
                    let is_hovered = hovered == Some(preset);
                    let front_facing = dir[2] <= 0.0;
                    let alpha = if is_hovered {
                        1.0
                    } else if primary {
                        if front_facing {
                            0.95
                        } else {
                            0.55
                        }
                    } else if front_facing {
                        0.68
                    } else {
                        0.38
                    };
                    let col = base_col.gamma_multiply(alpha);
                    let end = cap_pos(dir);
                    let line_w = if primary || is_hovered { 1.75 } else { 1.2 };
                    let cap_r =
                        if primary { 6.5 } else { 5.0 } + if is_hovered { 1.0 } else { 0.0 };

                    painter.line_segment([center, end], Stroke::new(line_w, col));
                    if primary || is_hovered {
                        painter.circle_filled(end, cap_r, col);
                        painter.text(
                            end,
                            egui::Align2::CENTER_CENTER,
                            label,
                            egui::FontId::proportional(if primary { 8.0 } else { 6.8 }),
                            Color32::WHITE,
                        );
                    } else {
                        painter.circle_filled(end, cap_r, pal.panel.gamma_multiply(0.85));
                        painter.circle_stroke(end, cap_r, Stroke::new(1.25, col));
                    }
                }
                painter.circle_filled(center, 2.2, pal.text.gamma_multiply(0.7));

                if resp.clicked() {
                    if let Some(preset) = resp.interact_pointer_pos().and_then(hit_preset) {
                        state.stop_camera_preview(false);
                        let fov = state.free_camera.fov_deg;
                        let mut next = apply_axis_preset(
                            preset,
                            state.free_camera.target,
                            state.free_camera.distance,
                        );
                        next.fov_deg = fov;
                        res.fly_anim = Some((next, 0.0));
                        ui.ctx().request_repaint();
                    }
                }

                let tooltip = hovered
                    .map(|p| format!("Snap to {} view", axis_preset_style(p).2))
                    .unwrap_or_else(|| "Click an axis cap to snap camera".to_string());
                resp.on_hover_text(tooltip);
            });
        });
}

pub(crate) fn switch_splat_camera_mode(state: &mut AppState, target: CameraMode) {
    state.stop_camera_preview(false);
    if target == state.camera_mode {
        return;
    }
    if target == CameraMode::Free3D {
        let (h, focal, focus_center) = if let Some(spv) = state.active_spv1() {
            let fc = spv
                .focus_center
                .filter(|c| c.iter().all(|v| v.is_finite()))
                .unwrap_or([0.0, 0.0, spv.center_depth.max(0.05)]);
            (spv.height, spv.focal, fc)
        } else {
            (720, 1000.0, [0.0, 0.0, 2.0])
        };
        state.free_camera = framed_to_free(&state.camera, focus_center, h, focal);
    } else if let Some(spv) = state.active_spv1() {
        let fc = spv
            .focus_center
            .filter(|c| c.iter().all(|v| v.is_finite()))
            .unwrap_or([0.0, 0.0, spv.center_depth.max(0.05)]);
        let mut next = free_to_framed(&state.free_camera, fc, spv.width, spv.height, spv.focal);
        let wrapped_yaw = wrap_angle_delta(0.0, state.free_camera.yaw);
        let (y, p) = clamp_scene_tilt(
            wrapped_yaw,
            state.free_camera.pitch,
            spv.width,
            spv.height,
            spv.focal,
            spv.max_tilt_deg,
        );
        next.yaw = y;
        next.pitch = p;
        state.camera = next;
    }
    state.camera_mode = target;
}

fn apply_hud_zoom(state: &mut AppState, factor: f32) {
    match state.camera_mode {
        CameraMode::Framed => {
            let (z, p) = zoom_around_point(state.camera.pan, state.camera.zoom, factor, [0.0, 0.0]);
            state.camera.zoom = z.clamp(MIN_ZOOM, MAX_ZOOM);
            state.camera.pan = p;
        }
        CameraMode::Free3D => {
            state.free_camera.distance = (state.free_camera.distance / factor).clamp(0.05, 2000.0);
        }
    }
}

fn reset_hud_zoom(state: &mut AppState) {
    match state.camera_mode {
        CameraMode::Framed => {
            state.camera.zoom = 1.0;
            state.camera.pan = [0.0, 0.0];
        }
        CameraMode::Free3D => {
            state.free_camera.distance = state.home_free_camera().distance.max(0.05);
        }
    }
}

fn hud_toggle_button(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    label: &str,
    active: bool,
    enabled: bool,
) -> egui::Response {
    let fg = if active { pal.accent } else { pal.text };
    let fill = if active {
        pal.accent_soft
    } else {
        Color32::TRANSPARENT
    };
    let stroke = if active {
        Stroke::new(1.0, pal.accent_border)
    } else {
        Stroke::NONE
    };
    ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(label).size(10.5).color(fg))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(egui::CornerRadius::same(10)),
    )
}

fn render_compare_overlay_control(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    enabled: bool,
) {
    let pct = (state.compare_opacity.clamp(0.0, 1.0) * 100.0).round() as u32;
    if ui
        .add_enabled(
            enabled,
            egui::Button::new(
                RichText::new(format!("Overlay {pct}%"))
                    .monospace()
                    .size(10.0)
                    .color(if enabled { pal.muted } else { pal.control }),
            )
            .frame(false),
        )
        .on_hover_text("Toggle original photo compare overlay (C)")
        .clicked()
    {
        state.compare_opacity = if state.compare_opacity > 0.01 {
            0.0
        } else {
            0.5
        };
    }
    ui.add_enabled(
        enabled,
        egui::Slider::new(&mut state.compare_opacity, 0.0..=1.0).show_value(false),
    );
}

fn render_fullscreen_button(ui: &mut egui::Ui, pal: &StudioPalette) {
    let is_fs = ui.input(|i| i.viewport().fullscreen.unwrap_or(false));
    let lbl = if is_fs { "Exit Full" } else { "Fullscreen" };
    if hud_toggle_button(ui, pal, lbl, is_fs, true)
        .on_hover_text("Toggle fullscreen viewport")
        .clicked()
    {
        ui.ctx()
            .send_viewport_cmd(egui::ViewportCommand::Fullscreen(!is_fs));
    }
}

fn aspect_mode_label(mode: PointCloudAspectMode) -> &'static str {
    match mode {
        PointCloudAspectMode::MatchA => "Match A",
        PointCloudAspectMode::MatchB => "Match B",
        PointCloudAspectMode::Ratio16x9 => "16:9",
        PointCloudAspectMode::Ratio9x16 => "9:16",
        PointCloudAspectMode::Ratio4x3 => "4:3",
        PointCloudAspectMode::Ratio1x1 => "1:1",
    }
}

fn dispatch_point_cloud_mp4_export(state: &mut AppState, worker: &mut WorkerHandle) {
    if state.busy_task.is_some() {
        return;
    }
    let Some(paired) = state.point_cloud_ui.paired.clone() else {
        return;
    };
    let stem = state
        .point_cloud_ui
        .slot_a
        .source_path
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("point-cloud");
    let Some(out_path) = rfd::FileDialog::new()
        .set_file_name(format!("{stem}-transition.mp4"))
        .add_filter("MP4 Video", &["mp4"])
        .save_file()
    else {
        return;
    };
    let pc = &state.point_cloud_ui;
    let opts = PointCloudExportOptions {
        duration_s: pc.duration_s,
        start_hold_s: pc.start_hold_s,
        end_hold_s: pc.end_hold_s,
        fps: pc.fps,
        max_edge: pc.max_edge,
        aspect_mode: pc.aspect_mode,
        preset: pc.preset.clone(),
    };
    state.busy_task = Some(ActiveTask::ExportingMp4);
    state.progress_pct = Some(0);
    worker.send(WorkerCommand::ExportPointCloudMp4 {
        paired,
        has_slot_b: pc.slot_b.cloud.is_some(),
        out_path,
        opts,
    });
}

fn render_point_cloud_timeline_hud_contents(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    max_width: f32,
) -> bool {
    let mut export_req = false;
    let pc = &mut state.point_cloud_ui;
    let total_s = (pc.start_hold_s + pc.duration_s.max(0.5) + pc.end_hold_s).max(0.5);
    let can_export = pc.paired.is_some() && state.busy_task.is_none();

    ui.set_max_width(max_width);
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        ui.horizontal_wrapped(|ui| {
            let play_lbl = if pc.playing { "❚❚" } else { "▶" };
            if ui
                .small_button(play_lbl)
                .on_hover_text("Play / Pause (Space)")
                .clicked()
            {
                if !pc.playing && pc.progress >= 1.0 - 1e-4 {
                    pc.time_s = 0.0;
                    pc.progress = 0.0;
                }
                pc.playing = !pc.playing;
            }
            ui.spacing_mut().slider_width = (max_width - 250.0).clamp(90.0, 220.0);
            if ui
                .add(egui::Slider::new(&mut pc.progress, 0.0..=1.0).show_value(false))
                .changed()
            {
                pc.playing = false;
                pc.time_s = pc.start_hold_s + pc.progress * pc.duration_s.max(0.5);
            }
            ui.label(
                RichText::new(format!("{:.1}s / {total_s:.1}s", pc.time_s))
                    .monospace()
                    .size(10.0)
                    .color(pal.muted),
            );
            if ui
                .small_button("Reset to Home")
                .on_hover_text("Reset camera to Home (R)")
                .clicked()
            {
                reset_point_cloud_camera_to_home(pc);
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().slider_width = 48.0;
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.label(RichText::new("Dur").size(10.0).color(pal.muted));
            ui.add(
                egui::Slider::new(&mut pc.duration_s, 0.5..=20.0)
                    .suffix("s")
                    .max_decimals(1),
            );
            ui.label(RichText::new("Hold A").size(10.0).color(pal.muted));
            ui.add(
                egui::Slider::new(&mut pc.start_hold_s, 0.0..=5.0)
                    .suffix("s")
                    .max_decimals(1),
            );
            ui.label(RichText::new("Hold B").size(10.0).color(pal.muted));
            ui.add(
                egui::Slider::new(&mut pc.end_hold_s, 0.0..=5.0)
                    .suffix("s")
                    .max_decimals(1),
            );
            egui::ComboBox::from_id_salt("pc_hud_fps_cb")
                .selected_text(format!("{} fps", pc.fps))
                .width(58.0)
                .show_ui(ui, |ui| {
                    for &fps in &[24u32, 30, 60] {
                        if ui
                            .selectable_label(pc.fps == fps, format!("{fps} fps"))
                            .clicked()
                        {
                            pc.fps = fps;
                        }
                    }
                });
            let res_lbl = match pc.max_edge {
                2560 => "1440p",
                3840 => "4K",
                _ => "1080p",
            };
            egui::ComboBox::from_id_salt("pc_hud_res_cb")
                .selected_text(res_lbl)
                .width(58.0)
                .show_ui(ui, |ui| {
                    for &(edge, lbl) in &[(1920u32, "1080p"), (2560, "1440p"), (3840, "4K")] {
                        if ui.selectable_label(pc.max_edge == edge, lbl).clicked() {
                            pc.max_edge = edge;
                        }
                    }
                });
            egui::ComboBox::from_id_salt("pc_hud_aspect_cb")
                .selected_text(aspect_mode_label(pc.aspect_mode))
                .width(70.0)
                .show_ui(ui, |ui| {
                    for &mode in &[
                        PointCloudAspectMode::MatchA,
                        PointCloudAspectMode::MatchB,
                        PointCloudAspectMode::Ratio16x9,
                        PointCloudAspectMode::Ratio9x16,
                        PointCloudAspectMode::Ratio4x3,
                        PointCloudAspectMode::Ratio1x1,
                    ] {
                        if ui
                            .selectable_label(pc.aspect_mode == mode, aspect_mode_label(mode))
                            .clicked()
                        {
                            pc.aspect_mode = mode;
                        }
                    }
                });
            if accent_button(ui, pal, "Export Transition MP4", can_export, false).clicked() {
                export_req = true;
            }
        });
    });

    export_req
}

fn render_point_cloud_timeline_hud(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    state: &mut AppState,
    worker: &mut WorkerHandle,
    max_width: f32,
) {
    if render_point_cloud_timeline_hud_contents(ui, pal, state, max_width) {
        dispatch_point_cloud_mp4_export(state, worker);
    }
}

fn render_bottom_hud(
    ui: &mut egui::Ui,
    pal: &StudioPalette,
    stage_rect: Rect,
    state: &mut AppState,
    worker: &mut WorkerHandle,
    res: &mut ViewportResources,
) {
    let hud_max_w = (stage_rect.width() - 24.0).max(160.0);
    // Reserve glass_pill_frame horizontal padding (12 * 2) + stroke (1 * 2) so the pill stays within hud_max_w.
    let content_max_w = (hud_max_w - 26.0).max(134.0);
    egui::Area::new(egui::Id::unique("stage_bottom_hud"))
        .constrain_to(stage_rect)
        .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -14.0))
        .show(ui.ctx(), |ui| {
            ui.set_max_width(hud_max_w);
            glass_pill_frame(pal, 16, 12, 5).show(ui, |ui| {
                ui.spacing_mut().slider_width = 68.0;
                if state.view_tab == ViewTab::PointCloud {
                    render_point_cloud_timeline_hud(ui, pal, state, worker, content_max_w);
                    return;
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    match state.view_tab {
                        ViewTab::Scene => {
                            if hud_toggle_button(
                                ui,
                                pal,
                                "Framed",
                                state.camera_mode == CameraMode::Framed,
                                true,
                            )
                            .clicked()
                            {
                                switch_splat_camera_mode(state, CameraMode::Framed);
                                res.fly_anim = None;
                            }
                            if hud_toggle_button(
                                ui,
                                pal,
                                "Free 3D",
                                state.camera_mode == CameraMode::Free3D,
                                true,
                            )
                            .clicked()
                            {
                                switch_splat_camera_mode(state, CameraMode::Free3D);
                                res.fly_anim = None;
                            }
                            ui.separator();

                            let zoom_pct = match state.camera_mode {
                                CameraMode::Framed => (state.camera.zoom * 100.0).round() as u32,
                                CameraMode::Free3D => {
                                    let home_d = state.home_free_camera().distance.max(0.05);
                                    ((home_d / state.free_camera.distance.max(0.05)) * 100.0)
                                        .round()
                                        .clamp(1.0, 9999.0)
                                        as u32
                                }
                            };
                            if ui.small_button("−").on_hover_text("Zoom out (-)").clicked() {
                                state.stop_camera_preview(false);
                                apply_hud_zoom(state, 1.0 / 1.1);
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(format!("{zoom_pct}%"))
                                            .monospace()
                                            .size(10.0)
                                            .color(pal.text),
                                    )
                                    .frame(false),
                                )
                                .on_hover_text("Reset zoom to 100%")
                                .clicked()
                            {
                                state.stop_camera_preview(false);
                                reset_hud_zoom(state);
                            }
                            if ui.small_button("+").on_hover_text("Zoom in (+)").clicked() {
                                state.stop_camera_preview(false);
                                apply_hud_zoom(state, 1.1);
                            }

                            if state.preview_photo.is_some() {
                                ui.separator();
                                render_compare_overlay_control(ui, pal, state, true);
                            }
                            ui.separator();
                            if ui
                                .small_button("Reset")
                                .on_hover_text("Reset view (R)")
                                .clicked()
                            {
                                state.stop_camera_preview(false);
                                state.camera = CameraState::default();
                                state.free_camera = state.home_free_camera();
                                res.fly_anim = None;
                            }
                            render_fullscreen_button(ui, pal);
                        }
                        ViewTab::Hybrid => {
                            let has_photo = state.preview_photo.is_some();
                            render_compare_overlay_control(ui, pal, state, has_photo);
                            ui.separator();
                            if hud_toggle_button(ui, pal, "Wire", state.hybrid_ui.wireframe, true)
                                .on_hover_text("Toggle wireframe (W)")
                                .clicked()
                            {
                                state.hybrid_ui.wireframe = !state.hybrid_ui.wireframe;
                            }
                            let selected_id = state.hybrid_ui.selected_id.clone();
                            if hud_toggle_button(ui, pal, "Focus", false, selected_id.is_some())
                                .on_hover_text("Fly to selected object (F)")
                                .clicked()
                            {
                                if let Some(id) = selected_id {
                                    state.stop_camera_preview(false);
                                    res.fly_to_item(state, &id);
                                }
                            }
                            if ui
                                .small_button("Reset")
                                .on_hover_text("Reset view (R)")
                                .clicked()
                            {
                                state.stop_camera_preview(false);
                                state.camera = CameraState::default();
                                state.free_camera = state.home_free_camera();
                                res.fly_anim = None;
                            }
                            render_fullscreen_button(ui, pal);
                        }
                        ViewTab::Photo | ViewTab::Mask | ViewTab::PointCloud => {
                            if ui.small_button("Reset View (R)").clicked() {
                                state.stop_camera_preview(false);
                                state.camera = CameraState::default();
                                state.free_camera = state.home_free_camera();
                                res.fly_anim = None;
                            }
                            render_fullscreen_button(ui, pal);
                        }
                    }
                });
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::is_plain_hybrid_shortcut_input;

    #[test]
    fn test_step_fly_anim_converges_on_target_and_fov_only() {
        let start = FreeCameraState {
            target: [0.0, 0.0, 5.0],
            distance: 5.0,
            yaw: 0.0,
            pitch: 0.0,
            fov_deg: 45.0,
        };
        let target_only = FreeCameraState {
            target: [2.0, 0.0, 5.0],
            ..start
        };
        let mut fc = start;
        assert!(
            step_fly_anim(&mut fc, target_only, 0.016),
            "target-only recenter must animate smoothly instead of snapping on frame 1"
        );
        assert!(fc.target[0] > 0.0 && fc.target[0] < 2.0);
        for _ in 0..200 {
            if !step_fly_anim(&mut fc, target_only, 0.016) {
                break;
            }
        }
        assert_eq!(fc, target_only);

        let fov_only = FreeCameraState {
            fov_deg: 30.0,
            ..start
        };
        let mut fc_fov = start;
        assert!(
            step_fly_anim(&mut fc_fov, fov_only, 0.016),
            "fov-only change must animate smoothly instead of snapping on frame 1"
        );
        assert!(fc_fov.fov_deg < 45.0 && fc_fov.fov_deg > 30.0);
    }

    #[test]
    fn test_apply_free_fly_delta_cancels_fly_anim_and_shifts_pan_start_target() {
        let mut free = FreeCameraState {
            target: [0.0, 0.0, 5.0],
            distance: 5.0,
            yaw: 0.0,
            pitch: 0.0,
            fov_deg: 45.0,
        };
        let mut res = ViewportResources::new(wgpu::TextureFormat::Bgra8Unorm);
        res.fly_anim = Some((FreeCameraState::default(), 0.0));
        res.drag = Some(ViewportDrag::PanFree {
            origin_pos: Pos2::ZERO,
            start_target: [0.0, 0.0, 5.0],
        });

        assert!(apply_free_fly_delta(
            &mut free, &mut res, 1.0, 0.0, 0.0, 0.05
        ));
        assert!(
            res.fly_anim.is_none(),
            "WASD/QE must cancel active fly_anim"
        );
        let dz = free.target[2] - 5.0;
        assert!(dz > 0.0);
        match res.drag {
            Some(ViewportDrag::PanFree { start_target, .. }) => {
                assert!(
                    (start_target[2] - (5.0 + dz)).abs() < 1e-5,
                    "PanFree start_target must track fly delta: start_target={start_target:?} dz={dz}"
                );
            }
            other => panic!("expected PanFree drag, got {other:?}"),
        }
    }

    #[test]
    fn test_switch_splat_camera_mode_wraps_yaw_before_clamp() {
        let g = splat_core::Gaussians3D {
            means: vec![[0.0, 0.0, 4.0]],
            scales: vec![[0.1, 0.1, 0.1]],
            quats: vec![[1.0, 0.0, 0.0, 0.0]],
            colors_lin: vec![[0.5, 0.5, 0.5]],
            opacities: vec![0.9],
        };
        let mut spv = splat_core::pack_gaussians_to_spv1(
            &g,
            1000,
            1000,
            1000.0,
            splat_core::DEFAULT_SPV1_LIMIT,
        )
        .unwrap();
        spv.max_tilt_deg = Some(20.0);

        let mut state = AppState::new();
        state.imported_spv1 = Some(Arc::new(spv));
        state.camera_mode = CameraMode::Free3D;
        state.free_camera.yaw = 2.0 * PI + 0.05;
        state.free_camera.pitch = -0.04;

        switch_splat_camera_mode(&mut state, CameraMode::Framed);
        assert_eq!(state.camera_mode, CameraMode::Framed);
        assert!(
            (state.camera.yaw - 0.05).abs() < 1e-4,
            "yaw should wrap to +0.05 before clamping, got {}",
            state.camera.yaw
        );
        assert!(
            (state.camera.pitch + 0.04).abs() < 1e-4,
            "pitch should remain preserved after yaw wrap, got {}",
            state.camera.pitch
        );
    }

    #[test]
    fn test_hybrid_shortcut_and_fly_gating() {
        let none = egui::Modifiers::NONE;
        let shift = egui::Modifiers {
            shift: true,
            ..none
        };
        let ctrl = egui::Modifiers { ctrl: true, ..none };
        let cmd = egui::Modifiers {
            command: true,
            ..none
        };
        let alt = egui::Modifiers { alt: true, ..none };
        let shift_ctrl = egui::Modifiers {
            shift: true,
            ctrl: true,
            ..none
        };

        assert!(is_plain_hybrid_shortcut_input(none, false));
        assert!(!is_plain_hybrid_shortcut_input(shift, false));
        assert!(!is_plain_hybrid_shortcut_input(none, true));
        assert!(!is_plain_hybrid_shortcut_input(ctrl, false));
        assert!(!is_plain_hybrid_shortcut_input(cmd, false));
        assert!(!is_plain_hybrid_shortcut_input(alt, false));

        assert!(!is_hybrid_fly_input(none, false));
        assert!(is_hybrid_fly_input(shift, false));
        assert!(is_hybrid_fly_input(none, true));
        assert!(!is_hybrid_fly_input(shift_ctrl, false));
        assert!(!is_hybrid_fly_input(
            egui::Modifiers {
                command: true,
                ..none
            },
            true
        ));
        assert!(!is_hybrid_fly_input(
            egui::Modifiers { alt: true, ..none },
            true
        ));
    }

    #[test]
    fn test_apply_hybrid_scene_reload_reset_clears_only_on_different_scene() {
        let mut ui = crate::state::HybridUiState {
            class_filter: "lantern".into(),
            selected_id: Some("obj_1".into()),
            hovered_id: Some("obj_2".into()),
            effects_dirty: true,
            ..Default::default()
        };

        let scene_a = Path::new("/scenes/a");
        let scene_b = Path::new("/scenes/b");

        // Same-scene reload preserves active filter and selection.
        apply_hybrid_scene_reload_reset(&mut ui, Some(scene_a), Some(scene_a));
        assert_eq!(ui.class_filter, "lantern");
        assert_eq!(ui.selected_id.as_deref(), Some("obj_1"));
        assert_eq!(ui.hovered_id.as_deref(), Some("obj_2"));
        assert!(ui.effects_dirty);

        // Different-scene reload resets filter, selection, hover, and effects_dirty.
        apply_hybrid_scene_reload_reset(&mut ui, Some(scene_a), Some(scene_b));
        assert_eq!(ui.class_filter, "all");
        assert_eq!(ui.selected_id, None);
        assert_eq!(ui.hovered_id, None);
        assert!(!ui.effects_dirty);

        // First load (None -> Some) also resets any stale state.
        ui.class_filter = "car".into();
        ui.selected_id = Some("stale".into());
        ui.hovered_id = Some("stale_h".into());
        ui.effects_dirty = true;
        apply_hybrid_scene_reload_reset(&mut ui, None, Some(scene_a));
        assert_eq!(ui.class_filter, "all");
        assert_eq!(ui.selected_id, None);
        assert_eq!(ui.hovered_id, None);
        assert!(!ui.effects_dirty);
    }

    fn collect_text_rects(shape: &egui::Shape, out: &mut Vec<(String, Rect)>) {
        match shape {
            egui::Shape::Text(ts) => {
                out.push((ts.galley.text().to_string(), ts.visual_bounding_rect()));
            }
            egui::Shape::Vec(shapes) => {
                for inner in shapes {
                    collect_text_rects(inner, out);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn test_point_cloud_timeline_hud_stays_within_narrow_stage() {
        let pal = StudioPalette::from_config(
            splat_models::ThemeMode::Dark,
            splat_models::AccentPreset::Amber,
        );
        let mut state = AppState::new();
        state.view_tab = ViewTab::PointCloud;

        for stage_w in [700.0_f32, 760.0, 1280.0] {
            let ctx = egui::Context::default();
            let stage_rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(stage_w, 640.0));
            let hud_max_w = (stage_rect.width() - 24.0).max(160.0);
            let content_max_w = (hud_max_w - 26.0).max(134.0);
            let mut texts = Vec::new();
            for _ in 0..2 {
                let raw_input = egui::RawInput {
                    screen_rect: Some(stage_rect),
                    ..Default::default()
                };
                let mut output = ctx.run_ui(raw_input, |ui| {
                    egui::Area::new(egui::Id::unique("test_pc_hud"))
                        .constrain_to(stage_rect)
                        .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -14.0))
                        .show(ui.ctx(), |ui| {
                            ui.set_max_width(hud_max_w);
                            glass_pill_frame(&pal, 16, 12, 5).show(ui, |ui| {
                                render_point_cloud_timeline_hud_contents(
                                    ui,
                                    &pal,
                                    &mut state,
                                    content_max_w,
                                );
                            });
                        });
                });
                output.textures_delta.clear();
                texts.clear();
                for cs in &output.shapes {
                    collect_text_rects(&cs.shape, &mut texts);
                }
            }

            let expected = [
                "Reset to Home",
                "Dur",
                "Hold A",
                "Hold B",
                "30 fps",
                "1080p",
                "Match A",
                "Export Transition MP4",
            ];
            for label in expected {
                let rect = texts
                    .iter()
                    .find(|(text, _)| text == label)
                    .map(|(_, r)| *r)
                    .unwrap_or_else(|| {
                        let seen: Vec<&str> = texts.iter().map(|(t, _)| t.as_str()).collect();
                        panic!("stage_w={stage_w}: missing label '{label}'; seen={seen:?}");
                    });
                assert!(
                    rect.left() >= stage_rect.left() + 12.0
                        && rect.right() <= stage_rect.right() - 12.0,
                    "stage_w={stage_w}: label '{label}' overflowed HUD bounds: {rect:?}"
                );
            }
        }
    }

    fn make_stage_test_cloud(model_tag: u32) -> PointCloudData {
        PointCloudData {
            width: 2,
            height: 2,
            focal_px: 500.0,
            center_depth_m: CANONICAL_STAGE_DEPTH_M,
            model_tag,
            flags: 0,
            points: vec![splat_core::PointCloudPoint {
                pos: [0.0, 0.0, CANONICAL_STAGE_DEPTH_M],
                rgb: [120, 160, 200],
                edge_weight: 64,
                normal: [0, 0, -127],
            }],
        }
    }

    #[test]
    fn test_point_cloud_cache_dir_matches_worker_and_upgrades_m2_to_m3() {
        let root = std::env::temp_dir().join(format!(
            "splat_stage_pc_cache_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let data_dir = root.join("data");
        let autosave_dir = root.join("autosave");
        let hybrid_dir = autosave_dir.join("hybrid");
        std::fs::create_dir_all(&hybrid_dir).unwrap();
        let cache_dir = point_cloud_cache_dir(&data_dir);
        assert_eq!(cache_dir, data_dir.join("point_clouds"));
        std::fs::create_dir_all(&cache_dir).unwrap();

        let source_bytes = b"fake-jpeg-bytes-for-cache-test";
        let source_path = autosave_dir.join("source.jpg");
        std::fs::write(&source_path, source_bytes).unwrap();
        let scene_json = hybrid_dir.join("scene.json");
        std::fs::write(&scene_json, b"{}").unwrap();
        let ply_path = root.join("imported.ply");
        std::fs::write(&ply_path, b"ply\n").unwrap();

        let hash16 = point_cloud_cache_hash(source_bytes);
        splat_core::write_mgp1_atomic(
            &cache_dir,
            &hash16,
            DEFAULT_POINT_CLOUD_EXTRACT_EDGE,
            &make_stage_test_cloud(2),
        )
        .unwrap();

        let mut state = AppState::new();
        state.hybrid_ui.scene_json_path = Some(scene_json);
        // Non-image active_photo_path falls back to autosave source.jpg.
        state.active_photo_path = Some(ply_path);
        assert_eq!(
            resolve_hybrid_bookend_source_path(&state),
            Some(source_path)
        );

        let preset = PointCloudPreset::default();
        let mut res = ViewportResources::new(wgpu::TextureFormat::Bgra8Unorm);
        assert!(res
            .resolve_hybrid_bookend_pair(&data_dir, &state, &preset)
            .is_some());
        assert_eq!(
            res.hybrid_bookend_disk_cloud.as_ref().map(|c| c.model_tag),
            Some(2)
        );

        // Write m3 and verify steady-state frames do not re-probe, while export finish upgrades.
        splat_core::write_mgp1_atomic(
            &cache_dir,
            &hash16,
            DEFAULT_POINT_CLOUD_EXTRACT_EDGE,
            &make_stage_test_cloud(3),
        )
        .unwrap();
        res.refresh_hybrid_bookend_probe(true, false);
        assert!(res.hybrid_bookend_probe_path.is_some());
        res.refresh_hybrid_bookend_probe(false, false);
        assert!(res.hybrid_bookend_probe_path.is_none());
        assert!(res
            .resolve_hybrid_bookend_pair(&data_dir, &state, &preset)
            .is_some());
        assert_eq!(
            res.hybrid_bookend_disk_cloud.as_ref().map(|c| c.model_tag),
            Some(3)
        );

        // Once m3 is loaded, export finish keeps the probe pinned.
        res.refresh_hybrid_bookend_probe(true, false);
        res.refresh_hybrid_bookend_probe(false, false);
        assert!(res.hybrid_bookend_probe_path.is_some());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_hybrid_bookend_overlay_skip_and_alpha_guards() {
        assert!(should_skip_hybrid_bookend_pc(true, 0.0, 0.0));
        assert!(should_skip_hybrid_bookend_pc(true, 1.0, 0.5));
        assert!(should_skip_hybrid_bookend_pc(true, 1.0 - 5e-5, 0.25));
        assert!(!should_skip_hybrid_bookend_pc(false, 1.0, 0.6));
        assert!(!should_skip_hybrid_bookend_pc(true, 0.5, 0.5));

        assert!((hybrid_bookend_pc_overlay_alpha(false, 1.0, 0.6) - 0.6).abs() < 1e-6);
        assert!((hybrid_bookend_pc_overlay_alpha(false, 0.8, 0.35) - 0.35).abs() < 1e-6);
        assert!((hybrid_bookend_pc_overlay_alpha(true, 0.5, 0.25) - 0.5).abs() < 1e-6);
        assert!((hybrid_bookend_pc_overlay_alpha(true, 0.0, 0.7) - 0.7).abs() < 1e-6);
    }
}
