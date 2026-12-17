//! Native `eframe`/`egui` + `wgpu` studio UI, 2D mask canvas widget, and 3D splat viewport.

use std::f32::consts::PI;
use std::path::PathBuf;
use std::sync::Arc;

use egui::{
    Align, Color32, ColorImage, CornerRadius, CursorIcon, Frame as EguiFrame, Key, Layout, OpenUrl,
    PointerButton, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions,
    Vec2,
};
use splat_core::RgbImage;
use splat_infer::{ExecutionDevice, SceneResult};
use splat_models::{ComputeDevice, ModelState};
use splat_render::{
    clamp_dpr, clamp_pan, clamp_tilt, fit_scale, zoom_around_point, CameraState, SplatRenderer,
    MAX_ZOOM, MIN_ZOOM,
};
use splat_video::VideoConfig;

use crate::mask_canvas::{compute_preview_dims, MaskTool, MaskView, MAX_PREVIEW_EDGE};
use crate::state::{
    ActiveTask, AppMode, AppState, StageView, WorkerCommand, EXAMPLE_DISPLAY_NAME,
    EXAMPLE_WEBP_BYTES,
};
use crate::worker::{ensure_sample_photo_path, validate_image_header, WorkerHandle};

const BG_DARK: Color32 = Color32::from_rgb(11, 13, 18);
const PANEL_BG: Color32 = Color32::from_rgb(16, 20, 29);
const CARD_BG: Color32 = Color32::from_rgb(22, 27, 38);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(44, 52, 70);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(236, 240, 248);
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 160, 184);
const ACCENT_EMERALD: Color32 = Color32::from_rgb(52, 211, 153);
const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
const ACCENT_RED: Color32 = Color32::from_rgb(239, 68, 68);
pub const MAX_UI_TEXTURE_EDGE: u32 = MAX_PREVIEW_EDGE;

struct SplatGpuResource {
    renderer: SplatRenderer,
    uploaded_scene_id: Option<u64>,
}

struct SplatViewportCallback {
    rect: Rect,
    camera: CameraState,
    scene: Option<Arc<SceneResult>>,
    scene_id: u64,
    target_format: wgpu::TextureFormat,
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
            });
        }
        if let Some(resource) = callback_resources.get_mut::<SplatGpuResource>() {
            if let Some(scene) = &self.scene {
                if resource.uploaded_scene_id != Some(self.scene_id) {
                    resource.renderer.upload_scene(device, queue, &scene.packed);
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
                resource.renderer.prepare_uniforms(
                    queue,
                    &self.camera,
                    (vp.width_px.max(1) as u32, vp.height_px.max(1) as u32),
                    dpr,
                );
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
enum ViewportDrag {
    Tilt {
        origin_pos: Pos2,
        start_yaw: f32,
        start_pitch: f32,
    },
    Pan {
        origin_pos: Pos2,
        start_pan: [f32; 2],
    },
}

/// Top-level `eframe::App` driving the Splat Studio desktop window.
pub struct SplatStudioApp {
    state: AppState,
    worker: WorkerHandle,
    target_format: wgpu::TextureFormat,
    preview_texture: Option<TextureHandle>,
    preview_tex_revision: u64,
    mask_texture: Option<TextureHandle>,
    mask_tex_revision: u64,
    viewport_drag: Option<ViewportDrag>,
}

impl SplatStudioApp {
    /// Initialize `SplatStudioApp`, register `wgpu` callback resources, and trigger initial model check.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_studio_theme(&cc.egui_ctx);

        let (gpu, target_format) = if let Some(rs) = &cc.wgpu_render_state {
            rs.renderer
                .write()
                .callback_resources
                .insert(SplatGpuResource {
                    renderer: SplatRenderer::new(&rs.device, rs.target_format),
                    uploaded_scene_id: None,
                });
            (
                Some((rs.device.clone(), rs.queue.clone())),
                rs.target_format,
            )
        } else {
            (None, wgpu::TextureFormat::Bgra8Unorm)
        };

        let mut worker = WorkerHandle::spawn(Some(cc.egui_ctx.clone()), gpu);
        let mut state = AppState::new();
        state.busy_task = Some(ActiveTask::CheckingModels);
        worker.send(WorkerCommand::CheckOrDownloadModels);

        Self {
            state,
            worker,
            target_format,
            preview_texture: None,
            preview_tex_revision: 0,
            mask_texture: None,
            mask_tex_revision: 0,
            viewport_drag: None,
        }
    }

    fn drain_worker_events(&mut self) {
        while let Some(ev) = self.worker.try_recv() {
            self.state.handle_worker_event(ev);
        }
    }

    fn open_photo_from_path(&mut self, path: PathBuf, display_name: Option<String>) {
        if self.state.busy_task.is_some() {
            self.state.info_banner =
                Some("Wait for the active task to finish or cancel it first.".to_string());
            return;
        }
        match validate_image_header(&path) {
            Ok((w, h)) => {
                self.state
                    .select_photo(path.clone(), display_name, Some((w, h)), None);
                self.worker.send(WorkerCommand::LoadPreview(path));
            }
            Err(err) => {
                self.state.error_banner = Some(err);
            }
        }
    }

    fn load_sample_photo(&mut self) {
        if self.state.busy_task.is_some() {
            return;
        }
        match ensure_sample_photo_path(self.worker.data_dir()) {
            Ok(path) => {
                let preview = splat_core::read_image_bytes(EXAMPLE_WEBP_BYTES)
                    .ok()
                    .map(|(rgb, _)| rgb);
                let dims = preview.as_ref().map(|r| (r.width, r.height));
                self.state.select_photo(
                    path,
                    Some(EXAMPLE_DISPLAY_NAME.to_string()),
                    dims,
                    preview,
                );
            }
            Err(err) => {
                self.state.error_banner = Some(err);
            }
        }
    }

    fn handle_drag_and_drop(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        if let Some(first_path) = dropped.into_iter().next() {
            self.open_photo_from_path(first_path, None);
        }

        let hovering_file = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if hovering_file {
            let screen = ctx.content_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::unique("drop_overlay"),
            ));
            painter.rect_filled(
                screen,
                0.0,
                Color32::from_rgba_unmultiplied(11, 13, 18, 200),
            );
            painter.rect_stroke(
                screen.shrink(16.0),
                12.0,
                Stroke::new(2.0, ACCENT_EMERALD),
                StrokeKind::Inside,
            );
            painter.text(
                screen.center(),
                egui::Align2::CENTER_CENTER,
                "Drop a photo to open",
                egui::FontId::proportional(20.0),
                TEXT_PRIMARY,
            );
        }
    }

    fn render_top_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("top_bar")
            .frame(
                EguiFrame::new()
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::symmetric(14, 8))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Splat Studio")
                            .strong()
                            .size(17.0)
                            .color(TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new("· Spatial imaging workbench")
                            .size(12.5)
                            .color(TEXT_MUTED),
                    );

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let setup_label = if self.state.stage == StageView::ModelSetup {
                            "Close Setup"
                        } else {
                            "Models"
                        };
                        let setup_btn = ui.add_enabled(
                            self.state.can_toggle_model_setup(),
                            egui::Button::new(setup_label),
                        );
                        if setup_btn.clicked() {
                            if self.state.stage == StageView::ModelSetup && self.state.models_ready
                            {
                                self.state.stage = if self.state.scene_result.is_some() {
                                    StageView::Viewport3D
                                } else if self.state.mask_editor.is_some() {
                                    StageView::MaskEditor
                                } else {
                                    StageView::Empty
                                };
                            } else {
                                self.state.stage = StageView::ModelSetup;
                            }
                        }

                        ui.add_space(8.0);
                        self.render_device_badge(ui);
                    });
                });
            });
    }

    fn render_device_badge(&self, ui: &mut egui::Ui) {
        let (dot_color, text, tooltip) = device_badge_copy(&self.state.device);

        let badge = EguiFrame::new()
            .fill(CARD_BG)
            .corner_radius(CornerRadius::same(12))
            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
            .inner_margin(egui::Margin::symmetric(10, 4))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                    ui.painter().circle_filled(rect.center(), 4.0, dot_color);
                    ui.label(RichText::new(text).size(12.0).color(TEXT_PRIMARY));
                });
            });
        badge.response.on_hover_text(tooltip);
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("studio_sidebar")
            .resizable(true)
            .default_size(292.0)
            .min_size(260.0)
            .max_size(380.0)
            .frame(
                EguiFrame::new()
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::same(12))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.render_source_controls(ui);
                        ui.add_space(10.0);
                        ui.separator();
                        ui.add_space(10.0);
                        self.render_mode_and_generate(ui);

                        if let Some(scene) = self.state.scene_result.clone() {
                            ui.add_space(10.0);
                            ui.separator();
                            ui.add_space(10.0);
                            self.render_scene_details(ui, &scene);
                        }

                        ui.add_space(10.0);
                        ui.separator();
                        ui.add_space(10.0);
                        self.render_pipeline_progress(ui);
                        self.render_banners(ui);
                    });
            });
    }

    fn render_source_controls(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Source").strong().color(TEXT_PRIMARY));
        ui.label(
            RichText::new(supported_formats_subtitle())
                .size(11.5)
                .color(TEXT_MUTED),
        );
        ui.add_space(6.0);

        let idle = self.state.busy_task.is_none();
        ui.horizontal(|ui| {
            let open_clicked = ui
                .add_enabled(idle, egui::Button::new("Open Photo"))
                .clicked();
            let sample_clicked = ui
                .add_enabled(idle, egui::Button::new("Try Sample"))
                .clicked();

            if open_clicked {
                if let Some(path) = open_image_dialog() {
                    self.open_photo_from_path(path, None);
                }
            }
            if sample_clicked {
                self.load_sample_photo();
            }
        });

        ui.add_space(4.0);
        let dims_label = self
            .state
            .active_photo_dims
            .map(|(w, h)| format!(" ({w} × {h})"))
            .unwrap_or_default();
        ui.label(
            RichText::new(format!("{}{}", self.state.active_photo_name, dims_label))
                .size(12.0)
                .color(TEXT_PRIMARY),
        );
    }

    fn render_mode_and_generate(&mut self, ui: &mut egui::Ui) {
        ui.label(
            RichText::new("Reconstruction Mode")
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.add_space(4.0);

        let mode_locked =
            self.state.busy_task.is_some() || self.state.stage == StageView::MaskEditor;
        ui.add_enabled_ui(!mode_locked, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.state.mode, AppMode::SubjectFocus, "Subject Focus");
                ui.selectable_value(&mut self.state.mode, AppMode::FullScene, "Full Scene");
            });
        });

        ui.add_space(8.0);
        ui.label(RichText::new("Compute Device").strong().color(TEXT_PRIMARY));
        ui.add_space(4.0);
        let mut selected_device = self.state.compute_device;
        ui.add_enabled_ui(self.state.busy_task.is_none(), |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut selected_device,
                    ComputeDevice::Auto,
                    "Auto (GPU → CPU)",
                );
                ui.selectable_value(&mut selected_device, ComputeDevice::Cpu, "CPU Only");
            });
        });
        if selected_device != self.state.compute_device {
            if let Some(cmd) = self.state.set_compute_device(selected_device) {
                self.worker.send(cmd);
            }
        }
        if self.state.compute_device == ComputeDevice::Cpu {
            ui.label(
                RichText::new("Forces CPU for all models (slower, avoids low-VRAM GPU issues).")
                    .size(11.0)
                    .color(TEXT_MUTED),
            );
        }

        ui.add_space(8.0);
        if let Some(active) = self.state.busy_task {
            let task_label = match active {
                ActiveTask::CheckingModels => "Checking models…",
                ActiveTask::DownloadingModels => "Downloading models…",
                ActiveTask::ImportingModels => "Importing models…",
                ActiveTask::Segmenting => "Segmenting subject…",
                ActiveTask::Reconstructing => "Reconstructing 3D…",
                ActiveTask::ExportingSplat => "Writing .splat…",
                ActiveTask::ExportingPly => "Exporting .ply…",
                ActiveTask::ExportingMp4 => "Encoding loop .mp4…",
            };
            ui.label(RichText::new(task_label).size(12.0).color(ACCENT_EMERALD));
            if let Some(pct) = self.state.progress_pct {
                ui.add(egui::ProgressBar::new(f32::from(pct) / 100.0).show_percentage());
            } else {
                ui.add(egui::ProgressBar::new(0.0).animate(true));
            }

            let cancellable = matches!(
                active,
                ActiveTask::DownloadingModels
                    | ActiveTask::Segmenting
                    | ActiveTask::Reconstructing
                    | ActiveTask::ExportingMp4
            );
            if cancellable {
                ui.add_space(4.0);
                let cancel_label = if self.state.cancelling {
                    "Cancelling…"
                } else {
                    "Cancel"
                };
                if ui
                    .add_enabled(!self.state.cancelling, egui::Button::new(cancel_label))
                    .clicked()
                {
                    self.worker.cancel_active();
                    self.state.cancelling = true;
                    self.state.status_message = "Cancelling…".to_string();
                }
            }
        } else {
            let can_generate = self.state.models_ready
                && self.state.active_photo_path.is_some()
                && self.state.stage != StageView::MaskEditor;
            let btn = ui.add_enabled(
                can_generate,
                egui::Button::new(RichText::new("Generate Scene").strong())
                    .min_size(Vec2::new(ui.available_width(), 32.0)),
            );
            if btn.clicked() {
                if let Some(cmd) = self.state.generate_scene_command() {
                    self.worker.send(cmd);
                }
            }
            if !self.state.models_ready {
                ui.label(
                    RichText::new("Finish Model Setup before generating a scene.")
                        .size(11.0)
                        .color(ACCENT_AMBER),
                );
            } else if self.state.stage == StageView::MaskEditor {
                ui.label(
                    RichText::new("Refine the mask on the right, then click Reconstruct 3D.")
                        .size(11.0)
                        .color(TEXT_MUTED),
                );
            }
        }
    }

    fn render_scene_details(&self, ui: &mut egui::Ui, scene: &SceneResult) {
        ui.label(RichText::new("Scene Details").strong().color(TEXT_PRIMARY));
        ui.add_space(4.0);
        let total_s: f32 = self.state.stage_timings.iter().map(|t| t.seconds).sum();
        egui::Grid::new("scene_details_grid")
            .num_columns(2)
            .spacing([12.0, 4.0])
            .show(ui, |ui| {
                ui.label(RichText::new("Preview splats").color(TEXT_MUTED));
                ui.label(format_count(scene.packed.splat_count));
                ui.end_row();

                ui.label(RichText::new("Predicted").color(TEXT_MUTED));
                ui.label(format_count(scene.merged.len()));
                ui.end_row();

                ui.label(RichText::new("Resolution").color(TEXT_MUTED));
                ui.label(format!("{} × {}", scene.packed.width, scene.packed.height));
                ui.end_row();

                ui.label(RichText::new("Pipeline time").color(TEXT_MUTED));
                ui.label(format_duration(total_s));
                ui.end_row();
            });
    }

    fn render_pipeline_progress(&self, ui: &mut egui::Ui) {
        ui.label(
            RichText::new("Pipeline Progress")
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.label(
            RichText::new(&self.state.status_message)
                .size(11.5)
                .color(TEXT_MUTED),
        );
        ui.add_space(6.0);

        let display_mode = self.state.last_pipeline_mode.unwrap_or(self.state.mode);
        let stages = AppState::stage_definitions(display_mode);

        let mut total_s = 0.0_f32;
        let mut slowest: Option<(&str, f32)> = None;

        for &(id, label) in stages {
            let completed = self.state.stage_timings.iter().find(|t| t.stage == id);
            let is_active = self.state.current_stage.as_deref() == Some(id);

            let (icon, color, time_str) = if let Some(t) = completed {
                total_s += t.seconds;
                if slowest.is_none_or(|(_, s)| t.seconds > s) {
                    slowest = Some((label, t.seconds));
                }
                ("✓", ACCENT_EMERALD, format_duration(t.seconds))
            } else if is_active {
                let elapsed = self
                    .state
                    .stage_started_at
                    .map(|t0| t0.elapsed().as_secs_f32())
                    .unwrap_or(0.0);
                ("●", ACCENT_AMBER, format_duration(elapsed))
            } else {
                ("○", TEXT_MUTED, "—".to_string())
            };

            ui.horizontal(|ui| {
                ui.label(RichText::new(icon).color(color));
                ui.label(RichText::new(label).color(if is_active {
                    TEXT_PRIMARY
                } else {
                    TEXT_MUTED
                }));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(RichText::new(time_str).monospace().size(11.5).color(color));
                });
            });
        }

        if let Some((slow_label, slow_s)) = slowest {
            if self.state.current_stage.is_none() {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!(
                        "Total {} · Slowest: {slow_label} ({})",
                        format_duration(total_s),
                        format_duration(slow_s)
                    ))
                    .size(11.0)
                    .color(TEXT_MUTED),
                );
            }
        }
    }

    fn render_banners(&mut self, ui: &mut egui::Ui) {
        if let Some(err) = self.state.error_banner.clone() {
            ui.add_space(8.0);
            EguiFrame::new()
                .fill(Color32::from_rgb(56, 20, 26))
                .stroke(Stroke::new(1.0, ACCENT_RED))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.horizontal_top(|ui| {
                        ui.label(RichText::new(err).size(12.0).color(TEXT_PRIMARY));
                        if ui.small_button("×").clicked() {
                            self.state.error_banner = None;
                        }
                    });
                });
        }

        if let Some(info) = self.state.info_banner.clone() {
            ui.add_space(6.0);
            EguiFrame::new()
                .fill(CARD_BG)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.horizontal_top(|ui| {
                        ui.label(RichText::new(info).size(12.0).color(TEXT_PRIMARY));
                        if ui.small_button("×").clicked() {
                            self.state.info_banner = None;
                        }
                    });
                });
        }
    }

    fn render_footer_export_bar(&mut self, ui: &mut egui::Ui) {
        if self.state.stage != StageView::Viewport3D || self.state.scene_result.is_none() {
            return;
        }
        let Some(scene) = self.state.scene_result.clone() else {
            return;
        };
        let idle = self.state.busy_task.is_none();
        let zoom = self.state.camera.zoom;

        egui::Panel::bottom("export_footer")
            .frame(
                EguiFrame::new()
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::symmetric(14, 8))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(zoom > MIN_ZOOM + 0.001, egui::Button::new(" - "))
                        .clicked()
                    {
                        let (nz, np) = zoom_around_point(
                            self.state.camera.pan,
                            self.state.camera.zoom,
                            1.0 / 1.25,
                            [0.0, 0.0],
                        );
                        self.state.camera.zoom = nz;
                        self.state.camera.pan = np;
                    }
                    if ui
                        .button(format!("{:.0}%", zoom * 100.0))
                        .on_hover_text("Reset zoom to 100%")
                        .clicked()
                    {
                        self.state.camera.zoom = 1.0;
                        self.state.camera.pan = [0.0, 0.0];
                    }
                    if ui
                        .add_enabled(zoom < MAX_ZOOM - 0.001, egui::Button::new(" + "))
                        .clicked()
                    {
                        let (nz, np) = zoom_around_point(
                            self.state.camera.pan,
                            self.state.camera.zoom,
                            1.25,
                            [0.0, 0.0],
                        );
                        self.state.camera.zoom = nz;
                        self.state.camera.pan = np;
                    }
                    if ui.button("Reset view").clicked() {
                        self.state.camera = CameraState::default();
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let stem = self
                            .state
                            .active_photo_path
                            .as_ref()
                            .and_then(|p| p.file_stem())
                            .and_then(|s| s.to_str())
                            .unwrap_or("scene");

                        let video_label = match self.state.video_progress {
                            Some((done, total))
                                if self.state.busy_task == Some(ActiveTask::ExportingMp4) =>
                            {
                                format!("Exporting MP4… {done}/{total}")
                            }
                            _ => "Download loop video".to_string(),
                        };
                        if ui
                            .add_enabled(idle, egui::Button::new(video_label))
                            .clicked()
                        {
                            if let Some(out_path) = rfd::FileDialog::new()
                                .set_file_name(format!("{stem}-loop.mp4"))
                                .add_filter("MP4 Video", &["mp4"])
                                .save_file()
                            {
                                self.state.busy_task = Some(ActiveTask::ExportingMp4);
                                self.state.cancelling = false;
                                self.state.video_progress = Some((0, 120));
                                self.state.progress_pct = Some(0);
                                self.state.error_banner = None;
                                self.worker.send(WorkerCommand::ExportMp4 {
                                    scene: Arc::new(scene.packed.clone()),
                                    out_path,
                                    config: VideoConfig::default(),
                                });
                            }
                        }

                        if ui
                            .add_enabled(idle, egui::Button::new("Export .ply"))
                            .clicked()
                        {
                            if let Some(out_path) = rfd::FileDialog::new()
                                .set_file_name(format!("{stem}.ply"))
                                .add_filter("3DGS PLY", &["ply"])
                                .save_file()
                            {
                                self.state.busy_task = Some(ActiveTask::ExportingPly);
                                self.state.cancelling = false;
                                self.state.progress_pct = None;
                                self.state.error_banner = None;
                                self.worker.send(WorkerCommand::ExportPly {
                                    merged: Arc::new(scene.merged.clone()),
                                    width: scene.packed.width,
                                    height: scene.packed.height,
                                    focal: scene.packed.focal,
                                    out_path,
                                });
                            }
                        }

                        if ui
                            .add_enabled(idle, egui::Button::new("Export .splat"))
                            .clicked()
                        {
                            if let Some(out_path) = rfd::FileDialog::new()
                                .set_file_name(format!("{stem}.splat"))
                                .add_filter("3D Splat", &["splat"])
                                .save_file()
                            {
                                self.state.busy_task = Some(ActiveTask::ExportingSplat);
                                self.state.cancelling = false;
                                self.state.progress_pct = None;
                                self.state.error_banner = None;
                                self.worker.send(WorkerCommand::ExportSplat {
                                    scene: Arc::new(scene.packed.clone()),
                                    out_path,
                                });
                            }
                        }
                    });
                });
            });
    }

    fn render_main_stage(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default()
            .frame(
                EguiFrame::new()
                    .fill(BG_DARK)
                    .inner_margin(egui::Margin::same(12)),
            )
            .show(ui, |ui| match self.state.stage {
                StageView::ModelSetup => self.render_model_setup(ui),
                StageView::Empty => self.render_empty_stage(ui),
                StageView::MaskEditor => self.render_mask_editor(ui),
                StageView::Viewport3D => self.render_viewport_3d(ui),
            });
    }

    fn render_model_setup(&mut self, ui: &mut egui::Ui) {
        ui.vertical(|ui| {
            ui.heading(RichText::new("First-Run Model Setup").color(TEXT_PRIMARY));
            ui.label(
                RichText::new(
                    "Splat Studio runs BiRefNet, LaMa, and MoGe-2 locally via ONNX Runtime.",
                )
                .color(TEXT_MUTED),
            );
            ui.add_space(10.0);

            if self.state.has_unconfigured_urls && !self.state.models_ready {
                EguiFrame::new()
                    .fill(Color32::from_rgb(56, 42, 16))
                    .stroke(Stroke::new(1.0, ACCENT_AMBER))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(
                                "No download URLs are configured in manifest.json. \
                                 Click 'Import local models folder' to load birefnet.onnx, lama.onnx, and moge2.onnx, \
                                 or set `url` / `mirror_urls` in config.json and click 'Check / Retry Download'.",
                            )
                            .color(TEXT_PRIMARY),
                        );
                    });
                ui.add_space(8.0);
            }

            let ctx = ui.ctx().clone();
            EguiFrame::new()
                .fill(CARD_BG)
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::same(12))
                .show(ui, |ui| {
                    egui::Grid::new("model_setup_grid")
                        .num_columns(4)
                        .spacing([18.0, 10.0])
                        .show(ui, |ui| {
                            ui.label(RichText::new("Model").strong());
                            ui.label(RichText::new("Size").strong());
                            ui.label(RichText::new("Status").strong());
                            ui.label(RichText::new("Manual Link").strong());
                            ui.end_row();

                            for (entry, st) in &self.state.model_statuses {
                                ui.label(&entry.filename);
                                ui.label(format_bytes(entry.bytes));
                                match st {
                                    ModelState::Ready => {
                                        ui.label(RichText::new("Ready").color(ACCENT_EMERALD));
                                    }
                                    ModelState::Missing => {
                                        ui.label(RichText::new("Missing").color(ACCENT_AMBER));
                                    }
                                    ModelState::Corrupted(msg) => {
                                        ui.label(RichText::new("Corrupted").color(ACCENT_RED))
                                            .on_hover_text(msg);
                                    }
                                }

                                let url = self
                                    .state
                                    .download_urls
                                    .iter()
                                    .find(|(id, _)| *id == entry.id)
                                    .map(|(_, u)| u.as_str())
                                    .unwrap_or("");
                                if url.is_empty() {
                                    ui.label(RichText::new("Not configured").color(TEXT_MUTED));
                                } else if ui.button("Download in Browser").clicked() {
                                    ctx.open_url(OpenUrl::new_tab(url.to_string()));
                                }
                                ui.end_row();
                            }
                        });
                });

            if let Some(prog) = self.state.download_progress {
                ui.add_space(10.0);
                let frac = if prog.total_bytes > 0 {
                    (prog.downloaded_bytes as f32 / prog.total_bytes as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                ui.add(egui::ProgressBar::new(frac).show_percentage());
                let speed = self
                    .state
                    .download_speed_bps
                    .map(|bps| format!("{:.1} MB/s", bps / (1024.0 * 1024.0)))
                    .unwrap_or_else(|| "—".to_string());
                let eta = self
                    .state
                    .download_eta_s
                    .map(|s| format_duration(s as f32))
                    .unwrap_or_else(|| "—".to_string());
                ui.label(
                    RichText::new(format!(
                        "{}: {} / {} · {} · ETA {}",
                        prog.model,
                        format_bytes(prog.downloaded_bytes),
                        format_bytes(prog.total_bytes),
                        speed,
                        eta
                    ))
                    .size(12.0)
                    .color(TEXT_MUTED),
                );
            }

            ui.add_space(12.0);
            let idle = self.state.busy_task.is_none();
            ui.horizontal(|ui| {
                let can_download = self.state.can_check_or_retry_download();
                if ui
                    .add_enabled(can_download, egui::Button::new("Check / Retry Download"))
                    .clicked()
                {
                    if let Some(cmd) = self.state.retry_model_check_command() {
                        self.worker.send(cmd);
                    }
                }

                if ui
                    .add_enabled(idle, egui::Button::new("Import local models folder"))
                    .clicked()
                {
                    if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                        self.state.busy_task = Some(ActiveTask::ImportingModels);
                        self.state.cancelling = false;
                        self.state.error_banner = None;
                        self.worker.send(WorkerCommand::ImportModelsFolder(folder));
                    }
                }

                if self.state.busy_task == Some(ActiveTask::DownloadingModels) {
                    let cancel_label = if self.state.cancelling {
                        "Cancelling…"
                    } else {
                        "Cancel Download"
                    };
                    if ui
                        .add_enabled(!self.state.cancelling, egui::Button::new(cancel_label))
                        .clicked()
                    {
                        self.worker.cancel_active();
                        self.state.cancelling = true;
                        self.state.status_message = "Cancelling…".to_string();
                    }
                }

                if self.state.models_ready && ui.button("Continue to Studio").clicked() {
                    self.state.stage = StageView::Empty;
                }
            });

            ui.add_space(10.0);
            if let Some(dir) = &self.state.models_dir {
                ui.label(
                    RichText::new(format!("Models folder: {}", dir.display()))
                        .size(11.5)
                        .color(TEXT_MUTED),
                );
            }
            if let Some(cfg) = &self.state.config_path {
                ui.label(
                    RichText::new(format!("Override config: {}", cfg.display()))
                        .size(11.5)
                        .color(TEXT_MUTED),
                );
            }
        });
    }

    fn render_empty_stage(&mut self, ui: &mut egui::Ui) {
        if self.draw_preview_photo(ui, 8.0) {
            return;
        }

        let avail = ui.available_rect_before_wrap();
        ui.scope_builder(egui::UiBuilder::new().max_rect(avail), |ui| {
            ui.centered_and_justified(|ui| {
                EguiFrame::new()
                    .fill(CARD_BG)
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(egui::Margin::same(28))
                    .show(ui, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.heading(
                                RichText::new("Turn a photo into an interactive 3D scene")
                                    .color(TEXT_PRIMARY),
                            );
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(
                                    "Drag and drop a photo here (JPEG, PNG, WebP, HEIC, TIFF, BMP, GIF), or choose a sample.",
                                )
                                .color(TEXT_MUTED),
                            );
                            ui.add_space(14.0);
                            ui.horizontal(|ui| {
                                if ui.button("Open Photo").clicked() {
                                    if let Some(path) = open_image_dialog() {
                                        self.open_photo_from_path(path, None);
                                    }
                                }
                                if ui.button("Try Sample").clicked() {
                                    self.load_sample_photo();
                                }
                            });
                        });
                    });
            });
        });
    }

    fn render_mask_editor(&mut self, ui: &mut egui::Ui) {
        if self.state.show_no_subject_banner {
            let mut switch_full = false;
            EguiFrame::new()
                .fill(Color32::from_rgb(56, 42, 16))
                .stroke(Stroke::new(1.0, ACCENT_AMBER))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(
                                "No clear subject detected. Paint the subject manually or switch to Full Scene.",
                            )
                            .color(TEXT_PRIMARY),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add_enabled(
                                    self.state.busy_task.is_none(),
                                    egui::Button::new("Switch to Full Scene"),
                                )
                                .clicked()
                            {
                                switch_full = true;
                            }
                        });
                    });
                });
            ui.add_space(6.0);
            if switch_full {
                if let Some(cmd) = self.state.switch_to_full_scene_command() {
                    self.worker.send(cmd);
                }
                return;
            }
        }

        // Ctrl+Z (Windows) / Cmd+Z (macOS) undo shortcut while mask editor is active and idle
        if self.state.busy_task.is_none()
            && ui.input(|i| i.modifiers.command && i.key_pressed(Key::Z))
        {
            self.state.undo_mask_edit();
        }

        let canvas_avail = ui.available_rect_before_wrap();

        let mut stroke_ended = false;
        let mut img_dims = (1u32, 1u32);
        let mut hover_tool = MaskTool::Add;
        let mut hover_brush = 24.0_f32;

        if let Some(editor) = &mut self.state.mask_editor {
            img_dims = (editor.width().max(1), editor.height().max(1));
            hover_tool = editor.tool();
            hover_brush = editor.brush_size();
            let rev = editor.preview_revision();
            if self.mask_texture.is_none() || self.mask_tex_revision != rev {
                let (pw, ph) = editor.preview_dims();
                let rgba = editor.render_preview_rgba();
                let img = build_preview_color_image(pw, ph, rgba);
                if let Some(tex) = &mut self.mask_texture {
                    tex.set(img, TextureOptions::LINEAR);
                } else {
                    self.mask_texture = Some(ui.ctx().load_texture(
                        "mask_editor_preview",
                        img,
                        TextureOptions::LINEAR,
                    ));
                }
                self.mask_tex_revision = rev;
            }
        }

        let img_rect = fit_aspect_rect(canvas_avail, img_dims.0, img_dims.1);
        ui.allocate_rect(canvas_avail, Sense::hover());
        ui.painter().rect_filled(canvas_avail, 6.0, BG_DARK);

        let canvas_resp = ui.interact(
            img_rect,
            egui::Id::unique("mask_canvas_interact"),
            Sense::click_and_drag(),
        );
        if let Some(tex) = &self.mask_texture {
            ui.painter().image(
                tex.id(),
                img_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }

        let idle = self.state.busy_task.is_none();
        if idle {
            let map_clamped = |pos: Pos2| -> (f32, f32) {
                let w = img_dims.0 as f32;
                let h = img_dims.1 as f32;
                let ix = (((pos.x - img_rect.min.x) / img_rect.width().max(1.0)) * w)
                    .clamp(0.0, (w - 1.0).max(0.0));
                let iy = (((pos.y - img_rect.min.y) / img_rect.height().max(1.0)) * h)
                    .clamp(0.0, (h - 1.0).max(0.0));
                (ix, iy)
            };

            if canvas_resp.drag_started_by(PointerButton::Primary) {
                if let Some(pos) = canvas_resp.interact_pointer_pos() {
                    if img_rect.contains(pos) {
                        let (ix, iy) = map_clamped(pos);
                        if let Some(editor) = &mut self.state.mask_editor {
                            editor.hover_pt = Some((ix, iy));
                            editor.begin_stroke(ix, iy);
                        }
                    }
                }
            } else if canvas_resp.dragged_by(PointerButton::Primary) {
                if let Some(pos) = canvas_resp.interact_pointer_pos() {
                    let (ix, iy) = map_clamped(pos);
                    if let Some(editor) = &mut self.state.mask_editor {
                        editor.hover_pt = Some((ix, iy));
                        editor.stroke_to(ix, iy);
                    }
                }
            } else if canvas_resp.clicked_by(PointerButton::Primary) {
                if let Some(pos) = canvas_resp.interact_pointer_pos() {
                    if img_rect.contains(pos) {
                        let (ix, iy) = map_clamped(pos);
                        if let Some(editor) = &mut self.state.mask_editor {
                            editor.begin_stroke(ix, iy);
                            editor.end_stroke();
                            stroke_ended = true;
                        }
                    }
                }
            }

            if let Some(hover_pos) = canvas_resp.hover_pos() {
                if img_rect.contains(hover_pos) && img_rect.width() > 0.0 && img_rect.height() > 0.0
                {
                    let (ix, iy) = map_clamped(hover_pos);
                    if let Some(editor) = &mut self.state.mask_editor {
                        editor.hover_pt = Some((ix, iy));
                    }
                    let scale = img_rect.width() / img_dims.0 as f32;
                    let screen_radius = (hover_brush * 0.5 * scale).max(1.5);
                    let ring_color = match hover_tool {
                        MaskTool::Add => Color32::from_rgb(119, 214, 173),
                        MaskTool::Erase => Color32::from_rgb(255, 107, 107),
                    };
                    ui.painter().circle_stroke(
                        hover_pos,
                        screen_radius,
                        Stroke::new(1.5, ring_color),
                    );
                    ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
                }
            } else if !canvas_resp.dragged() {
                if let Some(editor) = &mut self.state.mask_editor {
                    editor.hover_pt = None;
                }
            }

            if canvas_resp.drag_stopped() {
                if let Some(editor) = &mut self.state.mask_editor {
                    editor.end_stroke();
                    stroke_ended = true;
                }
            }
        }

        if stroke_ended {
            self.state.update_no_subject_from_editor();
        }
    }

    fn render_mask_footer_bar(&mut self, ui: &mut egui::Ui) {
        if self.state.stage != StageView::MaskEditor || self.state.mask_editor.is_none() {
            return;
        }
        let mut trigger_reconstruct = false;
        let mut trigger_switch_full = false;
        let mut update_no_subject = false;
        let idle = self.state.busy_task.is_none();

        egui::Panel::bottom("mask_toolbar_panel")
            .frame(
                EguiFrame::new()
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::symmetric(14, 10))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| {
                ui.add_enabled_ui(idle, |ui| {
                    if let Some(editor) = &mut self.state.mask_editor {
                        ui.horizontal_wrapped(|ui| {
                            let mut view = editor.view();
                            ui.selectable_value(&mut view, MaskView::Overlay, "Overlay");
                            ui.selectable_value(&mut view, MaskView::Cutout, "Cutout");
                            editor.set_view(view);

                            ui.separator();

                            let mut tool = editor.tool();
                            ui.selectable_value(&mut tool, MaskTool::Add, "Add");
                            ui.selectable_value(&mut tool, MaskTool::Erase, "Erase");
                            editor.set_tool(tool);

                            ui.separator();

                            let mut inpaint = editor.inpaint_bg();
                            ui.selectable_value(&mut inpaint, true, "Inpaint");
                            ui.selectable_value(&mut inpaint, false, "No inpaint");
                            editor.set_inpaint_bg(inpaint);

                            ui.separator();

                            if ui
                                .add_enabled(editor.can_undo(), egui::Button::new("Undo"))
                                .clicked()
                                && editor.undo()
                            {
                                update_no_subject = true;
                            }
                            let can_reset = editor.is_dirty()
                                || editor.edge_grow() != 0
                                || editor.edge_feather() != 1;
                            if ui
                                .add_enabled(can_reset, egui::Button::new("Reset"))
                                .clicked()
                            {
                                editor.reset();
                                editor.set_edge_params(0, 1);
                                update_no_subject = true;
                            }

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui
                                    .button(RichText::new("Reconstruct 3D").strong())
                                    .clicked()
                                {
                                    trigger_reconstruct = true;
                                }
                                if ui.button("Switch to Full Scene").clicked() {
                                    trigger_switch_full = true;
                                }
                            });
                        });

                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            let mut brush = editor.brush_size();
                            ui.label("Brush:");
                            if ui
                                .add(egui::Slider::new(&mut brush, 4.0..=80.0).suffix(" px"))
                                .changed()
                            {
                                editor.set_brush_size(brush);
                            }

                            ui.add_space(10.0);
                            let mut grow = editor.edge_grow();
                            ui.label("Edge grow:");
                            if ui
                                .add(egui::Slider::new(&mut grow, -10..=10).suffix(" px"))
                                .changed()
                            {
                                editor.set_edge_params(grow, editor.edge_feather());
                            }

                            ui.add_space(10.0);
                            let mut feather = editor.edge_feather();
                            ui.label("Edge softness:");
                            if ui
                                .add(egui::Slider::new(&mut feather, 0..=10).suffix(" px"))
                                .changed()
                            {
                                editor.set_edge_params(editor.edge_grow(), feather);
                            }
                        });
                    }
                });
            });

        if update_no_subject {
            self.state.update_no_subject_from_editor();
        }
        if trigger_reconstruct {
            if let Some(cmd) = self.state.reconstruct_layered_command() {
                self.worker.send(cmd);
            }
        } else if trigger_switch_full {
            if let Some(cmd) = self.state.switch_to_full_scene_command() {
                self.worker.send(cmd);
            }
        }
    }

    fn render_viewport_3d(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.state.viewing_photo_in_scene, false, "3D Scene");
            ui.selectable_value(&mut self.state.viewing_photo_in_scene, true, "Photo");
            ui.add_space(12.0);
            let help = if self.state.viewing_photo_in_scene {
                "Switch to 3D Scene to explore depth"
            } else {
                "Drag for depth · Scroll to zoom · Shift+Drag or Right-Drag to pan · Arrows/Home"
            };
            ui.label(RichText::new(help).size(11.5).color(TEXT_MUTED));
        });
        ui.add_space(6.0);

        if self.state.viewing_photo_in_scene {
            self.draw_preview_photo(ui, 6.0);
            return;
        }

        let rect = ui.available_rect_before_wrap();
        if rect.width() <= 2.0 || rect.height() <= 2.0 {
            return;
        }

        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        ui.painter().rect_filled(rect, 0.0, BG_DARK);

        if let Some(scene) = self.state.scene_result.clone() {
            self.handle_viewport_camera_input(ui, &response, rect, &scene);

            let cb = egui_wgpu::Callback::new_paint_callback(
                rect,
                SplatViewportCallback {
                    rect,
                    camera: self.state.camera,
                    scene: Some(scene),
                    scene_id: self.state.scene_id,
                    target_format: self.target_format,
                },
            );
            ui.painter().add(cb);
        }
    }

    fn handle_viewport_camera_input(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        rect: Rect,
        scene: &SceneResult,
    ) {
        if response.double_clicked() {
            self.state.camera = CameraState::default();
            self.viewport_drag = None;
            return;
        }

        let ppp = ui.ctx().pixels_per_point();
        let vp_w = (rect.width() * ppp).round().max(1.0) as u32;
        let vp_h = (rect.height() * ppp).round().max(1.0) as u32;
        let fit = fit_scale(scene.packed.width, scene.packed.height, vp_w, vp_h);
        let focal_base = (scene.packed.focal * fit).max(1.0);

        if response.drag_started() {
            if let Some(pos) = response.interact_pointer_pos() {
                let is_pan = ui.input(|i| {
                    i.pointer.button_down(PointerButton::Secondary)
                        || i.pointer.button_down(PointerButton::Middle)
                        || (i.pointer.button_down(PointerButton::Primary) && i.modifiers.shift)
                });
                self.viewport_drag = Some(if is_pan {
                    ViewportDrag::Pan {
                        origin_pos: pos,
                        start_pan: self.state.camera.pan,
                    }
                } else {
                    ViewportDrag::Tilt {
                        origin_pos: pos,
                        start_yaw: self.state.camera.yaw,
                        start_pitch: self.state.camera.pitch,
                    }
                });
            }
        }

        if response.dragged() {
            ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
            if let (Some(drag), Some(pos)) = (self.viewport_drag, response.interact_pointer_pos()) {
                match drag {
                    ViewportDrag::Pan {
                        origin_pos,
                        start_pan,
                    } => {
                        let dx = (pos.x - origin_pos.x) / rect.width().max(1.0);
                        let dy = (pos.y - origin_pos.y) / rect.height().max(1.0);
                        self.state.camera.pan = clamp_pan(
                            [start_pan[0] + dx, start_pan[1] + dy],
                            self.state.camera.zoom,
                        );
                    }
                    ViewportDrag::Tilt {
                        origin_pos,
                        start_yaw,
                        start_pitch,
                    } => {
                        let focal_zoom = (focal_base * self.state.camera.zoom).max(1.0);
                        let dx_px = (pos.x - origin_pos.x) * ppp;
                        let dy_px = (pos.y - origin_pos.y) * ppp;
                        let raw_yaw = start_yaw - dx_px.atan2(focal_zoom);
                        let raw_pitch = start_pitch - dy_px.atan2(focal_zoom);
                        let (yaw, pitch) = clamp_tilt(raw_yaw, raw_pitch, vp_w, vp_h, focal_base);
                        self.state.camera.yaw = yaw;
                        self.state.camera.pitch = pitch;
                    }
                }
            }
        } else if response.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::Grab);
        }

        if response.drag_stopped() {
            self.viewport_drag = None;
        }

        if response.hovered() {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.1 {
                let anchor = if let Some(h) = response.hover_pos() {
                    [
                        (h.x - rect.left()) / rect.width().max(1.0) - 0.5,
                        (h.y - rect.top()) / rect.height().max(1.0) - 0.5,
                    ]
                } else {
                    [0.0, 0.0]
                };
                let factor = (scroll_y * 0.0025).exp();
                let (nz, np) = zoom_around_point(
                    self.state.camera.pan,
                    self.state.camera.zoom,
                    factor,
                    anchor,
                );
                self.state.camera.zoom = nz;
                self.state.camera.pan = np;
            }
        }

        if !ui.ctx().egui_wants_keyboard_input() {
            let step = PI / 90.0;
            ui.input(|i| {
                let mut dyaw = 0.0_f32;
                let mut dpitch = 0.0_f32;
                if i.key_pressed(Key::ArrowLeft) {
                    dyaw -= step;
                }
                if i.key_pressed(Key::ArrowRight) {
                    dyaw += step;
                }
                if i.key_pressed(Key::ArrowUp) {
                    dpitch -= step;
                }
                if i.key_pressed(Key::ArrowDown) {
                    dpitch += step;
                }
                if dyaw != 0.0 || dpitch != 0.0 {
                    let (y, p) = clamp_tilt(
                        self.state.camera.yaw + dyaw,
                        self.state.camera.pitch + dpitch,
                        vp_w,
                        vp_h,
                        focal_base,
                    );
                    self.state.camera.yaw = y;
                    self.state.camera.pitch = p;
                }
                if i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals) {
                    let (nz, np) = zoom_around_point(
                        self.state.camera.pan,
                        self.state.camera.zoom,
                        1.1,
                        [0.0, 0.0],
                    );
                    self.state.camera.zoom = nz;
                    self.state.camera.pan = np;
                }
                if i.key_pressed(Key::Minus) {
                    let (nz, np) = zoom_around_point(
                        self.state.camera.pan,
                        self.state.camera.zoom,
                        1.0 / 1.1,
                        [0.0, 0.0],
                    );
                    self.state.camera.zoom = nz;
                    self.state.camera.pan = np;
                }
                if i.key_pressed(Key::Home) {
                    self.state.camera = CameraState::default();
                }
            });
        }
    }

    fn draw_preview_photo(&mut self, ui: &mut egui::Ui, rounding: f32) -> bool {
        let Some(preview) = self.state.preview_photo.as_ref() else {
            return false;
        };
        if self.preview_texture.is_none()
            || self.preview_tex_revision != self.state.preview_revision
        {
            let img = build_rgb_color_image(preview);
            if let Some(tex) = &mut self.preview_texture {
                tex.set(img, TextureOptions::LINEAR);
            } else {
                self.preview_texture = Some(ui.ctx().load_texture(
                    "source_photo_preview",
                    img,
                    TextureOptions::LINEAR,
                ));
            }
            self.preview_tex_revision = self.state.preview_revision;
        }
        let avail = ui.available_rect_before_wrap();
        let draw_rect = fit_aspect_rect(avail, preview.width, preview.height);
        ui.painter().rect_filled(avail, rounding, BG_DARK);
        if let Some(tex) = &self.preview_texture {
            ui.painter().image(
                tex.id(),
                draw_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        ui.allocate_rect(avail, Sense::hover());
        true
    }
}

impl eframe::App for SplatStudioApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.drain_worker_events();
        let ctx = ui.ctx().clone();
        self.handle_drag_and_drop(&ctx);

        if self.state.stage_started_at.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }

        self.render_top_bar(ui);
        self.render_sidebar(ui);
        self.render_mask_footer_bar(ui);
        self.render_footer_export_bar(ui);
        self.render_main_stage(ui);

        if self.state.mask_editor.is_none() && self.mask_texture.is_some() {
            self.mask_texture = None;
            self.mask_tex_revision = 0;
        }
        if self.state.preview_photo.is_none() && self.preview_texture.is_some() {
            self.preview_texture = None;
            self.preview_tex_revision = 0;
        }
    }

    fn on_exit(&mut self) {
        self.worker.request_shutdown();
    }
}

fn apply_studio_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_DARK;
    visuals.panel_fill = PANEL_BG;
    visuals.extreme_bg_color = BG_DARK;
    visuals.faint_bg_color = CARD_BG;
    visuals.widgets.noninteractive.bg_fill = CARD_BG;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(30, 36, 50);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(40, 49, 68);
    visuals.widgets.active.bg_fill = Color32::from_rgb(46, 58, 80);
    visuals.selection.bg_fill = Color32::from_rgb(16, 128, 92);
    ctx.set_visuals(visuals);
}

fn fit_aspect_rect(bounds: Rect, width: u32, height: u32) -> Rect {
    let bw = bounds.width().max(1.0);
    let bh = bounds.height().max(1.0);
    let iw = width.max(1) as f32;
    let ih = height.max(1) as f32;
    let scale = (bw / iw).min(bh / ih);
    let dw = iw * scale;
    let dh = ih * scale;
    Rect::from_center_size(bounds.center(), Vec2::new(dw, dh))
}

fn downsample_color_image(
    w: usize,
    h: usize,
    dw: usize,
    dh: usize,
    channels: usize,
    data: &[u8],
    map_pixel: impl Fn(&[u8]) -> Color32,
) -> ColorImage {
    let mut pixels = Vec::with_capacity(dw * dh);
    for dy in 0..dh {
        let sy = ((dy * h) / dh).min(h - 1);
        let row = sy * w;
        for dx in 0..dw {
            let sx = ((dx * w) / dw).min(w - 1);
            let off = (row + sx) * channels;
            pixels.push(map_pixel(&data[off..off + channels]));
        }
    }
    ColorImage::new([dw, dh], pixels)
}

/// Convert an [`RgbImage`] into an `egui::ColorImage` clamped to [`MAX_UI_TEXTURE_EDGE`].
pub fn build_rgb_color_image(rgb: &RgbImage) -> ColorImage {
    let w = rgb.width as usize;
    let h = rgb.height as usize;
    if w == 0 || h == 0 || rgb.data.len() != w * h * 3 {
        return ColorImage::filled([1, 1], BG_DARK);
    }
    let (dw_u32, dh_u32) = compute_preview_dims(rgb.width, rgb.height, MAX_UI_TEXTURE_EDGE);
    if (dw_u32, dh_u32) == (rgb.width, rgb.height) {
        let pixels: Vec<Color32> = rgb
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| Color32::from_rgb(c[0], c[1], c[2]))
            .collect();
        return ColorImage::new([w, h], pixels);
    }
    downsample_color_image(w, h, dw_u32 as usize, dh_u32 as usize, 3, &rgb.data, |c| {
        Color32::from_rgb(c[0], c[1], c[2])
    })
}

/// Convert an RGBA8 buffer into an `egui::ColorImage` clamped to [`MAX_UI_TEXTURE_EDGE`].
pub fn build_preview_color_image(width: u32, height: u32, rgba: &[u8]) -> ColorImage {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return ColorImage::filled([1, 1], BG_DARK);
    }
    let (dw_u32, dh_u32) = compute_preview_dims(width, height, MAX_UI_TEXTURE_EDGE);
    if (dw_u32, dh_u32) == (width, height) {
        return ColorImage::from_rgba_unmultiplied([w, h], rgba);
    }
    downsample_color_image(w, h, dw_u32 as usize, dh_u32 as usize, 4, rgba, |c| {
        Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3])
    })
}

fn format_bytes(bytes: u64) -> String {
    if bytes == 0 {
        return "—".to_string();
    }
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else {
        format!("{:.1} MB", b / MB)
    }
}

fn format_duration(seconds: f32) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "—".to_string();
    }
    if seconds < 0.1 {
        "<0.1 s".to_string()
    } else if seconds < 60.0 {
        format!("{seconds:.1} s")
    } else {
        let mins = (seconds / 60.0).floor() as u32;
        let rem = seconds % 60.0;
        format!("{mins}m {rem:.1}s")
    }
}

fn format_count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn supported_formats_subtitle() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "JPEG, PNG, WebP, HEIC, AVIF, TIFF, BMP, GIF · up to 32 MP"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "JPEG, PNG, WebP, TIFF, BMP, GIF · up to 32 MP"
    }
}

fn open_image_dialog() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    const EXTS: &[&str] = &[
        "public.image",
        "jpg",
        "JPG",
        "jpeg",
        "JPEG",
        "jpe",
        "JPE",
        "jfif",
        "JFIF",
        "png",
        "PNG",
        "webp",
        "WEBP",
        "heic",
        "HEIC",
        "heif",
        "HEIF",
        "avif",
        "AVIF",
        "tif",
        "TIF",
        "tiff",
        "TIFF",
        "bmp",
        "BMP",
        "gif",
        "GIF",
        "ico",
        "ICO",
        "tga",
        "TGA",
        "qoi",
        "QOI",
        "pnm",
        "ppm",
        "pgm",
        "pbm",
        "jp2",
        "JP2",
    ];
    #[cfg(not(target_os = "macos"))]
    const EXTS: &[&str] = &[
        "jpg", "jpeg", "jpe", "jfif", "png", "webp", "bmp", "gif", "tif", "tiff", "ico", "tga",
        "qoi", "pnm", "ppm", "pgm", "pbm",
    ];

    rfd::FileDialog::new()
        .add_filter("Images", EXTS)
        .pick_file()
}

/// Launch the native `eframe` desktop window.
pub fn run_app() -> eframe::Result {
    let mut wgpu_setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    wgpu_setup.native_adapter_selector = Some(Arc::new(select_preferred_adapter));

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Splat Studio")
            .with_inner_size([1240.0, 820.0])
            .with_min_inner_size([920.0, 620.0])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(wgpu_setup),
            ..Default::default()
        },
        ..Default::default()
    };

    eframe::run_native(
        "Splat Studio",
        native_options,
        Box::new(|cc| Ok(Box::new(SplatStudioApp::new(cc)))),
    )
}

fn select_preferred_adapter(
    adapters: &[wgpu::Adapter],
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter, String> {
    let rank = |a: &wgpu::Adapter| -> u8 {
        let info = a.get_info();
        let dev = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        };
        let backend = match info.backend {
            wgpu::Backend::Metal | wgpu::Backend::Dx12 => 0,
            wgpu::Backend::Vulkan => 1,
            _ => 2,
        };
        dev * 10 + backend
    };

    adapters
        .iter()
        .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
        .min_by_key(|a| rank(a))
        .cloned()
        .ok_or_else(|| {
            "No compatible Metal, DX12, Vulkan, or fallback wgpu adapter found".to_string()
        })
}

/// Return `(dot_color, badge_label, hover_tooltip)` for the active ONNX execution device.
pub fn device_badge_copy(device: &ExecutionDevice) -> (Color32, String, String) {
    match device {
        ExecutionDevice::DirectMl => (
            ACCENT_EMERALD,
            "GPU: DirectML".to_string(),
            "ONNX Runtime DirectML GPU acceleration (full-resolution LaMa falls back to CPU EP automatically if needed)."
                .to_string(),
        ),
        ExecutionDevice::CoreMl => (
            ACCENT_EMERALD,
            "GPU: CoreML".to_string(),
            "ONNX Runtime CoreML GPU acceleration (CPUAndGPU + MLProgram).".to_string(),
        ),
        ExecutionDevice::CpuDefault => (
            ACCENT_EMERALD,
            cpu_default_label().to_string(),
            cpu_default_tooltip().to_string(),
        ),
        ExecutionDevice::CpuForced => (
            Color32::from_rgb(96, 165, 250),
            "CPU only (manual)".to_string(),
            "Manual CPU mode selected in Compute Device. ONNX inference runs on CPU without attempting GPU acceleration."
                .to_string(),
        ),
        ExecutionDevice::CpuFallback(reason) => (
            ACCENT_AMBER,
            cpu_fallback_label().to_string(),
            cpu_fallback_tooltip(reason),
        ),
    }
}

fn cpu_default_label() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "CPU (Apple Silicon)"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "CPU"
    }
}

fn cpu_default_tooltip() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "ONNX inference runs on Apple Silicon CPU (MLAS/NEON); 3D rendering and video export use Metal and VideoToolbox."
    }
    #[cfg(not(target_os = "macos"))]
    {
        "ONNX inference runs on CPU."
    }
}

fn cpu_fallback_label() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "CPU fallback — CoreML unavailable"
    }
    #[cfg(target_os = "windows")]
    {
        "CPU fallback — DirectML unavailable"
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        "CPU fallback — GPU unavailable"
    }
}

fn cpu_fallback_tooltip(reason: &str) -> String {
    #[cfg(target_os = "macos")]
    {
        format!("CoreML unavailable or failed; running on CPU EP.\nReason: {reason}")
    }
    #[cfg(target_os = "windows")]
    {
        format!("DirectML unavailable or failed; running on CPU EP.\nReason: {reason}")
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        format!("GPU acceleration unavailable or failed; running on CPU EP.\nReason: {reason}")
    }
}
