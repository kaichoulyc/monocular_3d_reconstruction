//! Optical Darkroom modular `eframe`/`egui` + `wgpu` studio UI.

pub mod effects_panel;
pub mod left_dock;
pub mod model_setup;
pub mod point_cloud_panel;
pub mod right_inspector;
pub mod shortcuts;
pub mod telemetry_bar;
pub mod top_bar;
pub mod video_panel;
pub mod viewport_stage;

use std::path::PathBuf;
use std::sync::Arc;

use egui::{Color32, Key};
use splat_infer::ExecutionDevice;
use splat_models::UserConfig;
use splat_render::{CameraState, ObjectDisplayMode, SplatRenderer};

use crate::flow_brush::{show_flow_brush_modal, FlowBrushState};
use crate::mask_canvas::MAX_PREVIEW_EDGE;
use crate::state::{
    apply_hybrid_display_shortcut, is_autosave_or_hybrid_dir, is_supported_image_path, ActiveTask,
    AppState, StageView, ViewTab, WorkerCommand, WorkerEvent, EXAMPLE_DISPLAY_NAME,
    EXAMPLE_WEBP_BYTES,
};
use crate::theme::{apply_optical_darkroom_theme, StudioPalette};
use crate::worker::{ensure_sample_photo_path, validate_image_header, WorkerHandle};

use self::left_dock::render_left_dock;
use self::point_cloud_panel::{
    assign_point_cloud_slot, choose_point_cloud_drop_slot, reset_point_cloud_camera_to_home,
};
use self::right_inspector::render_right_inspector;
use self::shortcuts::{
    is_point_cloud_space_playback_input, is_point_cloud_tab_shortcut, show_shortcuts_dialog,
};
use self::telemetry_bar::render_telemetry_bar;
use self::top_bar::render_top_bar;
use self::viewport_stage::{render_viewport_stage, SplatGpuResource, ViewportResources};

pub const MAX_UI_TEXTURE_EDGE: u32 = MAX_PREVIEW_EDGE;

/// Build an `egui::ColorImage` from an [`RgbImage`], downscaling if its longest edge exceeds `MAX_UI_TEXTURE_EDGE`.
pub fn build_rgb_color_image(rgb: &splat_core::RgbImage) -> egui::ColorImage {
    let bounded = if rgb.width.max(rgb.height) > MAX_UI_TEXTURE_EDGE {
        crate::mask_canvas::downscale_rgb_preview(rgb, MAX_UI_TEXTURE_EDGE)
    } else {
        rgb.clone()
    };
    egui::ColorImage::from_rgb(
        [bounded.width as usize, bounded.height as usize],
        &bounded.data,
    )
}

/// Top-level `eframe::App` driving the Optical Darkroom Splat Studio desktop window.
pub struct SplatStudioApp {
    state: AppState,
    worker: WorkerHandle,
    viewport_res: ViewportResources,
    flow_brush: FlowBrushState,
    flow_brush_scene_dir: Option<PathBuf>,
    wgpu_rs: Option<egui_wgpu::RenderState>,
}

impl SplatStudioApp {
    /// Initialize `SplatStudioApp`, register `wgpu` callback resources, probe bridge, and check models.
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let initial_state = AppState::new();
        apply_optical_darkroom_theme(&cc.egui_ctx, initial_state.theme, initial_state.accent);

        let (gpu, target_format, wgpu_rs) = if let Some(rs) = &cc.wgpu_render_state {
            rs.renderer
                .write()
                .callback_resources
                .insert(SplatGpuResource {
                    renderer: SplatRenderer::new(&rs.device, rs.target_format),
                    uploaded_scene_id: None,
                    sort_wake_cb: None,
                });
            (
                Some((rs.device.clone(), rs.queue.clone())),
                rs.target_format,
                Some(rs.clone()),
            )
        } else {
            (None, wgpu::TextureFormat::Bgra8Unorm, None)
        };

        let mut worker = WorkerHandle::spawn(Some(cc.egui_ctx.clone()), gpu);
        let mut state = initial_state;
        if let Ok(cfg) = UserConfig::load(worker.data_dir()) {
            state.apply_user_config(&cfg);
            apply_optical_darkroom_theme(&cc.egui_ctx, state.theme, state.accent);
        }
        state.busy_task = Some(ActiveTask::CheckingModels);
        // Queue preset loading before model checks so active_cancel stays bound to CheckOrDownloadModels.
        worker.send(WorkerCommand::LoadPointCloudPresets);
        worker.send(WorkerCommand::CheckOrDownloadModels {
            skip_auto_download_if_bridge_ready: true,
        });

        Self {
            state,
            worker,
            viewport_res: ViewportResources::new(target_format),
            flow_brush: FlowBrushState::default(),
            flow_brush_scene_dir: None,
            wgpu_rs,
        }
    }

    fn open_flow_brush(&mut self) {
        let photo_dims = self
            .state
            .preview_photo
            .as_ref()
            .map(|p| (p.width, p.height))
            .or(self.state.active_photo_dims)
            .or_else(|| {
                self.viewport_res
                    .hybrid
                    .as_ref()
                    .map(|hyb| (hyb.image_hw[1], hyb.image_hw[0]))
            })
            .filter(|&(w, h)| w > 0 && h > 0);
        if let Some((w, h)) = photo_dims {
            self.flow_brush.resize_for_photo(w, h);
        }
        let scene_dir = self
            .state
            .hybrid_ui
            .scene_json_path
            .as_ref()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()));
        let scene_changed = scene_dir != self.flow_brush_scene_dir;
        self.flow_brush_scene_dir = scene_dir.clone();
        if let Some(dir) = scene_dir {
            let flow_path = dir.join("flow_map.png");
            match std::fs::read(&flow_path) {
                Ok(bytes) => {
                    if let Err(err) = self.flow_brush.load_png(&bytes) {
                        self.state.error_banner = Some(err);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    if scene_changed {
                        self.flow_brush.clear_for_new_scene();
                    }
                }
                Err(e) => {
                    self.state.error_banner = Some(format!("Failed to read flow_map.png: {e}"));
                }
            }
        } else if scene_changed {
            self.flow_brush.clear_for_new_scene();
        }
    }

    fn drain_worker_events(&mut self) {
        let was_bridge_ready = self.state.bridge_ready();
        let mut newly_bound_scene_refs = Vec::new();
        while let Some(ev) = self.worker.try_recv() {
            if let WorkerEvent::BridgeSceneRefBound(ref sref) = ev {
                newly_bound_scene_refs.push(sref.clone());
            }
            self.state.handle_worker_event(ev);
        }
        if !was_bridge_ready && self.state.bridge_ready() {
            self.worker.send(WorkerCommand::RefreshAutosaves {
                bridge_url: Some(self.state.bridge_url.clone()),
            });
            if let Some(sref) = self.state.hybrid_ui.bridge_scene_ref.clone() {
                if !newly_bound_scene_refs.contains(&sref) {
                    newly_bound_scene_refs.push(sref);
                }
            }
        }
        if self.state.bridge_ready() {
            for sref in newly_bound_scene_refs {
                self.worker.send(WorkerCommand::BridgeFetchEffectsMeta {
                    url: self.state.bridge_url.clone(),
                    scene_ref: sref,
                });
            }
        }
    }

    fn open_photo(&mut self, path: PathBuf) {
        match validate_image_header(&path) {
            Ok((w, h)) => {
                self.state
                    .select_photo(path.clone(), None, Some((w, h)), None);
                self.worker.send(WorkerCommand::LoadPreview(path));
            }
            Err(err) => {
                self.state.error_banner = Some(err);
            }
        }
    }

    fn load_sample_photo(&mut self) {
        let data_dir = self.worker.data_dir().to_path_buf();
        match ensure_sample_photo_path(&data_dir) {
            Ok(path) => {
                let preview = splat_core::read_image_bytes(EXAMPLE_WEBP_BYTES)
                    .ok()
                    .map(|(rgb, _)| rgb);
                let dims = preview.as_ref().map(|p| (p.width, p.height));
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

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        if self.state.busy_task.is_some() {
            return;
        }
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            let path = file.path().to_path_buf();
            if path.is_dir() {
                if is_autosave_or_hybrid_dir(&path) {
                    self.state.busy_task = Some(ActiveTask::LoadingAutosave);
                    self.worker.send(WorkerCommand::LoadAutosaveFolder(path));
                    break;
                }
                self.state.error_banner =
                    Some("Dropped folder is not an autosave or hybrid scene bundle.".to_string());
                continue;
            }
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            if matches!(ext.as_str(), "ply" | "splat" | "spv1") {
                self.state.busy_task = Some(ActiveTask::ImportingScene);
                self.worker.send(WorkerCommand::ImportSceneFile(path));
                break;
            } else if self.state.view_tab == ViewTab::PointCloud {
                if is_supported_image_path(&path) {
                    let slot_idx = choose_point_cloud_drop_slot(&self.state.point_cloud_ui);
                    assign_point_cloud_slot(&mut self.state, &mut self.worker, slot_idx, path);
                } else {
                    self.state.error_banner =
                        Some("Drop a supported image file for Photo A or Photo B.".to_string());
                }
            } else {
                self.open_photo(path);
            }
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let wants_kb = ctx.egui_wants_keyboard_input();
        if wants_kb {
            return;
        }
        ctx.input(|i| {
            let no_mod = !i.modifiers.ctrl && !i.modifiers.command && !i.modifiers.alt;
            if no_mod && i.key_pressed(Key::Num1) {
                self.state.switch_view_tab(ViewTab::Photo);
            }
            if no_mod && i.key_pressed(Key::Num2) {
                self.state.switch_view_tab(ViewTab::Mask);
            }
            if no_mod && i.key_pressed(Key::Num3) {
                self.state.switch_view_tab(ViewTab::Scene);
            }
            if no_mod && i.key_pressed(Key::Num4) {
                self.state.switch_view_tab(ViewTab::Hybrid);
            }
            if is_point_cloud_tab_shortcut(wants_kb, i.modifiers, i.key_pressed(Key::Num5)) {
                self.state.switch_view_tab(ViewTab::PointCloud);
            }
            if is_point_cloud_space_playback_input(
                self.state.view_tab,
                wants_kb,
                i.modifiers,
                i.key_pressed(Key::Space),
            ) {
                let pc = &mut self.state.point_cloud_ui;
                if !pc.playing && pc.progress >= 1.0 - 1e-4 {
                    pc.time_s = 0.0;
                    pc.progress = 0.0;
                }
                pc.playing = !pc.playing;
            }
            if no_mod && i.key_pressed(Key::Z) {
                self.state.zen_mode = !self.state.zen_mode;
            }
            if no_mod && i.key_pressed(Key::OpenBracket) {
                self.state.left_dock_open = !self.state.left_dock_open;
                self.worker
                    .send(WorkerCommand::SaveUserConfig(self.state.to_user_config()));
            }
            if no_mod && i.key_pressed(Key::CloseBracket) {
                self.state.right_inspector_open = !self.state.right_inspector_open;
                self.worker
                    .send(WorkerCommand::SaveUserConfig(self.state.to_user_config()));
            }
            if no_mod && i.key_pressed(Key::Questionmark) {
                self.state.shortcuts_open = !self.state.shortcuts_open;
            }
            if i.key_pressed(Key::Escape) {
                if self.state.view_tab == ViewTab::Mask
                    && (self
                        .state
                        .mask_editor
                        .as_ref()
                        .is_some_and(|ed| ed.has_sam_preview() || !ed.sam_points().is_empty())
                        || !self.state.selected_instance_ids.is_empty())
                {
                    self.state.clear_sam_state();
                    return;
                }
                if self.state.zen_mode {
                    self.state.zen_mode = false;
                } else {
                    self.state.hybrid_ui.selected_id = None;
                    self.state.shortcuts_open = false;
                }
            }
            if i.key_pressed(Key::Z)
                && (i.modifiers.command || i.modifiers.ctrl)
                && self.state.view_tab == ViewTab::Mask
            {
                self.state.undo_mask_edit();
            }
            if no_mod && i.key_pressed(Key::R) {
                if self.state.view_tab == ViewTab::PointCloud {
                    reset_point_cloud_camera_to_home(&mut self.state.point_cloud_ui);
                    self.viewport_res.drag = None;
                } else {
                    self.state.stop_camera_preview(false);
                    self.state.camera = CameraState::default();
                    self.state.free_camera = self.state.home_free_camera();
                    self.viewport_res.fly_anim = None;
                }
            }
            if no_mod && i.key_pressed(Key::C) {
                self.state.compare_opacity = if self.state.compare_opacity > 0.1 {
                    0.0
                } else {
                    0.5
                };
            }
            if self.state.view_tab == ViewTab::Hybrid
                && is_plain_hybrid_shortcut_input(i.modifiers, i.pointer.secondary_down())
            {
                if i.key_pressed(Key::W) {
                    self.state.hybrid_ui.wireframe = !self.state.hybrid_ui.wireframe;
                }
                if i.key_pressed(Key::F) {
                    if let Some(id) = self.state.hybrid_ui.selected_id.clone() {
                        self.state.stop_camera_preview(false);
                        self.viewport_res.fly_to_item(&self.state, &id);
                    }
                }
                let set_mode = if i.key_pressed(Key::M) {
                    Some(ObjectDisplayMode::Mesh)
                } else if i.key_pressed(Key::S) {
                    Some(ObjectDisplayMode::Splat)
                } else if i.key_pressed(Key::H) {
                    Some(ObjectDisplayMode::Off)
                } else {
                    None
                };
                if let Some(mode) = set_mode {
                    let cmd = apply_hybrid_display_shortcut(&mut self.state, mode);
                    if mode == ObjectDisplayMode::Splat {
                        if let Some(sel_id) = self.state.hybrid_ui.selected_id.clone() {
                            let should_load = self.state.hybrid_ui.items.iter().any(|it| {
                                it.id == sel_id
                                    && it.display == ObjectDisplayMode::Splat
                                    && it.has_splat
                            });
                            if should_load {
                                if let (Some(hyb), Some(rs)) =
                                    (&mut self.viewport_res.hybrid, &self.wgpu_rs)
                                {
                                    hyb.ensure_object_splat_loaded(&rs.device, &rs.queue, &sel_id);
                                }
                            }
                        }
                    }
                    if let Some(cmd) = cmd {
                        if self.state.bridge_ready() {
                            self.worker.send(cmd);
                        }
                    }
                }
            }
        });
    }
}

impl eframe::App for SplatStudioApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.drain_worker_events();
        self.handle_dropped_files(&ctx);
        self.handle_shortcuts(&ctx);

        apply_optical_darkroom_theme(&ctx, self.state.theme, self.state.accent);
        let pal = StudioPalette::from_config(self.state.theme, self.state.accent);

        if !self.state.zen_mode {
            render_top_bar(ui, &pal, &mut self.state, &mut self.worker);
            render_telemetry_bar(ui, &pal, &mut self.state);
        }

        let left_actions = render_left_dock(ui, &pal, &mut self.state, &mut self.worker);
        if let Some(p) = left_actions.open_photo_path {
            self.open_photo(p);
        }
        if left_actions.load_sample {
            self.load_sample_photo();
        }
        if let Some(splat_p) = left_actions.open_splat_path {
            self.state.busy_task = Some(ActiveTask::ImportingScene);
            self.worker.send(WorkerCommand::ImportSceneFile(splat_p));
        }
        if let Some(dir) = left_actions.open_autosave_dir {
            self.state.busy_task = Some(ActiveTask::LoadingAutosave);
            self.worker.send(WorkerCommand::LoadAutosaveFolder(dir));
        }

        let was_flow_brush_open = self.flow_brush.open;
        let insp_actions = render_right_inspector(
            ui,
            &pal,
            &mut self.state,
            &mut self.worker,
            &mut self.flow_brush.open,
        );
        if !was_flow_brush_open && self.flow_brush.open {
            self.open_flow_brush();
        }
        if let Some(item_id) = insp_actions.load_splat_for_item {
            if let (Some(hyb), Some(rs)) = (&mut self.viewport_res.hybrid, &self.wgpu_rs) {
                hyb.ensure_object_splat_loaded(&rs.device, &rs.queue, &item_id);
            }
        }
        if let Some(item_id) = insp_actions.fly_to_item {
            self.state.stop_camera_preview(false);
            self.viewport_res.fly_to_item(&self.state, &item_id);
        }

        let stage_actions = render_viewport_stage(
            ui,
            &pal,
            &mut self.state,
            &mut self.worker,
            &mut self.viewport_res,
            self.wgpu_rs.as_ref(),
        );
        if stage_actions.open_photo_req {
            if let Some(p) = open_image_dialog() {
                self.open_photo(p);
            }
        }
        if stage_actions.open_pc_photo_a_req {
            if let Some(p) = open_image_dialog() {
                assign_point_cloud_slot(
                    &mut self.state,
                    &mut self.worker,
                    crate::state::POINT_CLOUD_SLOT_A,
                    p,
                );
            }
        }
        if stage_actions.load_sample_req {
            self.load_sample_photo();
        }

        let scene_ref = self.state.hybrid_ui.bridge_scene_ref.clone();
        let local_import_dir = self.state.hybrid_ui.local_autosave_dir.clone();
        let local_hybrid_dir = self
            .state
            .hybrid_ui
            .scene_json_path
            .as_ref()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()));
        let can_bridge_ref = scene_ref.is_some() || local_import_dir.is_some();
        let ai_flow_ok = self.state.ai_water_flow_available()
            && self.state.busy_task.is_none()
            && can_bridge_ref;
        let fb_actions = show_flow_brush_modal(
            &ctx,
            &pal,
            &mut self.flow_brush,
            self.state.preview_photo.as_ref(),
            &mut self.state.hybrid_ui.effects.water,
            &mut self.state.hybrid_ui.effects.mist,
            ai_flow_ok,
        );
        if fb_actions.save_flow_map {
            match self.flow_brush.encode_png() {
                Ok(png_bytes) => {
                    self.state.hybrid_ui.effects.water.flow_map_file =
                        Some("flow_map.png".to_string());
                    self.state.hybrid_ui.effects.water.flow_source = "manual_brush".to_string();
                    self.state.hybrid_ui.effects.water.enabled = true;
                    if let Some(dir) = local_hybrid_dir.clone() {
                        self.worker.send(WorkerCommand::SaveLocalFlowMap {
                            scene_dir: dir.clone(),
                            png_bytes: png_bytes.clone(),
                        });
                        self.worker.send(WorkerCommand::SaveLocalEffects {
                            scene_dir: dir,
                            effects: self.state.hybrid_ui.effects.clone(),
                        });
                    }
                    if self.state.bridge_ready() && can_bridge_ref {
                        self.worker.send(WorkerCommand::BridgeUploadFlowMap {
                            url: self.state.bridge_url.clone(),
                            scene_ref: scene_ref.clone(),
                            local_import_dir: local_import_dir.clone(),
                            local_hybrid_dir: local_hybrid_dir.clone(),
                            png_bytes,
                            save_effects: Some(self.state.hybrid_ui.effects.clone()),
                        });
                    }
                    self.flow_brush.open = false;
                }
                Err(err) => {
                    self.state.error_banner = Some(err);
                }
            }
        }
        if fb_actions.trigger_ai_flow && can_bridge_ref {
            self.state.busy_task = Some(ActiveTask::BridgeJob);
            self.state.progress_pct = None;
            self.state.cancelling = false;
            self.worker.send(WorkerCommand::BridgeAiWaterFlow {
                url: self.state.bridge_url.clone(),
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
            });
        }

        show_shortcuts_dialog(&ctx, &pal, &mut self.state.shortcuts_open);

        if self.state.busy_task.is_some() && self.state.stage != StageView::ModelSetup {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }
    }

    fn on_exit(&mut self) {
        self.worker.request_shutdown();
    }
}

/// Open a native file dialog for supported image formats (preserving macOS UTI + case variants).
pub fn open_image_dialog() -> Option<PathBuf> {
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

/// Launch the native `eframe` Optical Darkroom desktop window.
pub fn run_app() -> eframe::Result {
    let mut wgpu_setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    wgpu_setup.native_adapter_selector = Some(Arc::new(select_preferred_adapter));

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Splat Studio")
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([960.0, 640.0])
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
    let ok = Color32::from_rgb(52, 211, 153);
    let amber = Color32::from_rgb(245, 158, 11);
    match device {
        ExecutionDevice::DirectMl => (
            ok,
            "GPU: DirectML".to_string(),
            "ONNX Runtime DirectML GPU acceleration (full-resolution LaMa falls back to CPU EP automatically if needed)."
                .to_string(),
        ),
        ExecutionDevice::CoreMl => (
            ok,
            "GPU: CoreML".to_string(),
            "ONNX Runtime CoreML GPU acceleration (CPUAndGPU + MLProgram).".to_string(),
        ),
        ExecutionDevice::CpuDefault => (
            ok,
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
            amber,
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

/// Return `true` when plain Hybrid viewport shortcuts (`W`/`S`/`M`/`H`/`F`) should fire.
pub(crate) fn is_plain_hybrid_shortcut_input(
    modifiers: egui::Modifiers,
    secondary_down: bool,
) -> bool {
    !modifiers.shift && !secondary_down && !modifiers.ctrl && !modifiers.command && !modifiers.alt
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
