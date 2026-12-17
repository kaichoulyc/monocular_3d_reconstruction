//! Headless application state machine, workflow timings, and worker message contracts.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use splat_core::{is_no_subject, Gaussians3D, GrayImage, MaskSettings, PackedScene, RgbImage};
use splat_infer::{ExecutionDevice, PipelineEvent, SceneResult, SegmentResult, StageTiming};
use splat_models::{ComputeDevice, DownloadProgress, ModelEntry, ModelId, ModelState};
use splat_render::CameraState;
use splat_video::VideoConfig;

use crate::mask_canvas::{downscale_rgb_preview, MaskEditorState};

/// Default maximum Gaussian splats packed into interactive scenes.
pub const DEFAULT_SPLAT_LIMIT: usize = 1_000_000;

/// Maximum edge length in pixels for sidebar/viewport photo preview thumbnails.
pub const PREVIEW_MAX_EDGE: u32 = 1400;

/// Built-in sample image (`web/assets/example.webp`) embedded directly into the desktop binary.
pub const EXAMPLE_WEBP_BYTES: &[u8] = include_bytes!("../../../../web/assets/example.webp");

/// Display name for the embedded sample photo.
pub const EXAMPLE_DISPLAY_NAME: &str = "Eileen Collins (Sample)";

/// Reconstruction pipeline mode selected by the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppMode {
    SubjectFocus,
    FullScene,
}

/// Active view displayed in the Main Stage panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageView {
    ModelSetup,
    Empty,
    MaskEditor,
    Viewport3D,
}

/// Long-running background job currently executing on the worker thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveTask {
    CheckingModels,
    DownloadingModels,
    ImportingModels,
    Segmenting,
    Reconstructing,
    ExportingSplat,
    ExportingPly,
    ExportingMp4,
}

/// File export format identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportKind {
    Splat,
    Ply,
    Mp4,
}

/// Commands dispatched from the UI thread to the background worker thread.
#[derive(Debug, Clone)]
pub enum WorkerCommand {
    CheckOrDownloadModels,
    SetComputeDevice(ComputeDevice),
    ImportModelsFolder(PathBuf),
    LoadPreview(PathBuf),
    SegmentPhoto {
        path: PathBuf,
        compute_device: ComputeDevice,
    },
    ReconstructLayered {
        segment: Arc<SegmentResult>,
        edited_mask: GrayImage,
        settings: MaskSettings,
        splat_limit: usize,
        compute_device: ComputeDevice,
    },
    ReconstructFull {
        path: PathBuf,
        compute_device: ComputeDevice,
    },
    ExportSplat {
        scene: Arc<PackedScene>,
        out_path: PathBuf,
    },
    ExportPly {
        merged: Arc<Gaussians3D>,
        width: u32,
        height: u32,
        focal: f32,
        out_path: PathBuf,
    },
    ExportMp4 {
        scene: Arc<PackedScene>,
        out_path: PathBuf,
        config: VideoConfig,
    },
}

/// Events emitted by the background worker thread to the UI thread.
#[derive(Debug, Clone)]
pub enum WorkerEvent {
    ModelsChecked {
        statuses: Vec<(ModelEntry, ModelState)>,
        all_ready: bool,
        download_urls: Vec<(ModelId, String)>,
        has_unconfigured_urls: bool,
        models_dir: PathBuf,
        config_path: PathBuf,
        compute_device: ComputeDevice,
    },
    ConfigSaveFailed(String),
    DownloadProgress(DownloadProgress),
    ModelsDownloadFinished {
        statuses: Vec<(ModelEntry, ModelState)>,
        all_ready: bool,
        error: Option<String>,
        cancelled: bool,
    },
    ModelsImported {
        imported: Vec<ModelId>,
        statuses: Vec<(ModelEntry, ModelState)>,
        all_ready: bool,
        error: Option<String>,
    },
    PreviewDecoded {
        photo_path: PathBuf,
        preview_rgb: RgbImage,
        orig_width: u32,
        orig_height: u32,
    },
    PreviewFailed(String),
    Pipeline(PipelineEvent),
    SegmentFinished {
        photo_path: PathBuf,
        result: SegmentResult,
    },
    SceneFinished {
        mode: AppMode,
        result: SceneResult,
    },
    VideoProgress {
        done_frames: u32,
        total_frames: u32,
    },
    ExportFinished {
        kind: ExportKind,
        path: PathBuf,
    },
    TaskCancelled(ActiveTask),
    TaskFailed {
        task: ActiveTask,
        error: String,
        media_feature_pack_missing: bool,
    },
}

/// Complete UI and pipeline state owned by the main thread.
#[derive(Debug)]
pub struct AppState {
    pub stage: StageView,
    pub mode: AppMode,
    pub active_photo_path: Option<PathBuf>,
    pub active_photo_name: String,
    pub active_photo_dims: Option<(u32, u32)>,
    pub preview_photo: Option<RgbImage>,
    pub preview_revision: u64,
    pub segment_result: Option<Arc<SegmentResult>>,
    pub mask_editor: Option<MaskEditorState>,
    pub show_no_subject_banner: bool,
    pub scene_result: Option<Arc<SceneResult>>,
    pub scene_id: u64,
    pub camera: CameraState,
    pub viewing_photo_in_scene: bool,
    pub model_statuses: Vec<(ModelEntry, ModelState)>,
    pub models_ready: bool,
    pub has_unconfigured_urls: bool,
    pub download_urls: Vec<(ModelId, String)>,
    pub models_dir: Option<PathBuf>,
    pub config_path: Option<PathBuf>,
    pub download_progress: Option<DownloadProgress>,
    pub download_speed_bps: Option<f64>,
    pub download_eta_s: Option<f64>,
    download_sample: Option<(ModelId, Instant, u64)>,
    pub compute_device: ComputeDevice,
    pub device: ExecutionDevice,
    pub busy_task: Option<ActiveTask>,
    pub cancelling: bool,
    pub progress_pct: Option<u8>,
    pub video_progress: Option<(u32, u32)>,
    pub current_stage: Option<String>,
    pub stage_started_at: Option<Instant>,
    pub stage_timings: Vec<StageTiming>,
    pub segment_elapsed_s: Option<f32>,
    pub last_pipeline_mode: Option<AppMode>,
    pub status_message: String,
    pub error_banner: Option<String>,
    pub info_banner: Option<String>,
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

impl AppState {
    /// Construct initial studio state before the first worker model check completes.
    pub fn new() -> Self {
        Self {
            stage: StageView::Empty,
            mode: AppMode::SubjectFocus,
            active_photo_path: None,
            active_photo_name: "No photo selected".to_string(),
            active_photo_dims: None,
            preview_photo: None,
            preview_revision: 0,
            segment_result: None,
            mask_editor: None,
            show_no_subject_banner: false,
            scene_result: None,
            scene_id: 0,
            camera: CameraState::default(),
            viewing_photo_in_scene: false,
            model_statuses: Vec::new(),
            models_ready: false,
            has_unconfigured_urls: false,
            download_urls: Vec::new(),
            models_dir: None,
            config_path: None,
            download_progress: None,
            download_speed_bps: None,
            download_eta_s: None,
            download_sample: None,
            compute_device: ComputeDevice::Auto,
            device: ExecutionDevice::platform_default(),
            busy_task: None,
            cancelling: false,
            progress_pct: None,
            video_progress: None,
            current_stage: None,
            stage_started_at: None,
            stage_timings: Vec::new(),
            segment_elapsed_s: None,
            last_pipeline_mode: None,
            status_message: "Checking local ONNX models…".to_string(),
            error_banner: None,
            info_banner: None,
        }
    }

    /// Stage `(id, label)` list for the given reconstruction mode.
    pub fn stage_definitions(mode: AppMode) -> &'static [(&'static str, &'static str)] {
        match mode {
            AppMode::SubjectFocus => &[
                ("segment", "Segment subject"),
                ("inpaint", "Inpaint background"),
                ("predict_bg", "Background 3D"),
                ("predict_fg", "Foreground 3D"),
                ("merge", "Merge layers"),
                ("pack", "Pack preview"),
            ],
            AppMode::FullScene => &[
                ("prepare", "Prepare image"),
                ("predict", "Estimate 3D"),
                ("inpaint", "Outpaint borders"),
                ("pack", "Pack preview"),
            ],
        }
    }

    /// Select a photo path (after header validation) and reset prior scene/mask state.
    pub fn select_photo(
        &mut self,
        photo_path: PathBuf,
        display_name: Option<String>,
        dims: Option<(u32, u32)>,
        preview: Option<RgbImage>,
    ) {
        let fallback_name = photo_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("photo")
            .to_string();
        self.active_photo_name = display_name.unwrap_or(fallback_name);
        self.active_photo_path = Some(photo_path);
        self.active_photo_dims = dims;
        self.preview_photo = preview.map(|rgb| {
            if rgb.width.max(rgb.height) > PREVIEW_MAX_EDGE {
                downscale_rgb_preview(&rgb, PREVIEW_MAX_EDGE)
            } else {
                rgb
            }
        });
        self.preview_revision = self.preview_revision.wrapping_add(1);
        self.segment_result = None;
        self.mask_editor = None;
        self.show_no_subject_banner = false;
        self.scene_result = None;
        self.viewing_photo_in_scene = false;
        self.camera = CameraState::default();
        self.stage_timings.clear();
        self.segment_elapsed_s = None;
        self.current_stage = None;
        self.stage_started_at = None;
        self.progress_pct = None;
        self.error_banner = None;
        self.info_banner = None;
        self.stage = if self.models_ready {
            StageView::Empty
        } else {
            StageView::ModelSetup
        };
        self.status_message = "Ready to generate scene.".to_string();
    }

    /// Prepare a `WorkerCommand` to generate a scene for the active photo in the current mode.
    pub fn generate_scene_command(&mut self) -> Option<WorkerCommand> {
        if !self.models_ready || self.busy_task.is_some() || self.stage == StageView::MaskEditor {
            return None;
        }
        let path = self.active_photo_path.clone()?;
        self.error_banner = None;
        self.info_banner = None;
        self.scene_result = None;
        self.mask_editor = None;
        self.segment_result = None;
        self.show_no_subject_banner = false;
        self.viewing_photo_in_scene = false;
        self.stage_timings.clear();
        self.segment_elapsed_s = None;
        self.last_pipeline_mode = Some(self.mode);
        self.stage = StageView::Empty;
        self.device = initial_execution_device(self.compute_device);
        self.stage_started_at = Some(Instant::now());
        self.cancelling = false;

        match self.mode {
            AppMode::SubjectFocus => {
                self.busy_task = Some(ActiveTask::Segmenting);
                self.current_stage = Some("segment".to_string());
                self.progress_pct = Some(5);
                self.status_message = "Segmenting subject…".to_string();
                Some(WorkerCommand::SegmentPhoto {
                    path,
                    compute_device: self.compute_device,
                })
            }
            AppMode::FullScene => {
                self.busy_task = Some(ActiveTask::Reconstructing);
                self.current_stage = Some("prepare".to_string());
                self.progress_pct = Some(5);
                self.status_message = "Starting full-scene 3D reconstruction…".to_string();
                Some(WorkerCommand::ReconstructFull {
                    path,
                    compute_device: self.compute_device,
                })
            }
        }
    }

    /// Prepare Phase 2 layered reconstruction from the active `MaskEditorState`.
    pub fn reconstruct_layered_command(&mut self) -> Option<WorkerCommand> {
        if !self.models_ready || self.busy_task.is_some() {
            return None;
        }
        let segment = self.segment_result.clone()?;
        let editor = self.mask_editor.as_ref()?;
        let edited_mask = editor.export_mask();
        let settings = editor.mask_settings();

        self.mode = AppMode::SubjectFocus;
        self.last_pipeline_mode = Some(AppMode::SubjectFocus);
        self.device = initial_execution_device(self.compute_device);
        self.error_banner = None;
        self.info_banner = None;
        self.scene_result = None;
        self.stage_timings.clear();
        if let Some(seg_s) = self.segment_elapsed_s {
            self.stage_timings.push(StageTiming {
                stage: "segment".to_string(),
                seconds: seg_s,
            });
        }
        self.busy_task = Some(ActiveTask::Reconstructing);
        self.cancelling = false;
        self.current_stage = Some(if settings.inpaint_bg {
            "inpaint".to_string()
        } else {
            "predict_bg".to_string()
        });
        self.stage_started_at = Some(Instant::now());
        self.progress_pct = Some(10);
        self.status_message = if settings.inpaint_bg {
            "Inpainting background…".to_string()
        } else {
            "Reconstructing background 3D…".to_string()
        };

        Some(WorkerCommand::ReconstructLayered {
            segment,
            edited_mask,
            settings,
            splat_limit: DEFAULT_SPLAT_LIMIT,
            compute_device: self.compute_device,
        })
    }

    /// Transition from Subject Focus (e.g., on `no_subject_detected`) into Full Scene reconstruction.
    pub fn switch_to_full_scene_command(&mut self) -> Option<WorkerCommand> {
        if !self.models_ready || self.busy_task.is_some() {
            return None;
        }
        let path = self.active_photo_path.clone()?;
        self.mode = AppMode::FullScene;
        self.last_pipeline_mode = Some(AppMode::FullScene);
        self.device = initial_execution_device(self.compute_device);
        self.mask_editor = None;
        self.segment_result = None;
        self.show_no_subject_banner = false;
        self.error_banner = None;
        self.info_banner = None;
        self.scene_result = None;
        self.stage = StageView::Empty;
        self.stage_timings.clear();
        self.segment_elapsed_s = None;
        self.busy_task = Some(ActiveTask::Reconstructing);
        self.cancelling = false;
        self.current_stage = Some("prepare".to_string());
        self.stage_started_at = Some(Instant::now());
        self.progress_pct = Some(5);
        self.status_message = "Switching to Full Scene reconstruction…".to_string();
        Some(WorkerCommand::ReconstructFull {
            path,
            compute_device: self.compute_device,
        })
    }

    /// Update the preferred compute device when idle and return a persistence command for the worker.
    pub fn set_compute_device(&mut self, device: ComputeDevice) -> Option<WorkerCommand> {
        if self.busy_task.is_some() || self.compute_device == device {
            return None;
        }
        self.compute_device = device;
        self.device = initial_execution_device(device);
        Some(WorkerCommand::SetComputeDevice(device))
    }

    /// Re-evaluate the no-subject banner from the current `MaskEditorState`.
    pub fn update_no_subject_from_editor(&mut self) {
        if let Some(editor) = &self.mask_editor {
            let mask = editor.export_mask();
            self.show_no_subject_banner = is_no_subject(&mask);
        }
    }

    /// Return whether the top-bar `Models` / `Close Setup` toggle button should be enabled.
    pub fn can_toggle_model_setup(&self) -> bool {
        self.busy_task.is_none() && (self.stage != StageView::ModelSetup || self.models_ready)
    }

    /// Return whether `Check / Retry Download` should be enabled in Model Setup.
    pub fn can_check_or_retry_download(&self) -> bool {
        self.busy_task.is_none() && !self.models_ready
    }

    /// Prepare a `WorkerCommand::CheckOrDownloadModels` to reload config.json/local models and retry download.
    pub fn retry_model_check_command(&mut self) -> Option<WorkerCommand> {
        if !self.can_check_or_retry_download() {
            return None;
        }
        self.busy_task = Some(ActiveTask::CheckingModels);
        self.cancelling = false;
        self.error_banner = None;
        self.info_banner = None;
        self.progress_pct = None;
        self.status_message = "Checking local ONNX models…".to_string();
        Some(WorkerCommand::CheckOrDownloadModels)
    }

    /// Undo the most recent mask brush stroke when idle.
    pub fn undo_mask_edit(&mut self) -> bool {
        if self.busy_task.is_some() {
            return false;
        }
        let undone = self
            .mask_editor
            .as_mut()
            .is_some_and(|editor| editor.undo());
        if undone {
            self.update_no_subject_from_editor();
        }
        undone
    }

    /// Populate mask editor state after Phase 1 BiRefNet segmentation finishes.
    pub fn apply_segment_result(&mut self, photo_path: PathBuf, result: SegmentResult) {
        let fallback_name = photo_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("photo")
            .to_string();
        let same_photo = self.active_photo_path.as_ref() == Some(&photo_path);
        if !same_photo {
            self.active_photo_name = fallback_name;
            self.active_photo_path = Some(photo_path);
            self.preview_photo = None;
        }
        self.active_photo_dims = Some((result.source_rgb.width, result.source_rgb.height));
        if self.preview_photo.is_none() {
            self.preview_photo = Some(downscale_rgb_preview(&result.source_rgb, PREVIEW_MAX_EDGE));
            self.preview_revision = self.preview_revision.wrapping_add(1);
        }
        self.show_no_subject_banner = result.no_subject_detected || is_no_subject(&result.mask);
        self.segment_elapsed_s = Some(result.elapsed_s);
        self.stage_timings = vec![StageTiming {
            stage: "segment".to_string(),
            seconds: result.elapsed_s,
        }];
        self.mask_editor = Some(MaskEditorState::from_source(
            &result.source_rgb,
            &result.mask,
        ));
        self.segment_result = Some(Arc::new(result));
        self.stage = StageView::MaskEditor;
        self.busy_task = None;
        self.cancelling = false;
        self.progress_pct = None;
        self.current_stage = None;
        self.stage_started_at = None;
        self.status_message = if self.show_no_subject_banner {
            "No clear subject detected. Paint the mask or switch to Full Scene.".to_string()
        } else {
            "Review the subject mask, then click Reconstruct 3D.".to_string()
        };
    }

    /// Apply a [`WorkerEvent`] emitted by the background worker thread.
    pub fn handle_worker_event(&mut self, event: WorkerEvent) {
        match event {
            WorkerEvent::ModelsChecked {
                statuses,
                all_ready,
                download_urls,
                has_unconfigured_urls,
                models_dir,
                config_path,
                compute_device,
            } => {
                self.model_statuses = statuses;
                self.models_ready = all_ready;
                self.download_urls = download_urls;
                self.has_unconfigured_urls = has_unconfigured_urls;
                self.models_dir = Some(models_dir);
                self.config_path = Some(config_path);
                self.compute_device = compute_device;
                match compute_device {
                    ComputeDevice::Cpu => {
                        self.device = ExecutionDevice::CpuForced;
                    }
                    ComputeDevice::Auto if matches!(self.device, ExecutionDevice::CpuForced) => {
                        self.device = ExecutionDevice::platform_default();
                    }
                    ComputeDevice::Auto => {}
                }
                self.progress_pct = None;
                if all_ready {
                    self.busy_task = None;
                    self.cancelling = false;
                    self.error_banner = None;
                    self.download_progress = None;
                    self.download_speed_bps = None;
                    self.download_eta_s = None;
                    self.download_sample = None;
                    if self.stage == StageView::ModelSetup {
                        self.stage = if self.scene_result.is_some() {
                            StageView::Viewport3D
                        } else if self.mask_editor.is_some() {
                            StageView::MaskEditor
                        } else {
                            StageView::Empty
                        };
                    }
                    self.status_message = "All ONNX models verified and ready.".to_string();
                } else {
                    self.stage = StageView::ModelSetup;
                    if has_unconfigured_urls {
                        self.busy_task = None;
                        self.cancelling = false;
                        self.status_message =
                            "Models missing — import a local ONNX folder or configure config.json."
                                .to_string();
                    } else {
                        self.busy_task = Some(ActiveTask::DownloadingModels);
                        self.cancelling = false;
                        self.status_message = "Downloading missing ONNX models…".to_string();
                    }
                }
            }
            WorkerEvent::DownloadProgress(prog) => {
                self.update_download_metrics(prog);
                self.download_progress = Some(prog);
                self.busy_task = Some(ActiveTask::DownloadingModels);
                self.stage = StageView::ModelSetup;
                if let Some(pct) = prog
                    .downloaded_bytes
                    .saturating_mul(100)
                    .checked_div(prog.total_bytes)
                {
                    self.progress_pct = Some(pct.min(100) as u8);
                }
                self.status_message = format!("Downloading {}…", prog.model);
            }
            WorkerEvent::ModelsDownloadFinished {
                statuses,
                all_ready,
                error,
                cancelled,
            } => {
                self.model_statuses = statuses;
                self.models_ready = all_ready;
                self.busy_task = None;
                self.cancelling = false;
                self.progress_pct = None;
                self.download_progress = None;
                self.download_speed_bps = None;
                self.download_eta_s = None;
                self.download_sample = None;
                if all_ready {
                    self.error_banner = None;
                    self.stage = if self.scene_result.is_some() {
                        StageView::Viewport3D
                    } else if self.mask_editor.is_some() {
                        StageView::MaskEditor
                    } else {
                        StageView::Empty
                    };
                    self.info_banner =
                        Some("All required ONNX models downloaded and verified.".to_string());
                    self.status_message = "Ready.".to_string();
                } else if cancelled {
                    self.stage = StageView::ModelSetup;
                    self.info_banner =
                        Some("Download paused — partial .part files preserved.".to_string());
                    self.status_message = "Download paused.".to_string();
                } else if let Some(err) = error {
                    self.stage = StageView::ModelSetup;
                    self.error_banner = Some(err);
                    self.status_message = "Model download incomplete.".to_string();
                }
            }
            WorkerEvent::ModelsImported {
                imported,
                statuses,
                all_ready,
                error,
            } => {
                self.model_statuses = statuses;
                self.models_ready = all_ready;
                self.busy_task = None;
                self.cancelling = false;
                self.progress_pct = None;
                if let Some(err) = error {
                    self.error_banner = Some(err);
                } else {
                    self.error_banner = None;
                }
                if all_ready {
                    self.stage = StageView::Empty;
                    self.info_banner = Some("All ONNX models verified and imported.".to_string());
                    self.status_message = "Models ready — open a photo or try sample.".to_string();
                } else {
                    self.stage = StageView::ModelSetup;
                    if imported.is_empty() && self.error_banner.is_none() {
                        self.info_banner = Some(
                            "No matching birefnet.onnx, lama.onnx, or moge2.onnx files found in folder."
                                .to_string(),
                        );
                    } else if !imported.is_empty() {
                        let names: Vec<&str> = imported.iter().map(|id| id.as_str()).collect();
                        self.info_banner = Some(format!("Imported: {}.", names.join(", ")));
                    }
                }
            }
            WorkerEvent::PreviewDecoded {
                photo_path,
                preview_rgb,
                orig_width,
                orig_height,
            } => {
                if self.active_photo_path.as_ref() == Some(&photo_path) {
                    self.active_photo_dims = Some((orig_width, orig_height));
                    let bounded = if preview_rgb.width.max(preview_rgb.height) > PREVIEW_MAX_EDGE {
                        downscale_rgb_preview(&preview_rgb, PREVIEW_MAX_EDGE)
                    } else {
                        preview_rgb
                    };
                    self.preview_photo = Some(bounded);
                    self.preview_revision = self.preview_revision.wrapping_add(1);
                }
            }
            WorkerEvent::PreviewFailed(error) | WorkerEvent::ConfigSaveFailed(error) => {
                self.error_banner = Some(error);
            }
            WorkerEvent::Pipeline(pev) => self.handle_pipeline_event(pev),
            WorkerEvent::SegmentFinished { photo_path, result } => {
                self.apply_segment_result(photo_path, result);
            }
            WorkerEvent::SceneFinished { mode, result } => {
                self.device = result.device.clone();
                let mut combined_timings = Vec::new();
                if mode == AppMode::SubjectFocus {
                    if let Some(seg_s) = self.segment_elapsed_s {
                        if !result.timings.iter().any(|t| t.stage == "segment") {
                            combined_timings.push(StageTiming {
                                stage: "segment".to_string(),
                                seconds: seg_s,
                            });
                        }
                    }
                }
                combined_timings.extend(result.timings.iter().cloned());
                self.stage_timings = combined_timings;
                let count = result.packed.splat_count;
                self.scene_result = Some(Arc::new(result));
                self.mask_editor = None;
                self.segment_result = None;
                self.scene_id = self.scene_id.wrapping_add(1);
                self.camera = CameraState::default();
                self.viewing_photo_in_scene = false;
                self.stage = StageView::Viewport3D;
                self.busy_task = None;
                self.cancelling = false;
                self.progress_pct = None;
                self.current_stage = None;
                self.stage_started_at = None;
                self.error_banner = None;
                self.status_message = format!("3D scene ready ({count} splats).");
            }
            WorkerEvent::VideoProgress {
                done_frames,
                total_frames,
            } => {
                self.video_progress = Some((done_frames, total_frames));
                if let Some(pct) = u64::from(done_frames)
                    .saturating_mul(100)
                    .checked_div(u64::from(total_frames))
                {
                    self.progress_pct = Some(pct.min(100) as u8);
                }
                self.status_message =
                    format!("Exporting looping MP4 ({done_frames}/{total_frames} frames)…");
            }
            WorkerEvent::ExportFinished { kind, path } => {
                self.busy_task = None;
                self.cancelling = false;
                self.progress_pct = None;
                self.video_progress = None;
                self.error_banner = None;
                let label = match kind {
                    ExportKind::Splat => ".splat scene",
                    ExportKind::Ply => "metric .ply",
                    ExportKind::Mp4 => "looping .mp4 video",
                };
                self.info_banner = Some(format!("Saved {label} to {}", path.display()));
                self.status_message = "Export complete.".to_string();
            }
            WorkerEvent::TaskCancelled(task) => {
                self.busy_task = None;
                self.cancelling = false;
                self.progress_pct = None;
                self.video_progress = None;
                self.current_stage = None;
                self.stage_started_at = None;
                self.download_progress = None;
                self.download_speed_bps = None;
                self.download_eta_s = None;
                self.download_sample = None;
                self.info_banner = Some("Operation cancelled.".to_string());
                self.status_message = "Cancelled.".to_string();
                self.restore_stage_after_abort(task);
            }
            WorkerEvent::TaskFailed {
                task,
                error,
                media_feature_pack_missing,
            } => {
                self.busy_task = None;
                self.cancelling = false;
                self.progress_pct = None;
                self.video_progress = None;
                self.current_stage = None;
                self.stage_started_at = None;
                self.download_progress = None;
                self.download_speed_bps = None;
                self.download_eta_s = None;
                self.download_sample = None;
                self.error_banner = Some(if media_feature_pack_missing {
                    format!(
                        "{error}. Install the Windows Media Feature Pack in Optional Features to enable H.264 MP4 export (.splat and .ply exports remain available)."
                    )
                } else {
                    error
                });
                self.status_message = "Operation failed.".to_string();
                self.restore_stage_after_abort(task);
            }
        }
    }

    fn handle_pipeline_event(&mut self, ev: PipelineEvent) {
        match ev {
            PipelineEvent::StageStarted(stage) => {
                if let (Some(prev_stage), Some(started)) =
                    (self.current_stage.take(), self.stage_started_at)
                {
                    if prev_stage != stage
                        && !self.stage_timings.iter().any(|t| t.stage == prev_stage)
                    {
                        self.stage_timings.push(StageTiming {
                            stage: prev_stage,
                            seconds: started.elapsed().as_secs_f32(),
                        });
                    }
                }
                self.stage_started_at = Some(Instant::now());
                self.status_message = friendly_stage_label(&stage).to_string();
                self.current_stage = Some(stage);
            }
            PipelineEvent::Progress(pct) => {
                self.progress_pct = Some(pct.min(100));
            }
            PipelineEvent::DeviceChanged(device) => {
                self.device = device;
            }
            PipelineEvent::Completed => {
                self.progress_pct = Some(100);
            }
            PipelineEvent::Cancelled => {
                self.current_stage = None;
                self.stage_started_at = None;
            }
            PipelineEvent::Error(err) => {
                self.error_banner = Some(err);
            }
        }
    }

    fn restore_stage_after_abort(&mut self, task: ActiveTask) {
        match task {
            ActiveTask::CheckingModels
            | ActiveTask::DownloadingModels
            | ActiveTask::ImportingModels => {
                if !self.models_ready {
                    self.stage = StageView::ModelSetup;
                }
            }
            ActiveTask::Segmenting => {
                self.stage = StageView::Empty;
            }
            ActiveTask::Reconstructing => {
                if self.mode == AppMode::SubjectFocus && self.mask_editor.is_some() {
                    self.stage = StageView::MaskEditor;
                } else if self.scene_result.is_some() {
                    self.stage = StageView::Viewport3D;
                } else {
                    self.stage = StageView::Empty;
                }
            }
            ActiveTask::ExportingSplat | ActiveTask::ExportingPly | ActiveTask::ExportingMp4 => {
                if self.scene_result.is_some() {
                    self.stage = StageView::Viewport3D;
                }
            }
        }
    }

    fn update_download_metrics(&mut self, prog: DownloadProgress) {
        let now = Instant::now();
        match self.download_sample {
            Some((prev_model, prev_time, prev_bytes)) if prev_model == prog.model => {
                let dt = now.duration_since(prev_time).as_secs_f64();
                if dt >= 0.25 {
                    let delta = prog.downloaded_bytes.saturating_sub(prev_bytes) as f64;
                    let inst_bps = delta / dt;
                    let smoothed = match self.download_speed_bps {
                        Some(prev_bps) if prev_bps > 0.0 => prev_bps * 0.65 + inst_bps * 0.35,
                        _ => inst_bps,
                    };
                    self.download_speed_bps = Some(smoothed);
                    if smoothed > 1.0 && prog.total_bytes > prog.downloaded_bytes {
                        let rem = (prog.total_bytes - prog.downloaded_bytes) as f64;
                        self.download_eta_s = Some(rem / smoothed);
                    } else {
                        self.download_eta_s = None;
                    }
                    self.download_sample = Some((prog.model, now, prog.downloaded_bytes));
                }
            }
            _ => {
                self.download_sample = Some((prog.model, now, prog.downloaded_bytes));
                self.download_speed_bps = None;
                self.download_eta_s = None;
            }
        }
    }
}

fn initial_execution_device(device: ComputeDevice) -> ExecutionDevice {
    match device {
        ComputeDevice::Auto => ExecutionDevice::platform_default(),
        ComputeDevice::Cpu => ExecutionDevice::CpuForced,
    }
}

fn friendly_stage_label(stage: &str) -> &'static str {
    match stage {
        "segment" => "Segmenting subject…",
        "inpaint" => "Inpainting background…",
        "predict_bg" => "Reconstructing background 3D…",
        "predict_fg" => "Reconstructing foreground 3D…",
        "merge" => "Merging layers…",
        "pack" => "Packing 3D splats…",
        "prepare" => "Preparing image…",
        "predict" => "Estimating depth and 3D geometry…",
        _ => "Processing…",
    }
}
