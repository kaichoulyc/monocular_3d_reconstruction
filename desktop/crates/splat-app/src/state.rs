//! Headless Optical Darkroom application state machine, multi-source store,
//! workflow timings, Hybrid 3D state, and worker message contracts.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

use splat_bridge::{BridgeJobOptions, BridgeStatus, ExtractPropsRequest, SamTextInstance};
use splat_core::{
    compute_coverage, is_no_subject, normalize_point_cloud, pair_point_clouds, saved_at_sort_key,
    DefocusSettings, Gaussians3D, GrayImage, LoadedAutosave, MaskSettings, MorphTarget,
    PackedScene, PairedPointClouds, PointCloudData, RgbImage, Spv1Scene, CANONICAL_STAGE_DEPTH_M,
};
use splat_infer::{ExecutionDevice, PipelineEvent, SceneResult, SegmentResult, StageTiming};
use splat_models::{
    AccentPreset, ComputeDevice, DownloadProgress, ModelEntry, ModelId, ModelState, ThemeMode,
    UserConfig, DEFAULT_PYTHON_BRIDGE_URL,
};
use splat_render::{
    builtin_point_cloud_presets, CameraMode, CameraPose, CameraState, FreeCameraState,
    HybridItemState, HybridRenderSnapshot, HybridShading, HybridViewMode, ObjectDisplayMode,
    PointCloudPreset, SceneEffects,
};
use splat_video::{ExportVideoOptions, PointCloudAspectMode, PointCloudExportOptions};

use crate::mask_canvas::{downscale_rgb_preview, union_masks, MaskEditorState};

/// Default maximum Gaussian splats packed into legacy `.splat` export.
pub const DEFAULT_SPLAT_LIMIT: usize = 1_000_000;

/// Maximum edge length in pixels for sidebar/viewport photo preview thumbnails.
pub const PREVIEW_MAX_EDGE: u32 = 1400;

/// Default long-edge resolution for single-pass MoGe-3 / MoGe-2 point-cloud extraction.
pub const DEFAULT_POINT_CLOUD_EXTRACT_EDGE: u32 = 1024;

/// Slot index constants for the Path 2 two-photo point-cloud transition studio.
pub const POINT_CLOUD_SLOT_A: u8 = 0;
pub const POINT_CLOUD_SLOT_B: u8 = 1;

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

/// Active view displayed in the Main Stage panel (preserved for existing state machine contracts).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageView {
    ModelSetup,
    Empty,
    MaskEditor,
    Viewport3D,
}

/// Unified Optical Darkroom viewport tab (`1`–`5`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ViewTab {
    #[default]
    Photo,
    Mask,
    Scene,
    Hybrid,
    PointCloud,
}

/// Source entry kind in the LeftDock multi-source list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    Photo,
    Sample,
    ImportedSplat,
    Autosave,
}

/// Entry stored in the LeftDock multi-source list.
#[derive(Debug, Clone)]
pub struct SourceItem {
    pub id: u64,
    pub kind: SourceKind,
    pub name: String,
    pub status: String,
    pub path: Option<PathBuf>,
    pub dims: Option<(u32, u32)>,
    pub preview_rgb: Option<RgbImage>,
    pub scene: Option<Arc<SceneResult>>,
    pub spv1: Option<Arc<Spv1Scene>>,
    pub hybrid_scene_json: Option<PathBuf>,
    pub bridge_job_id: Option<String>,
    pub bridge_scene_ref: Option<String>,
    pub local_autosave_dir: Option<PathBuf>,
    pub removable: bool,
}

/// Origin backing an entry in the Saved Scenes browser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SavedSceneOrigin {
    Local(PathBuf),
    Server { folder: String },
}

/// Unified local or server-backed entry displayed in the LeftDock Saved Scenes list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedSceneEntry {
    pub origin: SavedSceneOrigin,
    pub folder: String,
    pub name: String,
    pub mode: String,
    pub saved_at: String,
    pub splats: Option<usize>,
    pub has_hybrid: bool,
}

/// UI state mirrored for the native `wgpu` Hybrid 3D viewer and Effects inspector.
#[derive(Debug, Clone)]
pub struct HybridUiState {
    pub view_mode: HybridViewMode,
    pub shading: HybridShading,
    pub wireframe: bool,
    pub brightness: f32,
    pub playing: bool,
    pub placing_light: bool,
    pub place_light_kind: String,
    pub selected_light_id: Option<String>,
    pub selected_id: Option<String>,
    pub hovered_id: Option<String>,
    pub items: Vec<HybridItemState>,
    pub effects: SceneEffects,
    pub scene_json_path: Option<PathBuf>,
    pub bridge_scene_ref: Option<String>,
    pub local_autosave_dir: Option<PathBuf>,
    pub ai_water_flow_available: Option<bool>,
    pub street_has_backup: bool,
    pub has_fused_ply: bool,
    pub home_fov_deg: f32,
    pub home_pivot_depth_m: f32,
    pub fps: f32,
    pub flow_map_rev: u64,
    pub needs_reload: bool,
    pub effects_dirty: bool,
    pub sub_tab_effects: bool,
    pub outliner_query: String,
    pub class_filter: String,
    pub draft_prompt: String,
    pub prompt_list: Vec<String>,
    pub prop_mode: String,
    pub prop_heroes: u32,
    pub prop_max_per_prompt: u32,
    pub prop_cutout: bool,
}

impl Default for HybridUiState {
    fn default() -> Self {
        Self {
            view_mode: HybridViewMode::Hybrid,
            shading: HybridShading::Unlit,
            wireframe: false,
            brightness: 1.0,
            playing: true,
            placing_light: false,
            place_light_kind: "headlight".to_string(),
            selected_light_id: None,
            selected_id: None,
            hovered_id: None,
            items: Vec::new(),
            effects: SceneEffects::default(),
            scene_json_path: None,
            bridge_scene_ref: None,
            local_autosave_dir: None,
            ai_water_flow_available: None,
            street_has_backup: false,
            has_fused_ply: false,
            home_fov_deg: 45.0,
            home_pivot_depth_m: 20.0,
            fps: 0.0,
            flow_map_rev: 0,
            needs_reload: false,
            effects_dirty: false,
            sub_tab_effects: true,
            outliner_query: String::new(),
            class_filter: "all".to_string(),
            draft_prompt: String::new(),
            prompt_list: vec!["red paper lantern".to_string()],
            prop_mode: "unique".to_string(),
            prop_heroes: 2,
            prop_max_per_prompt: 8,
            prop_cutout: false,
        }
    }
}

/// One loaded or loading photo slot in the Path 2 Point Cloud transition studio.
#[derive(Debug, Clone, Default)]
pub struct PointCloudSlot {
    pub label: String,
    pub source_path: Option<PathBuf>,
    pub cloud: Option<Arc<PointCloudData>>,
    pub model_tag: Option<u32>,
    pub loading: bool,
    pub error: Option<String>,
}

/// Persistent UI state for the Path 2 Point Cloud presentation and transition studio.
#[derive(Debug, Clone)]
pub struct PointCloudUiState {
    pub slot_a: PointCloudSlot,
    pub slot_b: PointCloudSlot,
    pub paired: Option<Arc<PairedPointClouds>>,
    pub pair_revision: u64,
    pub preset: PointCloudPreset,
    pub saved_presets: Vec<PointCloudPreset>,
    pub playing: bool,
    pub progress: f32,
    pub time_s: f32,
    pub duration_s: f32,
    pub start_hold_s: f32,
    pub end_hold_s: f32,
    pub fps: u32,
    pub max_edge: u32,
    pub aspect_mode: PointCloudAspectMode,
    pub camera: FreeCameraState,
    pub camera_override: bool,
    last_pair_error: Option<String>,
}

impl Default for PointCloudUiState {
    fn default() -> Self {
        Self {
            slot_a: PointCloudSlot {
                label: "Photo A".to_string(),
                ..Default::default()
            },
            slot_b: PointCloudSlot {
                label: "Photo B".to_string(),
                ..Default::default()
            },
            paired: None,
            pair_revision: 0,
            preset: PointCloudPreset::default(),
            saved_presets: builtin_point_cloud_presets(),
            playing: false,
            progress: 0.0,
            time_s: 0.0,
            duration_s: 4.0,
            start_hold_s: 0.0,
            end_hold_s: 0.0,
            fps: 30,
            max_edge: 1920,
            aspect_mode: PointCloudAspectMode::MatchA,
            camera: FreeCameraState {
                target: [0.0, 0.0, CANONICAL_STAGE_DEPTH_M],
                distance: CANONICAL_STAGE_DEPTH_M,
                yaw: 0.0,
                pitch: 0.0,
                fov_deg: 45.0,
            },
            camera_override: false,
            last_pair_error: None,
        }
    }
}

fn ensure_normalized_cloud(cloud: &PointCloudData) -> Result<PointCloudData, String> {
    if (cloud.center_depth_m - CANONICAL_STAGE_DEPTH_M).abs() <= 1e-4 {
        return Ok(cloud.clone());
    }
    normalize_point_cloud(cloud).map_err(|e| e.to_string())
}

impl PointCloudUiState {
    /// Return a mutable reference to slot A (`0`) or slot B (`1`).
    pub fn slot_mut(&mut self, slot_index: u8) -> Option<&mut PointCloudSlot> {
        match slot_index {
            POINT_CLOUD_SLOT_A => Some(&mut self.slot_a),
            POINT_CLOUD_SLOT_B => Some(&mut self.slot_b),
            _ => None,
        }
    }

    /// Normalize and pair slot A (with optional slot B, or A→A for single-cloud mode).
    pub fn recompute_paired_clouds(&mut self) -> Result<(), String> {
        let Some(cloud_a) = self.slot_a.cloud.as_deref() else {
            if self.paired.is_some() {
                self.paired = None;
                self.pair_revision = self.pair_revision.wrapping_add(1);
            }
            self.clear_stale_pair_error();
            return Ok(());
        };
        let result = (|| -> Result<PairedPointClouds, String> {
            let norm_a = ensure_normalized_cloud(cloud_a)?;
            let norm_b = match self.slot_b.cloud.as_deref() {
                Some(cloud_b) => ensure_normalized_cloud(cloud_b)?,
                None => norm_a.clone(),
            };
            pair_point_clouds(
                &norm_a,
                &MorphTarget::Cloud(norm_b),
                self.preset.pairing,
                self.preset.point_budget,
            )
            .map_err(|e| e.to_string())
        })();
        match result {
            Ok(paired) => {
                self.paired = Some(Arc::new(paired));
                self.pair_revision = self.pair_revision.wrapping_add(1);
                self.clear_stale_pair_error();
                Ok(())
            }
            Err(err) => {
                self.paired = None;
                self.pair_revision = self.pair_revision.wrapping_add(1);
                self.last_pair_error = Some(err.clone());
                self.slot_a.error = Some(err.clone());
                Err(err)
            }
        }
    }

    fn clear_stale_pair_error(&mut self) {
        if let Some(prev) = self.last_pair_error.take() {
            if self.slot_a.error.as_deref() == Some(prev.as_str()) {
                self.slot_a.error = None;
            }
        }
    }

    /// Return a non-fatal reminder when Photo A and Photo B aspect ratios differ by > 2%.
    pub fn aspect_mismatch_warning(&self) -> Option<String> {
        let (Some(a), Some(b)) = (self.slot_a.cloud.as_deref(), self.slot_b.cloud.as_deref())
        else {
            return None;
        };
        if a.width == 0 || a.height == 0 || b.width == 0 || b.height == 0 {
            return None;
        }
        let ar_a = f64::from(a.width) / f64::from(a.height);
        let ar_b = f64::from(b.width) / f64::from(b.height);
        let rel_diff = (ar_a - ar_b).abs() / ar_a.max(ar_b);
        if rel_diff <= 0.02 {
            return None;
        }
        Some(format!(
            "Aspect ratios differ by {:.1}% (A: {}×{}, B: {}×{}) — match the target clip's aspect ratio in your NLE or export settings.",
            rel_diff * 100.0,
            a.width,
            a.height,
            b.width,
            b.height,
        ))
    }

    /// Resolve a preset by name across saved/built-in presets, falling back to active or default.
    pub fn resolve_preset_by_name(&self, name: &str) -> PointCloudPreset {
        if let Some(found) = self
            .saved_presets
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
        {
            return found.clone();
        }
        if self.preset.name.eq_ignore_ascii_case(name) {
            return self.preset.clone();
        }
        PointCloudPreset::default()
    }
}

/// Long-running background job currently executing on the worker thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveTask {
    CheckingModels,
    DownloadingModels,
    ImportingModels,
    Segmenting,
    RefiningEdges,
    ExportingFocusPng,
    Reconstructing,
    ImportingScene,
    LoadingAutosave,
    ExportingSplat,
    ExportingPly,
    ExportingMp4,
    BridgeJob,
}

/// File export format identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportKind {
    Splat,
    Ply,
    Mp4,
    FocusPng,
}

/// Commands dispatched from the UI thread to the background worker thread.
#[derive(Debug, Clone)]
pub enum WorkerCommand {
    CheckOrDownloadModels {
        skip_auto_download_if_bridge_ready: bool,
    },
    SetComputeDevice(ComputeDevice),
    SaveUserConfig(UserConfig),
    ImportModelsFolder(PathBuf),
    LoadPreview(PathBuf),
    SegmentPhoto {
        path: PathBuf,
        compute_device: ComputeDevice,
    },
    RefineBiRefNet {
        source_rgb: Arc<RgbImage>,
        current_mask: GrayImage,
        compute_device: ComputeDevice,
    },
    ExportFocusPng {
        source_rgb: Arc<RgbImage>,
        mask: GrayImage,
        settings: DefocusSettings,
        out_path: PathBuf,
    },
    ReconstructLayered {
        segment: Arc<SegmentResult>,
        edited_mask: GrayImage,
        settings: MaskSettings,
        splat_limit: usize,
        compute_device: ComputeDevice,
        autosave_enabled: bool,
        source_filename: String,
        source_path: Option<PathBuf>,
    },
    ReconstructFull {
        path: PathBuf,
        compute_device: ComputeDevice,
        autosave_enabled: bool,
    },
    ImportSceneFile(PathBuf),
    RefreshAutosaves {
        bridge_url: Option<String>,
    },
    LoadAutosaveFolder(PathBuf),
    LoadServerAutosave {
        url: String,
        folder: String,
        cache_dir: PathBuf,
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
    ExportCameraPathMp4 {
        spv1: Arc<Spv1Scene>,
        home_pose: CameraPose,
        photo_path: Option<PathBuf>,
        out_path: PathBuf,
        opts: ExportVideoOptions,
    },
    ExportHybridMp4 {
        scene_json_path: PathBuf,
        snapshot: Box<HybridRenderSnapshot>,
        home_pose: Option<CameraPose>,
        photo_path: Option<PathBuf>,
        point_cloud_preset: Option<PointCloudPreset>,
        source_photo_path: Option<PathBuf>,
        out_path: PathBuf,
        opts: ExportVideoOptions,
    },
    ExtractPointCloudSlot {
        slot_index: u8,
        path: PathBuf,
        max_edge: u32,
        bridge_url: Option<String>,
        compute_device: ComputeDevice,
    },
    LoadPointCloudPresets,
    SavePointCloudPreset(PointCloudPreset),
    DeletePointCloudPreset(String),
    ExportPointCloudMp4 {
        paired: Arc<PairedPointClouds>,
        has_slot_b: bool,
        out_path: PathBuf,
        opts: PointCloudExportOptions,
    },
    ProbePythonBridge {
        url: String,
    },
    BridgeCreateFullJob {
        url: String,
        photo_path: PathBuf,
        opts: BridgeJobOptions,
        cache_dir: PathBuf,
    },
    BridgeCreateLayeredJob {
        url: String,
        photo_path: PathBuf,
        filename: String,
    },
    BridgeRefineBiRefNet {
        url: String,
        job_id: String,
        mask_png: Vec<u8>,
    },
    BridgeExportFocusPng {
        url: String,
        job_id: String,
        mask_png: Vec<u8>,
        settings: DefocusSettings,
        out_path: PathBuf,
    },
    BridgeReconstructLayered {
        url: String,
        job_id: String,
        mask_png: Vec<u8>,
        settings: MaskSettings,
        cache_dir: PathBuf,
        source_name: String,
    },
    BridgeSwitchJobToFull {
        url: String,
        job_id: String,
        opts: BridgeJobOptions,
        cache_dir: PathBuf,
    },
    BridgeFetchEffectsMeta {
        url: String,
        scene_ref: String,
    },
    StartPythonBridge {
        url: String,
        explicit_dir: Option<PathBuf>,
    },
    BridgeSamPoints {
        url: String,
        job_id: String,
        points: Vec<(f32, f32, i32)>,
    },
    BridgeSamText {
        url: String,
        job_id: String,
        prompt: String,
    },
    BridgeFetchSamInstance {
        url: String,
        job_id: String,
        index: usize,
    },
    BridgeSaveEffects {
        url: String,
        scene_ref: String,
        effects: SceneEffects,
    },
    BridgeAutoLights {
        url: String,
        scene_ref: Option<String>,
        local_import_dir: Option<PathBuf>,
        local_hybrid_dir: Option<PathBuf>,
    },
    BridgeExtractProps {
        url: String,
        scene_ref: Option<String>,
        local_import_dir: Option<PathBuf>,
        local_hybrid_dir: Option<PathBuf>,
        req: ExtractPropsRequest,
    },
    BridgePatchPropsVisibility {
        url: String,
        scene_ref: String,
        updates: HashMap<String, String>,
    },
    BridgeRemoveProps {
        url: String,
        scene_ref: Option<String>,
        local_import_dir: Option<PathBuf>,
        local_hybrid_dir: Option<PathBuf>,
        prompt: String,
    },
    BridgeCutoutInpaint {
        url: String,
        scene_ref: Option<String>,
        local_import_dir: Option<PathBuf>,
        local_hybrid_dir: Option<PathBuf>,
    },
    BridgeRestoreStreet {
        url: String,
        scene_ref: Option<String>,
        local_import_dir: Option<PathBuf>,
        local_hybrid_dir: Option<PathBuf>,
    },
    BridgeAutoWater {
        url: String,
        scene_ref: Option<String>,
        local_import_dir: Option<PathBuf>,
        local_hybrid_dir: Option<PathBuf>,
    },
    BridgeAiWaterFlow {
        url: String,
        scene_ref: Option<String>,
        local_import_dir: Option<PathBuf>,
        local_hybrid_dir: Option<PathBuf>,
    },
    BridgeUploadFlowMap {
        url: String,
        scene_ref: Option<String>,
        local_import_dir: Option<PathBuf>,
        local_hybrid_dir: Option<PathBuf>,
        png_bytes: Vec<u8>,
        save_effects: Option<SceneEffects>,
    },
    SaveLocalFlowMap {
        scene_dir: PathBuf,
        png_bytes: Vec<u8>,
    },
    SaveLocalEffects {
        scene_dir: PathBuf,
        effects: SceneEffects,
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
        auto_download_skipped: bool,
        models_dir: PathBuf,
        config_path: PathBuf,
        compute_device: ComputeDevice,
    },
    ConfigLoaded(UserConfig),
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
    BiRefNetRefineFinished(GrayImage),
    SceneFinished {
        mode: AppMode,
        result: SceneResult,
    },
    SceneImported {
        path: PathBuf,
        spv1: Spv1Scene,
    },
    SavedScenesListed {
        entries: Vec<SavedSceneEntry>,
        include_server: bool,
    },
    AutosaveLoaded {
        loaded: Box<LoadedAutosave>,
        preview_rgb: Option<RgbImage>,
        spv1: Option<Spv1Scene>,
        bridge_scene_ref: Option<String>,
        local_autosave_dir: Option<PathBuf>,
        ai_water_flow_available: Option<bool>,
    },
    BridgeSceneRefBound(String),
    VideoProgress {
        done_frames: u32,
        total_frames: u32,
    },
    ExportFinished {
        kind: ExportKind,
        path: PathBuf,
    },
    BridgeStarting {
        url: String,
    },
    BridgeStartFailed {
        url: String,
        error: String,
    },
    BridgeStatusChecked {
        url: String,
        status: Option<BridgeStatus>,
    },
    BridgeLayeredSegmentFinished {
        job_id: String,
        photo_path: PathBuf,
        source_rgb: RgbImage,
        focal: f32,
        mask: GrayImage,
        no_subject_detected: bool,
        elapsed_s: f32,
    },
    BridgeJobFinished {
        job_id: String,
        spv1: Option<Spv1Scene>,
        hybrid_scene_json: Option<PathBuf>,
        source_name: String,
        stage_timings: Vec<StageTiming>,
        ai_water_flow_available: Option<bool>,
        is_full_scene: bool,
    },
    BridgeEffectsMetaLoaded {
        ai_water_flow_available: bool,
    },
    SamMaskReady(GrayImage),
    SamInstanceMaskReady {
        index: usize,
        mask: GrayImage,
    },
    SamTextResults(Vec<SamTextInstance>),
    BridgeEffectsUpdated {
        effects: SceneEffects,
        done_busy: bool,
    },
    BridgeHybridReloadNeeded {
        done_busy: bool,
    },
    LocalFlowMapSaved,
    PointCloudSlotReady {
        slot_index: u8,
        source_path: PathBuf,
        cloud: Arc<PointCloudData>,
        model_tag: u32,
    },
    PointCloudSlotFailed {
        slot_index: u8,
        error: String,
    },
    PointCloudPresetsLoaded(Vec<PointCloudPreset>),
    TaskCancelled(ActiveTask),
    TaskFailed {
        task: ActiveTask,
        error: String,
        media_feature_pack_missing: bool,
    },
}

#[derive(Debug)]
struct WorldFramingCache {
    scene_id: u64,
    spv: Weak<Spv1Scene>,
    count: usize,
    center: [f32; 3],
    distance: f32,
}

/// Complete UI and pipeline state owned by the main thread.
#[derive(Debug)]
pub struct AppState {
    pub stage: StageView,
    pub view_tab: ViewTab,
    pub mode: AppMode,
    pub theme: ThemeMode,
    pub accent: AccentPreset,
    pub left_dock_open: bool,
    pub right_inspector_open: bool,
    pub zen_mode: bool,
    pub shortcuts_open: bool,
    pub telemetry_expanded: bool,
    pub compare_opacity: f32,
    pub autosave_enabled: bool,
    pub autosaves: Vec<SavedSceneEntry>,
    pub sources: Vec<SourceItem>,
    pub selected_source_id: Option<u64>,
    next_source_id: u64,
    pub active_photo_path: Option<PathBuf>,
    pub active_photo_name: String,
    pub active_photo_dims: Option<(u32, u32)>,
    pub preview_photo: Option<RgbImage>,
    pub preview_revision: u64,
    pub segment_result: Option<Arc<SegmentResult>>,
    pub mask_editor: Option<MaskEditorState>,
    pub show_no_subject_banner: bool,
    pub sam_text: String,
    pub sam_instances: Vec<SamTextInstance>,
    pub selected_instance_ids: Vec<usize>,
    pub sam_instance_masks: HashMap<usize, GrayImage>,
    pub sam_busy: bool,
    pub sam_pending_fetches: usize,
    pub biref_busy: bool,
    pub scene_result: Option<Arc<SceneResult>>,
    pub imported_spv1: Option<Arc<Spv1Scene>>,
    pub scene_id: u64,
    world_framing_cache: Mutex<Option<WorldFramingCache>>,
    #[cfg(test)]
    world_framing_computes: AtomicU64,
    pub camera_mode: CameraMode,
    pub camera: CameraState,
    pub free_camera: FreeCameraState,
    pub viewing_photo_in_scene: bool,
    pub full_quality: String,
    pub full_auto_objects: bool,
    pub full_export_meshes: bool,
    pub full_object_preset: String,
    pub hybrid_ui: HybridUiState,
    pub point_cloud_ui: PointCloudUiState,
    pub video_options: ExportVideoOptions,
    pub video_source_hybrid: bool,
    pub camera_preview_active: bool,
    pub camera_preview_started_at: Option<f64>,
    pub camera_preview_time_s: Option<f32>,
    pub camera_preview_prev_playing: Option<bool>,
    pub show_path_overlay: bool,
    pub bridge_enabled: bool,
    pub bridge_auto_start: bool,
    pub bridge_url: String,
    pub bridge_dir: Option<String>,
    pub bridge_starting: bool,
    pub bridge_status: Option<BridgeStatus>,
    pub bridge_job_id: Option<String>,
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
    pub last_pipeline_was_bridge_full: bool,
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
            view_tab: ViewTab::Photo,
            mode: AppMode::SubjectFocus,
            theme: ThemeMode::Dark,
            accent: AccentPreset::Amber,
            left_dock_open: true,
            right_inspector_open: true,
            zen_mode: false,
            shortcuts_open: false,
            telemetry_expanded: false,
            compare_opacity: 0.0,
            autosave_enabled: true,
            autosaves: Vec::new(),
            sources: Vec::new(),
            selected_source_id: None,
            next_source_id: 1,
            active_photo_path: None,
            active_photo_name: "No photo selected".to_string(),
            active_photo_dims: None,
            preview_photo: None,
            preview_revision: 0,
            segment_result: None,
            mask_editor: None,
            show_no_subject_banner: false,
            sam_text: String::new(),
            sam_instances: Vec::new(),
            selected_instance_ids: Vec::new(),
            sam_instance_masks: HashMap::new(),
            sam_busy: false,
            sam_pending_fetches: 0,
            biref_busy: false,
            scene_result: None,
            imported_spv1: None,
            scene_id: 0,
            world_framing_cache: Mutex::new(None),
            #[cfg(test)]
            world_framing_computes: AtomicU64::new(0),
            camera_mode: CameraMode::Framed,
            camera: CameraState::default(),
            free_camera: FreeCameraState::default(),
            viewing_photo_in_scene: false,
            full_quality: "high".to_string(),
            full_auto_objects: true,
            full_export_meshes: true,
            full_object_preset: "vehicles".to_string(),
            hybrid_ui: HybridUiState::default(),
            point_cloud_ui: PointCloudUiState::default(),
            video_options: ExportVideoOptions::default(),
            video_source_hybrid: false,
            camera_preview_active: false,
            camera_preview_started_at: None,
            camera_preview_time_s: None,
            camera_preview_prev_playing: None,
            show_path_overlay: true,
            bridge_enabled: true,
            bridge_auto_start: true,
            bridge_url: DEFAULT_PYTHON_BRIDGE_URL.to_string(),
            bridge_dir: None,
            bridge_starting: false,
            bridge_status: None,
            bridge_job_id: None,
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
            last_pipeline_was_bridge_full: false,
            status_message: "Checking local ONNX models…".to_string(),
            error_banner: None,
            info_banner: None,
        }
    }

    /// Build a [`UserConfig`] snapshot of current UI & runtime settings.
    pub fn to_user_config(&self) -> UserConfig {
        UserConfig {
            compute_device: self.compute_device,
            theme: self.theme,
            accent: self.accent,
            left_dock_open: self.left_dock_open,
            right_inspector_open: self.right_inspector_open,
            autosave_enabled: self.autosave_enabled,
            python_bridge_enabled: self.bridge_enabled,
            python_bridge_auto_start: self.bridge_auto_start,
            python_bridge_url: self.bridge_url.clone(),
            python_bridge_dir: self.bridge_dir.clone(),
            models: HashMap::new(),
        }
    }

    /// Apply persisted [`UserConfig`] fields loaded at startup.
    pub fn apply_user_config(&mut self, cfg: &UserConfig) {
        self.compute_device = cfg.compute_device;
        self.theme = cfg.theme;
        self.accent = cfg.accent;
        self.left_dock_open = cfg.left_dock_open;
        self.right_inspector_open = cfg.right_inspector_open;
        self.autosave_enabled = cfg.autosave_enabled;
        self.bridge_enabled = cfg.python_bridge_enabled;
        self.bridge_auto_start = cfg.python_bridge_auto_start;
        self.bridge_dir = cfg.python_bridge_dir.clone();
        if !cfg.python_bridge_url.trim().is_empty() {
            self.bridge_url = cfg.python_bridge_url.clone();
        }
    }

    /// Snapshot live Hybrid 3D viewer settings and item overrides for offline MP4 export.
    pub fn hybrid_render_snapshot(&self) -> HybridRenderSnapshot {
        let pal = crate::theme::StudioPalette::from_config(self.theme, self.accent);
        // Guard item_overrides during cold export before the Hybrid tab reloads scene items.
        let item_overrides = if self.hybrid_ui.needs_reload {
            HashMap::new()
        } else {
            self.hybrid_ui
                .items
                .iter()
                .map(|it| (it.id.clone(), (it.display, it.length_factor)))
                .collect()
        };
        HybridRenderSnapshot {
            view_mode: self.hybrid_ui.view_mode,
            shading: self.hybrid_ui.shading,
            wireframe: self.hybrid_ui.wireframe,
            brightness: self.hybrid_ui.brightness,
            accent_rgb: pal.accent_rgb_f32(),
            clear_color: pal.wgpu_clear_color(false),
            effects: (!self.hybrid_ui.needs_reload).then(|| self.hybrid_ui.effects.clone()),
            item_overrides,
        }
    }

    /// Return the photo-matched home [`FreeCameraState`] for either Hybrid 3D or the SPV1 scene.
    pub fn home_free_camera_for_source(&self, is_hybrid: bool) -> FreeCameraState {
        if is_hybrid && self.has_hybrid() {
            let z = self.hybrid_ui.home_pivot_depth_m.max(0.5);
            return FreeCameraState {
                target: [0.0, 0.0, z],
                distance: z,
                yaw: 0.0,
                pitch: 0.0,
                fov_deg: self.hybrid_ui.home_fov_deg.clamp(5.0, 140.0),
            };
        }
        if let Some(spv) = self.active_spv1() {
            let custom_target = spv.focus_center.filter(|c| c.iter().all(|v| v.is_finite()));
            let custom_dist = spv.orbit_distance.filter(|d| d.is_finite() && *d > 0.05);
            if spv.default_free_camera {
                let (target, distance) = match (custom_target, custom_dist) {
                    (Some(t), Some(d)) => (t, d),
                    _ => {
                        let (center, dist) = self.cached_world_framing(&spv);
                        (custom_target.unwrap_or(center), custom_dist.unwrap_or(dist))
                    }
                };
                return FreeCameraState {
                    target,
                    distance,
                    yaw: 0.0,
                    pitch: 0.0,
                    fov_deg: 45.0,
                };
            }
            let z = spv.center_depth.max(0.25);
            return FreeCameraState {
                target: custom_target.unwrap_or([0.0, 0.0, z]),
                distance: custom_dist.unwrap_or(z),
                yaw: 0.0,
                pitch: 0.0,
                fov_deg: spv.vertical_fov_deg(),
            };
        }
        FreeCameraState::default()
    }

    /// Return the active scene's photo-matched home [`FreeCameraState`].
    pub fn home_free_camera(&self) -> FreeCameraState {
        self.home_free_camera_for_source(self.view_tab == ViewTab::Hybrid)
    }

    /// Stop any active camera-motion preview, optionally restoring the home camera
    /// and resetting `compare_opacity` when Photo → Scene Fade is enabled.
    pub fn stop_camera_preview(&mut self, restore_home: bool) {
        let was_active = self.camera_preview_active
            || self.camera_preview_started_at.is_some()
            || self.camera_preview_time_s.is_some();
        self.camera_preview_active = false;
        self.camera_preview_started_at = None;
        self.camera_preview_time_s = None;
        if let Some(prev) = self.camera_preview_prev_playing.take() {
            self.hybrid_ui.playing = prev;
        }
        if !was_active {
            return;
        }
        if restore_home {
            self.free_camera = self.home_free_camera();
        }
        if self
            .hybrid_ui
            .effects
            .camera_motion
            .overlay_transition
            .enabled
        {
            self.compare_opacity = 0.0;
        }
    }

    fn cached_world_framing(&self, spv: &Arc<Spv1Scene>) -> ([f32; 3], f32) {
        if let Some(entry) = self
            .world_framing_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            if entry.scene_id == self.scene_id
                && entry.count == spv.count
                && std::ptr::eq(entry.spv.as_ptr(), Arc::as_ptr(spv))
            {
                return (entry.center, entry.distance);
            }
        }
        #[cfg(test)]
        self.world_framing_computes.fetch_add(1, Ordering::Relaxed);
        let (center, distance) = spv.world_framing();
        *self
            .world_framing_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(WorldFramingCache {
            scene_id: self.scene_id,
            spv: Arc::downgrade(spv),
            count: spv.count,
            center,
            distance,
        });
        (center, distance)
    }

    /// Return the currently displayed [`Spv1Scene`], whether generated or imported.
    pub fn active_spv1(&self) -> Option<Arc<Spv1Scene>> {
        if let Some(imp) = &self.imported_spv1 {
            return Some(Arc::clone(imp));
        }
        self.scene_result.as_ref().map(|r| Arc::clone(&r.spv1))
    }

    pub fn has_photo(&self) -> bool {
        self.preview_photo.is_some()
            || self
                .active_photo_path
                .as_deref()
                .is_some_and(is_supported_image_path)
    }

    pub fn has_mask(&self) -> bool {
        self.mask_editor.is_some()
    }

    pub fn has_scene(&self) -> bool {
        self.scene_result.is_some() || self.imported_spv1.is_some()
    }

    pub fn has_hybrid(&self) -> bool {
        self.hybrid_ui.scene_json_path.is_some()
    }

    pub fn bridge_ready(&self) -> bool {
        self.bridge_enabled && self.bridge_status.as_ref().is_some_and(|s| s.ready)
    }

    pub fn can_run_pipeline(&self) -> bool {
        self.models_ready || self.bridge_ready()
    }

    pub fn ai_water_flow_available(&self) -> bool {
        if !self.bridge_ready() {
            return false;
        }
        if let Some(avail) = self.hybrid_ui.ai_water_flow_available {
            return avail;
        }
        if self.hybrid_ui.bridge_scene_ref.is_none() && self.hybrid_ui.local_autosave_dir.is_some()
        {
            return true;
        }
        self.bridge_status
            .as_ref()
            .is_some_and(|s| s.ai_water_flow_available)
    }

    /// Clear per-scene reconstruction, mask, SAM, bridge, and Hybrid UI state while preserving
    /// general user preferences (panel tabs, prop presets, outliner query, playing flag).
    pub fn reset_scene_state(&mut self) {
        self.segment_result = None;
        self.clear_sam_state();
        self.mask_editor = None;
        self.biref_busy = false;
        self.show_no_subject_banner = false;
        self.scene_result = None;
        self.imported_spv1 = None;
        self.bridge_job_id = None;
        self.stop_camera_preview(false);
        self.hybrid_ui.scene_json_path = None;
        self.hybrid_ui.bridge_scene_ref = None;
        self.hybrid_ui.local_autosave_dir = None;
        self.hybrid_ui.ai_water_flow_available = None;
        self.hybrid_ui.needs_reload = false;
        self.hybrid_ui.effects_dirty = false;
        self.hybrid_ui.items.clear();
        self.hybrid_ui.selected_id = None;
        self.hybrid_ui.hovered_id = None;
        self.hybrid_ui.selected_light_id = None;
        self.hybrid_ui.placing_light = false;
        self.hybrid_ui.class_filter = "all".to_string();
        self.hybrid_ui.effects = SceneEffects::default();
        self.hybrid_ui.street_has_backup = false;
        self.hybrid_ui.has_fused_ply = false;
        self.video_source_hybrid = false;
        self.viewing_photo_in_scene = false;
        self.compare_opacity = 0.0;
        self.camera = CameraState::default();
    }

    /// Switch the Optical Darkroom view tab if its backing content is available.
    pub fn switch_view_tab(&mut self, tab: ViewTab) -> bool {
        let allowed = match tab {
            ViewTab::Photo => {
                self.has_photo() || (!self.has_scene() && !self.has_hybrid() && !self.has_mask())
            }
            ViewTab::Mask => self.has_mask(),
            ViewTab::Scene => self.has_scene(),
            ViewTab::Hybrid => self.has_hybrid(),
            ViewTab::PointCloud => true,
        };
        if !allowed {
            return false;
        }
        let changed = self.view_tab != tab;
        self.view_tab = tab;
        if changed {
            self.stop_camera_preview(true);
        }
        self.viewing_photo_in_scene = tab == ViewTab::Photo && self.has_scene();
        if self.stage != StageView::ModelSetup {
            self.stage = match tab {
                ViewTab::Photo => {
                    if self.has_scene() {
                        StageView::Viewport3D
                    } else {
                        StageView::Empty
                    }
                }
                ViewTab::Mask => StageView::MaskEditor,
                ViewTab::Scene | ViewTab::Hybrid | ViewTab::PointCloud => StageView::Viewport3D,
            };
        }
        true
    }

    /// Register or activate a source entry in the LeftDock multi-source list.
    pub fn register_source(&mut self, mut item: SourceItem) -> u64 {
        if let Some(path) = &item.path {
            if let Some(existing) = self
                .sources
                .iter_mut()
                .find(|s| s.path.as_ref() == Some(path))
            {
                let id = existing.id;
                if item.preview_rgb.is_some() {
                    existing.preview_rgb = item.preview_rgb;
                }
                if item.dims.is_some() {
                    existing.dims = item.dims;
                }
                self.selected_source_id = Some(id);
                return id;
            }
        }
        let id = self.next_source_id;
        self.next_source_id += 1;
        item.id = id;
        self.sources.push(item);
        self.selected_source_id = Some(id);
        id
    }

    /// Remove a user source entry by ID.
    pub fn remove_source(&mut self, id: u64) {
        if let Some(pos) = self.sources.iter().position(|s| s.id == id && s.removable) {
            self.sources.remove(pos);
            if self.selected_source_id == Some(id) {
                if let Some(next_id) = self.sources.last().map(|s| s.id) {
                    self.select_source_by_id(next_id);
                } else {
                    self.selected_source_id = None;
                    self.active_photo_path = None;
                    self.active_photo_name = "No photo selected".to_string();
                    self.active_photo_dims = None;
                    self.preview_photo = None;
                    self.preview_revision = self.preview_revision.wrapping_add(1);
                    self.reset_scene_state();
                    self.view_tab = ViewTab::Photo;
                    self.stage = if self.can_run_pipeline() {
                        StageView::Empty
                    } else {
                        StageView::ModelSetup
                    };
                }
            }
        }
    }

    /// Activate an existing source entry from the LeftDock list.
    pub fn select_source_by_id(&mut self, id: u64) {
        let Some(item) = self.sources.iter().find(|s| s.id == id).cloned() else {
            return;
        };
        self.reset_scene_state();
        self.selected_source_id = Some(id);
        self.active_photo_name = item.name.clone();
        self.active_photo_path = item.path.clone();
        self.active_photo_dims = item.dims;
        self.preview_photo = item.preview_rgb.clone();
        self.preview_revision = self.preview_revision.wrapping_add(1);
        self.scene_result = item.scene.clone();
        self.imported_spv1 = item.spv1.clone();
        self.hybrid_ui.scene_json_path = item.hybrid_scene_json.clone();
        self.bridge_job_id = item.bridge_job_id.clone();
        self.hybrid_ui.bridge_scene_ref = item.bridge_scene_ref.clone().or_else(|| {
            item.hybrid_scene_json
                .as_ref()
                .and_then(|_| item.bridge_job_id.clone())
        });
        self.hybrid_ui.local_autosave_dir = item.local_autosave_dir.clone();
        if item.hybrid_scene_json.is_some() {
            self.hybrid_ui.needs_reload = true;
            self.video_source_hybrid = true;
        }
        self.camera_mode = if self.active_spv1().is_some_and(|s| s.default_free_camera) {
            CameraMode::Free3D
        } else {
            CameraMode::Framed
        };
        self.scene_id = self.scene_id.wrapping_add(1);
        if item.hybrid_scene_json.is_some() {
            self.view_tab = ViewTab::Hybrid;
            self.stage = StageView::Viewport3D;
        } else if item.scene.is_some() || item.spv1.is_some() {
            self.view_tab = ViewTab::Scene;
            self.stage = StageView::Viewport3D;
        } else {
            self.view_tab = ViewTab::Photo;
            self.stage = if self.can_run_pipeline() {
                StageView::Empty
            } else {
                StageView::ModelSetup
            };
        }
        self.free_camera = self.home_free_camera();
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

    /// Stage `(id, label)` list for the given mode and backend (Bridge Full Scene vs local ONNX).
    pub fn stage_definitions_for_run(
        mode: AppMode,
        bridge_full: bool,
    ) -> &'static [(&'static str, &'static str)] {
        if mode == AppMode::FullScene && bridge_full {
            &[
                ("objects", "Detect objects"),
                ("geometry", "3D geometry"),
                ("warm_fit", "Warm 3DGS fit"),
                ("refine", "Tiled Difix refine"),
                ("preview", "Pack preview"),
            ]
        } else {
            Self::stage_definitions(mode)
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
        let name = display_name.unwrap_or(fallback_name);
        let bounded = preview.map(|rgb| {
            if rgb.width.max(rgb.height) > PREVIEW_MAX_EDGE {
                downscale_rgb_preview(&rgb, PREVIEW_MAX_EDGE)
            } else {
                rgb
            }
        });
        let is_sample = name == EXAMPLE_DISPLAY_NAME;
        self.reset_scene_state();
        self.active_photo_name = name.clone();
        self.active_photo_path = Some(photo_path.clone());
        self.active_photo_dims = dims;
        self.preview_photo = bounded.clone();
        self.preview_revision = self.preview_revision.wrapping_add(1);
        self.stage_timings.clear();
        self.segment_elapsed_s = None;
        self.current_stage = None;
        self.stage_started_at = None;
        self.progress_pct = None;
        self.error_banner = None;
        self.info_banner = None;
        self.view_tab = ViewTab::Photo;
        self.stage = if self.can_run_pipeline() {
            StageView::Empty
        } else {
            StageView::ModelSetup
        };
        self.last_pipeline_was_bridge_full = false;
        self.register_source(SourceItem {
            id: 0,
            kind: if is_sample {
                SourceKind::Sample
            } else {
                SourceKind::Photo
            },
            name,
            status: if is_sample { "Sample" } else { "Ready" }.to_string(),
            path: Some(photo_path),
            dims,
            preview_rgb: bounded,
            scene: None,
            spv1: None,
            hybrid_scene_json: None,
            bridge_job_id: None,
            bridge_scene_ref: None,
            local_autosave_dir: None,
            removable: !is_sample,
        });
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
        self.imported_spv1 = None;
        self.mask_editor = None;
        self.segment_result = None;
        self.show_no_subject_banner = false;
        self.viewing_photo_in_scene = false;
        self.stage_timings.clear();
        self.segment_elapsed_s = None;
        self.last_pipeline_mode = Some(self.mode);
        self.last_pipeline_was_bridge_full = false;
        self.stage = StageView::Empty;
        self.view_tab = ViewTab::Photo;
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
                    autosave_enabled: self.autosave_enabled,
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
        self.last_pipeline_was_bridge_full = false;
        self.device = initial_execution_device(self.compute_device);
        self.error_banner = None;
        self.info_banner = None;
        self.scene_result = None;
        self.imported_spv1 = None;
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

        let source_path = self.active_photo_path.clone();
        let source_filename = source_path
            .as_deref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                let trimmed = self.active_photo_name.trim();
                if trimmed.is_empty() || trimmed == "No photo selected" {
                    "focus_scene".to_string()
                } else {
                    trimmed.to_string()
                }
            });

        Some(WorkerCommand::ReconstructLayered {
            segment,
            edited_mask,
            settings,
            splat_limit: DEFAULT_SPLAT_LIMIT,
            compute_device: self.compute_device,
            autosave_enabled: self.autosave_enabled,
            source_filename,
            source_path,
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
        self.last_pipeline_was_bridge_full = false;
        self.device = initial_execution_device(self.compute_device);
        self.mask_editor = None;
        self.segment_result = None;
        self.show_no_subject_banner = false;
        self.error_banner = None;
        self.info_banner = None;
        self.scene_result = None;
        self.imported_spv1 = None;
        self.stage = StageView::Empty;
        self.view_tab = ViewTab::Photo;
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
            autosave_enabled: self.autosave_enabled,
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

    /// Clear cached SAM 3 instances, selections, fetched masks, busy flag, and editor preview.
    pub fn clear_sam_state(&mut self) {
        self.sam_instances.clear();
        self.selected_instance_ids.clear();
        self.sam_instance_masks.clear();
        self.sam_pending_fetches = 0;
        self.sam_busy = false;
        if let Some(editor) = &mut self.mask_editor {
            editor.clear_sam();
        }
    }

    /// Return whether the top-bar `Models` / `Close Setup` toggle button should be enabled.
    pub fn can_toggle_model_setup(&self) -> bool {
        self.busy_task.is_none() && (self.stage != StageView::ModelSetup || self.can_run_pipeline())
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
        Some(WorkerCommand::CheckOrDownloadModels {
            skip_auto_download_if_bridge_ready: false,
        })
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

    fn apply_mask_editor_state(
        &mut self,
        photo_path: PathBuf,
        source_rgb: &RgbImage,
        mask: &GrayImage,
        no_subject_detected: bool,
        elapsed_s: f32,
    ) {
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
        self.active_photo_dims = Some((source_rgb.width, source_rgb.height));
        if self.preview_photo.is_none() {
            self.preview_photo = Some(downscale_rgb_preview(source_rgb, PREVIEW_MAX_EDGE));
            self.preview_revision = self.preview_revision.wrapping_add(1);
        }
        self.show_no_subject_banner = no_subject_detected || is_no_subject(mask);
        self.segment_elapsed_s = Some(elapsed_s);
        self.stage_timings = vec![StageTiming {
            stage: "segment".to_string(),
            seconds: elapsed_s,
        }];
        self.clear_sam_state();
        self.mask_editor = Some(MaskEditorState::from_source(source_rgb, mask));
        self.stage = StageView::MaskEditor;
        self.view_tab = ViewTab::Mask;
        self.busy_task = None;
        self.cancelling = false;
        self.progress_pct = None;
        self.current_stage = None;
        self.stage_started_at = None;
        self.error_banner = None;
        self.status_message = if self.show_no_subject_banner {
            "No clear subject detected. Paint the mask or switch to Full Scene.".to_string()
        } else {
            "Review the subject mask, then click Reconstruct 3D.".to_string()
        };
    }

    /// Populate mask editor state after Phase 1 BiRefNet segmentation finishes.
    pub fn apply_segment_result(&mut self, photo_path: PathBuf, result: SegmentResult) {
        self.apply_mask_editor_state(
            photo_path,
            &result.source_rgb,
            &result.mask,
            result.no_subject_detected,
            result.elapsed_s,
        );
        self.segment_result = Some(Arc::new(result));
    }

    /// Apply a [`WorkerEvent`] emitted by the background worker thread.
    pub fn handle_worker_event(&mut self, event: WorkerEvent) {
        match event {
            WorkerEvent::ModelsChecked {
                statuses,
                all_ready,
                download_urls,
                has_unconfigured_urls,
                auto_download_skipped,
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
                        self.stage = if self.has_scene() {
                            StageView::Viewport3D
                        } else if self.mask_editor.is_some() {
                            StageView::MaskEditor
                        } else {
                            StageView::Empty
                        };
                    }
                    self.status_message = "All ONNX models verified and ready.".to_string();
                } else if auto_download_skipped {
                    self.busy_task = None;
                    self.cancelling = false;
                    self.status_message =
                        "Connected to Python/CUDA bridge (local ONNX models optional).".to_string();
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
            WorkerEvent::ConfigLoaded(cfg) => self.apply_user_config(&cfg),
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
                    self.stage = if self.has_scene() {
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
                self.error_banner = error;
                if all_ready {
                    self.stage = StageView::Empty;
                    self.info_banner = Some("All ONNX models verified and imported.".to_string());
                    self.status_message = "Models ready — open a photo or try sample.".to_string();
                } else {
                    self.stage = StageView::ModelSetup;
                    if imported.is_empty() && self.error_banner.is_none() {
                        self.info_banner = Some(
                            "No matching birefnet.onnx, lama.onnx, or moge2.onnx files found."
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
                let bounded = if preview_rgb.width.max(preview_rgb.height) > PREVIEW_MAX_EDGE {
                    downscale_rgb_preview(&preview_rgb, PREVIEW_MAX_EDGE)
                } else {
                    preview_rgb
                };
                if let Some(src) = self
                    .sources
                    .iter_mut()
                    .find(|s| s.path.as_ref() == Some(&photo_path))
                {
                    src.preview_rgb = Some(bounded.clone());
                    src.dims = Some((orig_width, orig_height));
                }
                if self.active_photo_path.as_ref() == Some(&photo_path) {
                    self.active_photo_dims = Some((orig_width, orig_height));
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
            WorkerEvent::BiRefNetRefineFinished(mask) => {
                self.biref_busy = false;
                self.busy_task = None;
                self.progress_pct = None;
                self.current_stage = None;
                self.stage_started_at = None;
                self.clear_sam_state();
                if let Some(editor) = &mut self.mask_editor {
                    editor.replace_working_mask(mask);
                    self.update_no_subject_from_editor();
                    self.status_message = "BiRefNet edge refinement applied.".to_string();
                }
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
                let count = result.spv1.count.max(result.packed.splat_count);
                let free_cam = result.spv1.default_free_camera;
                let arc_res = Arc::new(result);
                self.reset_scene_state();
                if let Some(sel) = self.selected_source_id {
                    if let Some(src) = self.sources.iter_mut().find(|s| s.id == sel) {
                        src.scene = Some(Arc::clone(&arc_res));
                        src.spv1 = Some(Arc::clone(&arc_res.spv1));
                        src.status = format!("{count} splats");
                    }
                }
                self.scene_result = Some(arc_res);
                self.scene_id = self.scene_id.wrapping_add(1);
                self.camera_mode = if free_cam {
                    CameraMode::Free3D
                } else {
                    CameraMode::Framed
                };
                self.free_camera = self.home_free_camera();
                self.stage = StageView::Viewport3D;
                self.view_tab = ViewTab::Scene;
                self.busy_task = None;
                self.cancelling = false;
                self.progress_pct = None;
                self.current_stage = None;
                self.stage_started_at = None;
                self.error_banner = None;
                self.status_message = format!("3D scene ready ({count} splats).");
            }
            WorkerEvent::SceneImported { path, spv1 } => {
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("scene")
                    .to_string();
                let count = spv1.count;
                let free_cam = spv1.default_free_camera;
                let spv_arc = Arc::new(spv1);
                self.reset_scene_state();
                self.imported_spv1 = Some(Arc::clone(&spv_arc));
                self.active_photo_name = name.clone();
                self.active_photo_path = Some(path.clone());
                self.active_photo_dims = None;
                self.preview_photo = None;
                self.preview_revision = self.preview_revision.wrapping_add(1);
                self.scene_id = self.scene_id.wrapping_add(1);
                self.camera_mode = if free_cam {
                    CameraMode::Free3D
                } else {
                    CameraMode::Framed
                };
                self.free_camera = self.home_free_camera();
                self.view_tab = ViewTab::Scene;
                self.stage = StageView::Viewport3D;
                self.busy_task = None;
                self.progress_pct = None;
                self.stage_timings.clear();
                self.segment_elapsed_s = None;
                self.current_stage = None;
                self.stage_started_at = None;
                self.error_banner = None;
                self.register_source(SourceItem {
                    id: 0,
                    kind: SourceKind::ImportedSplat,
                    name,
                    status: format!("{count} splats"),
                    path: Some(path),
                    dims: None,
                    preview_rgb: None,
                    scene: None,
                    spv1: Some(spv_arc),
                    hybrid_scene_json: None,
                    bridge_job_id: None,
                    bridge_scene_ref: None,
                    local_autosave_dir: None,
                    removable: true,
                });
                self.status_message = format!("Imported {count} splats.");
            }
            WorkerEvent::SavedScenesListed {
                entries,
                include_server,
            } => {
                if include_server {
                    self.autosaves = entries;
                } else {
                    let mut merged: Vec<SavedSceneEntry> = self
                        .autosaves
                        .iter()
                        .filter(|e| matches!(e.origin, SavedSceneOrigin::Server { .. }))
                        .cloned()
                        .collect();
                    merged.extend(entries);
                    merged.sort_by(|a, b| {
                        saved_at_sort_key(&b.saved_at)
                            .cmp(&saved_at_sort_key(&a.saved_at))
                            .then_with(|| b.folder.cmp(&a.folder))
                    });
                    self.autosaves = merged;
                }
            }
            WorkerEvent::AutosaveLoaded {
                loaded,
                preview_rgb,
                spv1,
                bridge_scene_ref,
                local_autosave_dir,
                ai_water_flow_available,
            } => {
                let spv_arc = spv1.map(Arc::new);
                let free_cam = spv_arc.as_ref().is_some_and(|s| s.default_free_camera);
                let has_hyb = loaded.hybrid_scene_json.is_some();
                self.reset_scene_state();
                self.active_photo_name = loaded.name.clone();
                self.active_photo_path = loaded.source_path.clone();
                self.active_photo_dims = match (loaded.width, loaded.height) {
                    (Some(w), Some(h)) => Some((w, h)),
                    _ => preview_rgb.as_ref().map(|p| (p.width, p.height)),
                };
                self.preview_photo = preview_rgb.clone();
                self.preview_revision = self.preview_revision.wrapping_add(1);
                self.imported_spv1 = spv_arc.clone();
                self.hybrid_ui.scene_json_path = loaded.hybrid_scene_json.clone();
                self.hybrid_ui.bridge_scene_ref = bridge_scene_ref.clone();
                self.hybrid_ui.local_autosave_dir = local_autosave_dir.clone();
                self.hybrid_ui.ai_water_flow_available = ai_water_flow_available;
                if has_hyb {
                    self.hybrid_ui.needs_reload = true;
                    self.video_source_hybrid = true;
                }
                self.scene_id = self.scene_id.wrapping_add(1);
                self.busy_task = None;
                self.progress_pct = None;
                self.stage_timings.clear();
                self.segment_elapsed_s = None;
                self.current_stage = None;
                self.stage_started_at = None;
                self.error_banner = None;
                self.stage = StageView::Viewport3D;
                self.view_tab = if has_hyb {
                    ViewTab::Hybrid
                } else {
                    ViewTab::Scene
                };
                self.camera_mode = if free_cam {
                    CameraMode::Free3D
                } else {
                    CameraMode::Framed
                };
                self.free_camera = self.home_free_camera();
                self.register_source(SourceItem {
                    id: 0,
                    kind: SourceKind::Autosave,
                    name: loaded.name,
                    status: if has_hyb { "Hybrid" } else { "Saved" }.to_string(),
                    path: loaded.source_path,
                    dims: self.active_photo_dims,
                    preview_rgb,
                    scene: None,
                    spv1: spv_arc,
                    hybrid_scene_json: loaded.hybrid_scene_json,
                    bridge_job_id: None,
                    bridge_scene_ref,
                    local_autosave_dir,
                    removable: true,
                });
                self.status_message = "Loaded saved scene.".to_string();
            }
            WorkerEvent::BridgeSceneRefBound(scene_ref) => {
                self.hybrid_ui.bridge_scene_ref = Some(scene_ref.clone());
                if let Some(sel) = self.selected_source_id {
                    if let Some(src) = self.sources.iter_mut().find(|s| s.id == sel) {
                        src.bridge_scene_ref = Some(scene_ref);
                    }
                }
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
                    format!("Exporting MP4 ({done_frames}/{total_frames} frames)…");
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
                    ExportKind::Mp4 => "MP4 video",
                    ExportKind::FocusPng => "Focus PNG",
                };
                self.info_banner = Some(format!("Saved {label} to {}", path.display()));
                self.status_message = "Export complete.".to_string();
            }
            WorkerEvent::BridgeStarting { url } => {
                if self.bridge_url.trim_end_matches('/') == url.trim_end_matches('/') {
                    self.bridge_starting = true;
                    self.status_message = "Starting local Python/CUDA backend…".to_string();
                }
            }
            WorkerEvent::BridgeStartFailed { url, error } => {
                if self.bridge_url.trim_end_matches('/') == url.trim_end_matches('/') {
                    self.bridge_starting = false;
                    self.bridge_status = None;
                    self.info_banner = Some(error);
                    self.status_message =
                        "Python/CUDA backend offline — running standalone.".to_string();
                }
            }
            WorkerEvent::BridgeStatusChecked { url, status } => {
                if self.bridge_url.trim_end_matches('/') == url.trim_end_matches('/') {
                    self.bridge_starting = false;
                    self.bridge_status = status;
                    if self.bridge_ready()
                        && self.stage == StageView::ModelSetup
                        && self.busy_task.is_none()
                    {
                        self.stage = if self.has_scene() {
                            StageView::Viewport3D
                        } else if self.has_mask() {
                            StageView::MaskEditor
                        } else {
                            StageView::Empty
                        };
                        self.status_message = "CUDA bridge connected and ready.".to_string();
                    }
                }
            }
            WorkerEvent::BridgeLayeredSegmentFinished {
                job_id,
                photo_path,
                source_rgb,
                focal,
                mask,
                no_subject_detected,
                elapsed_s,
            } => {
                self.apply_mask_editor_state(
                    photo_path,
                    &source_rgb,
                    &mask,
                    no_subject_detected,
                    elapsed_s,
                );
                let coverage = compute_coverage(&mask);
                self.segment_result = Some(Arc::new(SegmentResult {
                    source_rgb,
                    focal,
                    mask,
                    coverage,
                    no_subject_detected,
                    elapsed_s,
                }));
                self.bridge_job_id = Some(job_id);
            }
            WorkerEvent::BridgeJobFinished {
                job_id,
                spv1,
                hybrid_scene_json,
                source_name,
                stage_timings,
                ai_water_flow_available,
                is_full_scene,
            } => {
                self.busy_task = None;
                self.cancelling = false;
                self.progress_pct = None;
                self.current_stage = None;
                self.stage_started_at = None;
                if spv1.is_none() && hybrid_scene_json.is_none() {
                    self.error_banner = Some(format!(
                        "CUDA reconstruction for {source_name} returned no scene assets."
                    ));
                    self.status_message = "Bridge job returned no scene assets.".to_string();
                    return;
                }
                self.error_banner = None;
                let seg_s = self.segment_elapsed_s;
                let spv_arc = spv1.map(Arc::new);
                let count = spv_arc.as_ref().map(|s| s.count).unwrap_or(0);
                let free_cam = spv_arc.as_ref().is_some_and(|s| s.default_free_camera);
                self.reset_scene_state();
                self.bridge_job_id = Some(job_id.clone());
                self.imported_spv1 = spv_arc.clone();
                let mut combined_timings = Vec::new();
                if !is_full_scene {
                    if let Some(seg_s) = seg_s {
                        if !stage_timings.iter().any(|t| t.stage == "segment") {
                            combined_timings.push(StageTiming {
                                stage: "segment".to_string(),
                                seconds: seg_s,
                            });
                        }
                    }
                }
                combined_timings.extend(stage_timings);
                self.stage_timings = combined_timings;
                if let Some(hyb) = hybrid_scene_json.clone() {
                    self.hybrid_ui.ai_water_flow_available = ai_water_flow_available;
                    self.hybrid_ui.scene_json_path = Some(hyb);
                    self.hybrid_ui.bridge_scene_ref = Some(job_id.clone());
                    self.hybrid_ui.needs_reload = true;
                    self.video_source_hybrid = true;
                    self.view_tab = ViewTab::Hybrid;
                } else {
                    self.view_tab = ViewTab::Scene;
                }
                self.last_pipeline_mode = Some(if is_full_scene {
                    AppMode::FullScene
                } else {
                    AppMode::SubjectFocus
                });
                self.last_pipeline_was_bridge_full = is_full_scene;
                let status = if hybrid_scene_json.is_some() {
                    "Hybrid".to_string()
                } else {
                    format!("{count} splats")
                };
                if let Some(sel) = self.selected_source_id {
                    if let Some(src) = self.sources.iter_mut().find(|s| s.id == sel) {
                        src.scene = None;
                        src.spv1 = spv_arc;
                        src.bridge_scene_ref = hybrid_scene_json.as_ref().map(|_| job_id.clone());
                        src.local_autosave_dir = None;
                        src.hybrid_scene_json = hybrid_scene_json;
                        src.bridge_job_id = Some(job_id);
                        src.status = status;
                    }
                }
                self.stage = StageView::Viewport3D;
                self.camera_mode = if free_cam {
                    CameraMode::Free3D
                } else {
                    CameraMode::Framed
                };
                self.free_camera = self.home_free_camera();
                self.scene_id = self.scene_id.wrapping_add(1);
                self.status_message = format!("CUDA reconstruction ready for {source_name}.");
            }
            WorkerEvent::BridgeEffectsMetaLoaded {
                ai_water_flow_available,
            } => {
                self.hybrid_ui.ai_water_flow_available = Some(ai_water_flow_available);
            }
            WorkerEvent::SamMaskReady(mask) => {
                self.sam_busy = false;
                if let Some(editor) = &mut self.mask_editor {
                    editor.set_sam_preview(mask);
                    self.status_message =
                        "SAM 3 selection ready — hover & choose Add / Remove / Replace."
                            .to_string();
                }
            }
            WorkerEvent::SamInstanceMaskReady { index, mask } => {
                self.sam_instance_masks.insert(index, mask);
                self.sam_pending_fetches = self.sam_pending_fetches.saturating_sub(1);
                if self.sam_pending_fetches == 0 {
                    self.sam_busy = false;
                }
                if self.selected_instance_ids.contains(&index) {
                    if let Some(editor) = &mut self.mask_editor {
                        let masks: Vec<&GrayImage> = self
                            .selected_instance_ids
                            .iter()
                            .filter_map(|id| self.sam_instance_masks.get(id))
                            .collect();
                        if !masks.is_empty() {
                            let union = union_masks(&masks, editor.width(), editor.height());
                            editor.set_sam_preview(union);
                            self.status_message = format!(
                                "SAM 3 selection ready ({} instance(s)) — hover & choose Add / Remove / Replace.",
                                masks.len()
                            );
                        }
                    }
                }
            }
            WorkerEvent::SamTextResults(instances) => {
                self.sam_instance_masks.clear();
                self.selected_instance_ids.clear();
                self.sam_instances = instances;
                if let Some(first) = self.sam_instances.first() {
                    self.selected_instance_ids.push(first.index);
                    // Keep sam_busy true while the worker eagerly fetches the first instance mask.
                    self.sam_pending_fetches = 1;
                    self.sam_busy = true;
                } else {
                    self.sam_pending_fetches = 0;
                    self.sam_busy = false;
                }
                if let Some(editor) = &mut self.mask_editor {
                    editor.clear_sam_preview();
                }
                self.status_message =
                    format!("Found {} SAM 3 instances.", self.sam_instances.len());
            }
            WorkerEvent::BridgeEffectsUpdated { effects, done_busy } => {
                self.hybrid_ui.effects = effects;
                if done_busy {
                    self.busy_task = None;
                    self.cancelling = false;
                    self.progress_pct = None;
                }
                self.status_message = "Scene effects updated.".to_string();
            }
            WorkerEvent::BridgeHybridReloadNeeded { done_busy } => {
                self.hybrid_ui.needs_reload = true;
                if done_busy {
                    self.busy_task = None;
                    self.cancelling = false;
                    self.progress_pct = None;
                }
                self.status_message = "Hybrid scene updated — reloading…".to_string();
            }
            WorkerEvent::LocalFlowMapSaved => {
                self.hybrid_ui.flow_map_rev = self.hybrid_ui.flow_map_rev.wrapping_add(1);
            }
            WorkerEvent::PointCloudSlotReady {
                slot_index,
                source_path,
                cloud,
                model_tag,
            } => {
                let Some(slot) = self.point_cloud_ui.slot_mut(slot_index) else {
                    return;
                };
                slot.source_path = Some(source_path);
                slot.cloud = Some(cloud);
                slot.model_tag = Some(model_tag);
                slot.loading = false;
                slot.error = None;
                let pair_err = self.point_cloud_ui.recompute_paired_clouds().err();
                let engine_lbl = if model_tag == 3 {
                    "MoGe-3 CUDA"
                } else {
                    "MoGe-2 Local"
                };
                let slot_lbl = if slot_index == POINT_CLOUD_SLOT_B {
                    "B"
                } else {
                    "A"
                };
                self.status_message = match pair_err {
                    Some(err) => format!("Point cloud pairing failed: {err}"),
                    None => format!("Point cloud {slot_lbl} ready ({engine_lbl})."),
                };
            }
            WorkerEvent::PointCloudSlotFailed { slot_index, error } => {
                if let Some(slot) = self.point_cloud_ui.slot_mut(slot_index) {
                    slot.loading = false;
                    slot.error = Some(error.clone());
                }
                self.status_message = format!("Point cloud extraction failed: {error}");
            }
            WorkerEvent::PointCloudPresetsLoaded(presets) => {
                self.point_cloud_ui.saved_presets = presets;
            }
            WorkerEvent::TaskCancelled(task) => {
                self.busy_task = None;
                self.biref_busy = false;
                self.sam_pending_fetches = 0;
                self.sam_busy = false;
                self.cancelling = false;
                self.progress_pct = None;
                self.video_progress = None;
                self.current_stage = None;
                self.stage_started_at = None;
                self.download_progress = None;
                self.download_speed_bps = None;
                self.download_eta_s = None;
                self.download_sample = None;
                let is_job_task = matches!(
                    task,
                    ActiveTask::Segmenting | ActiveTask::Reconstructing | ActiveTask::BridgeJob
                );
                let had_bridge_job = self.bridge_job_id.is_some();
                if is_job_task {
                    self.bridge_job_id = None;
                }
                self.info_banner = Some(
                    if is_job_task && had_bridge_job && self.mask_editor.is_some() {
                        "Cancelled server job — click Generate or Reconstruct to start a new job."
                            .to_string()
                    } else {
                        "Operation cancelled.".to_string()
                    },
                );
                self.status_message = "Cancelled.".to_string();
                self.restore_stage_after_abort(task);
            }
            WorkerEvent::TaskFailed {
                task,
                error,
                media_feature_pack_missing,
            } => {
                self.busy_task = None;
                self.biref_busy = false;
                self.sam_pending_fetches = 0;
                self.sam_busy = false;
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
            ActiveTask::BridgeJob
            | ActiveTask::Reconstructing
            | ActiveTask::RefiningEdges
            | ActiveTask::ExportingFocusPng => {
                if self.mask_editor.is_some() {
                    self.stage = StageView::MaskEditor;
                    self.view_tab = ViewTab::Mask;
                    if self.mode == AppMode::SubjectFocus {
                        self.last_pipeline_mode = Some(AppMode::SubjectFocus);
                        self.last_pipeline_was_bridge_full = false;
                    }
                } else if matches!(task, ActiveTask::BridgeJob | ActiveTask::Reconstructing) {
                    if self.has_scene() {
                        self.stage = StageView::Viewport3D;
                    } else {
                        self.stage = StageView::Empty;
                    }
                }
            }
            ActiveTask::ExportingSplat
            | ActiveTask::ExportingPly
            | ActiveTask::ExportingMp4
            | ActiveTask::ImportingScene
            | ActiveTask::LoadingAutosave => {
                if self.has_scene() {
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

/// Resolve whether MP4 export should render the Hybrid 3D scene or the 3D Splat scene.
///
/// Honors `state.video_source_hybrid` when both sources are available, and safely falls back
/// to whichever source exists when only one is loaded.
pub fn resolve_export_uses_hybrid(state: &AppState) -> bool {
    match (state.has_hybrid(), state.active_spv1().is_some()) {
        (true, true) => state.video_source_hybrid,
        (true, false) => true,
        (false, _) => false,
    }
}

/// Apply a guarded Hybrid display shortcut (`M`/`S`/`H`) to the currently selected item.
///
/// Enforces `item.has_mesh` for [`ObjectDisplayMode::Mesh`] and `item.has_splat` for
/// [`ObjectDisplayMode::Splat`]; [`ObjectDisplayMode::Off`] is always allowed. When the
/// display mode changes on a bridge-backed scene (`bridge_scene_ref.is_some()`), returns
/// a [`WorkerCommand::BridgePatchPropsVisibility`] command for synchronization.
pub fn apply_hybrid_display_shortcut(
    state: &mut AppState,
    mode: ObjectDisplayMode,
) -> Option<WorkerCommand> {
    let sel_id = state.hybrid_ui.selected_id.clone()?;
    let item = state
        .hybrid_ui
        .items
        .iter_mut()
        .find(|it| it.id == sel_id)?;
    let allowed = match mode {
        ObjectDisplayMode::Mesh => item.has_mesh,
        ObjectDisplayMode::Splat => item.has_splat,
        ObjectDisplayMode::Off => true,
    };
    if !allowed || item.display == mode {
        return None;
    }
    item.display = mode;
    let mut updates = HashMap::new();
    updates.insert(sel_id, mode.as_str().to_string());
    state.hybrid_ui.bridge_scene_ref.as_ref().map(|sref| {
        WorkerCommand::BridgePatchPropsVisibility {
            url: state.bridge_url.clone(),
            scene_ref: sref.clone(),
            updates,
        }
    })
}

fn initial_execution_device(device: ComputeDevice) -> ExecutionDevice {
    match device {
        ComputeDevice::Auto => ExecutionDevice::platform_default(),
        ComputeDevice::Cpu => ExecutionDevice::CpuForced,
    }
}

/// Return `true` when `path` carries a supported raster photo extension (case-insensitive).
pub fn is_supported_image_path(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "jpg"
            | "jpeg"
            | "jpe"
            | "jfif"
            | "png"
            | "webp"
            | "bmp"
            | "gif"
            | "tif"
            | "tiff"
            | "ico"
            | "tga"
            | "qoi"
            | "pnm"
            | "ppm"
            | "pgm"
            | "pbm"
            | "heic"
            | "heif"
            | "avif"
            | "jp2"
    )
}

/// Return `true` when `path` is a directory containing an autosave or standalone Hybrid bundle.
pub fn is_autosave_or_hybrid_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    ["scene.spv1", "scene.splat", "scene.ply", "scene.json"]
        .iter()
        .any(|name| path.join(name).exists())
        || path.join("hybrid").join("scene.json").exists()
}

fn friendly_stage_label(stage: &str) -> &'static str {
    match stage {
        "segment" => "Segmenting subject…",
        "refine_edges" => "Refining edges with BiRefNet…",
        "inpaint" => "Inpainting background…",
        "predict_bg" => "Reconstructing background 3D…",
        "predict_fg" => "Reconstructing foreground 3D…",
        "merge" => "Merging layers…",
        "pack" => "Packing 3D splats…",
        "prepare" => "Preparing image…",
        "predict" => "Estimating depth and 3D geometry…",
        "upload" => "Uploading photo to CUDA bridge…",
        "queue" => "Waiting in CUDA bridge queue…",
        "objects" => "Detecting 3D objects…",
        "geometry" => "Estimating 3D geometry…",
        "warm_fit" => "Warm-fitting 3DGS…",
        "refine" => "Refining views with tiled Difix…",
        "preview" => "Packing preview scene…",
        _ => "Processing…",
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use splat_core::{convert_packed_splat_to_spv1, pack_scene};

    use super::*;

    fn make_world_spv1(z_base: f32) -> Spv1Scene {
        let mut positions = vec![[0.0_f32, 0.0, z_base]; 99];
        for (i, p) in positions.iter_mut().enumerate() {
            p[0] = ((i % 10) as f32 - 4.5) * 0.2;
            p[1] = ((i / 10) as f32 - 4.5) * 0.2;
        }
        positions.push([0.0, 0.0, 10_000.0]);
        let g = Gaussians3D {
            means: positions,
            scales: vec![[0.05, 0.05, 0.05]; 100],
            quats: vec![[1.0, 0.0, 0.0, 0.0]; 100],
            colors_lin: vec![[0.5, 0.5, 0.5]; 100],
            opacities: vec![0.9; 100],
        };
        let packed = pack_scene(&g, 100, (1.0, 1.0), (512, 512, 512.0));
        let mut spv = convert_packed_splat_to_spv1(&packed).unwrap();
        spv.default_free_camera = true;
        spv
    }

    #[test]
    fn test_home_free_camera_caches_world_framing_and_skips_when_overridden() {
        let mut state = AppState::new();
        state.view_tab = ViewTab::Scene;

        // 1. Both overrides present: world_framing() is never called.
        let mut overridden = make_world_spv1(2.0);
        overridden.focus_center = Some([1.0, -2.0, 4.0]);
        overridden.orbit_distance = Some(7.5);
        state.imported_spv1 = Some(Arc::new(overridden));
        for _ in 0..3 {
            let home = state.home_free_camera();
            assert_eq!(home.target, [1.0, -2.0, 4.0]);
            assert!((home.distance - 7.5).abs() < 1e-4);
        }
        assert_eq!(state.world_framing_computes.load(Ordering::Relaxed), 0);

        // 2. Missing metadata: computes once and reuses cache across repeated calls.
        let raw = make_world_spv1(2.0);
        let (expected_center, expected_dist) = raw.world_framing();
        state.imported_spv1 = Some(Arc::new(raw));
        for _ in 0..5 {
            let home = state.home_free_camera();
            assert_eq!(home.target, expected_center);
            assert!((home.distance - expected_dist).abs() < 1e-4);
        }
        assert_eq!(state.world_framing_computes.load(Ordering::Relaxed), 1);

        // 3. Replacing Arc<Spv1Scene> even without bumping scene_id invalidates cache.
        let raw_shifted = make_world_spv1(6.0);
        let (shifted_center, shifted_dist) = raw_shifted.world_framing();
        state.imported_spv1 = Some(Arc::new(raw_shifted));
        let home_shifted = state.home_free_camera();
        assert_eq!(home_shifted.target, shifted_center);
        assert!((home_shifted.distance - shifted_dist).abs() < 1e-4);
        assert_eq!(state.world_framing_computes.load(Ordering::Relaxed), 2);
        let _ = state.home_free_camera();
        assert_eq!(state.world_framing_computes.load(Ordering::Relaxed), 2);

        // 4. Partial override computes once and reuses cached fallback for missing field.
        let mut partial = make_world_spv1(3.0);
        partial.focus_center = Some([0.5, 0.5, 3.0]);
        let (_, partial_dist) = partial.world_framing();
        state.imported_spv1 = Some(Arc::new(partial));
        let h1 = state.home_free_camera();
        let h2 = state.home_free_camera();
        assert_eq!(h1.target, [0.5, 0.5, 3.0]);
        assert!((h1.distance - partial_dist).abs() < 1e-4);
        assert_eq!(h1, h2);
        assert_eq!(state.world_framing_computes.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn test_local_flow_map_saved_increments_flow_map_rev() {
        let mut state = AppState::new();
        assert_eq!(state.hybrid_ui.flow_map_rev, 0);
        state.handle_worker_event(WorkerEvent::LocalFlowMapSaved);
        assert_eq!(state.hybrid_ui.flow_map_rev, 1);
        state.hybrid_ui.flow_map_rev = u64::MAX;
        state.handle_worker_event(WorkerEvent::LocalFlowMapSaved);
        assert_eq!(state.hybrid_ui.flow_map_rev, 0);
    }

    fn make_test_cloud(
        width: u32,
        height: u32,
        center_depth_m: f32,
        model_tag: u32,
    ) -> PointCloudData {
        PointCloudData {
            width,
            height,
            focal_px: width.max(height) as f32,
            center_depth_m,
            model_tag,
            flags: 0,
            points: vec![
                splat_core::PointCloudPoint {
                    pos: [0.0, 0.0, center_depth_m],
                    rgb: [120, 140, 160],
                    edge_weight: 10,
                    normal: [0, 0, -127],
                },
                splat_core::PointCloudPoint {
                    pos: [0.5, -0.25, center_depth_m * 1.5],
                    rgb: [200, 180, 160],
                    edge_weight: 200,
                    normal: [0, 0, -127],
                },
            ],
        }
    }

    #[test]
    fn test_view_tab_point_cloud_switching_and_reset_preserves_presets() {
        let mut state = AppState::new();
        assert!(state.switch_view_tab(ViewTab::PointCloud));
        assert_eq!(state.view_tab, ViewTab::PointCloud);

        let custom_preset = PointCloudPreset {
            name: "Studio Custom".to_string(),
            point_budget: 8,
            ..Default::default()
        };
        state.point_cloud_ui.preset = custom_preset.clone();
        state.point_cloud_ui.saved_presets = vec![custom_preset.clone()];
        state.point_cloud_ui.duration_s = 7.5;
        state.point_cloud_ui.fps = 60;
        state.point_cloud_ui.aspect_mode = PointCloudAspectMode::Ratio16x9;
        state.point_cloud_ui.slot_a = PointCloudSlot {
            label: "Photo A".to_string(),
            source_path: Some(PathBuf::from("a.jpg")),
            cloud: Some(Arc::new(make_test_cloud(1280, 720, 4.0, 3))),
            model_tag: Some(3),
            loading: false,
            error: None,
        };
        state
            .point_cloud_ui
            .recompute_paired_clouds()
            .expect("single-cloud pairing should succeed");
        let rev_before = state.point_cloud_ui.pair_revision;
        assert!(state.point_cloud_ui.paired.is_some());

        state.reset_scene_state();

        assert_eq!(state.point_cloud_ui.preset.name, "Studio Custom");
        assert_eq!(state.point_cloud_ui.saved_presets, vec![custom_preset]);
        assert!((state.point_cloud_ui.duration_s - 7.5).abs() < 1e-6);
        assert_eq!(state.point_cloud_ui.fps, 60);
        assert_eq!(
            state.point_cloud_ui.aspect_mode,
            PointCloudAspectMode::Ratio16x9
        );
        assert_eq!(
            state.point_cloud_ui.slot_a.source_path,
            Some(PathBuf::from("a.jpg"))
        );
        assert_eq!(state.point_cloud_ui.slot_a.model_tag, Some(3));
        assert_eq!(state.point_cloud_ui.pair_revision, rev_before);
        assert!(state.point_cloud_ui.paired.is_some());

        // Worker preset & slot events update state cleanly.
        let loaded_preset = PointCloudPreset {
            name: "Loaded".to_string(),
            ..Default::default()
        };
        state.handle_worker_event(WorkerEvent::PointCloudPresetsLoaded(vec![
            loaded_preset.clone()
        ]));
        assert_eq!(state.point_cloud_ui.saved_presets, vec![loaded_preset]);

        state.point_cloud_ui.slot_b.loading = true;
        state.handle_worker_event(WorkerEvent::PointCloudSlotFailed {
            slot_index: 1,
            error: "boom".to_string(),
        });
        assert!(!state.point_cloud_ui.slot_b.loading);
        assert_eq!(state.point_cloud_ui.slot_b.error.as_deref(), Some("boom"));

        state.handle_worker_event(WorkerEvent::PointCloudSlotReady {
            slot_index: 1,
            source_path: PathBuf::from("b.jpg"),
            cloud: Arc::new(make_test_cloud(640, 480, 2.0, 2)),
            model_tag: 2,
        });
        assert_eq!(state.point_cloud_ui.slot_b.model_tag, Some(2));
        assert!(state.point_cloud_ui.slot_b.error.is_none());
        assert!(state.point_cloud_ui.pair_revision > rev_before);
    }

    #[test]
    fn test_recompute_paired_clouds_supports_single_cloud_and_ab_pair() {
        let mut ui_state = PointCloudUiState::default();
        ui_state.preset.point_budget = 6;
        assert!(ui_state.recompute_paired_clouds().is_ok());
        assert!(ui_state.paired.is_none());

        // Single cloud A (unnormalized center_depth_m = 6.0).
        ui_state.slot_a.cloud = Some(Arc::new(make_test_cloud(800, 600, 6.0, 3)));
        ui_state
            .recompute_paired_clouds()
            .expect("single cloud A should pair");
        let rev_single = ui_state.pair_revision;
        assert!(rev_single > 0);
        let single = ui_state.paired.as_ref().expect("single pair present");
        assert_eq!(single.count, 6);
        assert_eq!(single.width_a, 800);
        assert_eq!(single.height_a, 600);
        assert_eq!(single.width_b, 800);
        assert_eq!(single.height_b, 600);
        // SpatialGrid reorders by Morton code, so check all normalized depths (6.0 -> 3.0, 9.0 -> 4.5).
        assert!(single
            .a_pos_edge
            .iter()
            .any(|p| (p[2] - splat_core::CANONICAL_STAGE_DEPTH_M).abs() < 1e-4));
        assert!(single
            .a_pos_edge
            .iter()
            .all(|p| (p[2] - 3.0).abs() < 1e-4 || (p[2] - 4.5).abs() < 1e-4));

        // A -> B pair (distinct dims and unnormalized depth = 12.0).
        ui_state.slot_b.cloud = Some(Arc::new(make_test_cloud(640, 360, 12.0, 2)));
        ui_state
            .recompute_paired_clouds()
            .expect("A->B clouds should pair");
        assert!(ui_state.pair_revision > rev_single);
        let ab = ui_state.paired.as_ref().expect("A->B pair present");
        assert_eq!(ab.count, 6);
        assert_eq!(ab.width_a, 800);
        assert_eq!(ab.width_b, 640);
        assert_eq!(ab.height_b, 360);
        assert!(ab
            .b_pos_edge
            .iter()
            .any(|p| (p[2] - splat_core::CANONICAL_STAGE_DEPTH_M).abs() < 1e-4));
        assert!(ab
            .b_pos_edge
            .iter()
            .all(|p| (p[2] - 3.0).abs() < 1e-4 || (p[2] - 4.5).abs() < 1e-4));

        // Clearing A clears paired output and bumps revision.
        let rev_ab = ui_state.pair_revision;
        ui_state.slot_a.cloud = None;
        assert!(ui_state.recompute_paired_clouds().is_ok());
        assert!(ui_state.paired.is_none());
        assert!(ui_state.pair_revision > rev_ab);
    }

    #[test]
    fn test_aspect_mismatch_warning_triggers_above_2_percent() {
        let mut ui_state = PointCloudUiState::default();
        ui_state.slot_a.cloud = Some(Arc::new(make_test_cloud(1000, 1000, 3.0, 3)));
        assert!(ui_state.aspect_mismatch_warning().is_none());

        ui_state.slot_b.cloud = Some(Arc::new(make_test_cloud(1010, 1000, 3.0, 3)));
        assert!(ui_state.aspect_mismatch_warning().is_none());

        ui_state.slot_b.cloud = Some(Arc::new(make_test_cloud(1020, 1000, 3.0, 3)));
        assert!(ui_state.aspect_mismatch_warning().is_none());

        ui_state.slot_b.cloud = Some(Arc::new(make_test_cloud(1030, 1000, 3.0, 3)));
        let warn = ui_state
            .aspect_mismatch_warning()
            .expect("should warn when aspect ratio differs by > 2%");
        assert!(warn.contains("aspect") || warn.contains("Aspect"));

        // Symmetry check: swapping A and B still warns.
        std::mem::swap(&mut ui_state.slot_a, &mut ui_state.slot_b);
        assert!(ui_state.aspect_mismatch_warning().is_some());
    }

    #[test]
    fn test_recompute_clears_stale_pair_error_and_ignores_invalid_slot_index() {
        let mut state = AppState::new();
        state.point_cloud_ui.preset.point_budget = 4;

        // Invalid cloud triggers a pairing error recorded on slot_a.error.
        state.point_cloud_ui.slot_a.cloud = Some(Arc::new(make_test_cloud(100, 100, 0.0, 3)));
        assert!(state.point_cloud_ui.recompute_paired_clouds().is_err());
        assert!(state.point_cloud_ui.slot_a.error.is_some());
        assert!(state.point_cloud_ui.paired.is_none());

        // Subsequent valid pairing clears the stale pairing error without touching slot_b.error.
        state.point_cloud_ui.slot_b.error = Some("unrelated b load error".to_string());
        state.point_cloud_ui.slot_a.cloud = Some(Arc::new(make_test_cloud(100, 100, 3.0, 3)));
        assert!(state.point_cloud_ui.recompute_paired_clouds().is_ok());
        assert!(state.point_cloud_ui.slot_a.error.is_none());
        assert_eq!(
            state.point_cloud_ui.slot_b.error.as_deref(),
            Some("unrelated b load error")
        );

        // Genuine load error on slot_a is preserved when slot_b finishes pairing.
        state.point_cloud_ui.slot_a.error = Some("genuine a load error".to_string());
        state.handle_worker_event(WorkerEvent::PointCloudSlotReady {
            slot_index: POINT_CLOUD_SLOT_B,
            source_path: PathBuf::from("b.jpg"),
            cloud: Arc::new(make_test_cloud(100, 100, 3.0, 3)),
            model_tag: 3,
        });
        assert_eq!(
            state.point_cloud_ui.slot_a.error.as_deref(),
            Some("genuine a load error")
        );

        // Invalid slot_index returns early without bumping pair_revision or changing status_message.
        let rev_before = state.point_cloud_ui.pair_revision;
        state.status_message = "unchanged".to_string();
        state.handle_worker_event(WorkerEvent::PointCloudSlotReady {
            slot_index: 99,
            source_path: PathBuf::from("ignored.jpg"),
            cloud: Arc::new(make_test_cloud(100, 100, 3.0, 3)),
            model_tag: 3,
        });
        assert_eq!(state.point_cloud_ui.pair_revision, rev_before);
        assert_eq!(state.status_message, "unchanged");
    }
}
