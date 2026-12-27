//! Background worker thread for photo decoding, autosave, scene import,
//! C2 camera-path / Hybrid MP4 encoding, and local Python/CUDA bridge RPCs.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const WORKER_DROP_JOIN_TIMEOUT: Duration = Duration::from_millis(500);
const BRIDGE_START_POLL_INTERVAL: Duration = Duration::from_millis(500);
const BRIDGE_START_MAX_POLLS: usize = 120;

use splat_bridge::{
    collect_local_autosave_files, hybrid_scene_json_url_for_ref, BridgeClient, BridgeError,
    BridgeJob, BridgeJobOptions, BridgeStatus,
};
use splat_core::{
    convert_splat_bytes_to_spv1, import_scene_file, list_autosaves, load_autosave_folder,
    merge_spv1_layers, normalize_spv1_for_morph, point_cloud_cache_hash, read_image,
    read_image_bytes, render_focus_png_bytes, resolve_autosave_dir, saved_at_sort_key,
    validate_autosave_folder_name, validate_image_header as core_validate_image_header,
    write_spv1_atomic, DefocusSettings, GrayImage, LoadedAutosave, MaskSettings, NormalizedSpv1,
    PairedSplatScenes, RgbImage, Spv1Scene, UserConfig, DEFAULT_SPV1_LIMIT, MAX_COMPOSED_SPLATS,
};
#[cfg(test)]
use splat_core::{lookup_cached_mgp1, normalize_point_cloud, write_mgp1_atomic, PointCloudData};
use splat_render::{
    create_headless_device, resolve_initial_display, CameraPose, HybridRenderSnapshot,
    HybridRenderer, HybridSceneManifest, IntroTransitionMode, ObjectDisplayMode,
    OutroTransitionMode, PointCloudPreset, PointCloudPresetStore, PreviewBudgetCap, SceneEffects,
    SplatMorphRenderer, SplatRenderer,
};
use splat_video::{
    export_camera_path_mp4, export_hybrid_mp4_with_bookends, export_point_cloud_mp4,
    HybridPointCloudBookend, PointCloudExportOptions, VideoError,
};

use crate::bridge_launcher::{
    parse_local_bridge_target, read_log_tail, resolve_backend_launch_spec,
    resolve_python_backend_root, BackendLaunchSpec, ManagedBridgeProcess,
};
use crate::mask_canvas::downscale_rgb_preview;
use crate::pipeline_types::{PipelineEvent, StageTiming};
use crate::state::{
    is_supported_image_path, ActiveTask, ExportKind, SavedSceneEntry, SavedSceneOrigin,
    WorkerCommand, WorkerEvent, EXAMPLE_WEBP_BYTES, PREVIEW_MAX_EDGE,
};

#[cfg(test)]
const POINTCLOUD_MIN_EDGE: u32 = 256;
#[cfg(test)]
const POINTCLOUD_MAX_EDGE: u32 = 1536;
#[cfg(test)]
const AUTOSAVE_SOURCE_CANDIDATES: &[&str] = &[
    "source.jpg",
    "source.jpeg",
    "source.png",
    "source.webp",
    "source.img",
];

/// Fast header-only validation rejecting unsupported formats and >32 MP photos before queuing.
pub fn validate_image_header(path: &Path) -> Result<(u32, u32), String> {
    core_validate_image_header(path).map_err(|e| e.to_string())
}

/// Ensure the embedded sample photo is staged inside `data_dir` and return its path.
pub fn ensure_sample_photo_path(data_dir: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(data_dir)
        .map_err(|e| format!("Failed to create {}: {e}", data_dir.display()))?;
    let dest = data_dir.join("example.webp");
    let needs_write = match fs::metadata(&dest) {
        Ok(meta) => meta.len() != EXAMPLE_WEBP_BYTES.len() as u64,
        Err(_) => true,
    };
    if needs_write {
        let tmp = temp_path_for(&dest);
        {
            let mut f = File::create(&tmp)
                .map_err(|e| format!("Failed to stage sample photo {}: {e}", tmp.display()))?;
            f.write_all(EXAMPLE_WEBP_BYTES)
                .map_err(|e| format!("Failed to write sample photo: {e}"))?;
            f.sync_all()
                .map_err(|e| format!("Failed to flush sample photo: {e}"))?;
        }
        fs::rename(&tmp, &dest)
            .map_err(|e| format!("Failed to finalize sample photo {}: {e}", dest.display()))?;
    }
    Ok(dest)
}

fn resolve_data_dir() -> PathBuf {
    if let Some(base) = directories::BaseDirs::new() {
        return base.data_local_dir().join("SplatStudio");
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("SplatStudio");
    }
    std::env::temp_dir().join("SplatStudio")
}

fn autosaves_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("autosaves")
}

pub fn point_cloud_cache_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("point_clouds")
}

fn point_cloud_presets_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("point_cloud_presets")
}
/// Handle to the dedicated background worker thread.
pub struct WorkerHandle {
    cmd_tx: Option<mpsc::Sender<(WorkerCommand, Arc<AtomicBool>)>>,
    event_rx: mpsc::Receiver<WorkerEvent>,
    active_cancel: Option<Arc<AtomicBool>>,
    join_handle: Option<JoinHandle<()>>,
    finished: Arc<(Mutex<bool>, Condvar)>,
    managed_bridge: Arc<ManagedBridgeProcess>,
    shutdown_flag: Arc<AtomicBool>,
    data_dir: PathBuf,
}

struct BridgeStartGuard(Arc<AtomicBool>);

impl Drop for BridgeStartGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct WorkerExitGuard(Arc<(Mutex<bool>, Condvar)>);

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.0;
        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        cvar.notify_all();
    }
}

impl WorkerHandle {
    /// Spawn the background worker thread and return a non-blocking handle.
    pub fn spawn(
        egui_ctx: Option<egui::Context>,
        gpu: Option<(wgpu::Device, wgpu::Queue)>,
    ) -> Self {
        let data_dir = resolve_data_dir();
        let data_dir_bg = data_dir.clone();
        let managed_bridge = Arc::new(ManagedBridgeProcess::default());
        let managed_bridge_bg = Arc::clone(&managed_bridge);
        let bridge_start_in_flight = Arc::new(AtomicBool::new(false));
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let shutdown_bg = Arc::clone(&shutdown_flag);
        Self::spawn_with_loop(
            data_dir,
            managed_bridge,
            shutdown_flag,
            move |cmd_rx, event_tx| {
                worker_loop(
                    cmd_rx,
                    event_tx,
                    egui_ctx,
                    gpu,
                    data_dir_bg,
                    managed_bridge_bg,
                    bridge_start_in_flight,
                    shutdown_bg,
                );
            },
        )
    }

    #[cfg(test)]
    fn spawn_with_loop_test(
        loop_fn: impl FnOnce(mpsc::Receiver<(WorkerCommand, Arc<AtomicBool>)>, mpsc::Sender<WorkerEvent>)
            + Send
            + 'static,
    ) -> Self {
        Self::spawn_with_loop(
            resolve_data_dir(),
            Arc::new(ManagedBridgeProcess::default()),
            Arc::new(AtomicBool::new(false)),
            loop_fn,
        )
    }

    fn spawn_with_loop(
        data_dir: PathBuf,
        managed_bridge: Arc<ManagedBridgeProcess>,
        shutdown_flag: Arc<AtomicBool>,
        loop_fn: impl FnOnce(mpsc::Receiver<(WorkerCommand, Arc<AtomicBool>)>, mpsc::Sender<WorkerEvent>)
            + Send
            + 'static,
    ) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<(WorkerCommand, Arc<AtomicBool>)>();
        let (event_tx, event_rx) = mpsc::channel::<WorkerEvent>();
        let finished = Arc::new((Mutex::new(false), Condvar::new()));
        let finished_bg = Arc::clone(&finished);

        let join_handle = std::thread::Builder::new()
            .name("splat-worker".to_string())
            .spawn(move || {
                let _exit_guard = WorkerExitGuard(finished_bg);
                loop_fn(cmd_rx, event_tx);
            })
            .expect("failed to spawn splat-worker thread");

        Self {
            cmd_tx: Some(cmd_tx),
            event_rx,
            active_cancel: None,
            join_handle: Some(join_handle),
            finished,
            managed_bridge,
            shutdown_flag,
            data_dir,
        }
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn send(&mut self, cmd: WorkerCommand) {
        if let Some(tx) = &self.cmd_tx {
            let cancel = Arc::new(AtomicBool::new(false));
            self.active_cancel = Some(Arc::clone(&cancel));
            let _ = tx.send((cmd, cancel));
        }
    }

    pub fn cancel_active(&self) {
        if let Some(cancel) = &self.active_cancel {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    pub fn request_shutdown(&mut self) {
        self.shutdown_flag.store(true, Ordering::Relaxed);
        self.cancel_active();
        self.managed_bridge.shutdown();
        drop(self.cmd_tx.take());
    }

    pub fn shutdown_with_timeout(&mut self, timeout: Duration) -> bool {
        self.request_shutdown();
        let (lock, cvar) = &*self.finished;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + timeout;
        while !*guard {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let (next, res) = cvar
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next;
            if res.timed_out() {
                break;
            }
        }
        let done = *guard;
        drop(guard);
        if done {
            if let Some(handle) = self.join_handle.take() {
                let _ = handle.join();
            }
            true
        } else {
            let _ = self.join_handle.take();
            false
        }
    }

    pub fn try_recv(&self) -> Option<WorkerEvent> {
        self.event_rx.try_recv().ok()
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        let _ = self.shutdown_with_timeout(WORKER_DROP_JOIN_TIMEOUT);
    }
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    cmd_rx: mpsc::Receiver<(WorkerCommand, Arc<AtomicBool>)>,
    event_tx: mpsc::Sender<WorkerEvent>,
    egui_ctx: Option<egui::Context>,
    gpu: Option<(wgpu::Device, wgpu::Queue)>,
    data_dir: PathBuf,
    managed_bridge: Arc<ManagedBridgeProcess>,
    bridge_start_in_flight: Arc<AtomicBool>,
    shutdown_flag: Arc<AtomicBool>,
) {
    let emit = |event: WorkerEvent| {
        let _ = event_tx.send(event);
        if let Some(ctx) = &egui_ctx {
            ctx.request_repaint();
        }
    };

    while let Ok((cmd, cancel)) = cmd_rx.recv() {
        match cmd {
            WorkerCommand::StartupBridgeAndAutosaves => {
                let bridge_url = handle_startup_bridge_and_autosaves(
                    &data_dir,
                    &managed_bridge,
                    &bridge_start_in_flight,
                    &shutdown_flag,
                    &event_tx,
                    egui_ctx.as_ref(),
                    &emit,
                );
                handle_refresh_autosaves(&data_dir, bridge_url.as_deref(), &emit);
            }
            WorkerCommand::SaveUserConfig(cfg) => handle_save_user_config(cfg, &data_dir, &emit),
            WorkerCommand::LoadPreview(path) => handle_load_preview(&path, &emit),
            WorkerCommand::ExportFocusPng {
                source_rgb,
                mask,
                settings,
                out_path,
            } => handle_export_focus_png(&source_rgb, &mask, &settings, &out_path, &emit),
            WorkerCommand::ImportSceneFile(path) => handle_import_scene(&path, &emit),
            WorkerCommand::RefreshAutosaves { bridge_url } => {
                handle_refresh_autosaves(&data_dir, bridge_url.as_deref(), &emit);
            }
            WorkerCommand::LoadAutosaveFolder(dir) => handle_load_autosave(&dir, &emit),
            WorkerCommand::LoadServerAutosave {
                url,
                folder,
                cache_dir,
            } => handle_load_server_autosave(&url, &folder, &cache_dir, &emit),
            WorkerCommand::ExportCameraPathMp4 {
                spv1,
                home_pose,
                photo_path,
                out_path,
                opts,
            } => handle_export_camera_path_mp4(
                gpu.as_ref(),
                &spv1,
                home_pose,
                photo_path.as_deref(),
                &out_path,
                opts,
                &emit,
                &cancel,
            ),
            WorkerCommand::ExportHybridMp4 {
                scene_json_path,
                snapshot,
                home_pose,
                photo_path,
                point_cloud_preset,
                source_photo_path,
                out_path,
                opts,
            } => handle_export_hybrid_mp4(
                gpu.as_ref(),
                &data_dir,
                &scene_json_path,
                &snapshot,
                home_pose,
                photo_path.as_deref(),
                point_cloud_preset,
                source_photo_path.as_deref(),
                &out_path,
                opts,
                &emit,
                &cancel,
            ),
            WorkerCommand::LoadTransitionSlotScene { slot_index, path } => {
                handle_load_transition_slot_scene(slot_index, &path, &emit)
            }
            WorkerCommand::LoadTransitionSlotServerScene {
                slot_index,
                url,
                folder,
                cache_dir,
            } => handle_load_transition_slot_server_scene(
                slot_index, &url, &folder, &cache_dir, &emit,
            ),
            WorkerCommand::ReconstructTransitionSlotPhoto { slot_index, path } => {
                handle_reconstruct_transition_slot_photo(
                    slot_index, &path, &data_dir, &emit, &cancel,
                )
            }
            WorkerCommand::LoadPointCloudPresets => {
                let presets = PointCloudPresetStore::list_all(&point_cloud_presets_dir(&data_dir));
                emit(WorkerEvent::PointCloudPresetsLoaded(presets));
            }
            WorkerCommand::SavePointCloudPreset(preset) => {
                let dir = point_cloud_presets_dir(&data_dir);
                match PointCloudPresetStore::save_preset(&dir, &preset) {
                    Ok(_) => emit(WorkerEvent::PointCloudPresetsLoaded(
                        PointCloudPresetStore::list_all(&dir),
                    )),
                    Err(e) => emit(WorkerEvent::ConfigSaveFailed(e.to_string())),
                }
            }
            WorkerCommand::DeletePointCloudPreset(name) => {
                let dir = point_cloud_presets_dir(&data_dir);
                match PointCloudPresetStore::delete_preset(&dir, &name) {
                    Ok(()) => emit(WorkerEvent::PointCloudPresetsLoaded(
                        PointCloudPresetStore::list_all(&dir),
                    )),
                    Err(e) => emit(WorkerEvent::ConfigSaveFailed(e.to_string())),
                }
            }
            WorkerCommand::ExportPointCloudMp4 {
                paired,
                has_slot_b,
                out_path,
                opts,
            } => handle_export_point_cloud_mp4(
                gpu.as_ref(),
                &paired,
                has_slot_b,
                &out_path,
                &opts,
                &emit,
                &cancel,
            ),
            WorkerCommand::SaveLocalFlowMap {
                scene_dir,
                png_bytes,
            } => match write_bytes_atomic(&png_bytes, &scene_dir.join("flow_map.png")) {
                Ok(()) => emit(WorkerEvent::LocalFlowMapSaved),
                Err(e) => emit(WorkerEvent::ConfigSaveFailed(e)),
            },
            WorkerCommand::SaveLocalEffects { scene_dir, effects } => {
                if let Ok(bytes) = serde_json::to_vec_pretty(&effects) {
                    if let Err(e) = write_bytes_atomic(&bytes, &scene_dir.join("effects.json")) {
                        emit(WorkerEvent::ConfigSaveFailed(e));
                    }
                }
            }
            WorkerCommand::ProbePythonBridge { url } => {
                let status = BridgeClient::new(&url)
                    .ok()
                    .and_then(|c| c.check_status().ok());
                emit(WorkerEvent::BridgeStatusChecked { url, status });
            }
            WorkerCommand::StartPythonBridge { url, explicit_dir } => {
                spawn_bridge_starter_thread(
                    url,
                    explicit_dir,
                    data_dir.clone(),
                    Arc::clone(&managed_bridge),
                    Arc::clone(&bridge_start_in_flight),
                    Arc::clone(&shutdown_flag),
                    event_tx.clone(),
                    egui_ctx.clone(),
                    true,
                );
            }
            WorkerCommand::BridgeCreateFullJob {
                url,
                photo_path,
                opts,
                cache_dir,
            } => handle_bridge_full_job(
                &url,
                &photo_path,
                &opts,
                &cache_dir,
                &data_dir,
                &emit,
                &cancel,
            ),
            WorkerCommand::BridgeCreateLayeredJob {
                url,
                photo_path,
                filename,
            } => handle_bridge_layered_job(&url, &photo_path, &filename, &emit, &cancel),
            WorkerCommand::BridgeRefineBiRefNet {
                url,
                job_id,
                mask_png,
            } => handle_bridge_refine_birefnet(&url, &job_id, mask_png, &emit),
            WorkerCommand::BridgeExportFocusPng {
                url,
                job_id,
                mask_png,
                settings,
                out_path,
            } => {
                handle_bridge_export_focus_png(&url, &job_id, mask_png, settings, &out_path, &emit)
            }
            WorkerCommand::BridgeReconstructLayered {
                url,
                job_id,
                mask_png,
                settings,
                cache_dir,
                source_name,
            } => handle_bridge_reconstruct_layered(
                &url,
                &job_id,
                mask_png,
                &settings,
                &cache_dir,
                &source_name,
                &data_dir,
                &emit,
                &cancel,
            ),
            WorkerCommand::BridgeSwitchJobToFull {
                url,
                job_id,
                opts,
                cache_dir,
            } => handle_bridge_switch_job_to_full(
                &url, &job_id, &opts, &cache_dir, &data_dir, &emit, &cancel,
            ),
            WorkerCommand::BridgeFetchEffectsMeta { url, scene_ref } => {
                match BridgeClient::new(&url) {
                    Ok(c) => {
                        if let Ok(env) = c.get_effects(&scene_ref) {
                            emit(WorkerEvent::BridgeEffectsMetaLoaded {
                                ai_water_flow_available: env.ai_water_flow_available,
                            });
                        }
                    }
                    Err(e) => emit(WorkerEvent::ConfigSaveFailed(e.to_string())),
                }
            }
            WorkerCommand::BridgeSamPoints {
                url,
                job_id,
                points,
            } => handle_bridge_sam_points(&url, &job_id, &points, &emit),
            WorkerCommand::BridgeSamText {
                url,
                job_id,
                prompt,
            } => handle_bridge_sam_text(&url, &job_id, &prompt, &emit),
            WorkerCommand::BridgeFetchSamInstance { url, job_id, index } => {
                handle_bridge_sam_instance(&url, &job_id, index, &emit)
            }
            WorkerCommand::BridgeSaveEffects {
                url,
                scene_ref,
                effects,
            } => match BridgeClient::new(&url) {
                Ok(c) => match c.save_effects(&scene_ref, &effects) {
                    Ok(fx) => emit(WorkerEvent::BridgeEffectsUpdated {
                        effects: fx,
                        done_busy: false,
                    }),
                    Err(e) => emit(WorkerEvent::ConfigSaveFailed(e.to_string())),
                },
                Err(e) => emit(WorkerEvent::ConfigSaveFailed(e.to_string())),
            },
            WorkerCommand::BridgeAutoLights {
                url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
            } => handle_bridge_auto_lights(
                &url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
                &emit,
            ),
            WorkerCommand::BridgeAutoWater {
                url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
            } => handle_bridge_hybrid_mutation(
                &url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
                |c, sref| c.auto_water(sref).map(Some),
                &emit,
            ),
            WorkerCommand::BridgeAiWaterFlow {
                url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
            } => handle_bridge_hybrid_mutation(
                &url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
                |c, sref| c.ai_water_flow(sref).map(Some),
                &emit,
            ),
            WorkerCommand::BridgeExtractProps {
                url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
                req,
            } => handle_bridge_hybrid_mutation(
                &url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
                |c, sref| {
                    let v = c.extract_props(sref, &req)?;
                    Ok(parse_optional_effects(&v))
                },
                &emit,
            ),
            WorkerCommand::BridgePatchPropsVisibility {
                url,
                scene_ref,
                updates,
            } => {
                if let Ok(c) = BridgeClient::new(&url) {
                    let _ = c.patch_props_visibility(&scene_ref, &updates);
                }
            }
            WorkerCommand::BridgeRemoveProps {
                url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
                prompt,
            } => handle_bridge_hybrid_mutation(
                &url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
                |c, sref| {
                    let v = c.remove_props(sref, Some(&prompt), &[])?;
                    Ok(parse_optional_effects(&v))
                },
                &emit,
            ),
            WorkerCommand::BridgeCutoutInpaint {
                url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
            } => handle_bridge_hybrid_mutation(
                &url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
                |c, sref| c.cutout_inpaint_props(sref).map(|_| None),
                &emit,
            ),
            WorkerCommand::BridgeRestoreStreet {
                url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
            } => handle_bridge_hybrid_mutation(
                &url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir,
                |c, sref| c.restore_street(sref).map(|_| None),
                &emit,
            ),
            WorkerCommand::BridgeUploadFlowMap {
                url,
                scene_ref,
                local_import_dir,
                local_hybrid_dir: _,
                png_bytes,
                save_effects,
            } => handle_bridge_upload_flow_map(
                &url,
                scene_ref,
                local_import_dir,
                png_bytes,
                save_effects,
                &emit,
            ),
        }
    }
}

fn resolve_local_launch_spec(
    url: &str,
    explicit_dir: Option<&Path>,
) -> Result<BackendLaunchSpec, String> {
    let target = parse_local_bridge_target(url).ok_or_else(|| {
        "Auto-start is only supported for local http://127.0.0.1 or http://localhost URLs."
            .to_string()
    })?;
    let root = resolve_python_backend_root(explicit_dir).ok_or_else(|| {
        "Could not locate local splat_studio backend directory (set SPLAT_STUDIO_ROOT or python_bridge_dir in config.json)."
            .to_string()
    })?;
    resolve_backend_launch_spec(&root, &target).ok_or_else(|| {
        format!(
            "Found backend at {}, but neither .venv Python nor uv was found.",
            root.display()
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn try_start_and_wait_for_bridge(
    url: &str,
    spec: &BackendLaunchSpec,
    data_dir: &Path,
    managed_bridge: &ManagedBridgeProcess,
    shutdown_flag: &AtomicBool,
    cancel: &AtomicBool,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) -> Option<splat_bridge::BridgeStatus> {
    if shutdown_flag.load(Ordering::Relaxed) {
        return None;
    }
    emit(WorkerEvent::BridgeStarting {
        url: url.to_string(),
    });
    let log_path = data_dir.join("python_bridge.log");
    if let Err(error) = managed_bridge.spawn(spec, &log_path) {
        emit(WorkerEvent::BridgeStartFailed {
            url: url.to_string(),
            error,
        });
        return None;
    }

    let client = match BridgeClient::new(url) {
        Ok(c) => c,
        Err(e) => {
            managed_bridge.stop();
            emit(WorkerEvent::BridgeStartFailed {
                url: url.to_string(),
                error: e.to_string(),
            });
            return None;
        }
    };

    for _ in 0..BRIDGE_START_MAX_POLLS {
        if shutdown_flag.load(Ordering::Relaxed) {
            managed_bridge.stop();
            return None;
        }
        if cancel.load(Ordering::Relaxed) {
            managed_bridge.stop();
            emit(WorkerEvent::BridgeStartFailed {
                url: url.to_string(),
                error: "Python backend startup cancelled.".to_string(),
            });
            return None;
        }
        if let Some(status) = managed_bridge.try_exit_status() {
            let tail = read_log_tail(&log_path, 8)
                .map(|t| format!("\n{t}"))
                .unwrap_or_default();
            emit(WorkerEvent::BridgeStartFailed {
                url: url.to_string(),
                error: format!("Python backend exited early ({status}).{tail}"),
            });
            return None;
        }
        if let Ok(st) = client.check_status() {
            if st.ready {
                emit(WorkerEvent::BridgeStatusChecked {
                    url: url.to_string(),
                    status: Some(st.clone()),
                });
                return Some(st);
            }
        }
        std::thread::sleep(BRIDGE_START_POLL_INTERVAL);
    }

    let tail = read_log_tail(&log_path, 8)
        .map(|t| format!("\n{t}"))
        .unwrap_or_default();
    emit(WorkerEvent::BridgeStartFailed {
        url: url.to_string(),
        error: format!("Timed out waiting for Python backend at {url}.{tail}"),
    });
    None
}

#[allow(clippy::too_many_arguments)]
fn spawn_bridge_starter_thread(
    url: String,
    explicit_dir: Option<PathBuf>,
    data_dir: PathBuf,
    managed_bridge: Arc<ManagedBridgeProcess>,
    in_flight: Arc<AtomicBool>,
    shutdown_flag: Arc<AtomicBool>,
    event_tx: mpsc::Sender<WorkerEvent>,
    egui_ctx: Option<egui::Context>,
    emit_missing_error: bool,
) {
    if in_flight
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let in_flight_bg = Arc::clone(&in_flight);
    let spawn_res = std::thread::Builder::new()
        .name("splat-bridge-starter".to_string())
        .spawn(move || {
            let _guard = BridgeStartGuard(in_flight_bg);
            let emit = |event: WorkerEvent| {
                let _ = event_tx.send(event);
                if let Some(ctx) = &egui_ctx {
                    ctx.request_repaint();
                }
            };
            if let Ok(st) = BridgeClient::new(&url).and_then(|c| c.check_status()) {
                if st.ready {
                    emit(WorkerEvent::BridgeStatusChecked {
                        url,
                        status: Some(st),
                    });
                    return;
                }
            }
            let spec = match resolve_local_launch_spec(&url, explicit_dir.as_deref()) {
                Ok(s) => s,
                Err(error) => {
                    if emit_missing_error {
                        emit(WorkerEvent::BridgeStartFailed { url, error });
                    } else {
                        emit(WorkerEvent::BridgeStatusChecked { url, status: None });
                    }
                    return;
                }
            };
            let never_cancel = AtomicBool::new(false);
            let _ = try_start_and_wait_for_bridge(
                &url,
                &spec,
                &data_dir,
                &managed_bridge,
                &shutdown_flag,
                &never_cancel,
                &emit,
            );
        });
    if spawn_res.is_err() {
        in_flight.store(false, Ordering::Release);
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_startup_bridge_and_autosaves(
    data_dir: &Path,
    managed_bridge: &Arc<ManagedBridgeProcess>,
    bridge_start_in_flight: &Arc<AtomicBool>,
    shutdown_flag: &Arc<AtomicBool>,
    event_tx: &mpsc::Sender<WorkerEvent>,
    egui_ctx: Option<&egui::Context>,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) -> Option<String> {
    let cfg = UserConfig::load(data_dir).unwrap_or_default();
    let bridge_url = cfg.python_bridge_url.clone();
    let bridge_enabled = cfg.python_bridge_enabled;
    let bridge_auto_start = cfg.python_bridge_auto_start;
    let bridge_dir = cfg.python_bridge_dir.as_deref().map(PathBuf::from);
    emit(WorkerEvent::ConfigLoaded(cfg));

    if !bridge_enabled {
        return None;
    }

    let status = BridgeClient::new(&bridge_url)
        .ok()
        .and_then(|c| c.check_status().ok());
    let is_ready = status.as_ref().is_some_and(|s| s.ready);
    if is_ready {
        emit(WorkerEvent::BridgeStatusChecked {
            url: bridge_url.clone(),
            status,
        });
        return Some(bridge_url);
    }

    emit(WorkerEvent::BridgeStatusChecked {
        url: bridge_url.clone(),
        status: None,
    });
    if bridge_auto_start {
        spawn_bridge_starter_thread(
            bridge_url,
            bridge_dir,
            data_dir.to_path_buf(),
            Arc::clone(managed_bridge),
            Arc::clone(bridge_start_in_flight),
            Arc::clone(shutdown_flag),
            event_tx.clone(),
            egui_ctx.cloned(),
            false,
        );
    }
    None
}

fn handle_save_user_config(
    incoming: UserConfig,
    data_dir: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    if let Err(err) = incoming.save(data_dir) {
        emit(WorkerEvent::ConfigSaveFailed(format!(
            "Failed to save preferences: {err}"
        )));
    }
}

fn handle_load_preview(path: &Path, emit: &(dyn Fn(WorkerEvent) + Sync)) {
    match read_image(path) {
        Ok((rgb, _focal)) => {
            let orig_width = rgb.width;
            let orig_height = rgb.height;
            let preview_rgb = downscale_rgb_preview(&rgb, PREVIEW_MAX_EDGE);
            emit(WorkerEvent::PreviewDecoded {
                photo_path: path.to_path_buf(),
                preview_rgb,
                orig_width,
                orig_height,
            });
        }
        Err(err) => emit(WorkerEvent::PreviewFailed(err.to_string())),
    }
}

fn handle_export_focus_png(
    source_rgb: &splat_core::RgbImage,
    mask: &GrayImage,
    settings: &splat_core::DefocusSettings,
    out_path: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let bytes = match render_focus_png_bytes(source_rgb, mask, settings) {
        Ok(b) => b,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::ExportingFocusPng,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    match write_bytes_atomic(&bytes, out_path) {
        Ok(()) => emit(WorkerEvent::ExportFinished {
            kind: ExportKind::FocusPng,
            path: out_path.to_path_buf(),
        }),
        Err(err) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::ExportingFocusPng,
            error: err,
            media_feature_pack_missing: false,
        }),
    }
}

fn handle_import_scene(path: &Path, emit: &(dyn Fn(WorkerEvent) + Sync)) {
    match import_scene_file(path, DEFAULT_SPV1_LIMIT) {
        Ok(spv1) => emit(WorkerEvent::SceneImported {
            path: path.to_path_buf(),
            spv1,
        }),
        Err(err) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::ImportingScene,
            error: err.to_string(),
            media_feature_pack_missing: false,
        }),
    }
}

fn handle_refresh_autosaves(
    data_dir: &Path,
    bridge_url: Option<&str>,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let mut entries = Vec::new();
    if let Some(root) = resolve_autosave_dir(&autosaves_dir(data_dir)) {
        for s in list_autosaves(&root) {
            entries.push(SavedSceneEntry {
                origin: SavedSceneOrigin::Local(s.path),
                folder: s.folder,
                name: s.name,
                mode: s.mode,
                saved_at: s.saved_at,
                splats: s.splats,
                has_hybrid: s.has_hybrid,
            });
        }
    }
    if let Some(url) = bridge_url {
        if let Ok(items) = BridgeClient::new(url).and_then(|c| c.list_server_autosaves()) {
            for item in items {
                let name = if item.name.is_empty() {
                    item.folder.clone()
                } else {
                    item.name
                };
                let mode = if item.mode.is_empty() {
                    "full".to_string()
                } else {
                    item.mode
                };
                entries.push(SavedSceneEntry {
                    origin: SavedSceneOrigin::Server {
                        folder: item.folder.clone(),
                    },
                    folder: item.folder,
                    name,
                    mode,
                    saved_at: item.saved_at,
                    splats: item.splats,
                    has_hybrid: item.has_hybrid,
                });
            }
        }
    }
    entries.sort_by(|a, b| {
        saved_at_sort_key(&b.saved_at)
            .cmp(&saved_at_sort_key(&a.saved_at))
            .then_with(|| b.folder.cmp(&a.folder))
    });
    emit(WorkerEvent::SavedScenesListed {
        entries,
        include_server: bridge_url.is_some(),
    });
}

fn json_f32_array3(val: Option<&serde_json::Value>) -> Option<[f32; 3]> {
    let arr = val?.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ])
}

fn loaded_autosave_from_server_descriptor(
    safe_folder: &str,
    bundle_root: &Path,
    descriptor: &serde_json::Value,
    scene: &serde_json::Map<String, serde_json::Value>,
) -> LoadedAutosave {
    let name = descriptor
        .get("name")
        .or_else(|| descriptor.get("source_filename"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(safe_folder)
        .to_string();
    let mode = descriptor
        .get("mode")
        .or_else(|| scene.get("mode"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("full")
        .to_string();
    let saved_at = descriptor
        .get("saved_at")
        .and_then(|v| v.as_str())
        .map(str::to_string);

    LoadedAutosave {
        folder: safe_folder.to_string(),
        dir: bundle_root.to_path_buf(),
        name,
        mode,
        saved_at,
        source_path: None,
        mask_path: None,
        spv1_path: None,
        splat_path: None,
        ply_path: None,
        hybrid_scene_json: None,
        width: scene
            .get("width")
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok()),
        height: scene
            .get("height")
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok()),
        focal: scene
            .get("focal")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        depth: scene
            .get("depth")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        focus_center: json_f32_array3(scene.get("focus_center")),
        orbit_distance: scene
            .get("orbit_distance")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        max_tilt_deg: scene
            .get("max_tilt_deg")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        ewa_filter: scene
            .get("ewa_filter")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32),
        antialiased: scene.get("antialiased").and_then(|v| v.as_bool()),
        is_lifted: scene.get("is_lifted").and_then(|v| v.as_bool()),
        default_camera_mode: scene
            .get("default_camera_mode")
            .and_then(|v| v.as_str())
            .map(str::to_string),
    }
}

fn handle_load_server_autosave(
    url: &str,
    folder: &str,
    cache_dir: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let safe_folder = match validate_autosave_folder_name(folder) {
        Ok(f) => f.to_string(),
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::LoadingAutosave,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let client = match BridgeClient::new(url) {
        Ok(c) => c,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::LoadingAutosave,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let descriptor = match client.load_server_autosave(&safe_folder) {
        Ok(d) => d,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::LoadingAutosave,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let Some(scene) = descriptor.get("scene").and_then(|v| v.as_object()) else {
        emit(WorkerEvent::TaskFailed {
            task: ActiveTask::LoadingAutosave,
            error: format!("Server autosave {safe_folder:?} response missing scene descriptor"),
            media_feature_pack_missing: false,
        });
        return;
    };

    let bundle_root = cache_dir.join(format!("autosave_{safe_folder}"));
    let mut loaded =
        loaded_autosave_from_server_descriptor(&safe_folder, &bundle_root, &descriptor, scene);

    let mut spv1 = if let Some(u) = scene.get("viewer_url").and_then(|v| v.as_str()) {
        let bytes = match client.download_bytes(u) {
            Ok(b) => b,
            Err(e) => {
                emit(WorkerEvent::TaskFailed {
                    task: ActiveTask::LoadingAutosave,
                    error: format!("Failed to download server autosave preview: {e}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        };
        match splat_core::parse_spv1_bytes(&bytes) {
            Ok(parsed) => Some(parsed),
            Err(e) => {
                emit(WorkerEvent::TaskFailed {
                    task: ActiveTask::LoadingAutosave,
                    error: format!("Failed to parse server autosave SPV1: {e}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        }
    } else if let Some(u) = scene.get("url").and_then(|v| v.as_str()) {
        let bytes = match client.download_bytes(u) {
            Ok(b) => b,
            Err(e) => {
                emit(WorkerEvent::TaskFailed {
                    task: ActiveTask::LoadingAutosave,
                    error: format!("Failed to download server autosave .splat: {e}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        };
        match convert_splat_bytes_to_spv1(
            &bytes,
            loaded.width.unwrap_or(1280),
            loaded.height.unwrap_or(720),
            loaded.focal.unwrap_or(1280.0),
        ) {
            Ok(parsed) => Some(parsed),
            Err(e) => {
                emit(WorkerEvent::TaskFailed {
                    task: ActiveTask::LoadingAutosave,
                    error: format!("Failed to decode server autosave .splat: {e}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        }
    } else {
        None
    };
    if let Some(ref mut s) = spv1 {
        apply_loaded_autosave_metadata(s, &loaded);
    }

    let preview_rgb = scene
        .get("source_url")
        .or_else(|| descriptor.get("source_url"))
        .and_then(|v| v.as_str())
        .and_then(|u| client.download_bytes(u).ok())
        .and_then(|bytes| read_image_bytes(&bytes).ok())
        .map(|(rgb, _)| downscale_rgb_preview(&rgb, PREVIEW_MAX_EDGE));

    let hybrid_scene_json = if let Some(u) = scene.get("hybrid_scene_url").and_then(|v| v.as_str())
    {
        let dest = bundle_root.join("hybrid");
        match client.download_hybrid_bundle(u, &dest) {
            Ok(path) => Some(path),
            Err(e) => {
                emit(WorkerEvent::TaskFailed {
                    task: ActiveTask::LoadingAutosave,
                    error: format!("Failed to download server autosave hybrid bundle: {e}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        }
    } else {
        None
    };

    if spv1.is_none() && hybrid_scene_json.is_none() {
        emit(WorkerEvent::TaskFailed {
            task: ActiveTask::LoadingAutosave,
            error: "Server autosave contains no loadable 3D scene.".to_string(),
            media_feature_pack_missing: false,
        });
        return;
    }

    let scene_ref = format!("autosave:{safe_folder}");
    let ai_water_flow_available = hybrid_scene_json
        .as_ref()
        .and_then(|_| client.get_effects(&scene_ref).ok())
        .map(|env| env.ai_water_flow_available);
    loaded.hybrid_scene_json = hybrid_scene_json;

    emit(WorkerEvent::AutosaveLoaded {
        loaded: Box::new(loaded),
        preview_rgb,
        spv1,
        bridge_scene_ref: Some(scene_ref),
        local_autosave_dir: None,
        ai_water_flow_available,
    });
}

fn handle_load_autosave(dir: &Path, emit: &(dyn Fn(WorkerEvent) + Sync)) {
    let loaded = match load_autosave_folder(dir) {
        Ok(l) => l,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::LoadingAutosave,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let preview_rgb = loaded
        .source_path
        .as_deref()
        .and_then(|p| read_image(p).ok())
        .map(|(rgb, _)| downscale_rgb_preview(&rgb, PREVIEW_MAX_EDGE));
    let mut spv1 = if let Some(p) = loaded.spv1_path.as_deref() {
        import_scene_file(p, DEFAULT_SPV1_LIMIT).ok()
    } else if let Some(p) = loaded.ply_path.as_deref() {
        import_scene_file(p, DEFAULT_SPV1_LIMIT).ok()
    } else if let Some(p) = loaded.splat_path.as_deref() {
        fs::read(p).ok().and_then(|bytes| {
            convert_splat_bytes_to_spv1(
                &bytes,
                loaded.width.unwrap_or(1280),
                loaded.height.unwrap_or(720),
                loaded.focal.unwrap_or(1280.0),
            )
            .ok()
        })
    } else {
        None
    };
    if let Some(ref mut s) = spv1 {
        apply_loaded_autosave_metadata(s, &loaded);
    }
    emit(WorkerEvent::AutosaveLoaded {
        loaded: Box::new(loaded),
        preview_rgb,
        spv1,
        bridge_scene_ref: None,
        local_autosave_dir: Some(dir.to_path_buf()),
        ai_water_flow_available: None,
    });
}

struct Spv1SceneMeta<'a> {
    mode: &'a str,
    width: Option<u32>,
    height: Option<u32>,
    focal: Option<f32>,
    depth: Option<f32>,
    focus_center: Option<[f32; 3]>,
    orbit_distance: Option<f32>,
    max_tilt_deg: Option<f32>,
    ewa_filter: Option<f32>,
    antialiased: Option<bool>,
    is_lifted: Option<bool>,
    default_camera_mode: Option<&'a str>,
}

fn apply_spv1_scene_meta(spv: &mut Spv1Scene, meta: &Spv1SceneMeta<'_>) {
    spv.apply_camera_metadata(meta.width, meta.height, meta.focal, meta.depth);
    match meta.default_camera_mode {
        Some("free") => spv.default_free_camera = true,
        Some("framed") => spv.default_free_camera = false,
        _ => {}
    }
    if let Some(fc) = meta
        .focus_center
        .filter(|c| c.iter().all(|v| v.is_finite()))
    {
        spv.focus_center = Some(fc);
    }
    if let Some(od) = meta.orbit_distance.filter(|v| v.is_finite() && *v > 0.05) {
        spv.orbit_distance = Some(od);
    }
    if let Some(mt) = meta.max_tilt_deg.filter(|v| v.is_finite() && *v > 0.0) {
        spv.max_tilt_deg = Some(mt);
    }
    if let Some(ef) = meta.ewa_filter.filter(|v| v.is_finite() && *v >= 0.0) {
        spv.ewa_filter = ef;
    }
    if let Some(aa) = meta.antialiased {
        spv.antialiased = aa;
    }
    spv.is_lifted = meta.is_lifted.unwrap_or_else(|| {
        meta.mode == "layered"
            || (meta.mode == "full" && spv.sh_degree == 0 && spv.ewa_filter <= 0.2)
    });
}

pub(crate) fn apply_loaded_autosave_metadata(spv: &mut Spv1Scene, loaded: &LoadedAutosave) {
    apply_spv1_scene_meta(
        spv,
        &Spv1SceneMeta {
            mode: &loaded.mode,
            width: loaded.width,
            height: loaded.height,
            focal: loaded.focal,
            depth: loaded.depth,
            focus_center: loaded.focus_center,
            orbit_distance: loaded.orbit_distance,
            max_tilt_deg: loaded.max_tilt_deg,
            ewa_filter: loaded.ewa_filter,
            antialiased: loaded.antialiased,
            is_lifted: loaded.is_lifted,
            default_camera_mode: loaded.default_camera_mode.as_deref(),
        },
    );
}

fn write_bytes_atomic(bytes: &[u8], out_path: &Path) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Create folder failed: {e}"))?;
        }
    }
    let tmp_path = temp_path_for(out_path);
    let _ = fs::remove_file(&tmp_path);
    let mut guard = TempGuard::new(tmp_path.clone());
    {
        let file = File::create(&tmp_path).map_err(|e| format!("Create file failed: {e}"))?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        writer
            .write_all(bytes)
            .map_err(|e| format!("Write failed: {e}"))?;
        writer.flush().map_err(|e| format!("Flush failed: {e}"))?;
        writer
            .into_inner()
            .map_err(|e| format!("Flush failed: {e}"))?
            .sync_all()
            .map_err(|e| format!("Sync failed: {e}"))?;
    }
    fs::rename(&tmp_path, out_path).map_err(|e| format!("Rename failed: {e}"))?;
    guard.disarm();
    Ok(())
}

fn load_full_res_overlay_photo(
    photo_path: Option<&Path>,
    fallback: Option<RgbImage>,
    enabled: bool,
) -> Option<RgbImage> {
    if !enabled {
        return None;
    }
    if let Some(path) = photo_path {
        match read_image(path) {
            Ok((rgb, _)) => return Some(rgb),
            Err(err) => {
                eprintln!(
                    "[video] failed to load full-res overlay photo {}: {err}",
                    path.display()
                );
            }
        }
    }
    fallback
}

#[allow(clippy::too_many_arguments)]
fn handle_export_camera_path_mp4(
    gpu: Option<&(wgpu::Device, wgpu::Queue)>,
    spv1: &splat_core::Spv1Scene,
    home_pose: CameraPose,
    photo_path: Option<&Path>,
    out_path: &Path,
    mut opts: splat_video::ExportVideoOptions,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let owned_gpu;
    let (device, queue) = match gpu {
        Some((d, q)) => (d, q),
        None => match create_headless_device() {
            Ok(pair) => {
                owned_gpu = pair;
                (&owned_gpu.0, &owned_gpu.1)
            }
            Err(err) => {
                emit(WorkerEvent::TaskFailed {
                    task: ActiveTask::ExportingMp4,
                    error: format!("No wgpu device available: {err}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        },
    };
    let mut renderer = SplatRenderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
    renderer.upload_spv1(device, queue, spv1);
    let fallback = opts.overlay_photo.take();
    opts.overlay_photo = load_full_res_overlay_photo(
        photo_path,
        fallback,
        opts.camera_motion.overlay_transition.enabled,
    );
    emit_video_result(
        export_camera_path_mp4(
            device,
            queue,
            &mut renderer,
            (spv1.width, spv1.height),
            home_pose,
            out_path,
            &opts,
            &|done, total| {
                emit(WorkerEvent::VideoProgress {
                    done_frames: done,
                    total_frames: total,
                });
            },
            cancel,
        ),
        out_path,
        emit,
    );
}

/// Directory backing content-hashed `gs-refine` SPV1 scenes for Path 2 auto-3DGS.
pub(crate) fn splat_cache_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("splat_cache")
}

/// Content-hashed cache file path for a high-quality `gs-refine` SPV1 scene.
pub(crate) fn splat_cache_path(cache_dir: &Path, hash16: &str) -> PathBuf {
    cache_dir.join(format!("{hash16}_gsrefine_high.spv1"))
}

/// Strict gate enforcing that raw-photo auto-3DGS uses a ready bridge with `gs-refine`.
pub(crate) fn validate_bridge_for_gs_refine(status: &BridgeStatus) -> Result<(), String> {
    if !status.ready {
        return Err(
            "Local Python/CUDA backend is not ready yet. Wait for it to finish starting before reconstructing raw photos into 3DGS."
                .to_string(),
        );
    }
    if !status.gs_refine_available {
        return Err(
            "Local Python/CUDA backend does not have gs-refine available (gs_refine_available=false). Raw-photo auto-3DGS requires gs-refine and will not fall back to MoGe-3."
                .to_string(),
        );
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedTransitionSlot {
    pub source_path: PathBuf,
    pub label: String,
    pub scene: NormalizedSpv1,
    pub badge: String,
}

fn autosave_dir_from_scene_json(scene_json_path: &Path) -> Option<PathBuf> {
    let scene_dir = scene_json_path.parent()?;
    if scene_dir.file_name().and_then(|n| n.to_str()) == Some("hybrid") {
        scene_dir.parent().map(Path::to_path_buf)
    } else {
        Some(scene_dir.to_path_buf())
    }
}

fn find_scene_url_in_job(job: &BridgeJob) -> Option<(String, bool)> {
    let scene_obj = job.scene.as_ref()?.as_object()?;
    for key in ["spv1_url", "viewer_url"] {
        if let Some(url) = scene_obj
            .get(key)
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            return Some((url.to_string(), false));
        }
    }
    if let Some(url) = scene_obj
        .get("splat_url")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        return Some((url.to_string(), true));
    }
    None
}

fn poll_transition_bridge_job(
    client: &BridgeClient,
    job_id: &str,
    opts: &BridgeJobOptions,
    slot_index: u8,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) -> Result<BridgeJob, String> {
    let mut last_msg: Option<String> = None;
    let mut triggered_full = false;
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = client.delete_job(job_id);
            return Err("3DGS reconstruction cancelled.".to_string());
        }
        std::thread::sleep(Duration::from_millis(500));
        if cancel.load(Ordering::Relaxed) {
            let _ = client.delete_job(job_id);
            return Err("3DGS reconstruction cancelled.".to_string());
        }
        let job = client.poll_job(job_id).map_err(|e| e.to_string())?;
        let stage = job
            .workflow
            .as_ref()
            .and_then(|w| w.get("current"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(job.phase.as_str());
        let msg = match job.progress {
            Some(p) => format!("3DGS: {stage} ({:.0}%)", p.clamp(0.0, 100.0)),
            None => format!("3DGS: {stage}…"),
        };
        if last_msg.as_deref() != Some(msg.as_str()) {
            last_msg = Some(msg.clone());
            emit(WorkerEvent::TransitionSlotProgress {
                slot_index,
                message: msg,
            });
        }
        if job.phase == "cancelled" {
            return Err(job
                .error
                .or(job.detail)
                .unwrap_or_else(|| "CUDA bridge 3DGS job was cancelled.".to_string()));
        }
        if job.phase == "error" || job.phase == "failed" {
            return Err(job
                .error
                .or(job.detail)
                .unwrap_or_else(|| "CUDA bridge 3DGS job failed".to_string()));
        }
        if !triggered_full && matches!(job.phase.as_str(), "awaiting_mask" | "mask_ready") {
            triggered_full = true;
            client
                .reconstruct_job_full(job_id, opts)
                .map_err(|e| e.to_string())?;
            continue;
        }
        if job.phase == "ready" {
            return Ok(job);
        }
    }
}

pub(crate) fn resolve_or_reconstruct_transition_slot_photo(
    data_dir: &Path,
    photo_path: &Path,
    bridge_url: Option<&str>,
    slot_index: u8,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) -> Result<ResolvedTransitionSlot, String> {
    let label = photo_path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("photo.jpg")
        .to_string();
    let image_bytes = fs::read(photo_path)
        .map_err(|err| format!("Failed to read {}: {err}", photo_path.display()))?;
    let hash16 = point_cloud_cache_hash(&image_bytes);
    let cache_dir = splat_cache_dir(data_dir);
    let cache_file = splat_cache_path(&cache_dir, &hash16);

    if let Ok(cached_bytes) = fs::read(&cache_file) {
        if let Ok(spv) = splat_core::parse_spv1_bytes(&cached_bytes) {
            if let Ok(norm) = normalize_spv1_for_morph(&spv) {
                return Ok(ResolvedTransitionSlot {
                    source_path: photo_path.to_path_buf(),
                    label,
                    scene: norm,
                    badge: "3DGS · Cached".to_string(),
                });
            }
        }
    }

    if cancel.load(Ordering::Relaxed) {
        return Err("3DGS reconstruction cancelled.".to_string());
    }

    let url = bridge_url
        .map(str::trim)
        .filter(|u| !u.is_empty())
        .ok_or_else(|| {
            "Scene not cached in splat_cache and the local Python/CUDA backend is disabled or offline. Start the backend with gs-refine enabled to reconstruct raw photos into 3DGS."
                .to_string()
        })?;
    let client =
        BridgeClient::new(url).map_err(|e| format!("Invalid Python backend URL ({url}): {e}"))?;
    let status = client.check_status().map_err(|e| {
        format!(
            "Scene not cached in splat_cache and the local Python/CUDA backend is unreachable ({e}). Start the backend with gs-refine enabled."
        )
    })?;
    validate_bridge_for_gs_refine(&status)?;

    emit(WorkerEvent::TransitionSlotProgress {
        slot_index,
        message: "3DGS: uploading photo…".to_string(),
    });
    let opts = BridgeJobOptions {
        mode: "full".to_string(),
        quality: "high".to_string(),
        auto_objects: false,
        export_meshes: false,
        object_preset: "vehicles".to_string(),
        filename: label.clone(),
    };
    let created = client
        .create_job(photo_path, &opts)
        .map_err(|e| format!("Failed to start gs-refine 3DGS job: {e}"))?;
    let job = poll_transition_bridge_job(&client, &created.id, &opts, slot_index, emit, cancel)?;

    let (scene_url, is_splat) = find_scene_url_in_job(&job).ok_or_else(|| {
        "gs-refine 3DGS job finished without an SPV1/viewer download URL.".to_string()
    })?;
    emit(WorkerEvent::TransitionSlotProgress {
        slot_index,
        message: "3DGS: downloading scene…".to_string(),
    });
    let scene_bytes = client
        .download_bytes(&scene_url)
        .map_err(|e| format!("Failed to download reconstructed 3DGS scene: {e}"))?;
    let mut spv = if is_splat && !scene_bytes.starts_with(b"SPV1") {
        let w = job
            .scene
            .as_ref()
            .and_then(|s| s.get("width"))
            .and_then(|v| v.as_u64())
            .unwrap_or(1280) as u32;
        let h = job
            .scene
            .as_ref()
            .and_then(|s| s.get("height"))
            .and_then(|v| v.as_u64())
            .unwrap_or(720) as u32;
        let focal = job
            .scene
            .as_ref()
            .and_then(|s| s.get("focal"))
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::from(w.max(h))) as f32;
        convert_splat_bytes_to_spv1(&scene_bytes, w, h, focal)
            .map_err(|e| format!("Failed to convert downloaded .splat scene: {e}"))?
    } else {
        splat_core::parse_spv1_bytes(&scene_bytes)
            .map_err(|e| format!("Failed to parse downloaded SPV1 scene: {e}"))?
    };
    if let Some(scene_map) = job.scene.as_ref().and_then(|s| s.as_object()) {
        apply_scene_json_camera_meta(&mut spv, scene_map, "full");
    }

    let norm = normalize_spv1_for_morph(&spv)
        .map_err(|e| format!("Failed to normalize 3DGS scene for morphing: {e}"))?;
    write_spv1_atomic(&spv, &cache_file)
        .map_err(|e| format!("Failed to cache 3DGS scene in splat_cache: {e}"))?;

    handle_refresh_autosaves(data_dir, Some(client.base_url()), emit);

    Ok(ResolvedTransitionSlot {
        source_path: photo_path.to_path_buf(),
        label,
        scene: norm,
        badge: "3DGS · gs-refine".to_string(),
    })
}

fn handle_reconstruct_transition_slot_photo(
    slot_index: u8,
    path: &Path,
    data_dir: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let cfg = UserConfig::load(data_dir).unwrap_or_default();
    let bridge_url = cfg
        .python_bridge_enabled
        .then_some(cfg.python_bridge_url.as_str());
    match resolve_or_reconstruct_transition_slot_photo(
        data_dir, path, bridge_url, slot_index, emit, cancel,
    ) {
        Ok(resolved) => emit(WorkerEvent::TransitionSlotReady {
            slot_index,
            source_path: resolved.source_path,
            label: resolved.label,
            scene: Arc::new(resolved.scene),
            badge: resolved.badge,
        }),
        Err(error) => emit(WorkerEvent::TransitionSlotFailed { slot_index, error }),
    }
}

fn resolve_safe_hybrid_rel(base_dir: &Path, rel: &str) -> Option<PathBuf> {
    let clean = rel.trim();
    if clean.is_empty() || clean.contains("..") {
        return None;
    }
    let path = Path::new(clean);
    if path.is_absolute() {
        return None;
    }
    Some(base_dir.join(path))
}

fn load_spv1_file_checked(path: &Path) -> Option<Spv1Scene> {
    if !path.is_file() {
        return None;
    }
    import_scene_file(path, DEFAULT_SPV1_LIMIT)
        .ok()
        .filter(|s| s.count > 0)
}

fn merge_hybrid_manifest_layers(
    scene_dir: &Path,
    street_rel: Option<&str>,
    object_rels: &[String],
) -> Option<Spv1Scene> {
    let street = street_rel
        .and_then(|rel| resolve_safe_hybrid_rel(scene_dir, rel))
        .and_then(|p| load_spv1_file_checked(&p));
    let mut obj_scenes = Vec::new();
    let mut sorted = object_rels.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    for rel in &sorted {
        if let Some(spv) =
            resolve_safe_hybrid_rel(scene_dir, rel).and_then(|p| load_spv1_file_checked(&p))
        {
            obj_scenes.push(spv);
        }
    }
    let mut layers: Vec<(&Spv1Scene, u32)> = Vec::new();
    if let Some(s) = street.as_ref() {
        layers.push((s, 0));
    }
    for obj in &obj_scenes {
        layers.push((obj, 1));
    }
    match layers.len() {
        0 => None,
        1 => street.or_else(|| obj_scenes.into_iter().next()),
        _ => Some(merge_spv1_layers(&layers, MAX_COMPOSED_SPLATS)),
    }
}

fn load_autosave_spv1_cpu(autosave_dir: Option<&Path>) -> Option<Spv1Scene> {
    let dir = autosave_dir?;
    for candidate in ["scene.spv1", "fused_3dgs.ply", "fused.ply", "scene.ply"] {
        if let Some(spv) = load_spv1_file_checked(&dir.join(candidate)) {
            return Some(spv);
        }
    }
    None
}

fn load_spv1_from_hybrid_scene_json(
    scene_json_path: &Path,
    autosave_dir: Option<&Path>,
) -> Result<Spv1Scene, String> {
    let scene_dir = scene_json_path
        .parent()
        .ok_or_else(|| "Invalid hybrid scene.json path.".to_string())?;
    if let Ok(raw) = fs::read_to_string(scene_json_path) {
        if let Ok(manifest) = serde_json::from_str::<HybridSceneManifest>(&raw) {
            let mut has_cutout_mesh = false;
            let mut visible_rels = Vec::new();
            let mut splat_rels = Vec::new();
            for o in &manifest.objects {
                let display = resolve_initial_display(o.display.as_deref(), o.visible);
                if display == ObjectDisplayMode::Mesh && o.cutout_applied {
                    has_cutout_mesh = true;
                }
                if let Some(rel) = o.splat_ply.as_deref() {
                    if display != ObjectDisplayMode::Off {
                        visible_rels.push(rel.to_string());
                    }
                    if display == ObjectDisplayMode::Splat {
                        splat_rels.push(rel.to_string());
                    }
                }
            }
            for i in &manifest.instances {
                let display = resolve_initial_display(i.display.as_deref(), i.visible);
                if display == ObjectDisplayMode::Mesh && i.cutout_applied {
                    has_cutout_mesh = true;
                }
                if let Some(rel) = i.splat_ply.as_deref() {
                    if display != ObjectDisplayMode::Off {
                        visible_rels.push(rel.to_string());
                    }
                    if display == ObjectDisplayMode::Splat {
                        splat_rels.push(rel.to_string());
                    }
                }
            }
            let fused = manifest
                .fused_ply
                .as_deref()
                .and_then(|rel| resolve_safe_hybrid_rel(scene_dir, rel))
                .and_then(|p| load_spv1_file_checked(&p));
            let resolved = if has_cutout_mesh {
                fused
                    .or_else(|| load_autosave_spv1_cpu(autosave_dir))
                    .or_else(|| {
                        merge_hybrid_manifest_layers(
                            scene_dir,
                            manifest.street_ply.as_deref(),
                            &visible_rels,
                        )
                    })
            } else {
                merge_hybrid_manifest_layers(scene_dir, manifest.street_ply.as_deref(), &splat_rels)
                    .or(fused)
                    .or_else(|| load_autosave_spv1_cpu(autosave_dir))
            };
            if let Some(spv) = resolved {
                return Ok(spv);
            }
        }
    }
    for candidate in ["fused_3dgs.ply", "fused.ply", "scene.spv1", "street.spv1"] {
        if let Some(spv) = load_spv1_file_checked(&scene_dir.join(candidate)) {
            return Ok(spv);
        }
    }
    if let Some(spv) = load_autosave_spv1_cpu(autosave_dir) {
        return Ok(spv);
    }
    Err(format!(
        "No 3DGS splat scene found in {}.",
        scene_json_path.display()
    ))
}

fn handle_load_transition_slot_server_scene(
    slot_index: u8,
    url: &str,
    folder: &str,
    cache_dir: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let result = (|| -> Result<(PathBuf, String, Spv1Scene), String> {
        let safe_folder = validate_autosave_folder_name(folder).map_err(|e| e.to_string())?;
        let client = BridgeClient::new(url).map_err(|e| e.to_string())?;
        emit(WorkerEvent::TransitionSlotProgress {
            slot_index,
            message: format!("Loading server scene {safe_folder}…"),
        });
        let descriptor = client
            .load_server_autosave(safe_folder)
            .map_err(|e| e.to_string())?;
        let scene = descriptor
            .get("scene")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                format!("Server autosave {safe_folder:?} response missing scene descriptor")
            })?;
        let bundle_root = cache_dir.join(format!("autosave_{safe_folder}"));
        let loaded =
            loaded_autosave_from_server_descriptor(safe_folder, &bundle_root, &descriptor, scene);
        let spv = if let Some(u) = scene.get("viewer_url").and_then(|v| v.as_str()) {
            let bytes = client
                .download_bytes(u)
                .map_err(|e| format!("Failed to download server autosave preview: {e}"))?;
            let mut parsed = splat_core::parse_spv1_bytes(&bytes)
                .map_err(|e| format!("Failed to parse server autosave SPV1: {e}"))?;
            apply_loaded_autosave_metadata(&mut parsed, &loaded);
            parsed
        } else if let Some(u) = scene.get("url").and_then(|v| v.as_str()) {
            let bytes = client
                .download_bytes(u)
                .map_err(|e| format!("Failed to download server autosave .splat: {e}"))?;
            let mut parsed = convert_splat_bytes_to_spv1(
                &bytes,
                loaded.width.unwrap_or(1280),
                loaded.height.unwrap_or(720),
                loaded.focal.unwrap_or(1280.0),
            )
            .map_err(|e| format!("Failed to decode server autosave .splat: {e}"))?;
            apply_loaded_autosave_metadata(&mut parsed, &loaded);
            parsed
        } else if let Some(u) = scene.get("hybrid_scene_url").and_then(|v| v.as_str()) {
            let dest = bundle_root.join("hybrid");
            let scene_json_path = client
                .download_hybrid_bundle(u, &dest)
                .map_err(|e| format!("Failed to download server autosave hybrid bundle: {e}"))?;
            load_spv1_from_hybrid_scene_json(&scene_json_path, None)?
        } else {
            return Err("Server autosave contains no loadable 3D scene.".to_string());
        };
        Ok((bundle_root, loaded.name, spv))
    })();

    match result {
        Ok((source_path, label, spv)) => match normalize_spv1_for_morph(&spv) {
            Ok(normalized) => emit(WorkerEvent::TransitionSlotReady {
                slot_index,
                source_path,
                label,
                scene: Arc::new(normalized),
                badge: "3DGS · Server".to_string(),
            }),
            Err(err) => emit(WorkerEvent::TransitionSlotFailed {
                slot_index,
                error: format!("Failed to normalize server 3DGS scene: {err}"),
            }),
        },
        Err(error) => emit(WorkerEvent::TransitionSlotFailed { slot_index, error }),
    }
}

fn handle_load_transition_slot_scene(
    slot_index: u8,
    path: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let result = (|| -> Result<(String, Spv1Scene, &'static str), String> {
        let fallback_label = path
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("Scene")
            .to_string();
        if path.is_dir() {
            let loaded = load_autosave_folder(path).map_err(|e| e.to_string())?;
            let label = if loaded.name.is_empty() {
                fallback_label
            } else {
                loaded.name.clone()
            };
            let mut spv = if let Some(scene_json) = loaded.hybrid_scene_json.as_deref() {
                load_spv1_from_hybrid_scene_json(scene_json, Some(path))?
            } else if let Some(p) = loaded.spv1_path.as_deref() {
                import_scene_file(p, DEFAULT_SPV1_LIMIT).map_err(|e| e.to_string())?
            } else if let Some(p) = loaded.ply_path.as_deref() {
                import_scene_file(p, DEFAULT_SPV1_LIMIT).map_err(|e| e.to_string())?
            } else if let Some(p) = loaded.splat_path.as_deref() {
                let bytes = fs::read(p).map_err(|e| e.to_string())?;
                convert_splat_bytes_to_spv1(
                    &bytes,
                    loaded.width.unwrap_or(1280),
                    loaded.height.unwrap_or(720),
                    loaded.focal.unwrap_or(1280.0),
                )
                .map_err(|e| e.to_string())?
            } else {
                return Err(format!(
                    "Saved scene folder {} has no SPV1/PLY/SPLAT or hybrid scene.",
                    path.display()
                ));
            };
            apply_loaded_autosave_metadata(&mut spv, &loaded);
            Ok((label, spv, "3DGS · Saved Scene"))
        } else if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("scene.json"))
        {
            let autosave_dir = autosave_dir_from_scene_json(path);
            let spv = load_spv1_from_hybrid_scene_json(path, autosave_dir.as_deref())?;
            Ok((fallback_label, spv, "3DGS · Hybrid"))
        } else {
            let spv = import_scene_file(path, DEFAULT_SPV1_LIMIT).map_err(|e| e.to_string())?;
            Ok((fallback_label, spv, "3DGS · Imported"))
        }
    })();

    match result {
        Ok((label, spv, badge)) => match normalize_spv1_for_morph(&spv) {
            Ok(norm) => emit(WorkerEvent::TransitionSlotReady {
                slot_index,
                source_path: path.to_path_buf(),
                label,
                scene: Arc::new(norm),
                badge: badge.to_string(),
            }),
            Err(e) => emit(WorkerEvent::TransitionSlotFailed {
                slot_index,
                error: format!("Failed to normalize 3DGS scene: {e}"),
            }),
        },
        Err(error) => emit(WorkerEvent::TransitionSlotFailed { slot_index, error }),
    }
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct ResolvedPointCloudSource {
    pub image_bytes: Vec<u8>,
    pub filename: String,
    pub warning: Option<String>,
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct ResolvePointCloudParams<'a> {
    pub cache_dir: &'a Path,
    pub image_bytes: &'a [u8],
    pub filename: &'a str,
    pub max_edge: u32,
    pub bridge_url: Option<&'a str>,
}

#[cfg(test)]
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) enum PointCloudExtractError {
    Cancelled,
    Failed(String),
}

#[cfg(test)]
fn find_autosave_source_photo(autosave_dir: &Path) -> Option<PathBuf> {
    AUTOSAVE_SOURCE_CANDIDATES
        .iter()
        .map(|name| autosave_dir.join(name))
        .find(|p| p.is_file())
}

#[cfg(test)]
fn encode_rgb_png_bytes(rgb: &RgbImage) -> Result<Vec<u8>, String> {
    use image::ImageEncoder;
    let expected = (rgb.width as usize)
        .checked_mul(rgb.height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| "preview image dimensions overflowed".to_string())?;
    if rgb.width == 0 || rgb.height == 0 || rgb.data.len() < expected {
        return Err("preview image buffer is empty or truncated".to_string());
    }
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(std::io::Cursor::new(&mut out))
        .write_image(
            &rgb.data[..expected],
            rgb.width,
            rgb.height,
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|e| format!("failed to encode preview photo PNG: {e}"))?;
    Ok(out)
}

#[cfg(test)]
pub(crate) fn resolve_autosave_source_from_scene_json(scene_json_path: &Path) -> Option<PathBuf> {
    let scene_dir = scene_json_path.parent()?;
    if let Some(found) = find_autosave_source_photo(scene_dir) {
        return Some(found);
    }
    if scene_dir.file_name().and_then(|n| n.to_str()) == Some("hybrid") {
        if let Some(parent) = scene_dir.parent() {
            return find_autosave_source_photo(parent);
        }
    }
    None
}

/// Resolve raw image bytes for legacy MGP1 point-cloud extraction tests.
#[cfg(test)]
pub(crate) fn resolve_point_cloud_source(
    source_photo_path: Option<&Path>,
    scene_json_path: &Path,
    fallback_rgb: Option<&RgbImage>,
) -> Result<ResolvedPointCloudSource, String> {
    if let Some(path) = source_photo_path.filter(|p| p.is_file() && is_supported_image_path(p)) {
        match fs::read(path) {
            Ok(image_bytes) => {
                let filename = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("photo.jpg")
                    .to_string();
                return Ok(ResolvedPointCloudSource {
                    image_bytes,
                    filename,
                    warning: None,
                });
            }
            Err(err) => {
                eprintln!(
                    "[point-cloud] failed to read source photo {}: {err}",
                    path.display()
                );
            }
        }
    }
    if let Some(path) = resolve_autosave_source_from_scene_json(scene_json_path) {
        if let Ok(image_bytes) = fs::read(&path) {
            let filename = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("source.jpg")
                .to_string();
            return Ok(ResolvedPointCloudSource {
                image_bytes,
                filename,
                warning: None,
            });
        }
    }
    if let Some(rgb) = fallback_rgb {
        let image_bytes = encode_rgb_png_bytes(rgb)?;
        let warning =
            "Source photo unavailable; extracted point cloud from preview image.".to_string();
        return Ok(ResolvedPointCloudSource {
            image_bytes,
            filename: "preview.png".to_string(),
            warning: Some(warning),
        });
    }
    Err("No source photo available for point-cloud bookend extraction.".to_string())
}

#[cfg(test)]
fn cache_and_return_normalized(
    cache_dir: &Path,
    hash16: &str,
    max_edge: u32,
    raw: &PointCloudData,
) -> Result<PointCloudData, PointCloudExtractError> {
    let normalized =
        normalize_point_cloud(raw).map_err(|e| PointCloudExtractError::Failed(e.to_string()))?;
    if let Err(err) = write_mgp1_atomic(cache_dir, hash16, max_edge, &normalized) {
        eprintln!("[point-cloud] failed to write MGP1 cache: {err}");
    }
    Ok(normalized)
}

/// Resolve a normalized MGP1 point cloud using `m3`-first disk cache lookup and
/// local Python/CUDA MoGe-3 bridge extraction on cache miss (legacy Globe helper).
#[cfg(test)]
pub(crate) fn resolve_or_extract_point_cloud(
    params: &ResolvePointCloudParams<'_>,
    cancel: &AtomicBool,
) -> Result<PointCloudData, PointCloudExtractError> {
    let max_edge = params
        .max_edge
        .clamp(POINTCLOUD_MIN_EDGE, POINTCLOUD_MAX_EDGE);
    let hash16 = point_cloud_cache_hash(params.image_bytes);
    if let Some(cached) = lookup_cached_mgp1(params.cache_dir, &hash16, max_edge) {
        if let Ok(normalized) = normalize_point_cloud(&cached) {
            return Ok(normalized);
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(PointCloudExtractError::Cancelled);
    }

    let url = params
        .bridge_url
        .map(str::trim)
        .filter(|u| !u.is_empty())
        .ok_or_else(|| {
            PointCloudExtractError::Failed(
                "Point cloud not cached locally and the Python backend is disabled or offline. Start the local Python backend to extract MoGe-3 point clouds.".to_string(),
            )
        })?;
    let client = BridgeClient::new(url).map_err(|e| {
        PointCloudExtractError::Failed(format!("Invalid Python backend URL ({url}): {e}"))
    })?;
    let status = client.check_status().map_err(|e| {
        PointCloudExtractError::Failed(format!(
            "Point cloud not cached locally and the Python backend is unreachable ({e}). Start the local Python backend to extract MoGe-3 point clouds."
        ))
    })?;
    if !status.ready {
        return Err(PointCloudExtractError::Failed(
            "Point cloud not cached locally and the Python backend is not ready yet. Wait for it to finish starting or check backend logs.".to_string(),
        ));
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(PointCloudExtractError::Cancelled);
    }
    match client.extract_moge3_point_cloud(params.image_bytes.to_vec(), params.filename, max_edge) {
        Ok(raw) => cache_and_return_normalized(params.cache_dir, &hash16, max_edge, &raw),
        Err(err) => Err(PointCloudExtractError::Failed(format!(
            "MoGe-3 backend point-cloud extraction failed: {err}"
        ))),
    }
}

fn resolve_point_cloud_preset_for_export(
    data_dir: &Path,
    preset_name: &str,
    supplied: Option<PointCloudPreset>,
) -> PointCloudPreset {
    if let Some(p) = supplied {
        if p.name.eq_ignore_ascii_case(preset_name) {
            return p;
        }
    }
    PointCloudPresetStore::list_all(&point_cloud_presets_dir(data_dir))
        .into_iter()
        .find(|cand| cand.name.eq_ignore_ascii_case(preset_name))
        .unwrap_or_default()
}

fn vertical_fov_deg_from_focal(height: u32, focal_px: f32) -> f32 {
    if height == 0 || !focal_px.is_finite() || focal_px <= 0.0 {
        return 45.0;
    }
    (2.0 * (height as f32 * 0.5 / focal_px).atan())
        .to_degrees()
        .clamp(5.0, 140.0)
}

fn handle_export_point_cloud_mp4(
    gpu: Option<&(wgpu::Device, wgpu::Queue)>,
    paired: &PairedSplatScenes,
    has_slot_b: bool,
    out_path: &Path,
    opts: &PointCloudExportOptions,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let owned_gpu;
    let (device, queue) = match gpu {
        Some((d, q)) => (d, q),
        None => match create_headless_device() {
            Ok(pair) => {
                owned_gpu = pair;
                (&owned_gpu.0, &owned_gpu.1)
            }
            Err(err) => {
                emit(WorkerEvent::TaskFailed {
                    task: ActiveTask::ExportingMp4,
                    error: format!("No wgpu device available: {err}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        },
    };
    let mut renderer = SplatMorphRenderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
    renderer.set_preview_cap(PreviewBudgetCap::Full);
    renderer.upload_pair(device, queue, paired);
    let dims_a = (paired.width_a, paired.height_a);
    let dims_b = has_slot_b.then_some((paired.width_b, paired.height_b));
    let fov_a = vertical_fov_deg_from_focal(paired.height_a, paired.focal_a);
    let fov_b = if has_slot_b {
        vertical_fov_deg_from_focal(paired.height_b, paired.focal_b)
    } else {
        fov_a
    };
    emit_video_result(
        export_point_cloud_mp4(
            device,
            queue,
            &mut renderer,
            dims_a,
            dims_b,
            fov_a,
            fov_b,
            out_path,
            opts,
            &|done, total| {
                emit(WorkerEvent::VideoProgress {
                    done_frames: done,
                    total_frames: total,
                });
            },
            cancel,
        ),
        out_path,
        emit,
    );
}

#[allow(clippy::too_many_arguments)]
fn handle_export_hybrid_mp4(
    gpu: Option<&(wgpu::Device, wgpu::Queue)>,
    data_dir: &Path,
    scene_json_path: &Path,
    snapshot: &HybridRenderSnapshot,
    home_pose: Option<CameraPose>,
    photo_path: Option<&Path>,
    point_cloud_preset: Option<PointCloudPreset>,
    source_photo_path: Option<&Path>,
    out_path: &Path,
    mut opts: splat_video::ExportVideoOptions,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let owned_gpu;
    let (device, queue) = match gpu {
        Some((d, q)) => (d, q),
        None => match create_headless_device() {
            Ok(pair) => {
                owned_gpu = pair;
                (&owned_gpu.0, &owned_gpu.1)
            }
            Err(err) => {
                emit(WorkerEvent::TaskFailed {
                    task: ActiveTask::ExportingMp4,
                    error: format!("No wgpu device available: {err}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        },
    };
    let mut hybrid = HybridRenderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
    if let Err(err) = hybrid.load_scene_json(device, queue, scene_json_path) {
        emit(WorkerEvent::TaskFailed {
            task: ActiveTask::ExportingMp4,
            error: err.to_string(),
            media_feature_pack_missing: false,
        });
        return;
    }
    hybrid.apply_render_snapshot(device, queue, snapshot);
    if snapshot.effects.is_none() {
        opts.camera_motion = hybrid.effects.camera_motion.clone();
    }
    let intro_mode = opts.camera_motion.overlay_transition.effective_intro_mode();
    let outro_mode = opts.camera_motion.overlay_transition.effective_outro_mode();
    let needs_pc_bookend = matches!(
        intro_mode,
        IntroTransitionMode::PointCloud | IntroTransitionMode::PhotoToPointCloud
    ) || outro_mode == OutroTransitionMode::PointCloud;
    let home_pose = if needs_pc_bookend {
        hybrid.home_camera_pose()
    } else {
        home_pose.unwrap_or_else(|| hybrid.home_camera_pose())
    };
    let photo_overlay_needed = matches!(
        intro_mode,
        IntroTransitionMode::Photo | IntroTransitionMode::PhotoToPointCloud
    ) || outro_mode == OutroTransitionMode::Photo;
    let image_source_path = source_photo_path
        .filter(|p| is_supported_image_path(p))
        .or_else(|| photo_path.filter(|p| is_supported_image_path(p)));
    let fallback = opts.overlay_photo.take();
    opts.overlay_photo =
        load_full_res_overlay_photo(image_source_path, fallback, photo_overlay_needed);

    let mut morph_renderer_storage: Option<SplatMorphRenderer> = None;
    let mut pc_preset_storage: Option<PointCloudPreset> = None;
    let continuous_leak = opts
        .camera_motion
        .overlay_transition
        .point_cloud_continuous_leak;

    if needs_pc_bookend {
        let preset_name = opts
            .camera_motion
            .overlay_transition
            .point_cloud_preset
            .clone();
        let preset =
            resolve_point_cloud_preset_for_export(data_dir, &preset_name, point_cloud_preset);
        let autosave_dir = autosave_dir_from_scene_json(scene_json_path);
        let Some(bookend_spv1) = hybrid.resolve_bookend_spv1(autosave_dir.as_deref()) else {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::ExportingMp4,
                error: "No 3DGS splat scene available for Hybrid bookend export.".to_string(),
                media_feature_pack_missing: false,
            });
            return;
        };
        let paired = match PairedSplatScenes::from_native_single(&bookend_spv1, preset.point_budget)
        {
            Ok(p) => p,
            Err(err) => {
                emit(WorkerEvent::TaskFailed {
                    task: ActiveTask::ExportingMp4,
                    error: format!("Failed to prepare 3DGS bookend splats: {err}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        };
        let mut morph_renderer = SplatMorphRenderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
        morph_renderer.set_preview_cap(PreviewBudgetCap::Full);
        morph_renderer.upload_pair(device, queue, &paired);
        morph_renderer_storage = Some(morph_renderer);
        pc_preset_storage = Some(preset);
    }

    let bookend = match (morph_renderer_storage.as_mut(), pc_preset_storage.as_ref()) {
        (Some(renderer), Some(preset)) => Some(HybridPointCloudBookend {
            renderer,
            preset,
            continuous_leak,
        }),
        _ => None,
    };
    emit_video_result(
        export_hybrid_mp4_with_bookends(
            device,
            queue,
            &mut hybrid,
            home_pose,
            out_path,
            &opts,
            bookend,
            &|done, total| {
                emit(WorkerEvent::VideoProgress {
                    done_frames: done,
                    total_frames: total,
                });
            },
            cancel,
        ),
        out_path,
        emit,
    );
}

fn emit_video_result(
    res: Result<(), VideoError>,
    out_path: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    match res {
        Ok(()) => emit(WorkerEvent::ExportFinished {
            kind: ExportKind::Mp4,
            path: out_path.to_path_buf(),
        }),
        Err(VideoError::Cancelled) => emit(WorkerEvent::TaskCancelled(ActiveTask::ExportingMp4)),
        Err(VideoError::MediaFeaturePackMissing(msg)) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::ExportingMp4,
            error: msg,
            media_feature_pack_missing: true,
        }),
        Err(err) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::ExportingMp4,
            error: err.to_string(),
            media_feature_pack_missing: false,
        }),
    }
}

fn poll_bridge_job(
    client: &BridgeClient,
    job_id: &str,
    task: ActiveTask,
    target_phases: &[&str],
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) -> Option<BridgeJob> {
    let mut last_stage: Option<String> = None;
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = client.delete_job(job_id);
            emit(WorkerEvent::TaskCancelled(task));
            return None;
        }
        std::thread::sleep(Duration::from_millis(500));
        if cancel.load(Ordering::Relaxed) {
            let _ = client.delete_job(job_id);
            emit(WorkerEvent::TaskCancelled(task));
            return None;
        }
        let job = match client.poll_job(job_id) {
            Ok(j) => j,
            Err(e) => {
                emit(WorkerEvent::TaskFailed {
                    task,
                    error: e.to_string(),
                    media_feature_pack_missing: false,
                });
                return None;
            }
        };
        if let Some(current) = job
            .workflow
            .as_ref()
            .and_then(|w| w.get("current"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            if last_stage.as_deref() != Some(current) {
                last_stage = Some(current.to_string());
                emit(WorkerEvent::Pipeline(PipelineEvent::StageStarted(
                    current.to_string(),
                )));
            }
        }
        if let Some(p) = job.progress {
            emit(WorkerEvent::Pipeline(PipelineEvent::Progress(
                p.clamp(0.0, 100.0) as u8,
            )));
        }
        if job.phase == "error" || job.phase == "failed" {
            emit(WorkerEvent::TaskFailed {
                task,
                error: job
                    .error
                    .or(job.detail)
                    .unwrap_or_else(|| "CUDA bridge job failed".to_string()),
                media_feature_pack_missing: false,
            });
            return None;
        }
        if target_phases.contains(&job.phase.as_str()) {
            return Some(job);
        }
    }
}

fn apply_scene_json_camera_meta(
    spv: &mut Spv1Scene,
    scene: &serde_json::Map<String, serde_json::Value>,
    fallback_mode: &str,
) {
    let mode = scene
        .get("mode")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_mode);
    apply_spv1_scene_meta(
        spv,
        &Spv1SceneMeta {
            mode,
            width: scene
                .get("width")
                .and_then(|v| v.as_u64())
                .and_then(|v| u32::try_from(v).ok()),
            height: scene
                .get("height")
                .and_then(|v| v.as_u64())
                .and_then(|v| u32::try_from(v).ok()),
            focal: scene
                .get("focal")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32),
            depth: scene
                .get("depth")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32),
            focus_center: json_f32_array3(scene.get("focus_center")),
            orbit_distance: scene
                .get("orbit_distance")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32),
            max_tilt_deg: scene
                .get("max_tilt_deg")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32),
            ewa_filter: scene
                .get("ewa_filter")
                .and_then(|v| v.as_f64())
                .map(|v| v as f32),
            antialiased: scene.get("antialiased").and_then(|v| v.as_bool()),
            is_lifted: scene.get("is_lifted").and_then(|v| v.as_bool()),
            default_camera_mode: scene.get("default_camera_mode").and_then(|v| v.as_str()),
        },
    );
}

fn parse_workflow_seconds(workflow: Option<&serde_json::Value>) -> Vec<StageTiming> {
    let Some(map) = workflow
        .and_then(|w| w.get("seconds"))
        .and_then(|v| v.as_object())
    else {
        return Vec::new();
    };
    map.iter()
        .filter_map(|(stage, val)| {
            let secs = val.as_f64()? as f32;
            (secs.is_finite() && secs >= 0.0).then(|| StageTiming {
                stage: stage.clone(),
                seconds: secs,
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn finish_bridge_scene_job(
    client: &BridgeClient,
    job: BridgeJob,
    cache_dir: &Path,
    source_name: &str,
    is_full_scene: bool,
    data_dir: &Path,
    task: ActiveTask,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let scene_obj = job.scene.as_ref().and_then(|s| s.as_object());
    let spv1 = if let Some(url) = scene_obj
        .and_then(|s| s.get("viewer_url"))
        .and_then(|u| u.as_str())
    {
        let bytes = match client.download_bytes(url) {
            Ok(b) => b,
            Err(e) => {
                emit(WorkerEvent::TaskFailed {
                    task,
                    error: format!("Failed to download scene preview: {e}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        };
        let mut parsed = match splat_core::parse_spv1_bytes(&bytes) {
            Ok(p) => p,
            Err(e) => {
                emit(WorkerEvent::TaskFailed {
                    task,
                    error: format!("Failed to parse SPV1 preview: {e}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        };
        if let Some(scene_map) = scene_obj {
            let fallback_mode = if is_full_scene { "full" } else { "layered" };
            apply_scene_json_camera_meta(&mut parsed, scene_map, fallback_mode);
        }
        Some(parsed)
    } else {
        None
    };

    let (hybrid_scene_json, ai_water_flow_available) = if let Some(url) = scene_obj
        .and_then(|s| s.get("hybrid_scene_url"))
        .and_then(|u| u.as_str())
    {
        let dest = cache_dir.join(&job.id).join("hybrid");
        let scene_path = match client.download_hybrid_bundle(url, &dest) {
            Ok(p) => p,
            Err(e) => {
                emit(WorkerEvent::TaskFailed {
                    task,
                    error: format!("Failed to download hybrid bundle: {e}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        };
        let ai_flow = client
            .get_effects(&job.id)
            .ok()
            .map(|env| env.ai_water_flow_available);
        (Some(scene_path), ai_flow)
    } else {
        (None, None)
    };

    let stage_timings = parse_workflow_seconds(job.workflow.as_ref());
    emit(WorkerEvent::BridgeJobFinished {
        job_id: job.id,
        spv1,
        hybrid_scene_json,
        source_name: source_name.to_string(),
        stage_timings,
        ai_water_flow_available,
        is_full_scene,
    });
    handle_refresh_autosaves(data_dir, Some(client.base_url()), emit);
}

fn handle_bridge_full_job(
    url: &str,
    photo_path: &Path,
    opts: &BridgeJobOptions,
    cache_dir: &Path,
    data_dir: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let client = match BridgeClient::new(url) {
        Ok(c) => c,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::BridgeJob,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let created = match client.create_job(photo_path, opts) {
        Ok(j) => j,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::BridgeJob,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    if let Some(job) = poll_bridge_job(
        &client,
        &created.id,
        ActiveTask::BridgeJob,
        &["ready"],
        emit,
        cancel,
    ) {
        finish_bridge_scene_job(
            &client,
            job,
            cache_dir,
            &opts.filename,
            true,
            data_dir,
            ActiveTask::BridgeJob,
            emit,
        );
    }
}

fn handle_bridge_layered_job(
    url: &str,
    photo_path: &Path,
    filename: &str,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let started = Instant::now();
    let client = match BridgeClient::new(url) {
        Ok(c) => c,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::Segmenting,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let opts = BridgeJobOptions {
        mode: "layered".to_string(),
        filename: filename.to_string(),
        ..Default::default()
    };
    let created = match client.create_job(photo_path, &opts) {
        Ok(j) => j,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::Segmenting,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let Some(job) = poll_bridge_job(
        &client,
        &created.id,
        ActiveTask::Segmenting,
        &["awaiting_mask"],
        emit,
        cancel,
    ) else {
        return;
    };
    let mask_png = match client.fetch_job_mask(&job.id) {
        Ok(bytes) => bytes,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::Segmenting,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let mask = match decode_gray_png(&mask_png) {
        Ok(m) => m,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::Segmenting,
                error: e,
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let (source_rgb, focal) = match read_image(photo_path) {
        Ok(pair) => pair,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::Segmenting,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let no_subject_detected = job
        .mask_meta
        .as_ref()
        .and_then(|m| m.get("no_subject_detected"))
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| splat_core::is_no_subject(&mask));
    emit(WorkerEvent::BridgeLayeredSegmentFinished {
        job_id: job.id,
        photo_path: photo_path.to_path_buf(),
        source_rgb,
        focal,
        mask,
        no_subject_detected,
        elapsed_s: started.elapsed().as_secs_f32(),
    });
}

fn handle_bridge_refine_birefnet(
    url: &str,
    job_id: &str,
    mask_png: Vec<u8>,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let res = BridgeClient::new(url)
        .and_then(|c| c.refine_birefnet(job_id, Some(mask_png)))
        .and_then(|png| decode_gray_png(&png).map_err(BridgeError::InvalidResponse));
    match res {
        Ok(mask) => emit(WorkerEvent::BiRefNetRefineFinished(mask)),
        Err(e) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::RefiningEdges,
            error: e.to_string(),
            media_feature_pack_missing: false,
        }),
    }
}

fn handle_bridge_export_focus_png(
    url: &str,
    job_id: &str,
    mask_png: Vec<u8>,
    settings: DefocusSettings,
    out_path: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let bytes = match BridgeClient::new(url).and_then(|c| {
        c.focus_image(
            job_id,
            Some(mask_png),
            settings.strength,
            settings.edge_grow,
            settings.edge_feather,
        )
    }) {
        Ok(b) => b,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::ExportingFocusPng,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    match write_bytes_atomic(&bytes, out_path) {
        Ok(()) => emit(WorkerEvent::ExportFinished {
            kind: ExportKind::FocusPng,
            path: out_path.to_path_buf(),
        }),
        Err(error) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::ExportingFocusPng,
            error,
            media_feature_pack_missing: false,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_bridge_reconstruct_layered(
    url: &str,
    job_id: &str,
    mask_png: Vec<u8>,
    settings: &MaskSettings,
    cache_dir: &Path,
    source_name: &str,
    data_dir: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let client = match BridgeClient::new(url) {
        Ok(c) => c,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::Reconstructing,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    if let Err(e) = client.reconstruct_job_layered(
        job_id,
        Some(mask_png),
        settings.edge_grow,
        settings.edge_feather,
        settings.inpaint_bg,
    ) {
        emit(WorkerEvent::TaskFailed {
            task: ActiveTask::Reconstructing,
            error: e.to_string(),
            media_feature_pack_missing: false,
        });
        return;
    }
    if let Some(job) = poll_bridge_job(
        &client,
        job_id,
        ActiveTask::Reconstructing,
        &["ready"],
        emit,
        cancel,
    ) {
        finish_bridge_scene_job(
            &client,
            job,
            cache_dir,
            source_name,
            false,
            data_dir,
            ActiveTask::Reconstructing,
            emit,
        );
    }
}

fn handle_bridge_switch_job_to_full(
    url: &str,
    job_id: &str,
    opts: &BridgeJobOptions,
    cache_dir: &Path,
    data_dir: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let client = match BridgeClient::new(url) {
        Ok(c) => c,
        Err(e) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::BridgeJob,
                error: e.to_string(),
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    if let Err(e) = client.reconstruct_job_full(job_id, opts) {
        emit(WorkerEvent::TaskFailed {
            task: ActiveTask::BridgeJob,
            error: e.to_string(),
            media_feature_pack_missing: false,
        });
        return;
    }
    if let Some(job) = poll_bridge_job(
        &client,
        job_id,
        ActiveTask::BridgeJob,
        &["ready"],
        emit,
        cancel,
    ) {
        finish_bridge_scene_job(
            &client,
            job,
            cache_dir,
            &opts.filename,
            true,
            data_dir,
            ActiveTask::BridgeJob,
            emit,
        );
    }
}

fn ensure_bridge_scene_ref(
    client: &BridgeClient,
    scene_ref: Option<&str>,
    local_import_dir: Option<&Path>,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) -> Result<String, BridgeError> {
    if let Some(sref) = scene_ref.filter(|s| !s.is_empty()) {
        return Ok(sref.to_string());
    }
    if let Some(dir) = local_import_dir {
        let files = collect_local_autosave_files(dir)?;
        let folder_name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("autosave");
        let descriptor = client.import_autosave_folder(folder_name, &files)?;
        let id = descriptor
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                BridgeError::InvalidResponse("autosave import response missing 'id'".to_string())
            })?
            .to_string();
        emit(WorkerEvent::BridgeSceneRefBound(id.clone()));
        return Ok(id);
    }
    Err(BridgeError::InvalidResponse(
        "no bridge scene_ref or local autosave directory available".to_string(),
    ))
}

fn sync_remote_hybrid_cache(
    client: &BridgeClient,
    scene_ref: &str,
    local_hybrid_dir: &Path,
) -> Result<(), BridgeError> {
    let url = hybrid_scene_json_url_for_ref(scene_ref)?;
    client.download_hybrid_bundle(&url, local_hybrid_dir)?;
    Ok(())
}

fn parse_optional_effects(value: &serde_json::Value) -> Option<SceneEffects> {
    let raw = value.get("effects")?.clone();
    match serde_json::from_value::<SceneEffects>(raw) {
        Ok(fx) => Some(fx),
        Err(e) => {
            eprintln!("[bridge] failed to parse returned effects JSON: {e}");
            None
        }
    }
}

fn handle_bridge_upload_flow_map(
    url: &str,
    scene_ref: Option<String>,
    local_import_dir: Option<PathBuf>,
    png_bytes: Vec<u8>,
    save_effects: Option<SceneEffects>,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let res = (|| -> Result<Option<SceneEffects>, BridgeError> {
        let client = BridgeClient::new(url)?;
        let sref = ensure_bridge_scene_ref(
            &client,
            scene_ref.as_deref(),
            local_import_dir.as_deref(),
            emit,
        )?;
        client.upload_flow_map_png(&sref, &png_bytes)?;
        if let Some(fx) = save_effects {
            return Ok(Some(client.save_effects(&sref, &fx)?));
        }
        Ok(None)
    })();
    match res {
        Ok(Some(effects)) => emit(WorkerEvent::BridgeEffectsUpdated {
            effects,
            done_busy: false,
        }),
        Ok(None) => {}
        Err(e) => emit(WorkerEvent::ConfigSaveFailed(e.to_string())),
    }
}

fn handle_bridge_auto_lights(
    url: &str,
    scene_ref: Option<String>,
    local_import_dir: Option<PathBuf>,
    local_hybrid_dir: Option<PathBuf>,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let res = (|| -> Result<SceneEffects, String> {
        let client = BridgeClient::new(url).map_err(|e| e.to_string())?;
        let sref = ensure_bridge_scene_ref(
            &client,
            scene_ref.as_deref(),
            local_import_dir.as_deref(),
            emit,
        )
        .map_err(|e| e.to_string())?;
        let fx = client.auto_lights(&sref).map_err(|e| e.to_string())?;
        if let Some(dir) = local_hybrid_dir {
            let bytes = serde_json::to_vec_pretty(&fx)
                .map_err(|e| format!("Failed to serialize effects.json: {e}"))?;
            write_bytes_atomic(&bytes, &dir.join("effects.json"))?;
        }
        Ok(fx)
    })();
    match res {
        Ok(effects) => emit(WorkerEvent::BridgeEffectsUpdated {
            effects,
            done_busy: true,
        }),
        Err(error) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::BridgeJob,
            error,
            media_feature_pack_missing: false,
        }),
    }
}

fn handle_bridge_hybrid_mutation(
    url: &str,
    scene_ref: Option<String>,
    local_import_dir: Option<PathBuf>,
    local_hybrid_dir: Option<PathBuf>,
    op: impl FnOnce(&BridgeClient, &str) -> Result<Option<SceneEffects>, BridgeError>,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let res = (|| -> Result<(), BridgeError> {
        let client = BridgeClient::new(url)?;
        let sref = ensure_bridge_scene_ref(
            &client,
            scene_ref.as_deref(),
            local_import_dir.as_deref(),
            emit,
        )?;
        if let Some(effects) = op(&client, &sref)? {
            emit(WorkerEvent::BridgeEffectsUpdated {
                effects,
                done_busy: false,
            });
        }
        if let Some(dir) = local_hybrid_dir.as_deref() {
            sync_remote_hybrid_cache(&client, &sref, dir)?;
        }
        Ok(())
    })();
    match res {
        Ok(()) => emit(WorkerEvent::BridgeHybridReloadNeeded { done_busy: true }),
        Err(e) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::BridgeJob,
            error: e.to_string(),
            media_feature_pack_missing: false,
        }),
    }
}

fn handle_bridge_sam_points(
    url: &str,
    job_id: &str,
    points: &[(f32, f32, i32)],
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let res = BridgeClient::new(url)
        .and_then(|c| c.predict_sam_points(job_id, points))
        .and_then(|png| decode_gray_png(&png).map_err(splat_bridge::BridgeError::InvalidResponse));
    match res {
        Ok(mask) => emit(WorkerEvent::SamMaskReady(mask)),
        Err(e) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::BridgeJob,
            error: e.to_string(),
            media_feature_pack_missing: false,
        }),
    }
}

fn handle_bridge_sam_text(
    url: &str,
    job_id: &str,
    prompt: &str,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let res = BridgeClient::new(url).and_then(|c| c.predict_sam_text(job_id, prompt));
    match res {
        Ok(data) => {
            let first_idx = data.instances.first().map(|inst| inst.index);
            emit(WorkerEvent::SamTextResults(data.instances));
            if let Some(index) = first_idx {
                handle_bridge_sam_instance(url, job_id, index, emit);
            }
        }
        Err(e) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::BridgeJob,
            error: e.to_string(),
            media_feature_pack_missing: false,
        }),
    }
}

fn handle_bridge_sam_instance(
    url: &str,
    job_id: &str,
    index: usize,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let res = BridgeClient::new(url)
        .and_then(|c| c.fetch_sam_instance_mask(job_id, index))
        .and_then(|png| decode_gray_png(&png).map_err(splat_bridge::BridgeError::InvalidResponse));
    match res {
        Ok(mask) => emit(WorkerEvent::SamInstanceMaskReady { index, mask }),
        Err(e) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::BridgeJob,
            error: e.to_string(),
            media_feature_pack_missing: false,
        }),
    }
}

fn decode_gray_png(bytes: &[u8]) -> Result<GrayImage, String> {
    let (rgb, _) = read_image_bytes(bytes).map_err(|e| e.to_string())?;
    let mut data = Vec::with_capacity((rgb.width * rgb.height) as usize);
    for px in rgb.data.as_chunks::<3>().0 {
        data.push(px[0]);
    }
    Ok(GrayImage {
        width: rgb.width,
        height: rgb.height,
        data,
    })
}

fn temp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

struct TempGuard(Option<PathBuf>);

impl TempGuard {
    fn new(path: PathBuf) -> Self {
        Self(Some(path))
    }

    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = fs::remove_file(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_load_preview_emits_preview_failed_on_error() {
        let missing = std::env::temp_dir().join("splat_app_missing_preview_file_xyz.png");
        let events = Mutex::new(Vec::new());
        handle_load_preview(&missing, &|ev| events.lock().unwrap().push(ev));
        let evs = events.into_inner().unwrap();
        assert_eq!(evs.len(), 1);
        assert!(matches!(&evs[0], WorkerEvent::PreviewFailed(msg) if !msg.is_empty()));
    }

    #[test]
    fn shutdown_with_timeout_detaches_blocked_worker_without_freezing() {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let gate_worker = Arc::clone(&gate);
        let mut handle = WorkerHandle::spawn_with_loop_test(move |_cmd_rx, _event_tx| {
            let (lock, cvar) = &*gate_worker;
            let mut release = lock.lock().unwrap();
            while !*release {
                release = cvar.wait(release).unwrap();
            }
        });
        let joined = handle.shutdown_with_timeout(Duration::from_millis(50));
        assert!(!joined);
        let (lock, cvar) = &*gate;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
    }

    #[test]
    fn idle_worker_shutdown_joins_cleanly() {
        let mut handle = WorkerHandle::spawn(None, None);
        assert!(handle.shutdown_with_timeout(Duration::from_secs(1)));
    }

    fn dummy_spv1(sh_degree: u8, ewa_filter: f32) -> Spv1Scene {
        let mut spv =
            convert_splat_bytes_to_spv1(&make_one_splat_bytes(), 640, 480, 500.0).unwrap();
        spv.sh_degree = sh_degree;
        spv.ewa_filter = ewa_filter;
        spv.is_lifted = false;
        spv.focus_center = Some([1.0, 2.0, 3.0]);
        spv.orbit_distance = Some(5.0);
        spv.max_tilt_deg = Some(15.0);
        spv
    }

    fn dummy_loaded(mode: &str) -> LoadedAutosave {
        LoadedAutosave {
            folder: "test".to_string(),
            dir: PathBuf::from("test"),
            name: "test".to_string(),
            mode: mode.to_string(),
            saved_at: None,
            source_path: None,
            mask_path: None,
            spv1_path: None,
            splat_path: None,
            ply_path: None,
            hybrid_scene_json: None,
            width: None,
            height: None,
            focal: None,
            depth: None,
            focus_center: None,
            orbit_distance: None,
            max_tilt_deg: None,
            ewa_filter: None,
            antialiased: None,
            is_lifted: None,
            default_camera_mode: None,
        }
    }

    #[test]
    fn apply_loaded_autosave_metadata_derives_legacy_is_lifted() {
        let mut spv = dummy_spv1(3, 0.3);
        apply_loaded_autosave_metadata(&mut spv, &dummy_loaded("layered"));
        assert!(
            spv.is_lifted,
            "legacy layered autosave must derive is_lifted=true"
        );

        let mut spv_explicit_false = dummy_spv1(0, 0.1);
        let mut loaded_false = dummy_loaded("layered");
        loaded_false.is_lifted = Some(false);
        apply_loaded_autosave_metadata(&mut spv_explicit_false, &loaded_false);
        assert!(!spv_explicit_false.is_lifted);

        let mut spv_full_sh0 = dummy_spv1(0, 0.3);
        let mut loaded_full_sh0 = dummy_loaded("full");
        loaded_full_sh0.ewa_filter = Some(0.15);
        apply_loaded_autosave_metadata(&mut spv_full_sh0, &loaded_full_sh0);
        assert!(
            spv_full_sh0.is_lifted,
            "legacy full SH0 with loaded ewa_filter<=0.2 must derive is_lifted=true"
        );

        let mut spv_full_sh3 = dummy_spv1(3, 0.1);
        apply_loaded_autosave_metadata(&mut spv_full_sh3, &dummy_loaded("full"));
        assert!(
            !spv_full_sh3.is_lifted,
            "full SH3 must stay is_lifted=false"
        );

        let mut spv_full_sh0_wide = dummy_spv1(0, 0.3);
        apply_loaded_autosave_metadata(&mut spv_full_sh0_wide, &dummy_loaded("full"));
        assert!(
            !spv_full_sh0_wide.is_lifted,
            "full SH0 with ewa_filter > 0.2 must stay is_lifted=false"
        );
    }

    #[test]
    fn apply_loaded_autosave_metadata_honors_default_camera_mode() {
        let mut spv = dummy_spv1(0, 0.1);
        let mut free = dummy_loaded("full");
        free.width = Some(800);
        free.height = Some(600);
        free.focal = Some(500.0);
        free.default_camera_mode = Some("free".to_string());
        apply_loaded_autosave_metadata(&mut spv, &free);
        assert!(spv.default_free_camera);

        let mut framed = dummy_loaded("full");
        framed.default_camera_mode = Some("framed".to_string());
        apply_loaded_autosave_metadata(&mut spv, &framed);
        assert!(!spv.default_free_camera);
    }

    #[test]
    fn apply_loaded_autosave_metadata_enforces_finite_and_range_guards() {
        let mut spv = dummy_spv1(0, 0.25);
        let mut bad = dummy_loaded("full");
        bad.focus_center = Some([f32::NAN, 0.0, 1.0]);
        bad.orbit_distance = Some(0.05);
        bad.max_tilt_deg = Some(0.0);
        bad.ewa_filter = Some(-0.1);
        apply_loaded_autosave_metadata(&mut spv, &bad);
        assert_eq!(spv.focus_center, Some([1.0, 2.0, 3.0]));
        assert_eq!(spv.orbit_distance, Some(5.0));
        assert_eq!(spv.max_tilt_deg, Some(15.0));
        assert!((spv.ewa_filter - 0.25).abs() < 1e-6);

        bad.orbit_distance = Some(f32::NAN);
        bad.max_tilt_deg = Some(f32::NAN);
        bad.ewa_filter = Some(f32::NAN);
        apply_loaded_autosave_metadata(&mut spv, &bad);
        assert_eq!(spv.orbit_distance, Some(5.0));
        assert_eq!(spv.max_tilt_deg, Some(15.0));
        assert!((spv.ewa_filter - 0.25).abs() < 1e-6);
    }

    #[test]
    fn load_full_res_overlay_photo_respects_enabled_full_res_and_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "splat_app_overlay_photo_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let photo_path = dir.join("full.png");
        let full_img = image::RgbImage::from_pixel(16, 12, image::Rgb([200, 100, 50]));
        full_img.save(&photo_path).unwrap();

        let fallback = RgbImage {
            width: 4,
            height: 3,
            data: vec![10u8; 4 * 3 * 3],
        };

        assert!(
            load_full_res_overlay_photo(Some(&photo_path), Some(fallback.clone()), false).is_none()
        );

        let loaded = load_full_res_overlay_photo(Some(&photo_path), Some(fallback.clone()), true)
            .expect("should decode full-res photo");
        assert_eq!((loaded.width, loaded.height), (16, 12));
        assert_eq!(&loaded.data[0..3], &[200, 100, 50]);

        let fb = load_full_res_overlay_photo(None, Some(fallback.clone()), true)
            .expect("should use fallback when path is None");
        assert_eq!(fb, fallback);

        let missing = dir.join("missing.png");
        let fb_missing = load_full_res_overlay_photo(Some(&missing), Some(fallback.clone()), true)
            .expect("should use fallback when file cannot be read");
        assert_eq!(fb_missing, fallback);

        let _ = fs::remove_dir_all(&dir);
    }

    #[derive(Debug, Clone)]
    struct MockHttpReq {
        method: String,
        target: String,
        body: Vec<u8>,
    }

    fn read_mock_req(stream: &mut std::net::TcpStream) -> Option<MockHttpReq> {
        use std::io::Read;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut raw = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut chunk).ok()?;
            if n == 0 {
                return None;
            }
            raw.extend_from_slice(&chunk[..n]);
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos;
            }
        };
        let header_text = String::from_utf8_lossy(&raw[..header_end]).to_string();
        let mut lines = header_text.lines();
        let mut parts = lines.next()?.split_whitespace();
        let method = parts.next()?.to_string();
        let target = parts.next()?.to_string();
        let mut content_length = 0usize;
        let mut is_chunked = false;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                if key == "content-length" {
                    content_length = val.parse().unwrap_or(0);
                } else if key == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked")
                {
                    is_chunked = true;
                }
            }
        }
        let mut body = raw[header_end + 4..].to_vec();
        if is_chunked {
            while !body.ends_with(b"0\r\n\r\n") {
                let n = stream.read(&mut chunk).ok()?;
                if n == 0 {
                    break;
                }
                body.extend_from_slice(&chunk[..n]);
            }
        } else {
            while body.len() < content_length {
                let n = stream.read(&mut chunk).ok()?;
                if n == 0 {
                    break;
                }
                body.extend_from_slice(&chunk[..n]);
            }
            body.truncate(content_length);
        }
        Some(MockHttpReq {
            method,
            target,
            body,
        })
    }

    fn spawn_mock_bridge(
        max_reqs: usize,
        handler: impl Fn(usize, &MockHttpReq) -> (&'static str, &'static str, Vec<u8>) + Send + 'static,
    ) -> (String, Arc<Mutex<Vec<MockHttpReq>>>, JoinHandle<()>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_bg = Arc::clone(&captured);
        let handle = std::thread::spawn(move || {
            for idx in 0..max_reqs {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let Some(req) = read_mock_req(&mut stream) else {
                    break;
                };
                let (status, ct, body) = handler(idx, &req);
                captured_bg.lock().unwrap().push(req);
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body);
            }
        });
        (format!("http://{addr}"), captured, handle)
    }

    fn encode_test_png_rgb(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
        use image::ImageEncoder;
        let mut data = Vec::with_capacity((width * height * 3) as usize);
        for _ in 0..(width * height) {
            data.extend_from_slice(&rgb);
        }
        let mut out = Vec::new();
        image::codecs::png::PngEncoder::new(std::io::Cursor::new(&mut out))
            .write_image(&data, width, height, image::ExtendedColorType::Rgb8)
            .unwrap();
        out
    }

    fn encode_test_png_gray(width: u32, height: u32, val: u8) -> Vec<u8> {
        use image::ImageEncoder;
        let data = vec![val; (width * height) as usize];
        let mut out = Vec::new();
        image::codecs::png::PngEncoder::new(std::io::Cursor::new(&mut out))
            .write_image(&data, width, height, image::ExtendedColorType::L8)
            .unwrap();
        out
    }

    #[test]
    fn poll_bridge_job_fails_on_error_and_failed_and_deletes_on_cancel() {
        for (phase, msg) in [("error", "boom err"), ("failed", "boom fail")] {
            let body = serde_json::json!({
                "id": "j1",
                "phase": phase,
                "error": msg,
                "workflow": { "current": "predict_bg" },
                "progress": 42.0,
            })
            .to_string()
            .into_bytes();
            let (base, _reqs, srv) = spawn_mock_bridge(1, move |_i, req| {
                assert_eq!(req.target, "/api/jobs/j1");
                ("200 OK", "application/json", body.clone())
            });
            let client = BridgeClient::new(&base).unwrap();
            let events = Mutex::new(Vec::new());
            let cancel = AtomicBool::new(false);
            let res = poll_bridge_job(
                &client,
                "j1",
                ActiveTask::BridgeJob,
                &["ready"],
                &|ev| events.lock().unwrap().push(ev),
                &cancel,
            );
            srv.join().unwrap();
            assert!(res.is_none());
            let evs = events.into_inner().unwrap();
            assert!(evs.iter().any(|e| matches!(
                e,
                WorkerEvent::TaskFailed {
                    task: ActiveTask::BridgeJob,
                    error,
                    media_feature_pack_missing: false,
                } if error == msg
            )));
        }

        let (base_c, reqs_c, srv_c) = spawn_mock_bridge(1, |_i, _req| {
            (
                "200 OK",
                "application/json",
                br#"{"deleted":true}"#.to_vec(),
            )
        });
        let client_c = BridgeClient::new(&base_c).unwrap();
        let events_c = Mutex::new(Vec::new());
        let cancel_c = AtomicBool::new(true);
        let res_c = poll_bridge_job(
            &client_c,
            "j_cancel",
            ActiveTask::Segmenting,
            &["awaiting_mask"],
            &|ev| events_c.lock().unwrap().push(ev),
            &cancel_c,
        );
        srv_c.join().unwrap();
        assert!(res_c.is_none());
        let reqs = reqs_c.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].method, "DELETE");
        assert_eq!(reqs[0].target, "/api/jobs/j_cancel");
        assert!(events_c
            .into_inner()
            .unwrap()
            .iter()
            .any(|e| matches!(e, WorkerEvent::TaskCancelled(ActiveTask::Segmenting))));
    }

    #[test]
    fn handle_bridge_layered_job_polls_awaiting_mask_and_emits_segment_finished() {
        let dir =
            std::env::temp_dir().join(format!("splat_app_bridge_layered_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let photo_path = dir.join("subject.png");
        fs::write(&photo_path, encode_test_png_rgb(8, 6, [120, 80, 40])).unwrap();
        let mask_png = encode_test_png_gray(8, 6, 255);
        let mask_resp = mask_png.clone();

        let poll_count = Arc::new(Mutex::new(0usize));
        let poll_count_bg = Arc::clone(&poll_count);
        let (base, reqs, srv) = spawn_mock_bridge(4, move |_i, req| {
            if req.method == "POST" && req.target.starts_with("/api/jobs?mode=layered") {
                (
                    "202 OK",
                    "application/json",
                    br#"{"id":"lay1","phase":"queued"}"#.to_vec(),
                )
            } else if req.target == "/api/jobs/lay1" {
                let mut n = poll_count_bg.lock().unwrap();
                *n += 1;
                if *n == 1 {
                    (
                        "200 OK",
                        "application/json",
                        br#"{"id":"lay1","phase":"segmenting","progress":35.0,"workflow":{"current":"segment"}}"#.to_vec(),
                    )
                } else {
                    (
                        "200 OK",
                        "application/json",
                        br#"{"id":"lay1","phase":"awaiting_mask","progress":100.0,"mask_url":"/api/jobs/lay1/mask","mask_meta":{"no_subject_detected":false}}"#.to_vec(),
                    )
                }
            } else if req.target == "/api/jobs/lay1/mask" {
                ("200 OK", "image/png", mask_resp.clone())
            } else {
                ("404 Not Found", "application/json", br#"{}"#.to_vec())
            }
        });

        let events = Mutex::new(Vec::new());
        let cancel = AtomicBool::new(false);
        handle_bridge_layered_job(
            &base,
            &photo_path,
            "subject.png",
            &|ev| events.lock().unwrap().push(ev),
            &cancel,
        );
        srv.join().unwrap();

        let reqs_locked = reqs.lock().unwrap();
        assert_eq!(reqs_locked.len(), 4);
        assert!(reqs_locked[0].target.starts_with("/api/jobs?mode=layered"));
        assert_eq!(reqs_locked[3].target, "/api/jobs/lay1/mask");

        let evs = events.into_inner().unwrap();
        assert!(evs.iter().any(|e| matches!(
            e,
            WorkerEvent::BridgeLayeredSegmentFinished {
                job_id,
                photo_path: pp,
                source_rgb,
                focal,
                mask,
                no_subject_detected: false,
                elapsed_s,
            } if job_id == "lay1"
                && pp == &photo_path
                && (source_rgb.width, source_rgb.height) == (8, 6)
                && focal.is_finite()
                && *focal > 0.0
                && (mask.width, mask.height) == (8, 6)
                && mask.data.iter().all(|&v| v == 255)
                && *elapsed_s >= 0.0
        )));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bridge_extract_props_emits_effects_and_syncs_cache_before_reload() {
        let dir =
            std::env::temp_dir().join(format!("splat_app_extract_sync_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let initial_scene = br#"{"street_ply":"street.ply","objects":[]}"#;
        fs::write(dir.join("scene.json"), initial_scene).unwrap();
        let updated_scene =
            br#"{"street_ply":"street.ply","objects":[{"id":"prop_1","label":"lantern"}]}"#
                .to_vec();
        let updated_scene_resp = updated_scene.clone();

        let (base, reqs, srv) = spawn_mock_bridge(4, move |_i, req| match req.target.as_str() {
            "/api/scenes/job42/effects/extract-props" => (
                "200 OK",
                "application/json",
                br#"{"count":1,"effects":{"schema_version":1,"loop_duration_s":7.5,"lights":[]}}"#
                    .to_vec(),
            ),
            "/api/jobs/job42/hybrid/scene.json" => {
                ("200 OK", "application/json", updated_scene_resp.clone())
            }
            "/api/jobs/job42/hybrid/street.ply" => {
                ("200 OK", "application/octet-stream", b"PLYDATA".to_vec())
            }
            _ => ("404 Not Found", "application/json", br#"{}"#.to_vec()),
        });

        let log = Mutex::new(Vec::new());
        let dir_emit = dir.clone();
        let req = splat_bridge::ExtractPropsRequest {
            prompts: vec!["lantern".to_string()],
            mode: "unique".to_string(),
            heroes: 1,
            max_per_prompt: 4,
            cutout_inpaint: false,
        };
        handle_bridge_hybrid_mutation(
            &base,
            Some("job42".to_string()),
            None,
            Some(dir.clone()),
            |client, sref| {
                let v = client.extract_props(sref, &req)?;
                Ok(v.get("effects")
                    .cloned()
                    .and_then(|fx| serde_json::from_value(fx).ok()))
            },
            &|ev| {
                let mut entries = log.lock().unwrap();
                match &ev {
                    WorkerEvent::BridgeEffectsUpdated { effects, done_busy } => {
                        assert!(!done_busy);
                        assert!((effects.loop_duration_s - 7.5).abs() < 1e-5);
                        entries.push("effects".to_string());
                    }
                    WorkerEvent::BridgeHybridReloadNeeded { done_busy } => {
                        assert!(*done_busy);
                        let on_disk = fs::read(dir_emit.join("scene.json")).unwrap();
                        assert_eq!(
                            on_disk, updated_scene,
                            "remote scene.json must be downloaded before BridgeHybridReloadNeeded"
                        );
                        entries.push("reload".to_string());
                    }
                    other => entries.push(format!("other:{other:?}")),
                }
            },
        );
        srv.join().unwrap();

        assert_eq!(*log.lock().unwrap(), vec!["effects", "reload"]);
        assert!(reqs
            .lock()
            .unwrap()
            .iter()
            .any(|r| r.target == "/api/jobs/job42/hybrid/scene.json"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bridge_auto_import_emits_scene_ref_bound_before_rpc() {
        let dir =
            std::env::temp_dir().join(format!("splat_app_auto_import_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("metadata.json"), br#"{"mode":"full"}"#).unwrap();

        let (base, reqs, srv) = spawn_mock_bridge(2, |_i, req| {
            if req.target.starts_with("/api/autosaves/import") {
                (
                    "200 OK",
                    "application/json",
                    br#"{"id":"imp99","mode":"full"}"#.to_vec(),
                )
            } else if req.target == "/api/scenes/imp99/effects/auto-lights" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"schema_version":1,"loop_duration_s":5.0,"lights":[]}"#.to_vec(),
                )
            } else {
                ("404 Not Found", "application/json", br#"{}"#.to_vec())
            }
        });

        let order = Mutex::new(Vec::new());
        handle_bridge_auto_lights(&base, None, Some(dir.clone()), None, &|ev| {
            let mut entries = order.lock().unwrap();
            match ev {
                WorkerEvent::BridgeSceneRefBound(id) => {
                    assert_eq!(id, "imp99");
                    entries.push("bound".to_string());
                }
                WorkerEvent::BridgeEffectsUpdated { effects, done_busy } => {
                    assert!(done_busy);
                    assert!((effects.loop_duration_s - 5.0).abs() < 1e-5);
                    entries.push("effects".to_string());
                }
                other => entries.push(format!("other:{other:?}")),
            }
        });
        srv.join().unwrap();

        assert_eq!(*order.lock().unwrap(), vec!["bound", "effects"]);
        let reqs_locked = reqs.lock().unwrap();
        assert!(reqs_locked[0].target.starts_with("/api/autosaves/import"));
        let import_body = String::from_utf8_lossy(&reqs_locked[0].body);
        assert!(import_body.contains("metadata.json"));
        assert_eq!(
            reqs_locked[1].target,
            "/api/scenes/imp99/effects/auto-lights"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn finish_bridge_scene_job_propagates_viewer_and_hybrid_download_errors() {
        let dir =
            std::env::temp_dir().join(format!("splat_app_bridge_dl_err_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. viewer_url 500 error propagates as TaskFailed (no .ok() swallowing).
        let (base_v, _reqs_v, srv_v) = spawn_mock_bridge(1, |_i, _req| {
            (
                "500 Internal Server Error",
                "application/json",
                br#"{"detail":"viewer missing"}"#.to_vec(),
            )
        });
        let client_v = BridgeClient::new(&base_v).unwrap();
        let job_v = BridgeJob {
            id: "j_v_err".to_string(),
            phase: "ready".to_string(),
            scene: Some(serde_json::json!({
                "viewer_url": "/api/jobs/j_v_err/scene.spv1",
            })),
            ..Default::default()
        };
        let evs_v = Mutex::new(Vec::new());
        finish_bridge_scene_job(
            &client_v,
            job_v,
            &dir,
            "photo.png",
            true,
            &dir,
            ActiveTask::BridgeJob,
            &|ev| evs_v.lock().unwrap().push(ev),
        );
        srv_v.join().unwrap();
        let out_v = evs_v.into_inner().unwrap();
        assert!(out_v.iter().any(|e| matches!(
            e,
            WorkerEvent::TaskFailed {
                task: ActiveTask::BridgeJob,
                error,
                media_feature_pack_missing: false,
            } if error.contains("preview") && error.contains("500")
        )));
        assert!(!out_v
            .iter()
            .any(|e| matches!(e, WorkerEvent::BridgeJobFinished { .. })));

        // 2. hybrid_scene_url 500 error propagates as TaskFailed (no .ok() swallowing).
        let (base_h, _reqs_h, srv_h) = spawn_mock_bridge(1, |_i, _req| {
            (
                "500 Internal Server Error",
                "application/json",
                br#"{"detail":"hybrid boom"}"#.to_vec(),
            )
        });
        let client_h = BridgeClient::new(&base_h).unwrap();
        let job_h = BridgeJob {
            id: "j_h_err".to_string(),
            phase: "ready".to_string(),
            scene: Some(serde_json::json!({
                "hybrid_scene_url": "/api/jobs/j_h_err/hybrid/scene.json",
            })),
            ..Default::default()
        };
        let evs_h = Mutex::new(Vec::new());
        finish_bridge_scene_job(
            &client_h,
            job_h,
            &dir,
            "photo.png",
            false,
            &dir,
            ActiveTask::Reconstructing,
            &|ev| evs_h.lock().unwrap().push(ev),
        );
        srv_h.join().unwrap();
        let out_h = evs_h.into_inner().unwrap();
        assert!(out_h.iter().any(|e| matches!(
            e,
            WorkerEvent::TaskFailed {
                task: ActiveTask::Reconstructing,
                error,
                media_feature_pack_missing: false,
            } if error.contains("hybrid") && error.contains("500")
        )));
        assert!(!out_h
            .iter()
            .any(|e| matches!(e, WorkerEvent::BridgeJobFinished { .. })));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn apply_scene_json_camera_meta_derives_legacy_is_lifted() {
        let mut spv_layered = dummy_spv1(3, 0.3);
        let scene_layered = serde_json::json!({ "width": 800, "height": 600 })
            .as_object()
            .unwrap()
            .clone();
        apply_scene_json_camera_meta(&mut spv_layered, &scene_layered, "layered");
        assert!(spv_layered.is_lifted);

        let mut spv_full_sh0 = dummy_spv1(0, 0.3);
        let scene_full_sh0 = serde_json::json!({ "mode": "full", "ewa_filter": 0.15 })
            .as_object()
            .unwrap()
            .clone();
        apply_scene_json_camera_meta(&mut spv_full_sh0, &scene_full_sh0, "layered");
        assert!(spv_full_sh0.is_lifted);

        let mut spv_explicit_false = dummy_spv1(0, 0.1);
        let scene_false = serde_json::json!({ "mode": "layered", "is_lifted": false })
            .as_object()
            .unwrap()
            .clone();
        apply_scene_json_camera_meta(&mut spv_explicit_false, &scene_false, "layered");
        assert!(!spv_explicit_false.is_lifted);
    }

    #[test]
    fn parse_optional_effects_handles_valid_and_invalid_payloads() {
        let ok = serde_json::json!({
            "effects": { "schema_version": 1, "loop_duration_s": 6.5, "lights": [] }
        });
        let fx = parse_optional_effects(&ok).expect("valid effects should parse");
        assert!((fx.loop_duration_s - 6.5).abs() < 1e-5);

        let bad = serde_json::json!({ "effects": "not-an-object" });
        assert!(parse_optional_effects(&bad).is_none());

        let missing = serde_json::json!({ "count": 0 });
        assert!(parse_optional_effects(&missing).is_none());
    }

    #[test]
    fn bridge_upload_flow_map_auto_imports_and_saves_effects() {
        let dir =
            std::env::temp_dir().join(format!("splat_app_flow_upload_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("metadata.json"), br#"{"mode":"full"}"#).unwrap();

        let (base, reqs, srv) = spawn_mock_bridge(3, |_i, req| {
            if req.target.starts_with("/api/autosaves/import") {
                (
                    "200 OK",
                    "application/json",
                    br#"{"id":"imp_flow","mode":"full"}"#.to_vec(),
                )
            } else if req.target == "/api/scenes/imp_flow/effects/flow-map" {
                ("200 OK", "application/json", br#"{"ok":true}"#.to_vec())
            } else if req.target == "/api/scenes/imp_flow/effects" && req.method == "PUT" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"schema_version":1,"loop_duration_s":9.0,"lights":[]}"#.to_vec(),
                )
            } else {
                ("404 Not Found", "application/json", br#"{}"#.to_vec())
            }
        });

        let fx = SceneEffects {
            loop_duration_s: 9.0,
            ..Default::default()
        };
        let order = Mutex::new(Vec::new());
        handle_bridge_upload_flow_map(
            &base,
            None,
            Some(dir.clone()),
            b"PNGDATA".to_vec(),
            Some(fx),
            &|ev| {
                let mut entries = order.lock().unwrap();
                match ev {
                    WorkerEvent::BridgeSceneRefBound(id) => {
                        assert_eq!(id, "imp_flow");
                        entries.push("bound");
                    }
                    WorkerEvent::BridgeEffectsUpdated { effects, done_busy } => {
                        assert!(!done_busy);
                        assert!((effects.loop_duration_s - 9.0).abs() < 1e-5);
                        entries.push("effects");
                    }
                    other => panic!("unexpected event: {other:?}"),
                }
            },
        );
        srv.join().unwrap();

        assert_eq!(*order.lock().unwrap(), vec!["bound", "effects"]);
        let reqs_locked = reqs.lock().unwrap();
        assert_eq!(reqs_locked.len(), 3);
        assert!(reqs_locked[0].target.starts_with("/api/autosaves/import"));
        assert_eq!(
            reqs_locked[1].target,
            "/api/scenes/imp_flow/effects/flow-map"
        );
        assert_eq!(reqs_locked[2].method, "PUT");
        assert_eq!(reqs_locked[2].target, "/api/scenes/imp_flow/effects");
        let _ = fs::remove_dir_all(&dir);
    }

    fn make_one_splat_bytes() -> Vec<u8> {
        let mut bytes = vec![0u8; 32];
        // pos = (0, 0, 2)
        bytes[8..12].copy_from_slice(&2.0_f32.to_le_bytes());
        // scale = (0.1, 0.1, 0.1)
        bytes[12..16].copy_from_slice(&0.1_f32.to_le_bytes());
        bytes[16..20].copy_from_slice(&0.1_f32.to_le_bytes());
        bytes[20..24].copy_from_slice(&0.1_f32.to_le_bytes());
        // rgba = white opaque
        bytes[24..28].copy_from_slice(&[255, 255, 255, 255]);
        // quat identity (128 + 127 = 255)
        bytes[28..32].copy_from_slice(&[255, 128, 128, 128]);
        bytes
    }

    #[test]
    fn handle_load_server_autosave_propagates_errors_and_supports_splat_only() {
        let cache_dir =
            std::env::temp_dir().join(format!("splat_app_srv_auto_{}", std::process::id()));
        let _ = fs::remove_dir_all(&cache_dir);
        fs::create_dir_all(&cache_dir).unwrap();

        // 1. viewer_url HTTP 500 -> TaskFailed
        let (base1, _reqs1, srv1) = spawn_mock_bridge(2, |_i, req| {
            if req.target == "/api/autosaves/bad_spv" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"name":"BadSpv","scene":{"mode":"full","viewer_url":"/api/autosaves/bad_spv/scene.spv1"}}"#.to_vec(),
                )
            } else {
                ("500 Internal Server Error", "text/plain", b"boom".to_vec())
            }
        });
        let evs1 = Mutex::new(Vec::new());
        handle_load_server_autosave(&base1, "bad_spv", &cache_dir, &|ev| {
            evs1.lock().unwrap().push(ev);
        });
        srv1.join().unwrap();
        assert!(evs1.into_inner().unwrap().iter().any(|e| matches!(
            e,
            WorkerEvent::TaskFailed {
                task: ActiveTask::LoadingAutosave,
                ..
            }
        )));

        // 2. viewer_url invalid SPV1 bytes -> TaskFailed
        let (base2, _reqs2, srv2) = spawn_mock_bridge(2, |_i, req| {
            if req.target == "/api/autosaves/corrupt_spv" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"name":"Corrupt","scene":{"mode":"full","viewer_url":"/api/autosaves/corrupt_spv/scene.spv1"}}"#.to_vec(),
                )
            } else {
                ("200 OK", "application/octet-stream", b"NOT_SPV1".to_vec())
            }
        });
        let evs2 = Mutex::new(Vec::new());
        handle_load_server_autosave(&base2, "corrupt_spv", &cache_dir, &|ev| {
            evs2.lock().unwrap().push(ev);
        });
        srv2.join().unwrap();
        assert!(evs2.into_inner().unwrap().iter().any(|e| matches!(
            e,
            WorkerEvent::TaskFailed {
                task: ActiveTask::LoadingAutosave,
                ..
            }
        )));

        // 3. hybrid_scene_url failure -> TaskFailed
        let (base3, _reqs3, srv3) = spawn_mock_bridge(2, |_i, req| {
            if req.target == "/api/autosaves/bad_hyb" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"name":"BadHyb","scene":{"mode":"full","hybrid_scene_url":"/api/autosaves/bad_hyb/hybrid/scene.json"}}"#.to_vec(),
                )
            } else {
                ("404 Not Found", "text/plain", b"missing".to_vec())
            }
        });
        let evs3 = Mutex::new(Vec::new());
        handle_load_server_autosave(&base3, "bad_hyb", &cache_dir, &|ev| {
            evs3.lock().unwrap().push(ev);
        });
        srv3.join().unwrap();
        assert!(evs3.into_inner().unwrap().iter().any(|e| matches!(
            e,
            WorkerEvent::TaskFailed {
                task: ActiveTask::LoadingAutosave,
                ..
            }
        )));

        // 4. No loadable scene URLs -> TaskFailed
        let (base4, _reqs4, srv4) = spawn_mock_bridge(1, |_i, _req| {
            (
                "200 OK",
                "application/json",
                br#"{"name":"Empty","scene":{"mode":"full"}}"#.to_vec(),
            )
        });
        let evs4 = Mutex::new(Vec::new());
        handle_load_server_autosave(&base4, "empty_scene", &cache_dir, &|ev| {
            evs4.lock().unwrap().push(ev);
        });
        srv4.join().unwrap();
        assert!(evs4.into_inner().unwrap().iter().any(|e| matches!(
            e,
            WorkerEvent::TaskFailed {
                task: ActiveTask::LoadingAutosave,
                ..
            }
        )));

        // 5. .splat-only scene["url"] -> AutosaveLoaded { spv1: Some(count == 1) }
        let splat_bytes = make_one_splat_bytes();
        let (base5, _reqs5, srv5) = spawn_mock_bridge(2, move |_i, req| {
            if req.target == "/api/autosaves/splat_only" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"name":"SplatOnly","scene":{"mode":"full","width":320,"height":240,"focal":320.0,"url":"/api/autosaves/splat_only/scene.splat"}}"#.to_vec(),
                )
            } else {
                ("200 OK", "application/octet-stream", splat_bytes.clone())
            }
        });
        let evs5 = Mutex::new(Vec::new());
        handle_load_server_autosave(&base5, "splat_only", &cache_dir, &|ev| {
            evs5.lock().unwrap().push(ev);
        });
        srv5.join().unwrap();
        assert!(evs5.into_inner().unwrap().iter().any(|e| matches!(
            e,
            WorkerEvent::AutosaveLoaded { spv1: Some(s), .. } if s.count == 1
        )));

        let _ = fs::remove_dir_all(&cache_dir);
    }

    fn make_worker_test_cloud(model_tag: u32, center_depth_m: f32) -> splat_core::PointCloudData {
        splat_core::PointCloudData {
            width: 32,
            height: 24,
            focal_px: 32.0,
            center_depth_m,
            model_tag,
            flags: 0,
            points: vec![splat_core::PointCloudPoint {
                pos: [0.0, 0.0, center_depth_m],
                rgb: [100, 150, 200],
                edge_weight: 64,
                normal: [0, 0, -127],
            }],
        }
    }

    #[test]
    fn test_resolve_point_cloud_source_prefers_m3_cache_offline_and_falls_back_to_autosave_source()
    {
        let root = std::env::temp_dir().join(format!(
            "splat_app_pc_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let pc_cache = root.join("point_clouds");
        let autosave_dir = root.join("autosave_scene");
        let hybrid_dir = autosave_dir.join("hybrid");
        fs::create_dir_all(&pc_cache).unwrap();
        fs::create_dir_all(&hybrid_dir).unwrap();
        let scene_json = hybrid_dir.join("scene.json");
        fs::write(&scene_json, b"{}").unwrap();

        let img_bytes = encode_test_png_rgb(8, 6, [12, 34, 56]);
        let hash16 = splat_core::point_cloud_cache_hash(&img_bytes);
        let max_edge = 1024;
        splat_core::write_mgp1_atomic(
            &pc_cache,
            &hash16,
            max_edge,
            &make_worker_test_cloud(2, 3.0),
        )
        .unwrap();
        splat_core::write_mgp1_atomic(
            &pc_cache,
            &hash16,
            max_edge,
            &make_worker_test_cloud(3, 3.0),
        )
        .unwrap();

        let cancel = AtomicBool::new(false);
        let offline_cloud = resolve_or_extract_point_cloud(
            &ResolvePointCloudParams {
                cache_dir: &pc_cache,
                image_bytes: &img_bytes,
                filename: "photo.png",
                max_edge,
                bridge_url: None,
            },
            &cancel,
        )
        .expect("offline lookup should hit cached m3 file");
        assert_eq!(offline_cloud.model_tag, 3);

        // Cache miss with ready mock bridge writes normalized m3 cache file.
        let miss_bytes = encode_test_png_rgb(6, 4, [90, 80, 70]);
        let miss_hash = splat_core::point_cloud_cache_hash(&miss_bytes);
        let mgp_bytes = splat_core::serialize_mgp1_bytes(&make_worker_test_cloud(3, 6.0)).unwrap();
        let (base_url, _reqs, srv) = spawn_mock_bridge(2, move |_idx, req| {
            if req.target == "/api/status" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"ready":true,"device":"cuda"}"#.to_vec(),
                )
            } else {
                ("200 OK", "application/octet-stream", mgp_bytes.clone())
            }
        });
        let bridged = resolve_or_extract_point_cloud(
            &ResolvePointCloudParams {
                cache_dir: &pc_cache,
                image_bytes: &miss_bytes,
                filename: "miss.png",
                max_edge,
                bridge_url: Some(&base_url),
            },
            &cancel,
        )
        .expect("mock bridge should extract m3 cloud");
        srv.join().unwrap();
        assert_eq!(bridged.model_tag, 3);
        assert!((bridged.center_depth_m - splat_core::CANONICAL_STAGE_DEPTH_M).abs() < 1e-4);
        assert!((bridged.points[0].pos[2] - splat_core::CANONICAL_STAGE_DEPTH_M).abs() < 1e-4);
        let expected_cache = pc_cache.join(format!("{miss_hash}_m3_e{max_edge}.mgp1"));
        assert!(expected_cache.is_file());

        // Source resolution: missing source_photo_path -> autosave source.png (no warning).
        let autosave_source = autosave_dir.join("source.png");
        fs::write(&autosave_source, &img_bytes).unwrap();
        let resolved_autosave = resolve_point_cloud_source(None, &scene_json, None)
            .expect("should resolve autosave source.png");
        assert_eq!(resolved_autosave.image_bytes, img_bytes);
        assert!(resolved_autosave.warning.is_none());

        // Remove autosave source.* -> falls back to preview_photo with non-fatal warning.
        fs::remove_file(&autosave_source).unwrap();
        let preview = RgbImage {
            width: 4,
            height: 4,
            data: vec![128; 4 * 4 * 3],
        };
        let resolved_preview = resolve_point_cloud_source(None, &scene_json, Some(&preview))
            .expect("should fall back to preview_photo");
        assert!(!resolved_preview.image_bytes.is_empty());
        assert!(resolved_preview.warning.is_some());
        let (decoded, _) = read_image_bytes(&resolved_preview.image_bytes).unwrap();
        assert_eq!((decoded.width, decoded.height), (4, 4));

        // Neither source path, nor autosave source.*, nor preview -> Err.
        assert!(resolve_point_cloud_source(None, &scene_json, None).is_err());

        // Non-image source path (.ply) on disk is skipped in favor of autosave source.png.
        let ply_path = root.join("scene.ply");
        fs::write(&ply_path, b"ply\nformat ascii 1.0\n").unwrap();
        fs::write(&autosave_source, &img_bytes).unwrap();
        let from_autosave = resolve_point_cloud_source(Some(&ply_path), &scene_json, None)
            .expect("should skip .ply and resolve autosave source.png");
        assert_eq!(from_autosave.image_bytes, img_bytes);
        assert_eq!(from_autosave.filename, "source.png");
        assert!(from_autosave.warning.is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_resolve_point_cloud_preset_for_export_rejects_mismatched_supplied_preset() {
        let root = std::env::temp_dir().join(format!(
            "splat_app_preset_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();

        let other = PointCloudPreset {
            name: "Other Scene Preset".to_string(),
            point_budget: 123_456,
            ..Default::default()
        };
        let resolved_missing =
            resolve_point_cloud_preset_for_export(&root, "Deleted Preset", Some(other.clone()));
        assert_eq!(resolved_missing, PointCloudPreset::default());

        let resolved_match =
            resolve_point_cloud_preset_for_export(&root, "other scene preset", Some(other.clone()));
        assert_eq!(resolved_match, other);

        let _ = fs::remove_dir_all(&root);
    }

    fn make_worker_test_spv1(width: u32, height: u32, center_depth: f32) -> Spv1Scene {
        let mut bytes = Vec::with_capacity(2 * 32);
        for (x, y, z, rgb) in [
            (0.0_f32, 0.0_f32, center_depth, [100u8, 150, 200]),
            (0.3_f32, -0.1_f32, center_depth * 1.25, [200u8, 120, 80]),
        ] {
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.extend_from_slice(&y.to_le_bytes());
            bytes.extend_from_slice(&z.to_le_bytes());
            for _ in 0..3 {
                bytes.extend_from_slice(&0.05_f32.to_le_bytes());
            }
            bytes.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 230]);
            bytes.extend_from_slice(&[255, 128, 128, 128]);
        }
        let mut spv =
            convert_splat_bytes_to_spv1(&bytes, width, height, width.max(height) as f32).unwrap();
        spv.center_depth = center_depth;
        spv
    }

    #[test]
    fn test_splat_cache_hit_loads_without_bridge() {
        let root = std::env::temp_dir().join(format!(
            "splat_app_splat_cache_hit_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let data_dir = root.join("data");
        let cache_dir = splat_cache_dir(&data_dir);
        assert_eq!(cache_dir, data_dir.join("splat_cache"));
        fs::create_dir_all(&cache_dir).unwrap();

        let img_bytes = encode_test_png_rgb(8, 6, [11, 22, 33]);
        let photo_path = root.join("photo.png");
        fs::write(&photo_path, &img_bytes).unwrap();
        let hash16 = point_cloud_cache_hash(&img_bytes);
        let expected_cache = splat_cache_path(&cache_dir, &hash16);
        assert_eq!(
            expected_cache,
            cache_dir.join(format!("{hash16}_gsrefine_high.spv1"))
        );

        let spv = make_worker_test_spv1(640, 480, 6.0);
        splat_core::write_spv1_atomic(&spv, &expected_cache).unwrap();

        let cancel = AtomicBool::new(false);
        let resolved = resolve_or_reconstruct_transition_slot_photo(
            &data_dir,
            &photo_path,
            None,
            0,
            &|_| {},
            &cancel,
        )
        .expect("cache hit should succeed offline without a bridge URL");
        assert_eq!(resolved.badge, "3DGS · Cached");
        assert_eq!(resolved.scene.scene.count, 2);
        assert!(
            (resolved.scene.normalized_depth_m - splat_core::CANONICAL_STAGE_DEPTH_M).abs() < 1e-4
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_raw_photo_slot_rejects_missing_gs_refine_without_poisoning_cache() {
        let status = splat_bridge::BridgeStatus {
            ready: true,
            gs_refine_available: false,
            ..Default::default()
        };
        let err = validate_bridge_for_gs_refine(&status)
            .expect_err("must reject bridge missing gs-refine");
        assert!(
            err.to_ascii_lowercase().contains("gs-refine"),
            "error should mention gs-refine, got: {err}"
        );

        let root = std::env::temp_dir().join(format!(
            "splat_app_splat_cache_reject_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let data_dir = root.join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let img_bytes = encode_test_png_rgb(8, 6, [44, 55, 66]);
        let photo_path = root.join("miss.png");
        fs::write(&photo_path, &img_bytes).unwrap();
        let hash16 = point_cloud_cache_hash(&img_bytes);
        let cache_dir = splat_cache_dir(&data_dir);
        let cache_file = splat_cache_path(&cache_dir, &hash16);

        let (base_url, _reqs, srv) = spawn_mock_bridge(1, |_idx, _req| {
            (
                "200 OK",
                "application/json",
                br#"{"ready":true,"device":"cuda","gs_refine_available":false}"#.to_vec(),
            )
        });
        let cancel = AtomicBool::new(false);
        let err = resolve_or_reconstruct_transition_slot_photo(
            &data_dir,
            &photo_path,
            Some(&base_url),
            0,
            &|_| {},
            &cancel,
        )
        .expect_err("cache miss with gs_refine_available=false must error");
        srv.join().unwrap();
        assert!(
            err.to_ascii_lowercase().contains("gs-refine"),
            "error should mention gs-refine, got: {err}"
        );
        assert!(
            !cache_file.exists(),
            "failed gs-refine gate must never write to splat_cache"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_raw_photo_slot_reconstructs_caches_and_refreshes_saved_scenes() {
        let root = std::env::temp_dir().join(format!(
            "splat_app_splat_cache_reconstruct_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let data_dir = root.join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let img_bytes = encode_test_png_rgb(8, 6, [77, 88, 99]);
        let photo_path = root.join("shot.png");
        fs::write(&photo_path, &img_bytes).unwrap();
        let hash16 = point_cloud_cache_hash(&img_bytes);
        let cache_dir = splat_cache_dir(&data_dir);
        let cache_file = splat_cache_path(&cache_dir, &hash16);

        let spv_bytes = splat_core::serialize_spv1_bytes(&make_worker_test_spv1(640, 480, 5.0));
        // Sequence: /api/status, POST /api/jobs, GET /api/jobs/j1, GET /api/jobs/j1/viewer, GET /api/autosaves
        let (base_url, reqs, srv) = spawn_mock_bridge(5, move |_idx, req| {
            if req.target == "/api/status" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"ready":true,"device":"cuda","gs_refine_available":true}"#.to_vec(),
                )
            } else if req.target.starts_with("/api/jobs?") {
                (
                    "202 Accepted",
                    "application/json",
                    br#"{"id":"j1","phase":"queued","progress":10}"#.to_vec(),
                )
            } else if req.target == "/api/jobs/j1" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"id":"j1","phase":"ready","progress":100,"scene":{"mode":"full","viewer_url":"/api/jobs/j1/viewer","width":640,"height":480}}"#.to_vec(),
                )
            } else if req.target == "/api/jobs/j1/viewer" {
                ("200 OK", "application/octet-stream", spv_bytes.clone())
            } else {
                ("200 OK", "application/json", br#"[]"#.to_vec())
            }
        });

        let events = std::sync::Mutex::new(Vec::<WorkerEvent>::new());
        let cancel = AtomicBool::new(false);
        let resolved = resolve_or_reconstruct_transition_slot_photo(
            &data_dir,
            &photo_path,
            Some(&base_url),
            0,
            &|ev| events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("happy-path gs-refine reconstruction should succeed");
        srv.join().unwrap();

        let captured_reqs = reqs.lock().unwrap();
        let create_req = captured_reqs
            .iter()
            .find(|r| r.target.starts_with("/api/jobs?"))
            .expect("POST /api/jobs should be called");
        assert!(create_req.target.contains("mode=full"));
        assert!(create_req.target.contains("quality=high"));
        assert!(create_req.target.contains("auto_objects=false"));
        assert!(create_req.target.contains("export_meshes=false"));

        assert_eq!(resolved.badge, "3DGS · gs-refine");
        assert_eq!(resolved.scene.scene.count, 2);
        assert!(cache_file.is_file(), "reconstructed SPV1 must be cached");

        let emitted = events.lock().unwrap();
        assert!(emitted
            .iter()
            .any(|e| matches!(e, WorkerEvent::TransitionSlotProgress { slot_index: 0, .. })));
        assert!(emitted.iter().any(|e| matches!(
            e,
            WorkerEvent::SavedScenesListed {
                include_server: true,
                ..
            }
        )));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_raw_photo_slot_does_not_cache_unnormalizable_spv1() {
        let root = std::env::temp_dir().join(format!(
            "splat_app_splat_cache_invalid_spv1_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let data_dir = root.join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let img_bytes = encode_test_png_rgb(8, 6, [12, 99, 34]);
        let photo_path = root.join("bad.png");
        fs::write(&photo_path, &img_bytes).unwrap();
        let hash16 = point_cloud_cache_hash(&img_bytes);
        let cache_dir = splat_cache_dir(&data_dir);
        let cache_file = splat_cache_path(&cache_dir, &hash16);

        let mut bad_spv = make_worker_test_spv1(640, 480, 5.0);
        // Parses cleanly via parse_spv1_bytes, but fails normalize_spv1_for_morph.
        bad_spv.pos_alpha[0][0] = f32::NAN;
        let bad_spv_bytes = splat_core::serialize_spv1_bytes(&bad_spv);

        let (base_url, _reqs, srv) = spawn_mock_bridge(4, move |_idx, req| {
            if req.target == "/api/status" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"ready":true,"device":"cuda","gs_refine_available":true}"#.to_vec(),
                )
            } else if req.target.starts_with("/api/jobs?") {
                (
                    "202 Accepted",
                    "application/json",
                    br#"{"id":"jbad","phase":"queued","progress":10}"#.to_vec(),
                )
            } else if req.target == "/api/jobs/jbad" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"id":"jbad","phase":"ready","progress":100,"scene":{"mode":"full","viewer_url":"/api/jobs/jbad/viewer"}}"#.to_vec(),
                )
            } else {
                ("200 OK", "application/octet-stream", bad_spv_bytes.clone())
            }
        });

        let cancel = AtomicBool::new(false);
        let err = resolve_or_reconstruct_transition_slot_photo(
            &data_dir,
            &photo_path,
            Some(&base_url),
            0,
            &|_| {},
            &cancel,
        )
        .expect_err("un-normalizable SPV1 must return an error");
        srv.join().unwrap();
        assert!(
            err.to_ascii_lowercase().contains("normalize"),
            "expected normalize failure, got: {err}"
        );
        assert!(
            !cache_file.exists(),
            "un-normalizable SPV1 must never be written to splat_cache"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_poll_transition_bridge_job_treats_cancelled_as_terminal_error() {
        let (base_url, _reqs, srv) = spawn_mock_bridge(1, |_idx, req| {
            assert_eq!(req.target, "/api/jobs/jcancel");
            (
                "200 OK",
                "application/json",
                br#"{"id":"jcancel","phase":"cancelled","progress":40}"#.to_vec(),
            )
        });
        let client = BridgeClient::new(&base_url).unwrap();
        let cancel = AtomicBool::new(false);
        let err = poll_transition_bridge_job(
            &client,
            "jcancel",
            &BridgeJobOptions::default(),
            0,
            &|_| {},
            &cancel,
        )
        .expect_err("cancelled job must return an error");
        srv.join().unwrap();
        assert!(
            err.to_ascii_lowercase().contains("cancel"),
            "expected cancellation error message, got: {err}"
        );
    }

    #[test]
    fn test_load_transition_slot_server_scene_downloads_normalizes_and_emits_ready() {
        let root = std::env::temp_dir().join(format!(
            "splat_app_srv_slot_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let cache_dir = root.join("bridge_cache");
        fs::create_dir_all(&cache_dir).unwrap();

        let spv = make_worker_test_spv1(640, 480, 4.0);
        let spv_bytes = splat_core::serialize_spv1_bytes(&spv);
        let (base_url, _reqs, srv) = spawn_mock_bridge(2, move |_idx, req| {
            if req.target == "/api/autosaves/srv_ok" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"name":"Bridge Scene","mode":"full","scene":{"mode":"full","width":640,"height":480,"focal":640.0,"viewer_url":"/api/autosaves/srv_ok/viewer"}}"#.to_vec(),
                )
            } else {
                ("200 OK", "application/octet-stream", spv_bytes.clone())
            }
        });

        let evs = Mutex::new(Vec::new());
        handle_load_transition_slot_server_scene(1, &base_url, "srv_ok", &cache_dir, &|ev| {
            evs.lock().unwrap().push(ev);
        });
        srv.join().unwrap();

        let captured = evs.into_inner().unwrap();
        assert!(
            captured.iter().any(|e| matches!(
                e,
                WorkerEvent::TransitionSlotReady {
                    slot_index: 1,
                    label,
                    badge,
                    scene,
                    ..
                } if label == "Bridge Scene" && badge == "3DGS · Server" && scene.scene.count == 2
            )),
            "unexpected events: {captured:?}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_load_transition_slot_server_scene_reports_failure_for_empty_or_invalid_folder() {
        let root = std::env::temp_dir().join(format!(
            "splat_app_srv_slot_err_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let cache_dir = root.join("bridge_cache");
        fs::create_dir_all(&cache_dir).unwrap();

        // Path traversal rejected locally without contacting the server.
        let bad_evs = Mutex::new(Vec::new());
        handle_load_transition_slot_server_scene(
            0,
            "http://127.0.0.1:1",
            "../evil",
            &cache_dir,
            &|ev| bad_evs.lock().unwrap().push(ev),
        );
        assert!(bad_evs
            .into_inner()
            .unwrap()
            .iter()
            .any(|e| matches!(e, WorkerEvent::TransitionSlotFailed { slot_index: 0, .. })));

        // Empty scene descriptor fails cleanly.
        let (base_url, _reqs, srv) = spawn_mock_bridge(1, |_idx, _req| {
            (
                "200 OK",
                "application/json",
                br#"{"name":"Empty","scene":{"mode":"full"}}"#.to_vec(),
            )
        });
        let empty_evs = Mutex::new(Vec::new());
        handle_load_transition_slot_server_scene(1, &base_url, "empty_ok", &cache_dir, &|ev| {
            empty_evs.lock().unwrap().push(ev);
        });
        srv.join().unwrap();
        assert!(empty_evs.into_inner().unwrap().iter().any(|e| matches!(
            e,
            WorkerEvent::TransitionSlotFailed { slot_index: 1, error }
                if error.contains("no loadable 3D scene")
        )));

        let _ = fs::remove_dir_all(&root);
    }
}
