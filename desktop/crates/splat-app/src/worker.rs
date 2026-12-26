//! Background worker thread for downloads, ONNX inference, autosave, scene import,
//! C2 camera-path / Hybrid MP4 encoding, and optional local Python/CUDA bridge RPCs.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const WORKER_DROP_JOIN_TIMEOUT: Duration = Duration::from_millis(500);

use splat_bridge::{BridgeClient, BridgeJobOptions};
use splat_core::{
    autosave_scene, convert_splat_bytes_to_spv1, export_metric_ply, import_scene_file,
    list_autosaves, load_autosave_folder, read_image, read_image_bytes, render_focus_png_bytes,
    resolve_autosave_dir, validate_autosave_folder_name,
    validate_image_header as core_validate_image_header, AutosaveWriteRequest, GrayImage,
    LoadedAutosave, RgbImage, Spv1Scene, DEFAULT_SPV1_LIMIT,
};
use splat_infer::{InferError, InferenceEngine};
use splat_models::{
    ComputeDevice, DownloadProgress, ModelError, ModelId, ModelState, ModelStore, UserConfig,
};
use splat_render::{
    create_headless_device, CameraPose, HybridRenderSnapshot, HybridRenderer, SplatRenderer,
};
use splat_video::{export_camera_path_mp4, export_hybrid_mp4, VideoError};

use crate::mask_canvas::downscale_rgb_preview;
use crate::state::{
    ActiveTask, AppMode, ExportKind, SavedSceneEntry, SavedSceneOrigin, WorkerCommand, WorkerEvent,
    DEFAULT_SPLAT_LIMIT, EXAMPLE_WEBP_BYTES, PREVIEW_MAX_EDGE,
};

/// Fast header-only validation rejecting unsupported formats and >32 MP photos before queuing.
pub fn validate_image_header(path: &Path) -> Result<(u32, u32), String> {
    core_validate_image_header(path).map_err(|e| e.to_string())
}

/// Resolve the directory containing `manifest.json` relative to an executable directory.
pub fn resolve_manifest_dir_from_exe(exe_dir: &Path) -> Option<PathBuf> {
    if exe_dir.join("manifest.json").is_file() {
        return Some(exe_dir.to_path_buf());
    }
    if let Some(resources_dir) = exe_dir.parent().map(|p| p.join("Resources")) {
        if resources_dir.join("manifest.json").is_file() {
            return Some(resources_dir);
        }
    }
    None
}

/// Resolve `(install_dir, data_dir)` for `ModelStore`, staging `manifest.json` in dev `cargo run`.
pub fn resolve_storage_paths() -> Result<(PathBuf, PathBuf), String> {
    let data_dir = resolve_data_dir();
    fs::create_dir_all(&data_dir).map_err(|e| {
        format!(
            "Failed to create app data folder {}: {e}",
            data_dir.display()
        )
    })?;

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            if let Some(manifest_dir) = resolve_manifest_dir_from_exe(exe_dir) {
                return Ok((manifest_dir, data_dir));
            }
        }
    }

    for dir in dev_installer_candidate_dirs() {
        let src = dir.join("manifest.json");
        if src.is_file() {
            let staged_dir = data_dir.join("dev-manifest");
            fs::create_dir_all(&staged_dir).map_err(|e| {
                format!(
                    "Failed to create staged manifest dir {}: {e}",
                    staged_dir.display()
                )
            })?;
            let dst = staged_dir.join("manifest.json");
            fs::copy(&src, &dst).map_err(|e| {
                format!(
                    "Failed to stage manifest from {} to {}: {e}",
                    src.display(),
                    dst.display()
                )
            })?;
            return Ok((staged_dir, data_dir));
        }
    }

    Err(
        "Could not locate manifest.json next to executable, in app bundle Resources/, or in desktop/installer/."
            .to_string(),
    )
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

fn dev_installer_candidate_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    dirs.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("installer"),
    );
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("desktop").join("installer"));
        dirs.push(cwd.join("installer"));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(Path::to_path_buf);
        for _ in 0..6 {
            let Some(dir) = cur else {
                break;
            };
            dirs.push(dir.join("desktop").join("installer"));
            dirs.push(dir.join("installer"));
            cur = dir.parent().map(Path::to_path_buf);
        }
    }
    dirs
}

/// Handle to the dedicated background worker thread.
pub struct WorkerHandle {
    cmd_tx: Option<mpsc::Sender<(WorkerCommand, Arc<AtomicBool>)>>,
    event_rx: mpsc::Receiver<WorkerEvent>,
    active_cancel: Option<Arc<AtomicBool>>,
    join_handle: Option<JoinHandle<()>>,
    finished: Arc<(Mutex<bool>, Condvar)>,
    data_dir: PathBuf,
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
        Self::spawn_with_loop(data_dir, move |cmd_rx, event_tx| {
            worker_loop(cmd_rx, event_tx, egui_ctx, gpu, data_dir_bg);
        })
    }

    #[cfg(test)]
    fn spawn_with_loop_test(
        loop_fn: impl FnOnce(mpsc::Receiver<(WorkerCommand, Arc<AtomicBool>)>, mpsc::Sender<WorkerEvent>)
            + Send
            + 'static,
    ) -> Self {
        Self::spawn_with_loop(resolve_data_dir(), loop_fn)
    }

    fn spawn_with_loop(
        data_dir: PathBuf,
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
        self.cancel_active();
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

fn worker_loop(
    cmd_rx: mpsc::Receiver<(WorkerCommand, Arc<AtomicBool>)>,
    event_tx: mpsc::Sender<WorkerEvent>,
    egui_ctx: Option<egui::Context>,
    gpu: Option<(wgpu::Device, wgpu::Queue)>,
    data_dir: PathBuf,
) {
    let emit = |event: WorkerEvent| {
        let _ = event_tx.send(event);
        if let Some(ctx) = &egui_ctx {
            ctx.request_repaint();
        }
    };

    while let Ok((cmd, cancel)) = cmd_rx.recv() {
        match cmd {
            WorkerCommand::CheckOrDownloadModels => {
                handle_check_or_download(&emit, &cancel);
                handle_refresh_autosaves(&data_dir, None, &emit);
            }
            WorkerCommand::SetComputeDevice(device) => handle_set_compute_device(device, &emit),
            WorkerCommand::SaveUserConfig(cfg) => handle_save_user_config(cfg, &data_dir, &emit),
            WorkerCommand::ImportModelsFolder(folder) => handle_import_folder(&folder, &emit),
            WorkerCommand::LoadPreview(path) => handle_load_preview(&path, &emit),
            WorkerCommand::SegmentPhoto {
                path,
                compute_device,
            } => handle_segment_photo(&path, compute_device, &emit, &cancel),
            WorkerCommand::RefineBiRefNet {
                source_rgb,
                current_mask,
                compute_device,
            } => handle_refine_birefnet(&source_rgb, &current_mask, compute_device, &emit, &cancel),
            WorkerCommand::ExportFocusPng {
                source_rgb,
                mask,
                settings,
                out_path,
            } => handle_export_focus_png(&source_rgb, &mask, &settings, &out_path, &emit),
            WorkerCommand::ReconstructLayered {
                segment,
                edited_mask,
                settings,
                splat_limit,
                compute_device,
                autosave_enabled,
                source_filename,
                source_path,
            } => handle_reconstruct_layered(
                &segment,
                &edited_mask,
                &settings,
                splat_limit,
                compute_device,
                autosave_enabled,
                &source_filename,
                source_path.as_deref(),
                &data_dir,
                &emit,
                &cancel,
            ),
            WorkerCommand::ReconstructFull {
                path,
                compute_device,
                autosave_enabled,
            } => handle_reconstruct_full(
                &path,
                DEFAULT_SPLAT_LIMIT,
                compute_device,
                autosave_enabled,
                &data_dir,
                &emit,
                &cancel,
            ),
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
            WorkerCommand::ExportSplat { scene, out_path } => {
                handle_export_splat(&scene, &out_path, &emit)
            }
            WorkerCommand::ExportPly {
                merged,
                width,
                height,
                focal,
                out_path,
            } => handle_export_ply(&merged, width, height, focal, &out_path, &emit),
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
                out_path,
                opts,
            } => handle_export_hybrid_mp4(
                gpu.as_ref(),
                &scene_json_path,
                &snapshot,
                home_pose,
                photo_path.as_deref(),
                &out_path,
                opts,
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
            WorkerCommand::BridgeCreateFullJob {
                url,
                photo_path,
                opts,
                cache_dir,
            } => handle_bridge_full_job(&url, &photo_path, &opts, &cache_dir, &emit, &cancel),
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
            } => {
                if let Ok(c) = BridgeClient::new(&url) {
                    match c.save_effects(&scene_ref, &effects) {
                        Ok(fx) => emit(WorkerEvent::BridgeEffectsUpdated(fx)),
                        Err(e) => emit(WorkerEvent::ConfigSaveFailed(e.to_string())),
                    }
                }
            }
            WorkerCommand::BridgeAutoLights { url, scene_ref } => {
                handle_bridge_fx_action(&url, |c| c.auto_lights(&scene_ref), &emit, false)
            }
            WorkerCommand::BridgeAutoWater { url, scene_ref } => {
                handle_bridge_fx_action(&url, |c| c.auto_water(&scene_ref), &emit, false)
            }
            WorkerCommand::BridgeAiWaterFlow { url, scene_ref } => {
                handle_bridge_fx_action(&url, |c| c.ai_water_flow(&scene_ref), &emit, false)
            }
            WorkerCommand::BridgeExtractProps {
                url,
                scene_ref,
                req,
            } => {
                if let Ok(c) = BridgeClient::new(&url) {
                    match c.extract_props(&scene_ref, &req) {
                        Ok(_) => emit(WorkerEvent::BridgeHybridReloadNeeded),
                        Err(e) => emit(WorkerEvent::TaskFailed {
                            task: ActiveTask::BridgeJob,
                            error: e.to_string(),
                            media_feature_pack_missing: false,
                        }),
                    }
                }
            }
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
                prompt_slug,
            } => {
                if let Ok(c) = BridgeClient::new(&url) {
                    match c.remove_props(&scene_ref, Some(&prompt_slug), &[]) {
                        Ok(_) => emit(WorkerEvent::BridgeHybridReloadNeeded),
                        Err(e) => emit(WorkerEvent::ConfigSaveFailed(e.to_string())),
                    }
                }
            }
            WorkerCommand::BridgeCutoutInpaint { url, scene_ref } => {
                if let Ok(c) = BridgeClient::new(&url) {
                    match c.cutout_inpaint_props(&scene_ref) {
                        Ok(_) => emit(WorkerEvent::BridgeHybridReloadNeeded),
                        Err(e) => emit(WorkerEvent::ConfigSaveFailed(e.to_string())),
                    }
                }
            }
            WorkerCommand::BridgeRestoreStreet { url, scene_ref } => {
                if let Ok(c) = BridgeClient::new(&url) {
                    match c.restore_street(&scene_ref) {
                        Ok(_) => emit(WorkerEvent::BridgeHybridReloadNeeded),
                        Err(e) => emit(WorkerEvent::ConfigSaveFailed(e.to_string())),
                    }
                }
            }
            WorkerCommand::BridgeUploadFlowMap {
                url,
                scene_ref,
                png_bytes,
            } => {
                if let Ok(c) = BridgeClient::new(&url) {
                    if let Err(e) = c.upload_flow_map_png(&scene_ref, &png_bytes) {
                        emit(WorkerEvent::ConfigSaveFailed(e.to_string()));
                    }
                }
            }
        }
    }
}

fn open_store() -> Result<ModelStore, String> {
    let (install_dir, data_dir) = resolve_storage_paths()?;
    ModelStore::new(install_dir, data_dir).map_err(|e| e.to_string())
}

fn handle_check_or_download(emit: &(dyn Fn(WorkerEvent) + Sync), cancel: &AtomicBool) {
    let store = match open_store() {
        Ok(s) => s,
        Err(error) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::CheckingModels,
                error,
                media_feature_pack_missing: false,
            });
            return;
        }
    };

    let statuses = store.status();
    let all_ready = statuses.iter().all(|(_, st)| *st == ModelState::Ready);
    let has_unconfigured_urls = statuses
        .iter()
        .any(|(entry, st)| *st != ModelState::Ready && !entry.has_download_url());
    let download_urls: Vec<(ModelId, String)> = ModelId::all()
        .into_iter()
        .map(|id| (id, store.browser_download_url(id)))
        .collect();
    let models_dir = store.models_dir();
    let config_path = store.data_dir().join("config.json");
    let cfg = store.load_user_config().unwrap_or_default();
    let compute_device = cfg.compute_device;
    emit(WorkerEvent::ConfigLoaded(cfg));

    emit(WorkerEvent::ModelsChecked {
        statuses,
        all_ready,
        download_urls,
        has_unconfigured_urls,
        models_dir,
        config_path,
        compute_device,
    });

    if all_ready || has_unconfigured_urls {
        return;
    }

    let last_emit = Mutex::new((None::<ModelId>, Instant::now() - Duration::from_secs(1)));
    let res = store.download_missing(
        |prog: DownloadProgress| {
            let mut guard = last_emit.lock().expect("progress lock");
            let now = Instant::now();
            let model_changed = guard.0 != Some(prog.model);
            let done = prog.total_bytes > 0 && prog.downloaded_bytes >= prog.total_bytes;
            if model_changed || done || now.duration_since(guard.1) >= Duration::from_millis(100) {
                *guard = (Some(prog.model), now);
                drop(guard);
                emit(WorkerEvent::DownloadProgress(prog));
            }
        },
        cancel,
    );

    let updated_statuses = store.status();
    let updated_ready = updated_statuses
        .iter()
        .all(|(_, st)| *st == ModelState::Ready);
    match res {
        Ok(()) => emit(WorkerEvent::ModelsDownloadFinished {
            statuses: updated_statuses,
            all_ready: updated_ready,
            error: None,
            cancelled: false,
        }),
        Err(ModelError::Cancelled) => emit(WorkerEvent::ModelsDownloadFinished {
            statuses: updated_statuses,
            all_ready: updated_ready,
            error: None,
            cancelled: true,
        }),
        Err(err) => emit(WorkerEvent::ModelsDownloadFinished {
            statuses: updated_statuses,
            all_ready: updated_ready,
            error: Some(err.to_string()),
            cancelled: false,
        }),
    }
}

fn handle_set_compute_device(device: ComputeDevice, emit: &(dyn Fn(WorkerEvent) + Sync)) {
    let data_dir = resolve_data_dir();
    let save_res = (|| -> Result<(), ModelError> {
        let mut cfg = UserConfig::load(&data_dir)?;
        cfg.compute_device = device;
        cfg.save(&data_dir)
    })();
    if let Err(err) = save_res {
        emit(WorkerEvent::ConfigSaveFailed(format!(
            "Failed to save compute device setting: {err}"
        )));
    }
}

fn handle_save_user_config(
    mut incoming: UserConfig,
    data_dir: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    let res: Result<(), ModelError> = {
        let existing = UserConfig::load(data_dir).unwrap_or_default();
        incoming.models = existing.models;
        incoming.save(data_dir)
    };
    if let Err(err) = res {
        emit(WorkerEvent::ConfigSaveFailed(format!(
            "Failed to save preferences: {err}"
        )));
    }
}

fn handle_import_folder(folder: &Path, emit: &(dyn Fn(WorkerEvent) + Sync)) {
    let store = match open_store() {
        Ok(s) => s,
        Err(error) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::ImportingModels,
                error,
                media_feature_pack_missing: false,
            });
            return;
        }
    };

    match store.import_local_folder(folder) {
        Ok(imported) => {
            let statuses = store.status();
            let all_ready = statuses.iter().all(|(_, st)| *st == ModelState::Ready);
            emit(WorkerEvent::ModelsImported {
                imported,
                statuses,
                all_ready,
                error: None,
            });
        }
        Err(err) => {
            let statuses = store.status();
            let all_ready = statuses.iter().all(|(_, st)| *st == ModelState::Ready);
            emit(WorkerEvent::ModelsImported {
                imported: Vec::new(),
                statuses,
                all_ready,
                error: Some(err.to_string()),
            });
        }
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

fn handle_segment_photo(
    path: &Path,
    compute_device: ComputeDevice,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let store = match open_store() {
        Ok(s) => s,
        Err(error) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::Segmenting,
                error,
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let engine = InferenceEngine::new(store).with_compute_device(compute_device);
    match engine.segment(path, &|ev| emit(WorkerEvent::Pipeline(ev)), cancel) {
        Ok(result) => emit(WorkerEvent::SegmentFinished {
            photo_path: path.to_path_buf(),
            result,
        }),
        Err(InferError::Cancelled) => emit(WorkerEvent::TaskCancelled(ActiveTask::Segmenting)),
        Err(err) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::Segmenting,
            error: err.to_string(),
            media_feature_pack_missing: false,
        }),
    }
}

fn handle_refine_birefnet(
    source_rgb: &splat_core::RgbImage,
    current_mask: &GrayImage,
    compute_device: ComputeDevice,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let store = match open_store() {
        Ok(s) => s,
        Err(error) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::RefiningEdges,
                error,
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let engine = InferenceEngine::new(store).with_compute_device(compute_device);
    match engine.refine_mask_with_birefnet(
        source_rgb,
        current_mask,
        &|ev| emit(WorkerEvent::Pipeline(ev)),
        cancel,
    ) {
        Ok(mask) => emit(WorkerEvent::BiRefNetRefineFinished(mask)),
        Err(InferError::Cancelled) => emit(WorkerEvent::TaskCancelled(ActiveTask::RefiningEdges)),
        Err(err) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::RefiningEdges,
            error: err.to_string(),
            media_feature_pack_missing: false,
        }),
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

#[allow(clippy::too_many_arguments)]
fn handle_reconstruct_layered(
    segment: &splat_infer::SegmentResult,
    edited_mask: &GrayImage,
    settings: &splat_core::MaskSettings,
    splat_limit: usize,
    compute_device: ComputeDevice,
    autosave_enabled: bool,
    source_filename: &str,
    source_path: Option<&Path>,
    data_dir: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let store = match open_store() {
        Ok(s) => s,
        Err(error) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::Reconstructing,
                error,
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let engine = InferenceEngine::new(store).with_compute_device(compute_device);
    match engine.reconstruct_layered(
        segment,
        edited_mask,
        settings,
        splat_limit,
        &|ev| emit(WorkerEvent::Pipeline(ev)),
        cancel,
    ) {
        Ok(result) => {
            let timing_pairs: Vec<(String, f32)> = result
                .timings
                .iter()
                .map(|t| (t.stage.clone(), t.seconds))
                .collect();
            if autosave_enabled {
                if let Some(root) = resolve_autosave_dir(&autosaves_dir(data_dir)) {
                    let _ = autosave_scene(&AutosaveWriteRequest {
                        autosave_root: &root,
                        mode: "layered",
                        source_filename,
                        source_path,
                        mask: Some(edited_mask),
                        packed: &result.packed,
                        spv1: &result.spv1,
                        merged: &result.merged,
                        stage_timings: &timing_pairs,
                    });
                    handle_refresh_autosaves(data_dir, None, emit);
                }
            }
            emit(WorkerEvent::SceneFinished {
                mode: AppMode::SubjectFocus,
                result,
            });
        }
        Err(InferError::Cancelled) => emit(WorkerEvent::TaskCancelled(ActiveTask::Reconstructing)),
        Err(err) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::Reconstructing,
            error: err.to_string(),
            media_feature_pack_missing: false,
        }),
    }
}

fn handle_reconstruct_full(
    path: &Path,
    splat_limit: usize,
    compute_device: ComputeDevice,
    autosave_enabled: bool,
    data_dir: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    cancel: &AtomicBool,
) {
    let store = match open_store() {
        Ok(s) => s,
        Err(error) => {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::Reconstructing,
                error,
                media_feature_pack_missing: false,
            });
            return;
        }
    };
    let engine = InferenceEngine::new(store).with_compute_device(compute_device);
    match engine.reconstruct_full(
        path,
        splat_limit,
        &|ev| emit(WorkerEvent::Pipeline(ev)),
        cancel,
    ) {
        Ok(result) => {
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("full_scene");
            let timing_pairs: Vec<(String, f32)> = result
                .timings
                .iter()
                .map(|t| (t.stage.clone(), t.seconds))
                .collect();
            if autosave_enabled {
                if let Some(root) = resolve_autosave_dir(&autosaves_dir(data_dir)) {
                    let _ = autosave_scene(&AutosaveWriteRequest {
                        autosave_root: &root,
                        mode: "full",
                        source_filename: fname,
                        source_path: Some(path),
                        mask: None,
                        packed: &result.packed,
                        spv1: &result.spv1,
                        merged: &result.merged,
                        stage_timings: &timing_pairs,
                    });
                    handle_refresh_autosaves(data_dir, None, emit);
                }
            }
            emit(WorkerEvent::SceneFinished {
                mode: AppMode::FullScene,
                result,
            });
        }
        Err(InferError::Cancelled) => emit(WorkerEvent::TaskCancelled(ActiveTask::Reconstructing)),
        Err(err) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::Reconstructing,
            error: err.to_string(),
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

fn saved_at_sort_key(s: &str) -> (&str, &str) {
    let bytes = s.as_bytes();
    if s.is_ascii()
        && bytes.len() >= 20
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes[10] == b'T'
        && bytes[13] == b':'
        && bytes[16] == b':'
        && (s.ends_with('Z') || s.ends_with("+00:00") || s.ends_with("-00:00"))
    {
        let date_sec = &s[..19];
        let rest = &s[19..];
        let frac = if let Some(after_dot) = rest.strip_prefix('.') {
            let digits_end = after_dot
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(after_dot.len());
            after_dot[..digits_end].trim_end_matches('0')
        } else {
            ""
        };
        return (date_sec, frac);
    }
    (s, "")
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
    emit(WorkerEvent::SavedScenesListed(entries));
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

    let name = descriptor
        .get("name")
        .or_else(|| descriptor.get("source_filename"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&safe_folder)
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

    let bundle_root = cache_dir.join(format!("autosave_{safe_folder}"));
    let mut loaded = LoadedAutosave {
        folder: safe_folder.clone(),
        dir: bundle_root.clone(),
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
    };

    let mut spv1 = scene
        .get("viewer_url")
        .and_then(|v| v.as_str())
        .and_then(|u| client.download_bytes(u).ok())
        .and_then(|b| splat_core::parse_spv1_bytes(&b).ok());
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

    let hybrid_scene_json = scene
        .get("hybrid_scene_url")
        .and_then(|v| v.as_str())
        .and_then(|u| {
            let dest = bundle_root.join("hybrid");
            client.download_hybrid_bundle(u, &dest).ok()
        });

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

pub(crate) fn apply_loaded_autosave_metadata(spv: &mut Spv1Scene, loaded: &LoadedAutosave) {
    spv.apply_camera_metadata(loaded.width, loaded.height, loaded.focal, loaded.depth);
    match loaded.default_camera_mode.as_deref() {
        Some("free") => spv.default_free_camera = true,
        Some("framed") => spv.default_free_camera = false,
        _ => {}
    }
    if let Some(fc) = loaded
        .focus_center
        .filter(|c| c.iter().all(|v| v.is_finite()))
    {
        spv.focus_center = Some(fc);
    }
    if let Some(od) = loaded.orbit_distance.filter(|v| v.is_finite() && *v > 0.05) {
        spv.orbit_distance = Some(od);
    }
    if let Some(mt) = loaded.max_tilt_deg.filter(|v| v.is_finite() && *v > 0.0) {
        spv.max_tilt_deg = Some(mt);
    }
    if let Some(ef) = loaded.ewa_filter.filter(|v| v.is_finite() && *v >= 0.0) {
        spv.ewa_filter = ef;
    }
    if let Some(aa) = loaded.antialiased {
        spv.antialiased = aa;
    }
    spv.is_lifted = loaded.is_lifted.unwrap_or_else(|| {
        loaded.mode == "layered"
            || (loaded.mode == "full" && spv.sh_degree == 0 && spv.ewa_filter <= 0.2)
    });
}

fn handle_export_splat(
    scene: &splat_core::PackedScene,
    out_path: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    match write_bytes_atomic(&scene.splat_bytes, out_path) {
        Ok(()) => emit(WorkerEvent::ExportFinished {
            kind: ExportKind::Splat,
            path: out_path.to_path_buf(),
        }),
        Err(err) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::ExportingSplat,
            error: err,
            media_feature_pack_missing: false,
        }),
    }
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

fn handle_export_ply(
    merged: &splat_core::Gaussians3D,
    width: u32,
    height: u32,
    focal: f32,
    out_path: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                emit(WorkerEvent::TaskFailed {
                    task: ActiveTask::ExportingPly,
                    error: e.to_string(),
                    media_feature_pack_missing: false,
                });
                return;
            }
        }
    }
    let tmp_path = temp_path_for(out_path);
    let _ = fs::remove_file(&tmp_path);
    let mut guard = TempGuard::new(tmp_path.clone());
    match export_metric_ply(merged, focal, width, height, &tmp_path) {
        Ok(()) => {
            if let Err(e) = fs::rename(&tmp_path, out_path) {
                emit(WorkerEvent::TaskFailed {
                    task: ActiveTask::ExportingPly,
                    error: e.to_string(),
                    media_feature_pack_missing: false,
                });
            } else {
                guard.disarm();
                emit(WorkerEvent::ExportFinished {
                    kind: ExportKind::Ply,
                    path: out_path.to_path_buf(),
                });
            }
        }
        Err(e) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::ExportingPly,
            error: e.to_string(),
            media_feature_pack_missing: false,
        }),
    }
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

#[allow(clippy::too_many_arguments)]
fn handle_export_hybrid_mp4(
    gpu: Option<&(wgpu::Device, wgpu::Queue)>,
    scene_json_path: &Path,
    snapshot: &HybridRenderSnapshot,
    home_pose: Option<CameraPose>,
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
    let home_pose = home_pose.unwrap_or_else(|| hybrid.home_camera_pose());
    let fallback = opts.overlay_photo.take();
    opts.overlay_photo = load_full_res_overlay_photo(
        photo_path,
        fallback,
        opts.camera_motion.overlay_transition.enabled,
    );
    emit_video_result(
        export_hybrid_mp4(
            device,
            queue,
            &mut hybrid,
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

fn handle_bridge_full_job(
    url: &str,
    photo_path: &Path,
    opts: &BridgeJobOptions,
    cache_dir: &Path,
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
    loop {
        if cancel.load(Ordering::Relaxed) {
            emit(WorkerEvent::TaskCancelled(ActiveTask::BridgeJob));
            return;
        }
        std::thread::sleep(Duration::from_millis(750));
        let job = match client.poll_job(&created.id) {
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
        if let Some(p) = job.progress {
            emit(WorkerEvent::Pipeline(splat_infer::PipelineEvent::Progress(
                p.clamp(0.0, 100.0) as u8,
            )));
        }
        if job.phase == "failed" {
            emit(WorkerEvent::TaskFailed {
                task: ActiveTask::BridgeJob,
                error: job
                    .error
                    .or(job.detail)
                    .unwrap_or_else(|| "CUDA bridge job failed".to_string()),
                media_feature_pack_missing: false,
            });
            return;
        }
        if job.phase == "ready" {
            let scene_obj = job.scene.as_ref();
            let spv1 = scene_obj
                .and_then(|s| s.get("viewer_url").and_then(|u| u.as_str()))
                .and_then(|u| client.download_bytes(u).ok())
                .and_then(|b| splat_core::parse_spv1_bytes(&b).ok());
            let hybrid_scene_json = scene_obj
                .and_then(|s| s.get("hybrid_scene_url").and_then(|u| u.as_str()))
                .and_then(|u| {
                    let dest = cache_dir.join(&job.id).join("hybrid");
                    client.download_hybrid_bundle(u, &dest).ok()
                });
            emit(WorkerEvent::BridgeJobFinished {
                job_id: job.id,
                spv1,
                hybrid_scene_json,
                source_name: opts.filename.clone(),
            });
            return;
        }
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

fn handle_bridge_fx_action(
    url: &str,
    op: impl FnOnce(&BridgeClient) -> Result<splat_render::SceneEffects, splat_bridge::BridgeError>,
    emit: &(dyn Fn(WorkerEvent) + Sync),
    reload_hybrid: bool,
) {
    let res = BridgeClient::new(url).and_then(|c| op(&c));
    match res {
        Ok(fx) => {
            emit(WorkerEvent::BridgeEffectsUpdated(fx));
            if reload_hybrid {
                emit(WorkerEvent::BridgeHybridReloadNeeded);
            }
        }
        Err(e) => emit(WorkerEvent::ConfigSaveFailed(e.to_string())),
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
        let g = splat_core::Gaussians3D {
            means: vec![[0.0, 0.0, 2.0]],
            scales: vec![[0.1, 0.1, 0.1]],
            quats: vec![[1.0, 0.0, 0.0, 0.0]],
            colors_lin: vec![[0.5, 0.5, 0.5]],
            opacities: vec![0.9],
        };
        let mut spv =
            splat_core::pack_gaussians_to_spv1(&g, 640, 480, 500.0, DEFAULT_SPV1_LIMIT).unwrap();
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
}
