//! Background worker thread for downloads, ONNX inference, atomic exports, and MP4 encoding.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const WORKER_DROP_JOIN_TIMEOUT: Duration = Duration::from_millis(500);

use splat_core::{
    export_metric_ply, read_image, validate_image_header as core_validate_image_header,
};
use splat_infer::{InferError, InferenceEngine};
use splat_models::{
    ComputeDevice, DownloadProgress, ModelError, ModelId, ModelState, ModelStore, UserConfig,
};
use splat_render::{create_headless_device, SplatRenderer};
use splat_video::{export_loop_mp4, VideoError};

use crate::mask_canvas::downscale_rgb_preview;
use crate::state::{
    ActiveTask, AppMode, ExportKind, WorkerCommand, WorkerEvent, DEFAULT_SPLAT_LIMIT,
    EXAMPLE_WEBP_BYTES, PREVIEW_MAX_EDGE,
};

/// Fast header-only validation rejecting unsupported formats and >32 MP photos before queuing.
pub fn validate_image_header(path: &Path) -> Result<(u32, u32), String> {
    core_validate_image_header(path).map_err(|e| e.to_string())
}

/// Resolve the directory containing `manifest.json` relative to an executable directory.
///
/// Checks `exe_dir/manifest.json` first (Windows/standalone layout), then
/// `exe_dir/../Resources/manifest.json` (macOS `.app` bundle layout).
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

    let candidate_dirs = dev_installer_candidate_dirs();
    for dir in candidate_dirs {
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
        Self::spawn_with_loop(move |cmd_rx, event_tx| {
            worker_loop(cmd_rx, event_tx, egui_ctx, gpu);
        })
    }

    fn spawn_with_loop(
        loop_fn: impl FnOnce(mpsc::Receiver<(WorkerCommand, Arc<AtomicBool>)>, mpsc::Sender<WorkerEvent>)
            + Send
            + 'static,
    ) -> Self {
        let data_dir = resolve_data_dir();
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

    /// Return the user data directory path (`%LOCALAPPDATA%\SplatStudio` on Windows, `~/Library/Application Support/SplatStudio` on macOS).
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Enqueue a command on the background worker with a fresh cancellation token.
    pub fn send(&mut self, cmd: WorkerCommand) {
        if let Some(tx) = &self.cmd_tx {
            let cancel = Arc::new(AtomicBool::new(false));
            self.active_cancel = Some(Arc::clone(&cancel));
            let _ = tx.send((cmd, cancel));
        }
    }

    /// Signal cooperative cancellation for the currently running background task.
    pub fn cancel_active(&self) {
        if let Some(cancel) = &self.active_cancel {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Signal cancellation and close the worker command channel without blocking.
    pub fn request_shutdown(&mut self) {
        self.cancel_active();
        drop(self.cmd_tx.take());
    }

    /// Wait up to `timeout` for the worker to exit, joining if finished or detaching if blocked.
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
            // Detach a worker stuck in native FFI/I/O so the UI thread never deadlocks on quit.
            let _ = self.join_handle.take();
            false
        }
    }

    /// Drain the next pending worker event without blocking.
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
            }
            WorkerCommand::SetComputeDevice(device) => {
                handle_set_compute_device(device, &emit);
            }
            WorkerCommand::ImportModelsFolder(folder) => {
                handle_import_folder(&folder, &emit);
            }
            WorkerCommand::LoadPreview(path) => {
                handle_load_preview(&path, &emit);
            }
            WorkerCommand::SegmentPhoto {
                path,
                compute_device,
            } => {
                handle_segment_photo(&path, compute_device, &emit, &cancel);
            }
            WorkerCommand::ReconstructLayered {
                segment,
                edited_mask,
                settings,
                splat_limit,
                compute_device,
            } => {
                handle_reconstruct_layered(
                    &segment,
                    &edited_mask,
                    &settings,
                    splat_limit,
                    compute_device,
                    &emit,
                    &cancel,
                );
            }
            WorkerCommand::ReconstructFull {
                path,
                compute_device,
            } => {
                handle_reconstruct_full(&path, DEFAULT_SPLAT_LIMIT, compute_device, &emit, &cancel);
            }
            WorkerCommand::ExportSplat { scene, out_path } => {
                handle_export_splat(&scene, &out_path, &emit);
            }
            WorkerCommand::ExportPly {
                merged,
                width,
                height,
                focal,
                out_path,
            } => {
                handle_export_ply(&merged, width, height, focal, &out_path, &emit);
            }
            WorkerCommand::ExportMp4 {
                scene,
                out_path,
                config,
            } => {
                handle_export_mp4(gpu.as_ref(), &scene, &out_path, &config, &emit, &cancel);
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
    let compute_device = store
        .load_user_config()
        .map(|cfg| cfg.compute_device)
        .unwrap_or_default();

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
        Err(err) => {
            emit(WorkerEvent::PreviewFailed(err.to_string()));
        }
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

fn handle_reconstruct_layered(
    segment: &splat_infer::SegmentResult,
    edited_mask: &splat_core::GrayImage,
    settings: &splat_core::MaskSettings,
    splat_limit: usize,
    compute_device: ComputeDevice,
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
        Ok(result) => emit(WorkerEvent::SceneFinished {
            mode: AppMode::SubjectFocus,
            result,
        }),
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
        Ok(result) => emit(WorkerEvent::SceneFinished {
            mode: AppMode::FullScene,
            result,
        }),
        Err(InferError::Cancelled) => emit(WorkerEvent::TaskCancelled(ActiveTask::Reconstructing)),
        Err(err) => emit(WorkerEvent::TaskFailed {
            task: ActiveTask::Reconstructing,
            error: err.to_string(),
            media_feature_pack_missing: false,
        }),
    }
}

fn handle_export_splat(
    scene: &splat_core::PackedScene,
    out_path: &Path,
    emit: &(dyn Fn(WorkerEvent) + Sync),
) {
    if let Err(err) = write_splat_atomic(&scene.splat_bytes, out_path) {
        emit(WorkerEvent::TaskFailed {
            task: ActiveTask::ExportingSplat,
            error: err,
            media_feature_pack_missing: false,
        });
    } else {
        emit(WorkerEvent::ExportFinished {
            kind: ExportKind::Splat,
            path: out_path.to_path_buf(),
        });
    }
}

fn write_splat_atomic(bytes: &[u8], out_path: &Path) -> Result<(), String> {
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
            .map_err(|e| format!("Write .splat failed: {e}"))?;
        writer
            .flush()
            .map_err(|e| format!("Flush .splat failed: {e}"))?;
        writer
            .into_inner()
            .map_err(|e| format!("Flush .splat failed: {e}"))?
            .sync_all()
            .map_err(|e| format!("Sync .splat failed: {e}"))?;
    }
    fs::rename(&tmp_path, out_path).map_err(|e| format!("Rename .splat failed: {e}"))?;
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
    if let Err(err) = write_ply_atomic(merged, width, height, focal, out_path) {
        emit(WorkerEvent::TaskFailed {
            task: ActiveTask::ExportingPly,
            error: err,
            media_feature_pack_missing: false,
        });
    } else {
        emit(WorkerEvent::ExportFinished {
            kind: ExportKind::Ply,
            path: out_path.to_path_buf(),
        });
    }
}

fn write_ply_atomic(
    merged: &splat_core::Gaussians3D,
    width: u32,
    height: u32,
    focal: f32,
    out_path: &Path,
) -> Result<(), String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Create folder failed: {e}"))?;
        }
    }
    let tmp_path = temp_path_for(out_path);
    let _ = fs::remove_file(&tmp_path);
    let mut guard = TempGuard::new(tmp_path.clone());
    export_metric_ply(merged, focal, width, height, &tmp_path)
        .map_err(|e| format!("PLY export failed: {e}"))?;
    fs::rename(&tmp_path, out_path).map_err(|e| format!("Rename .ply failed: {e}"))?;
    guard.disarm();
    Ok(())
}

fn handle_export_mp4(
    gpu: Option<&(wgpu::Device, wgpu::Queue)>,
    scene: &splat_core::PackedScene,
    out_path: &Path,
    config: &splat_video::VideoConfig,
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
                    error: format!("No wgpu device available for video export: {err}"),
                    media_feature_pack_missing: false,
                });
                return;
            }
        },
    };

    let mut offscreen_renderer = SplatRenderer::new(device, wgpu::TextureFormat::Rgba8Unorm);
    offscreen_renderer.upload_scene(device, queue, scene);

    match export_loop_mp4(
        device,
        queue,
        &offscreen_renderer,
        scene,
        out_path,
        config,
        &|done, total| {
            emit(WorkerEvent::VideoProgress {
                done_frames: done,
                total_frames: total,
            });
        },
        cancel,
    ) {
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

    struct TestTempDir(PathBuf);

    impl TestTempDir {
        fn new(tag: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("splat_app_worker_{tag}_{}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp test dir");
            Self(path)
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn handle_load_preview_emits_preview_failed_on_error() {
        let missing = std::env::temp_dir().join("splat_app_missing_preview_file_xyz.png");
        let events = Mutex::new(Vec::new());
        handle_load_preview(&missing, &|ev| events.lock().unwrap().push(ev));
        let evs = events.into_inner().unwrap();
        assert_eq!(evs.len(), 1);
        assert!(
            matches!(&evs[0], WorkerEvent::PreviewFailed(msg) if !msg.is_empty()),
            "expected PreviewFailed, got {evs:?}"
        );
    }

    #[test]
    fn resolve_manifest_dir_prefers_sibling_then_macos_bundle_resources() {
        let tmp = TestTempDir::new("manifest_lookup");

        // (a) Windows/standalone layout: manifest.json next to executable.
        let standalone_bin = tmp.0.join("standalone").join("bin");
        fs::create_dir_all(&standalone_bin).expect("create standalone bin");
        fs::write(standalone_bin.join("manifest.json"), "{}").expect("write sibling manifest");
        assert_eq!(
            resolve_manifest_dir_from_exe(&standalone_bin),
            Some(standalone_bin.clone())
        );

        // Sibling takes precedence even when ../Resources/manifest.json also exists.
        let standalone_resources = tmp.0.join("standalone").join("Resources");
        fs::create_dir_all(&standalone_resources).expect("create standalone resources");
        fs::write(standalone_resources.join("manifest.json"), "{}")
            .expect("write standalone resources manifest");
        assert_eq!(
            resolve_manifest_dir_from_exe(&standalone_bin),
            Some(standalone_bin)
        );

        // (b) macOS .app bundle layout: Contents/MacOS/ -> Contents/Resources/manifest.json.
        let bundle_contents = tmp.0.join("Splat Studio.app").join("Contents");
        let macos_dir = bundle_contents.join("MacOS");
        let resources_dir = bundle_contents.join("Resources");
        fs::create_dir_all(&macos_dir).expect("create Contents/MacOS");
        fs::create_dir_all(&resources_dir).expect("create Contents/Resources");
        fs::write(resources_dir.join("manifest.json"), "{}").expect("write bundle manifest");
        assert_eq!(
            resolve_manifest_dir_from_exe(&macos_dir),
            Some(resources_dir)
        );

        // (c) Empty directory without manifest.json anywhere returns None.
        let empty_dir = tmp.0.join("empty").join("bin");
        fs::create_dir_all(&empty_dir).expect("create empty dir");
        assert_eq!(resolve_manifest_dir_from_exe(&empty_dir), None);
    }

    #[test]
    fn shutdown_with_timeout_detaches_blocked_worker_without_freezing() {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let gate_worker = Arc::clone(&gate);
        let mut handle = WorkerHandle::spawn_with_loop(move |_cmd_rx, _event_tx| {
            let (lock, cvar) = &*gate_worker;
            let mut release = lock.lock().unwrap();
            while !*release {
                release = cvar.wait(release).unwrap();
            }
        });

        let t0 = Instant::now();
        let joined = handle.shutdown_with_timeout(Duration::from_millis(50));
        let elapsed = t0.elapsed();
        assert!(
            !joined,
            "blocked worker should time out instead of hanging drop"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "shutdown_with_timeout took too long: {elapsed:?}"
        );

        // Release the blocked background thread cleanly before test exit.
        {
            let (lock, cvar) = &*gate;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        }
    }

    #[test]
    fn idle_worker_shutdown_joins_cleanly() {
        let mut handle = WorkerHandle::spawn(None, None);
        assert!(handle.shutdown_with_timeout(Duration::from_secs(1)));
    }
}
