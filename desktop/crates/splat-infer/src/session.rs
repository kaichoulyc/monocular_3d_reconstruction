//! ONNX Runtime session builder, GPU/CPU fallback policy, and runner traits.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

use ndarray::ArrayView4;
use ort::environment::Environment;
use ort::ep;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::session::{RunOptions, Session, SessionInputs, SessionOutputs};
use ort::value::{Tensor, TensorRef};
use splat_core::CoreError;
use splat_models::ModelId;
use thiserror::Error;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Execution device currently active or reported after inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionDevice {
    DirectMl,
    CoreMl,
    CpuDefault,
    CpuForced,
    CpuFallback(String),
}

impl ExecutionDevice {
    /// Return the primary GPU execution device for the current target OS.
    pub fn platform_gpu() -> Self {
        #[cfg(target_os = "windows")]
        {
            Self::DirectMl
        }
        #[cfg(target_os = "macos")]
        {
            Self::CoreMl
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            Self::CpuDefault
        }
    }

    /// Return the default execution device used by the platform's default pipeline policies.
    pub fn platform_default() -> Self {
        #[cfg(target_os = "windows")]
        {
            Self::DirectMl
        }
        #[cfg(not(target_os = "windows"))]
        {
            Self::CpuDefault
        }
    }

    /// Return `true` when this device represents hardware GPU acceleration (`DirectMl` or `CoreMl`).
    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::DirectMl | Self::CoreMl)
    }
}

/// Execution provider backend requested for an individual ONNX session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpBackend {
    DirectMl,
    CoreMl,
    Cpu,
}

impl EpBackend {
    /// Return the primary GPU execution provider backend for the current target OS.
    pub fn platform_gpu() -> Self {
        #[cfg(target_os = "windows")]
        {
            Self::DirectMl
        }
        #[cfg(target_os = "macos")]
        {
            Self::CoreMl
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            Self::Cpu
        }
    }

    /// Return `true` when this backend targets GPU execution (`DirectMl` or `CoreMl`).
    pub fn is_gpu(self) -> bool {
        matches!(self, Self::DirectMl | Self::CoreMl)
    }
}

/// Policy controlling Execution Provider selection for an ONNX model stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelEpPolicy {
    /// Attempt the platform GPU EP first; if session creation or execution fails, fall back to CPU EP.
    #[default]
    GpuWithCpuFallback,
    /// Always route this model directly to CPU EP without attempting GPU acceleration.
    ForceCpu,
}

/// Backward-compatible alias for [`ModelEpPolicy`].
pub type LamaEpPolicy = ModelEpPolicy;

/// Errors produced during ONNX Runtime initialization, model loading, or pipeline execution.
#[derive(Debug, Error)]
pub enum InferError {
    #[error("inference cancelled")]
    Cancelled,

    #[error(transparent)]
    Core(#[from] CoreError),

    #[error("required model {model} missing at {path}: {reason}")]
    ModelMissing {
        model: ModelId,
        path: PathBuf,
        reason: String,
    },

    #[error("ONNX Runtime error: {0}")]
    Runtime(String),

    #[error("invalid ONNX tensor output: {0}")]
    InvalidOutput(String),
}

impl InferError {
    /// Returns `true` when falling back from GPU EP to CPU EP makes sense.
    pub(crate) fn is_fallback_eligible(&self) -> bool {
        matches!(self, Self::Runtime(_) | Self::InvalidOutput(_))
    }
}

/// Validate BiRefNet raw logit tensor length and finiteness (`InferError::InvalidOutput` is fallback-eligible).
pub(crate) fn validate_birefnet_output(
    data: &[f32],
    expected_len: usize,
) -> Result<(), InferError> {
    if data.len() != expected_len {
        return Err(InferError::InvalidOutput(format!(
            "BiRefNet output has {} elements, expected {expected_len}",
            data.len()
        )));
    }
    if !data.iter().all(|v| v.is_finite()) {
        return Err(InferError::InvalidOutput(
            "BiRefNet output contains non-finite values".to_string(),
        ));
    }
    Ok(())
}

/// Validate LaMa raw RGB tensor length and finiteness (`InferError::InvalidOutput` is fallback-eligible).
pub(crate) fn validate_lama_output(data: &[f32], expected_len: usize) -> Result<(), InferError> {
    if data.len() != expected_len {
        return Err(InferError::InvalidOutput(format!(
            "LaMa output has {} elements, expected {expected_len}",
            data.len()
        )));
    }
    if !data.iter().all(|v| v.is_finite()) {
        return Err(InferError::InvalidOutput(
            "LaMa output contains non-finite values".to_string(),
        ));
    }
    Ok(())
}

/// Validate MoGe-2 raw tensor shapes and finiteness (`InferError::InvalidOutput` is fallback-eligible).
pub(crate) fn validate_moge_slices(
    points: &[f32],
    normals: &[f32],
    mask: &[f32],
    raw_h: u32,
    raw_w: u32,
    metric_scale: f32,
) -> Result<(), InferError> {
    if raw_h == 0 || raw_w == 0 {
        return Err(InferError::InvalidOutput(format!(
            "MoGe-2 output has zero spatial dimensions ({raw_h}x{raw_w})"
        )));
    }
    let raw_n = (raw_h as usize)
        .checked_mul(raw_w as usize)
        .ok_or_else(|| InferError::InvalidOutput("MoGe-2 spatial dimensions overflow".into()))?;
    let expected_vec = raw_n
        .checked_mul(3)
        .ok_or_else(|| InferError::InvalidOutput("MoGe-2 tensor length overflow".into()))?;
    if points.len() != expected_vec {
        return Err(InferError::InvalidOutput(format!(
            "MoGe-2 points len {} != expected {expected_vec}",
            points.len()
        )));
    }
    if normals.len() != expected_vec {
        return Err(InferError::InvalidOutput(format!(
            "MoGe-2 normal len {} != expected {expected_vec}",
            normals.len()
        )));
    }
    if !mask.is_empty() && mask.len() != raw_n {
        return Err(InferError::InvalidOutput(format!(
            "MoGe-2 mask len {} != expected {raw_n}",
            mask.len()
        )));
    }
    if !points.iter().all(|v| v.is_finite()) {
        return Err(InferError::InvalidOutput(
            "MoGe-2 points output contains non-finite values".to_string(),
        ));
    }
    if !normals.iter().all(|v| v.is_finite()) {
        return Err(InferError::InvalidOutput(
            "MoGe-2 normal output contains non-finite values".to_string(),
        ));
    }
    if !mask.iter().all(|v| v.is_finite()) {
        return Err(InferError::InvalidOutput(
            "MoGe-2 mask output contains non-finite values".to_string(),
        ));
    }
    if !metric_scale.is_finite() {
        return Err(InferError::InvalidOutput(format!(
            "MoGe-2 metric_scale is non-finite ({metric_scale})"
        )));
    }
    Ok(())
}

/// Validate a [`MogeRawOutput`] struct using [`validate_moge_slices`].
pub(crate) fn validate_moge_output(raw: &MogeRawOutput) -> Result<(), InferError> {
    validate_moge_slices(
        &raw.points,
        &raw.normals,
        &raw.mask,
        raw.raw_hw.0,
        raw.raw_hw.1,
        raw.metric_scale,
    )
}

/// Raw outputs produced by `moge2.onnx` before `splat_core::moge_postprocess`.
#[derive(Debug, Clone, PartialEq)]
pub struct MogeRawOutput {
    pub points: Vec<f32>,
    pub normals: Vec<f32>,
    pub mask: Vec<f32>,
    pub raw_hw: (u32, u32),
    pub metric_scale: f32,
}

/// Single-model inference session trait, dropped immediately when a stage finishes.
pub trait ModelSession: Send {
    /// Run BiRefNet matting on `[1, 3, H, W]` ImageNet-normalized RGB input; returns `[H * W]` logits.
    fn run_birefnet(
        &mut self,
        input_nchw: &[f32],
        height: u32,
        width: u32,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, InferError>;

    /// Run LaMa inpainting on `[1, 3, H, W]` image and `[1, 1, H, W]` mask; returns `[3 * H * W]` NCHW RGB `[0, 1]`.
    fn run_lama(
        &mut self,
        image_nchw: &[f32],
        mask_nchw: &[f32],
        height: u32,
        width: u32,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, InferError>;

    /// Run MoGe-2 geometry estimation on `[1, 3, H, W]` RGB `[0, 1]` and scalar `num_tokens`.
    fn run_moge2(
        &mut self,
        image_nchw: &[f32],
        height: u32,
        width: u32,
        num_tokens: u32,
        cancel: &AtomicBool,
    ) -> Result<MogeRawOutput, InferError>;
}

/// Factory creating one ONNX session per stage on GPU (DirectML/CoreML) or CPU EP.
pub trait SessionRunner: Send + Sync {
    /// Load `model` from `model_path` using the requested execution provider backend.
    fn open_session(
        &self,
        model: ModelId,
        model_path: &Path,
        backend: EpBackend,
        cancel: &AtomicBool,
    ) -> Result<Box<dyn ModelSession>, InferError>;
}

/// Default production [`SessionRunner`] backed by `ort` (ONNX Runtime + DirectML/CoreML/CPU).
#[derive(Debug, Default, Clone)]
pub struct OrtSessionRunner {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    coreml_cache_dir: Option<PathBuf>,
}

impl OrtSessionRunner {
    /// Construct an [`OrtSessionRunner`] configured with a CoreML compiled-model cache directory.
    pub fn with_coreml_cache_dir(cache_dir: PathBuf) -> Self {
        Self {
            coreml_cache_dir: Some(cache_dir),
        }
    }
}

fn ort_environment() -> Result<&'static Environment, InferError> {
    let env_res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("SplatStudio")
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    });
    env_res
        .as_ref()
        .map_err(|msg| InferError::Runtime(format!("failed to initialize ORT environment: {msg}")))
}

impl SessionRunner for OrtSessionRunner {
    fn open_session(
        &self,
        model: ModelId,
        model_path: &Path,
        backend: EpBackend,
        cancel: &AtomicBool,
    ) -> Result<Box<dyn ModelSession>, InferError> {
        if cancel.load(Ordering::Relaxed) {
            return Err(InferError::Cancelled);
        }
        if !model_path.is_file() {
            return Err(InferError::ModelMissing {
                model,
                path: model_path.to_path_buf(),
                reason: "ONNX file not found on disk".to_string(),
            });
        }

        let env = ort_environment()?;
        let mut builder = Session::builder(env)
            .map_err(|e| InferError::Runtime(format!("Session::builder failed: {e}")))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| InferError::Runtime(format!("auto device policy failed: {e}")))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| InferError::Runtime(format!("optimization level failed: {e}")))?;

        match backend {
            EpBackend::DirectMl => {
                #[cfg(target_os = "windows")]
                {
                    let dml = ep::DirectML::default()
                        .with_device_filter(ep::directml::DeviceFilter::Gpu)
                        .with_performance_preference(
                            ep::directml::PerformancePreference::HighPerformance,
                        )
                        .build()
                        .error_on_failure();
                    builder = builder
                        .with_memory_pattern(false)
                        .map_err(|e| {
                            InferError::Runtime(format!("disable mem pattern failed: {e}"))
                        })?
                        .with_execution_providers([dml])
                        .map_err(|e| {
                            InferError::Runtime(format!("DirectML EP unavailable for {model}: {e}"))
                        })?;
                }
                #[cfg(not(target_os = "windows"))]
                {
                    return Err(InferError::Runtime(
                        "DirectML EP is only supported on Windows".to_string(),
                    ));
                }
            }
            EpBackend::CoreMl => {
                #[cfg(target_os = "macos")]
                {
                    let mut coreml = ep::CoreML::default()
                        .with_compute_units(ep::coreml::ComputeUnits::CPUAndGPU)
                        .with_model_format(ep::coreml::ModelFormat::MLProgram);
                    if let Some(cache_dir) = &self.coreml_cache_dir {
                        std::fs::create_dir_all(cache_dir).map_err(|e| {
                            InferError::Runtime(format!(
                                "failed to create CoreML cache dir {}: {e}",
                                cache_dir.display()
                            ))
                        })?;
                        coreml = coreml.with_model_cache_dir(cache_dir.display());
                    }
                    let coreml_ep = coreml.build().error_on_failure();
                    builder = builder.with_execution_providers([coreml_ep]).map_err(|e| {
                        InferError::Runtime(format!("CoreML EP unavailable for {model}: {e}"))
                    })?;
                }
                #[cfg(not(target_os = "macos"))]
                {
                    return Err(InferError::Runtime(
                        "CoreML EP is only supported on macOS".to_string(),
                    ));
                }
            }
            EpBackend::Cpu => {
                let cpu = ep::CPU::default().with_arena_allocator(true).build();
                builder = builder.with_execution_providers([cpu]).map_err(|e| {
                    InferError::Runtime(format!("CPU EP registration failed for {model}: {e}"))
                })?;
            }
        }

        if cancel.load(Ordering::Relaxed) {
            return Err(InferError::Cancelled);
        }
        let canceler = builder.canceler();
        let done = (Mutex::new(false), Condvar::new());
        let res = std::thread::scope(|s| {
            let _watcher = s.spawn(|| {
                let mut guard = done.0.lock().unwrap_or_else(|e| e.into_inner());
                while !*guard {
                    if cancel.load(Ordering::Relaxed) {
                        let _ = canceler.cancel();
                        break;
                    }
                    let (next, _) = done
                        .1
                        .wait_timeout(guard, Duration::from_millis(25))
                        .unwrap_or_else(|e| e.into_inner());
                    guard = next;
                }
            });
            let out = builder.commit_from_file(model_path);
            *done.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
            done.1.notify_all();
            out
        });
        if cancel.load(Ordering::Relaxed) {
            return Err(InferError::Cancelled);
        }
        let session = res.map_err(|e| {
            InferError::Runtime(format!(
                "failed to create ORT session for {model} on {backend:?}: {e}"
            ))
        })?;
        Ok(Box::new(OrtModelSession { session }))
    }
}

struct OrtModelSession {
    session: Session,
}

fn run_with_cancel<'i, 'v: 'i, T, const N: usize>(
    session: &mut Session,
    inputs: impl Into<SessionInputs<'i, 'v, N>>,
    cancel: &AtomicBool,
    stage_name: &str,
    extract: impl FnOnce(SessionOutputs<'_>) -> Result<T, InferError>,
) -> Result<T, InferError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(InferError::Cancelled);
    }
    let run_options = RunOptions::new()
        .map_err(|e| InferError::Runtime(format!("{stage_name} RunOptions failed: {e}")))?;
    let done = (Mutex::new(false), Condvar::new());
    let res = std::thread::scope(|s| {
        let _watcher = s.spawn(|| {
            let mut guard = done.0.lock().unwrap_or_else(|e| e.into_inner());
            while !*guard {
                if cancel.load(Ordering::Relaxed) {
                    let _ = run_options.terminate();
                    break;
                }
                let (next, _) = done
                    .1
                    .wait_timeout(guard, Duration::from_millis(25))
                    .unwrap_or_else(|e| e.into_inner());
                guard = next;
            }
        });
        let out = session.run_with_options(inputs, &run_options);
        *done.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        done.1.notify_all();
        out
    });
    if cancel.load(Ordering::Relaxed) {
        return Err(InferError::Cancelled);
    }
    match res {
        Ok(outputs) => extract(outputs),
        Err(e) => Err(InferError::Runtime(format!("{stage_name} run failed: {e}"))),
    }
}

impl ModelSession for OrtModelSession {
    fn run_birefnet(
        &mut self,
        input_nchw: &[f32],
        height: u32,
        width: u32,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, InferError> {
        let shape = (1usize, 3usize, height as usize, width as usize);
        let view = ArrayView4::from_shape(shape, input_nchw)
            .map_err(|e| InferError::InvalidOutput(format!("BiRefNet input shape: {e}")))?;
        let tensor = TensorRef::from_array_view(view)
            .map_err(|e| InferError::Runtime(format!("BiRefNet TensorRef: {e}")))?;

        run_with_cancel(
            &mut self.session,
            ort::inputs! { "input" => tensor },
            cancel,
            "BiRefNet",
            |outputs| {
                let out_val = outputs
                    .get("output")
                    .or_else(|| (outputs.len() > 0).then(|| &outputs[0]))
                    .ok_or_else(|| {
                        InferError::InvalidOutput("BiRefNet returned zero outputs".into())
                    })?;

                let (_out_shape, data) = out_val.try_extract_tensor::<f32>().map_err(|e| {
                    InferError::InvalidOutput(format!("BiRefNet extract output: {e}"))
                })?;
                let expected = (height as usize) * (width as usize);
                validate_birefnet_output(data, expected)?;
                Ok(data.to_vec())
            },
        )
    }

    fn run_lama(
        &mut self,
        image_nchw: &[f32],
        mask_nchw: &[f32],
        height: u32,
        width: u32,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, InferError> {
        let h = height as usize;
        let w = width as usize;
        let img_view = ArrayView4::from_shape((1usize, 3usize, h, w), image_nchw)
            .map_err(|e| InferError::InvalidOutput(format!("LaMa image input shape: {e}")))?;
        let msk_view = ArrayView4::from_shape((1usize, 1usize, h, w), mask_nchw)
            .map_err(|e| InferError::InvalidOutput(format!("LaMa mask input shape: {e}")))?;

        let img_t = TensorRef::from_array_view(img_view)
            .map_err(|e| InferError::Runtime(format!("LaMa image TensorRef: {e}")))?;
        let msk_t = TensorRef::from_array_view(msk_view)
            .map_err(|e| InferError::Runtime(format!("LaMa mask TensorRef: {e}")))?;

        run_with_cancel(
            &mut self.session,
            ort::inputs! { "image" => img_t, "mask" => msk_t },
            cancel,
            "LaMa",
            |outputs| {
                let out_val = outputs
                    .get("inpainted")
                    .or_else(|| (outputs.len() > 0).then(|| &outputs[0]))
                    .ok_or_else(|| {
                        InferError::InvalidOutput("LaMa returned zero outputs".into())
                    })?;

                let (_out_shape, data) = out_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| InferError::InvalidOutput(format!("LaMa extract output: {e}")))?;
                let expected = 3 * h * w;
                validate_lama_output(data, expected)?;
                Ok(data.to_vec())
            },
        )
    }

    fn run_moge2(
        &mut self,
        image_nchw: &[f32],
        height: u32,
        width: u32,
        num_tokens: u32,
        cancel: &AtomicBool,
    ) -> Result<MogeRawOutput, InferError> {
        let img_view = ArrayView4::from_shape(
            (1usize, 3usize, height as usize, width as usize),
            image_nchw,
        )
        .map_err(|e| InferError::InvalidOutput(format!("MoGe-2 image input shape: {e}")))?;
        let img_t = TensorRef::from_array_view(img_view)
            .map_err(|e| InferError::Runtime(format!("MoGe-2 image TensorRef: {e}")))?;
        let ntok_t = Tensor::from_array(((), vec![i64::from(num_tokens)]))
            .map_err(|e| InferError::Runtime(format!("MoGe-2 num_tokens Tensor: {e}")))?;

        run_with_cancel(
            &mut self.session,
            ort::inputs! { "image" => img_t, "num_tokens" => ntok_t },
            cancel,
            "MoGe-2",
            |outputs| {
                let points_val = outputs.get("points").ok_or_else(|| {
                    InferError::InvalidOutput("MoGe-2 missing 'points' output".into())
                })?;
                let normal_val = outputs.get("normal").ok_or_else(|| {
                    InferError::InvalidOutput("MoGe-2 missing 'normal' output".into())
                })?;
                let mask_val = outputs.get("mask").ok_or_else(|| {
                    InferError::InvalidOutput("MoGe-2 missing 'mask' output".into())
                })?;
                let scale_val = outputs.get("metric_scale").ok_or_else(|| {
                    InferError::InvalidOutput("MoGe-2 missing 'metric_scale' output".into())
                })?;

                let (pts_shape, pts_data) =
                    points_val.try_extract_tensor::<f32>().map_err(|e| {
                        InferError::InvalidOutput(format!("MoGe-2 points extract: {e}"))
                    })?;
                if pts_shape.len() != 4 || pts_shape[0] != 1 || pts_shape[3] != 3 {
                    return Err(InferError::InvalidOutput(format!(
                        "unexpected MoGe-2 points shape {pts_shape:?}"
                    )));
                }
                let raw_h = u32::try_from(pts_shape[1]).map_err(|_| {
                    InferError::InvalidOutput(format!("invalid raw_h {}", pts_shape[1]))
                })?;
                let raw_w = u32::try_from(pts_shape[2]).map_err(|_| {
                    InferError::InvalidOutput(format!("invalid raw_w {}", pts_shape[2]))
                })?;
                let raw_n = (raw_h as usize) * (raw_w as usize);

                let (nrm_shape, nrm_data) =
                    normal_val.try_extract_tensor::<f32>().map_err(|e| {
                        InferError::InvalidOutput(format!("MoGe-2 normal extract: {e}"))
                    })?;
                if nrm_data.len() != raw_n * 3 {
                    return Err(InferError::InvalidOutput(format!(
                        "MoGe-2 normal shape {nrm_shape:?} len {} != expected {}",
                        nrm_data.len(),
                        raw_n * 3
                    )));
                }

                let (_msk_shape, msk_data) = mask_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| InferError::InvalidOutput(format!("MoGe-2 mask extract: {e}")))?;
                if msk_data.len() != raw_n {
                    return Err(InferError::InvalidOutput(format!(
                        "MoGe-2 mask len {} != expected {raw_n}",
                        msk_data.len()
                    )));
                }

                let metric_scale = scale_val.try_extract_scalar::<f32>().map_err(|e| {
                    InferError::InvalidOutput(format!("MoGe-2 metric_scale extract: {e}"))
                })?;

                validate_moge_slices(pts_data, nrm_data, msk_data, raw_h, raw_w, metric_scale)?;

                Ok(MogeRawOutput {
                    points: pts_data.to_vec(),
                    normals: nrm_data.to_vec(),
                    mask: msk_data.to_vec(),
                    raw_hw: (raw_h, raw_w),
                    metric_scale,
                })
            },
        )
    }
}
