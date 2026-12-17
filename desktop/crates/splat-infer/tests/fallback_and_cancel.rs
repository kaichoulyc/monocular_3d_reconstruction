use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use image::{DynamicImage, ImageFormat, RgbImage as ImgRgb};
use splat_core::{
    moge_postprocess, moge_preprocess, read_image, CoreError, GrayImage, MaskSettings, RgbImage,
    MOGE_DEFAULT_TOKENS,
};
use splat_infer::{
    ComputeDevice, EpBackend, ExecutionDevice, InferError, InferenceEngine, LamaEpPolicy,
    ModelEpPolicy, ModelSession, MogeRawOutput, OrtSessionRunner, PipelineEvent, SegmentResult,
    SessionRunner,
};
use splat_models::{ModelId, ModelStore};

#[derive(Debug, Clone, PartialEq, Eq)]
struct Invocation {
    model: ModelId,
    backend: EpBackend,
    width: u32,
    height: u32,
}

#[derive(Debug, Default)]
struct FakeConfig {
    fail_open_dml: Vec<ModelId>,
    fail_run_dml: Vec<ModelId>,
    fail_all_dml: bool,
    nan_dml: Vec<ModelId>,
    nan_cpu: Vec<ModelId>,
    nan_moge_metric_scale_dml: bool,
    cancel_on_lama: Option<Arc<AtomicBool>>,
}

struct FakeRunner {
    cfg: FakeConfig,
    invocations: Mutex<Vec<Invocation>>,
    active_sessions: AtomicUsize,
    peak_sessions: AtomicUsize,
}

impl FakeRunner {
    fn new(cfg: FakeConfig) -> Self {
        Self {
            cfg,
            invocations: Mutex::new(Vec::new()),
            active_sessions: AtomicUsize::new(0),
            peak_sessions: AtomicUsize::new(0),
        }
    }

    fn record_invocation(&self, model: ModelId, backend: EpBackend, width: u32, height: u32) {
        self.invocations.lock().unwrap().push(Invocation {
            model,
            backend,
            width,
            height,
        });
    }

    fn invocations(&self) -> Vec<Invocation> {
        self.invocations.lock().unwrap().clone()
    }

    fn peak_sessions(&self) -> usize {
        self.peak_sessions.load(Ordering::SeqCst)
    }

    fn active_sessions(&self) -> usize {
        self.active_sessions.load(Ordering::SeqCst)
    }
}

struct FakeSession {
    runner: Arc<FakeRunner>,
    model: ModelId,
    backend: EpBackend,
}

impl Drop for FakeSession {
    fn drop(&mut self) {
        self.runner.active_sessions.fetch_sub(1, Ordering::SeqCst);
    }
}

impl FakeSession {
    fn enter(runner: Arc<FakeRunner>, model: ModelId, backend: EpBackend) -> Self {
        let cur = runner.active_sessions.fetch_add(1, Ordering::SeqCst) + 1;
        runner.peak_sessions.fetch_max(cur, Ordering::SeqCst);
        Self {
            runner,
            model,
            backend,
        }
    }
}

impl ModelSession for FakeSession {
    fn run_birefnet(
        &mut self,
        input_nchw: &[f32],
        height: u32,
        width: u32,
    ) -> Result<Vec<f32>, InferError> {
        assert_eq!(input_nchw.len(), (3 * height * width) as usize);
        self.runner
            .record_invocation(self.model, self.backend, width, height);
        if self.backend.is_gpu()
            && (self.runner.cfg.fail_all_dml
                || self.runner.cfg.fail_run_dml.contains(&ModelId::BiRefNet))
        {
            return Err(InferError::Runtime("BiRefNet GPU run failure".into()));
        }
        let n = (height * width) as usize;
        let mut logits = vec![-6.0f32; n];
        for y in (height / 4)..(3 * height / 4) {
            for x in (width / 4)..(3 * width / 4) {
                logits[(y * width + x) as usize] = 6.0;
            }
        }
        let emit_nan = (self.backend.is_gpu()
            && self.runner.cfg.nan_dml.contains(&ModelId::BiRefNet))
            || (self.backend == EpBackend::Cpu
                && self.runner.cfg.nan_cpu.contains(&ModelId::BiRefNet));
        if emit_nan && !logits.is_empty() {
            logits[0] = f32::NAN;
        }
        Ok(logits)
    }

    fn run_lama(
        &mut self,
        image_nchw: &[f32],
        mask_nchw: &[f32],
        height: u32,
        width: u32,
    ) -> Result<Vec<f32>, InferError> {
        assert_eq!(image_nchw.len(), (3 * height * width) as usize);
        assert_eq!(mask_nchw.len(), (height * width) as usize);
        self.runner
            .record_invocation(self.model, self.backend, width, height);
        if self.backend.is_gpu()
            && (self.runner.cfg.fail_all_dml
                || self.runner.cfg.fail_run_dml.contains(&ModelId::LaMa))
        {
            return Err(InferError::Runtime(
                "GPU EP rejected LaMa FFT/DFT op".into(),
            ));
        }
        if let Some(flag) = &self.runner.cfg.cancel_on_lama {
            flag.store(true, Ordering::Relaxed);
        }
        let mut out = image_nchw.to_vec();
        let emit_nan = (self.backend.is_gpu() && self.runner.cfg.nan_dml.contains(&ModelId::LaMa))
            || (self.backend == EpBackend::Cpu && self.runner.cfg.nan_cpu.contains(&ModelId::LaMa));
        if emit_nan && !out.is_empty() {
            out[0] = f32::INFINITY;
        }
        Ok(out)
    }

    fn run_moge2(
        &mut self,
        image_nchw: &[f32],
        height: u32,
        width: u32,
        _num_tokens: u32,
    ) -> Result<MogeRawOutput, InferError> {
        assert_eq!(image_nchw.len(), (3 * height * width) as usize);
        self.runner
            .record_invocation(self.model, self.backend, width, height);
        if self.backend.is_gpu()
            && (self.runner.cfg.fail_all_dml
                || self.runner.cfg.fail_run_dml.contains(&ModelId::MoGe2))
        {
            return Err(InferError::Runtime("MoGe2 GPU run failure".into()));
        }
        let n = (height * width) as usize;
        let mut points = Vec::with_capacity(n * 3);
        let mut normals = Vec::with_capacity(n * 3);
        let aspect = width as f32 / height.max(1) as f32;
        for y in 0..height {
            let v = ((y as f32 + 0.5) / height as f32) - 0.5;
            for x in 0..width {
                let u = ((x as f32 + 0.5) / width as f32) - 0.5;
                let z = 2.0f32;
                points.extend_from_slice(&[u * aspect * z, v * z, z]);
                normals.extend_from_slice(&[0.0, 0.0, -1.0]);
            }
        }
        let emit_nan = (self.backend.is_gpu() && self.runner.cfg.nan_dml.contains(&ModelId::MoGe2))
            || (self.backend == EpBackend::Cpu
                && self.runner.cfg.nan_cpu.contains(&ModelId::MoGe2));
        if emit_nan && !points.is_empty() {
            points[0] = f32::NAN;
        }
        let metric_scale = if self.backend.is_gpu() && self.runner.cfg.nan_moge_metric_scale_dml {
            f32::NAN
        } else {
            1.0
        };
        Ok(MogeRawOutput {
            points,
            normals,
            mask: vec![1.0f32; n],
            raw_hw: (height, width),
            metric_scale,
        })
    }
}

struct ArcRunner(Arc<FakeRunner>);

impl SessionRunner for ArcRunner {
    fn open_session(
        &self,
        model: ModelId,
        _model_path: &Path,
        backend: EpBackend,
    ) -> Result<Box<dyn ModelSession>, InferError> {
        if backend.is_gpu()
            && (self.0.cfg.fail_all_dml || self.0.cfg.fail_open_dml.contains(&model))
        {
            return Err(InferError::Runtime(format!(
                "GPU EP unavailable for {model}"
            )));
        }
        Ok(Box::new(FakeSession::enter(
            Arc::clone(&self.0),
            model,
            backend,
        )))
    }
}

fn make_temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("splat_infer_test_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_dummy_store(root: &Path) -> ModelStore {
    let install_dir = root.join("install");
    let data_dir = root.join("data");
    let models_dir = data_dir.join("models");
    fs::create_dir_all(&install_dir).unwrap();
    fs::create_dir_all(&models_dir).unwrap();

    let manifest = r#"{
  "version": 1,
  "models": [
    {
      "id": "birefnet",
      "filename": "birefnet.onnx",
      "bytes": 0,
      "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "url": ""
    },
    {
      "id": "lama",
      "filename": "lama.onnx",
      "bytes": 0,
      "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "url": ""
    },
    {
      "id": "moge2",
      "filename": "moge2.onnx",
      "bytes": 0,
      "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "url": ""
    }
  ]
}"#;
    fs::write(install_dir.join("manifest.json"), manifest).unwrap();
    for name in ["birefnet.onnx", "lama.onnx", "moge2.onnx"] {
        fs::write(models_dir.join(name), b"").unwrap();
    }
    ModelStore::new(install_dir, data_dir).unwrap()
}

fn write_test_png(path: &Path, width: u32, height: u32) {
    let mut img = ImgRgb::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let inside =
                x >= width / 4 && x < 3 * width / 4 && y >= height / 4 && y < 3 * height / 4;
            let px = if inside { [220, 80, 60] } else { [30, 90, 180] };
            img.put_pixel(x, y, image::Rgb(px));
        }
    }
    DynamicImage::ImageRgb8(img)
        .write_to(&mut fs::File::create(path).unwrap(), ImageFormat::Png)
        .unwrap();
}

fn make_synthetic_segment(width: u32, height: u32, focal: f32) -> SegmentResult {
    let n = (width * height) as usize;
    let mut rgb_data = Vec::with_capacity(n * 3);
    let mut mask_data = vec![0u8; n];
    for y in 0..height {
        for x in 0..width {
            let inside =
                x >= width / 4 && x < 3 * width / 4 && y >= height / 4 && y < 3 * height / 4;
            if inside {
                mask_data[(y * width + x) as usize] = 255;
                rgb_data.extend_from_slice(&[220, 80, 60]);
            } else {
                rgb_data.extend_from_slice(&[40, 100, 180]);
            }
        }
    }
    SegmentResult {
        source_rgb: RgbImage {
            width,
            height,
            data: rgb_data,
        },
        focal,
        mask: GrayImage {
            width,
            height,
            data: mask_data,
        },
        coverage: 0.25,
        no_subject_detected: false,
        elapsed_s: 0.05,
    }
}

#[test]
fn test_directml_failure_falls_back_to_cpu_ep_and_reports_event() {
    let root = make_temp_dir("dml_fallback");
    let store = make_dummy_store(&root);
    let img_path = root.join("input.png");
    write_test_png(&img_path, 96, 72);

    let fake = Arc::new(FakeRunner::new(FakeConfig {
        fail_all_dml: true,
        ..Default::default()
    }));
    let engine = InferenceEngine::with_runner(store, Arc::new(ArcRunner(Arc::clone(&fake))));
    let cancel = AtomicBool::new(false);

    let seg_events = Mutex::new(Vec::new());
    let seg = engine
        .segment(
            &img_path,
            &|ev| seg_events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("segment should fall back to CPU EP");
    assert_eq!((seg.source_rgb.width, seg.source_rgb.height), (96, 72));
    assert_eq!((seg.mask.width, seg.mask.height), (96, 72));
    assert!(
        seg_events.lock().unwrap().iter().any(|ev| matches!(
            ev,
            PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(_))
        )),
        "segment must emit DeviceChanged(CpuFallback)"
    );

    let rec_events = Mutex::new(Vec::new());
    let scene = engine
        .reconstruct_layered(
            &seg,
            &seg.mask,
            &MaskSettings::default(),
            20_000,
            &|ev| rec_events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("reconstruct_layered should fall back to CPU EP");

    assert!(matches!(scene.device, ExecutionDevice::CpuFallback(_)));
    assert!(scene.packed.splat_count > 0);
    assert!(
        rec_events.lock().unwrap().iter().any(|ev| matches!(
            ev,
            PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(_))
        )),
        "reconstruct_layered must emit DeviceChanged(CpuFallback)"
    );
    assert!(rec_events
        .lock()
        .unwrap()
        .contains(&PipelineEvent::Completed));
    assert_eq!(
        fake.peak_sessions(),
        1,
        "must hold at most 1 session at a time"
    );
    assert_eq!(fake.active_sessions(), 0, "all sessions must be dropped");

    let full_events = Mutex::new(Vec::new());
    let full = engine
        .reconstruct_full(
            &img_path,
            20_000,
            &|ev| full_events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("reconstruct_full should fall back to CPU EP");
    assert!(matches!(full.device, ExecutionDevice::CpuFallback(_)));
    assert!(full_events.lock().unwrap().iter().any(|ev| matches!(
        ev,
        PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(_))
    )));
    assert_eq!(fake.peak_sessions(), 1);
    assert_eq!(fake.active_sessions(), 0);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_directml_run_failure_drops_session_before_cpu_fallback() {
    let root = make_temp_dir("dml_run_fallback");
    let store = make_dummy_store(&root);
    let img_path = root.join("input.png");
    write_test_png(&img_path, 96, 72);

    let fake = Arc::new(FakeRunner::new(FakeConfig {
        fail_run_dml: vec![ModelId::BiRefNet, ModelId::MoGe2],
        ..Default::default()
    }));
    let engine = InferenceEngine::with_runner(store, Arc::new(ArcRunner(Arc::clone(&fake))));
    let cancel = AtomicBool::new(false);

    let seg_events = Mutex::new(Vec::new());
    let seg = engine
        .segment(
            &img_path,
            &|ev| seg_events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("segment should fall back to CPU EP after DirectML run failure");
    assert!(
        seg_events.lock().unwrap().iter().any(|ev| matches!(
            ev,
            PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(_))
        )),
        "segment must emit DeviceChanged(CpuFallback)"
    );
    assert_eq!(fake.peak_sessions(), 1);
    assert_eq!(fake.active_sessions(), 0);

    let rec_events = Mutex::new(Vec::new());
    let scene = engine
        .reconstruct_layered(
            &seg,
            &seg.mask,
            &MaskSettings::default(),
            20_000,
            &|ev| rec_events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("reconstruct_layered should fall back to CPU EP after DirectML run failure");

    assert!(matches!(scene.device, ExecutionDevice::CpuFallback(_)));
    assert!(scene.packed.splat_count > 0);
    assert!(
        rec_events.lock().unwrap().iter().any(|ev| matches!(
            ev,
            PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(_))
        )),
        "reconstruct_layered must emit DeviceChanged(CpuFallback)"
    );
    assert!(rec_events
        .lock()
        .unwrap()
        .contains(&PipelineEvent::Completed));
    assert_eq!(
        fake.peak_sessions(),
        1,
        "must drop failed DirectML session before opening CPU fallback session"
    );
    assert_eq!(fake.active_sessions(), 0, "all sessions must be dropped");

    let cutout_events = Mutex::new(Vec::new());
    let cutout_settings = MaskSettings {
        inpaint_bg: false,
        ..MaskSettings::default()
    };
    let cutout_scene = engine
        .reconstruct_layered(
            &seg,
            &seg.mask,
            &cutout_settings,
            20_000,
            &|ev| cutout_events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("cutout reconstruct_layered should fall back to CPU EP after DirectML run failure");
    assert!(matches!(
        cutout_scene.device,
        ExecutionDevice::CpuFallback(_)
    ));
    assert!(cutout_events.lock().unwrap().iter().any(|ev| matches!(
        ev,
        PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(_))
    )));
    assert_eq!(fake.peak_sessions(), 1);
    assert_eq!(fake.active_sessions(), 0);

    let full_events = Mutex::new(Vec::new());
    let full = engine
        .reconstruct_full(
            &img_path,
            20_000,
            &|ev| full_events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("reconstruct_full should fall back to CPU EP after DirectML run failure");
    assert!(matches!(full.device, ExecutionDevice::CpuFallback(_)));
    assert!(full_events.lock().unwrap().iter().any(|ev| matches!(
        ev,
        PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(_))
    )));
    assert_eq!(fake.peak_sessions(), 1);
    assert_eq!(fake.active_sessions(), 0);

    let invs = fake.invocations();
    assert!(
        invs.iter()
            .any(|i| i.model == ModelId::BiRefNet && i.backend == EpBackend::platform_gpu()),
        "expected BiRefNet GPU run attempt before fallback: {invs:?}"
    );
    assert!(
        invs.iter()
            .any(|i| i.model == ModelId::BiRefNet && i.backend == EpBackend::Cpu),
        "expected BiRefNet CPU fallback invocation: {invs:?}"
    );
    assert!(
        invs.iter()
            .any(|i| i.model == ModelId::MoGe2 && i.backend == EpBackend::platform_gpu()),
        "expected MoGe2 GPU run attempt before fallback: {invs:?}"
    );
    assert!(
        invs.iter()
            .any(|i| i.model == ModelId::MoGe2 && i.backend == EpBackend::Cpu),
        "expected MoGe2 CPU fallback invocation: {invs:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_lama_routes_to_cpu_ep_at_full_resolution() {
    let root = make_temp_dir("lama_cpu_fullres");
    let store = make_dummy_store(&root);
    let cancel = AtomicBool::new(false);

    // Case 1: DirectML rejects LaMa FFT op while MoGe-2 runs on DirectML.
    // Input 1024x768, focal=1000 => pad = 177 => extended 1378x1122 => mult-of-8 padded 1384x1128.
    let fake_reject = Arc::new(FakeRunner::new(FakeConfig {
        fail_run_dml: vec![ModelId::LaMa],
        ..Default::default()
    }));
    let engine_reject =
        InferenceEngine::with_runner(store.clone(), Arc::new(ArcRunner(Arc::clone(&fake_reject))));
    let seg = make_synthetic_segment(1024, 768, 1000.0);

    let scene = engine_reject
        .reconstruct_layered(
            &seg,
            &seg.mask,
            &MaskSettings::default(),
            100_000,
            &|_| {},
            &cancel,
        )
        .expect("reconstruct_layered should route LaMa to CPU at full resolution");

    assert_eq!(scene.device, ExecutionDevice::platform_gpu());
    let invs = fake_reject.invocations();
    let lama_cpu: Vec<&Invocation> = invs
        .iter()
        .filter(|i| i.model == ModelId::LaMa && i.backend == EpBackend::Cpu)
        .collect();
    assert_eq!(
        lama_cpu.len(),
        1,
        "expected 1 CPU LaMa invocation: {invs:?}"
    );
    assert_eq!(lama_cpu[0].width % 8, 0);
    assert_eq!(lama_cpu[0].height % 8, 0);
    assert_eq!((lama_cpu[0].width, lama_cpu[0].height), (1384, 1128));
    assert!(
        lama_cpu[0].width > 512 && lama_cpu[0].height > 512,
        "LaMa must NOT shrink to 512px: {:?}",
        lama_cpu[0]
    );
    assert!(
        invs.iter()
            .any(|i| i.model == ModelId::MoGe2 && i.backend == EpBackend::platform_gpu()),
        "MoGe2 should still run on platform GPU"
    );

    // Case 2: ForceCpu policy + oversized image (>1536 after tilt pad) caps at 1536 multiple-of-8.
    let fake_force = Arc::new(FakeRunner::new(FakeConfig::default()));
    let engine_force =
        InferenceEngine::with_runner(store, Arc::new(ArcRunner(Arc::clone(&fake_force))))
            .with_lama_policy(LamaEpPolicy::ForceCpu);
    let seg_big = make_synthetic_segment(1600, 1200, 1200.0);
    let _scene_big = engine_force
        .reconstruct_layered(
            &seg_big,
            &seg_big.mask,
            &MaskSettings::default(),
            100_000,
            &|_| {},
            &cancel,
        )
        .expect("ForceCpu LaMa should succeed");
    let big_invs = fake_force.invocations();
    assert!(
        !big_invs
            .iter()
            .any(|i| i.model == ModelId::LaMa && i.backend.is_gpu()),
        "ForceCpu must not attempt GPU EP for LaMa"
    );
    let lama_big = big_invs
        .iter()
        .find(|i| i.model == ModelId::LaMa && i.backend == EpBackend::Cpu)
        .expect("CPU LaMa invocation");
    assert_eq!(lama_big.width, 1536);
    assert_eq!(lama_big.height % 8, 0);
    assert!(lama_big.height <= 1536 && lama_big.height > 512);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_cancellation_stops_between_stages() {
    let root = make_temp_dir("cancel_between_stages");
    let store = make_dummy_store(&root);
    let fake = Arc::new(FakeRunner::new(FakeConfig::default()));
    let engine = InferenceEngine::with_runner(store, Arc::new(ArcRunner(Arc::clone(&fake))));
    let seg = make_synthetic_segment(128, 96, 120.0);

    let cancel = AtomicBool::new(false);
    let events = Mutex::new(Vec::new());
    let err = engine
        .reconstruct_layered(
            &seg,
            &seg.mask,
            &MaskSettings::default(),
            50_000,
            &|ev| {
                if let PipelineEvent::StageStarted(ref stage) = ev {
                    if stage == "inpaint" {
                        cancel.store(true, Ordering::Relaxed);
                    }
                }
                events.lock().unwrap().push(ev);
            },
            &cancel,
        )
        .unwrap_err();

    assert!(matches!(err, InferError::Cancelled), "got {err:?}");
    let invs = fake.invocations();
    assert!(
        !invs.iter().any(|i| i.model == ModelId::MoGe2),
        "MoGe2 must not be invoked after cancellation in inpaint stage: {invs:?}"
    );
    let evs = events.lock().unwrap();
    assert!(evs.contains(&PipelineEvent::Cancelled));
    assert!(!evs.contains(&PipelineEvent::Completed));
    assert_eq!(fake.active_sessions(), 0);

    // Also verify cancellation right after StageStarted("predict_bg") stops before MoGe2 runs.
    let fake2 = Arc::new(FakeRunner::new(FakeConfig::default()));
    let engine2 = InferenceEngine::with_runner(
        make_dummy_store(&root),
        Arc::new(ArcRunner(Arc::clone(&fake2))),
    );
    let cancel2 = AtomicBool::new(false);
    let err2 = engine2
        .reconstruct_layered(
            &seg,
            &seg.mask,
            &MaskSettings::default(),
            50_000,
            &|ev| {
                if let PipelineEvent::StageStarted(ref stage) = ev {
                    if stage == "predict_bg" {
                        cancel2.store(true, Ordering::Relaxed);
                    }
                }
            },
            &cancel2,
        )
        .unwrap_err();
    assert!(matches!(err2, InferError::Cancelled));
    assert!(
        !fake2
            .invocations()
            .iter()
            .any(|i| i.model == ModelId::MoGe2),
        "MoGe2 must not run when cancelled at predict_bg"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_reconstruct_layered_rejects_zero_dimension_and_mismatched_lengths() {
    let root = make_temp_dir("zero_dim_guard");
    let store = make_dummy_store(&root);
    let fake = Arc::new(FakeRunner::new(FakeConfig::default()));
    let engine = InferenceEngine::with_runner(store, Arc::new(ArcRunner(Arc::clone(&fake))));
    let cancel = AtomicBool::new(false);

    let zero_seg = SegmentResult {
        source_rgb: RgbImage {
            width: 0,
            height: 16,
            data: Vec::new(),
        },
        focal: 100.0,
        mask: GrayImage {
            width: 0,
            height: 16,
            data: Vec::new(),
        },
        coverage: 0.0,
        no_subject_detected: true,
        elapsed_s: 0.0,
    };
    let err = engine
        .reconstruct_layered(
            &zero_seg,
            &zero_seg.mask,
            &MaskSettings::default(),
            10_000,
            &|_| {},
            &cancel,
        )
        .expect_err("zero-width source_rgb must return Err without underflow");
    assert!(
        matches!(
            err,
            InferError::InvalidOutput(_) | InferError::Core(CoreError::InvalidInput(_))
        ),
        "unexpected error: {err:?}"
    );

    let valid_seg = make_synthetic_segment(32, 24, 50.0);
    let bad_mask = GrayImage {
        width: 0,
        height: 24,
        data: Vec::new(),
    };
    let err_mask = engine
        .reconstruct_layered(
            &valid_seg,
            &bad_mask,
            &MaskSettings::default(),
            10_000,
            &|_| {},
            &cancel,
        )
        .expect_err("zero-width edited_mask must return Err");
    assert!(
        matches!(
            err_mask,
            InferError::InvalidOutput(_) | InferError::Core(CoreError::InvalidInput(_))
        ),
        "unexpected error: {err_mask:?}"
    );

    let bad_len_seg = SegmentResult {
        source_rgb: RgbImage {
            width: 32,
            height: 24,
            data: vec![0u8; 10],
        },
        ..valid_seg.clone()
    };
    let err_len = engine
        .reconstruct_layered(
            &bad_len_seg,
            &valid_seg.mask,
            &MaskSettings::default(),
            10_000,
            &|_| {},
            &cancel,
        )
        .expect_err("mismatched source_rgb length must return Err");
    assert!(
        matches!(
            err_len,
            InferError::InvalidOutput(_) | InferError::Core(CoreError::InvalidInput(_))
        ),
        "unexpected error: {err_len:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_reconstruct_full_cancel_after_lama_skips_align_and_pack() {
    let root = make_temp_dir("full_cancel_after_lama");
    let store = make_dummy_store(&root);
    let img_path = root.join("input.png");
    write_test_png(&img_path, 96, 72);

    let cancel = Arc::new(AtomicBool::new(false));
    let fake = Arc::new(FakeRunner::new(FakeConfig {
        cancel_on_lama: Some(Arc::clone(&cancel)),
        ..Default::default()
    }));
    let engine = InferenceEngine::with_runner(store, Arc::new(ArcRunner(Arc::clone(&fake))));

    let events = Mutex::new(Vec::new());
    let err = engine
        .reconstruct_full(
            &img_path,
            20_000,
            &|ev| events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect_err("cancel during LaMa in reconstruct_full must return Cancelled");
    assert!(matches!(err, InferError::Cancelled), "got {err:?}");
    let evs = events.lock().unwrap();
    assert!(evs.contains(&PipelineEvent::Cancelled));
    assert!(
        !evs.iter()
            .any(|ev| matches!(ev, PipelineEvent::StageStarted(s) if s == "pack")),
        "pack stage must not run after cancellation during inpaint: {evs:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_non_finite_directml_output_triggers_cpu_fallback() {
    let root = make_temp_dir("nan_dml_fallback");
    let store = make_dummy_store(&root);
    let img_path = root.join("input.png");
    write_test_png(&img_path, 96, 72);
    let cancel = AtomicBool::new(false);

    // 1. BiRefNet NaN on DirectML triggers CPU fallback cleanly.
    let fake_biref = Arc::new(FakeRunner::new(FakeConfig {
        nan_dml: vec![ModelId::BiRefNet],
        ..Default::default()
    }));
    let eng_biref =
        InferenceEngine::with_runner(store.clone(), Arc::new(ArcRunner(Arc::clone(&fake_biref))));
    let biref_evs = Mutex::new(Vec::new());
    let seg = eng_biref
        .segment(&img_path, &|ev| biref_evs.lock().unwrap().push(ev), &cancel)
        .expect("BiRefNet NaN on DirectML must fall back to CPU EP");
    assert!(biref_evs.lock().unwrap().iter().any(|ev| matches!(
        ev,
        PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(_))
    )));
    assert!(fake_biref
        .invocations()
        .iter()
        .any(|i| i.model == ModelId::BiRefNet && i.backend == EpBackend::Cpu));

    // 2. LaMa +Inf on DirectML triggers CPU fallback for LaMa without failing reconstruction.
    let fake_lama = Arc::new(FakeRunner::new(FakeConfig {
        nan_dml: vec![ModelId::LaMa],
        ..Default::default()
    }));
    let eng_lama =
        InferenceEngine::with_runner(store.clone(), Arc::new(ArcRunner(Arc::clone(&fake_lama))));
    let scene_lama = eng_lama
        .reconstruct_layered(
            &seg,
            &seg.mask,
            &MaskSettings::default(),
            20_000,
            &|_| {},
            &cancel,
        )
        .expect("LaMa non-finite DirectML output must fall back to CPU EP");
    assert!(scene_lama.packed.splat_count > 0);
    assert!(fake_lama
        .invocations()
        .iter()
        .any(|i| i.model == ModelId::LaMa && i.backend == EpBackend::Cpu));

    // 3. MoGe-2 NaN (points or metric_scale) on DirectML drops DirectML session and falls back to CPU EP.
    for cfg in [
        FakeConfig {
            nan_dml: vec![ModelId::MoGe2],
            ..Default::default()
        },
        FakeConfig {
            nan_moge_metric_scale_dml: true,
            ..Default::default()
        },
    ] {
        let fake_moge = Arc::new(FakeRunner::new(cfg));
        let eng_moge = InferenceEngine::with_runner(
            store.clone(),
            Arc::new(ArcRunner(Arc::clone(&fake_moge))),
        );
        let moge_evs = Mutex::new(Vec::new());
        let full = eng_moge
            .reconstruct_full(
                &img_path,
                20_000,
                &|ev| moge_evs.lock().unwrap().push(ev),
                &cancel,
            )
            .expect("MoGe2 NaN on DirectML must fall back to CPU EP");
        assert!(matches!(full.device, ExecutionDevice::CpuFallback(_)));
        assert!(full.packed.splat_count > 0);
        assert_eq!(fake_moge.peak_sessions(), 1);
        assert_eq!(fake_moge.active_sessions(), 0);
        assert!(moge_evs.lock().unwrap().iter().any(|ev| matches!(
            ev,
            PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(_))
        )));
    }

    // 4. Non-finite output on CPU too returns Err(InferError::InvalidOutput(_)).
    let fake_both = Arc::new(FakeRunner::new(FakeConfig {
        nan_dml: vec![ModelId::MoGe2],
        nan_cpu: vec![ModelId::MoGe2],
        ..Default::default()
    }));
    let eng_both = InferenceEngine::with_runner(store, Arc::new(ArcRunner(Arc::clone(&fake_both))));
    let err = eng_both
        .reconstruct_full(&img_path, 20_000, &|_| {}, &cancel)
        .expect_err("non-finite CPU fallback output must fail with InvalidOutput");
    assert!(matches!(err, InferError::InvalidOutput(_)), "got {err:?}");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_reconstruct_full_records_prepare_stage_timing() {
    let root = make_temp_dir("full_prepare_timing");
    let store = make_dummy_store(&root);
    let img_path = root.join("input.png");
    write_test_png(&img_path, 96, 72);

    let fake = Arc::new(FakeRunner::new(FakeConfig::default()));
    let engine = InferenceEngine::with_runner(store, Arc::new(ArcRunner(Arc::clone(&fake))));
    let cancel = AtomicBool::new(false);
    let started = Mutex::new(Vec::new());

    let full = engine
        .reconstruct_full(
            &img_path,
            20_000,
            &|ev| {
                if let PipelineEvent::StageStarted(stage) = ev {
                    started.lock().unwrap().push(stage);
                }
            },
            &cancel,
        )
        .expect("reconstruct_full succeeds");

    let timing_stages: Vec<&str> = full.timings.iter().map(|t| t.stage.as_str()).collect();
    let started_stages = started.lock().unwrap().clone();
    assert_eq!(timing_stages, started_stages);
    assert!(timing_stages.contains(&"prepare"));
    assert!(timing_stages.contains(&"predict"));
    assert!(timing_stages.contains(&"inpaint"));
    assert!(timing_stages.contains(&"pack"));

    let _ = fs::remove_dir_all(&root);
}

fn stage_live_model_store(repo_root: &Path, tmp_name: &str) -> (PathBuf, ModelStore) {
    let onnx_dir = repo_root.join("models").join("onnx");
    for file in ["birefnet.onnx", "lama.onnx", "moge2.onnx"] {
        assert!(
            onnx_dir.join(file).is_file(),
            "missing live ONNX model: {}",
            onnx_dir.join(file).display()
        );
    }

    // Stage a test ModelStore inside desktop/target using hard links (0 extra disk copy).
    let store_root = repo_root.join("desktop").join("target").join(tmp_name);
    let _ = fs::remove_dir_all(&store_root);
    let install_dir = store_root.join("install");
    let data_dir = store_root.join("data");
    let models_dir = data_dir.join("models");
    fs::create_dir_all(&install_dir).unwrap();
    fs::create_dir_all(&models_dir).unwrap();
    fs::copy(
        repo_root
            .join("desktop")
            .join("installer")
            .join("manifest.json"),
        install_dir.join("manifest.json"),
    )
    .unwrap();
    for file in ["birefnet.onnx", "lama.onnx", "moge2.onnx"] {
        let src = onnx_dir.join(file);
        let dst = models_dir.join(file);
        if fs::hard_link(&src, &dst).is_err() {
            fs::copy(&src, &dst).unwrap();
        }
    }
    let store = ModelStore::new(install_dir, data_dir).unwrap();
    (store_root, store)
}

#[test]
#[ignore = "requires local models/onnx/*.onnx and GPU EP (DirectML/CoreML)"]
fn test_live_onnx_pipeline_on_example_webp() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..");
    let webp_path = repo_root.join("web").join("assets").join("example.webp");
    let fixtures_dir = repo_root
        .join("desktop")
        .join("crates")
        .join("splat-core")
        .join("tests")
        .join("fixtures");

    assert!(webp_path.is_file(), "missing {}", webp_path.display());

    let (store_root, store) = stage_live_model_store(&repo_root, "tmp_live_infer_store");
    let engine = InferenceEngine::new(store);
    let cancel = AtomicBool::new(false);

    // 1. Explicitly verify raw moge2.onnx -> splat_core::moge_postprocess against example_fg_pts.bin (<= 0.02 med rel err).
    let (rgb, focal) = read_image(&webp_path).expect("read example.webp");
    let fov_x_deg = 2.0
        * (f64::from(rgb.width) / (2.0 * f64::from(focal.max(1e-3))))
            .atan()
            .to_degrees() as f32;
    let moge_inp = moge_preprocess(&rgb, MOGE_DEFAULT_TOKENS);
    let raw_moge = {
        let mut sess = engine
            .runner()
            .open_session(
                ModelId::MoGe2,
                &engine.store().model_path(ModelId::MoGe2),
                EpBackend::platform_gpu(),
            )
            .expect("open moge2.onnx on platform GPU");
        sess.run_moge2(
            &moge_inp.tensor_chw,
            moge_inp.height,
            moge_inp.width,
            moge_inp.num_tokens,
        )
        .expect("run moge2.onnx on platform GPU")
    };
    let (moge_pts, moge_nrm) = moge_postprocess(
        &raw_moge.points,
        &raw_moge.normals,
        &raw_moge.mask,
        raw_moge.raw_hw,
        raw_moge.metric_scale,
        (rgb.height, rgb.width),
        fov_x_deg,
    );
    let fg_pts_bin =
        fs::read(fixtures_dir.join("example_fg_pts.bin")).expect("read example_fg_pts.bin");
    let ref_z: Vec<f32> = fg_pts_bin
        .as_chunks::<12>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[8], c[9], c[10], c[11]]))
        .collect();
    let fg_nrm_bin =
        fs::read(fixtures_dir.join("example_fg_nrm.bin")).expect("read example_fg_nrm.bin");
    let ref_nrm: Vec<[f32; 3]> = fg_nrm_bin
        .as_chunks::<12>()
        .0
        .iter()
        .map(|c| {
            [
                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
            ]
        })
        .collect();
    assert_eq!(moge_pts.xyz.len(), ref_z.len());
    let mut rel_errs: Vec<f32> = moge_pts
        .xyz
        .iter()
        .zip(ref_z.iter())
        .map(|(p, &rz)| (p[2] - rz).abs() / rz.abs().max(1e-4))
        .collect();
    rel_errs.sort_by(f32::total_cmp);
    let med_rel_err = rel_errs[rel_errs.len() / 2];
    let mean_normal_cos = moge_nrm
        .nrm
        .iter()
        .zip(ref_nrm.iter())
        .map(|(a, b)| {
            f64::from(a[0]) * f64::from(b[0])
                + f64::from(a[1]) * f64::from(b[1])
                + f64::from(a[2]) * f64::from(b[2])
        })
        .sum::<f64>()
        / ref_nrm.len() as f64;
    eprintln!(
        "LIVE_MOGE2_RAW_POSTPROCESS: med_rel_err={med_rel_err:.6} mean_normal_cos={mean_normal_cos:.6}"
    );
    assert!(
        med_rel_err <= 0.02,
        "moge2.onnx raw->moge_postprocess med_rel_err={med_rel_err} > 0.02"
    );
    assert!(
        mean_normal_cos >= 0.98,
        "moge2.onnx raw->moge_postprocess mean_normal_cos={mean_normal_cos} < 0.98"
    );

    // 2. Full segment -> reconstruct_layered and reconstruct_full on example.webp.
    let seg = engine
        .segment(&webp_path, &|ev| eprintln!("[segment] {ev:?}"), &cancel)
        .expect("live segment");
    let ref_mask = fs::read(fixtures_dir.join("example_mask.bin")).expect("read example_mask.bin");
    let mask_inter = seg
        .mask
        .data
        .iter()
        .zip(ref_mask.iter())
        .filter(|(&a, &b)| a > 127 && b > 127)
        .count();
    let mask_union = seg
        .mask
        .data
        .iter()
        .zip(ref_mask.iter())
        .filter(|(&a, &b)| a > 127 || b > 127)
        .count();
    let birefnet_iou = mask_inter as f64 / mask_union.max(1) as f64;
    eprintln!(
        "LIVE_SEGMENT: {}x{} coverage={:.4} no_subject={} birefnet_iou={:.6} elapsed={:.3}s",
        seg.mask.width,
        seg.mask.height,
        seg.coverage,
        seg.no_subject_detected,
        birefnet_iou,
        seg.elapsed_s
    );
    assert_eq!((seg.mask.width, seg.mask.height), (512, 512));
    assert!(!seg.no_subject_detected);
    assert!(seg.coverage > 0.3 && seg.coverage < 0.7);
    assert!(birefnet_iou >= 0.98, "birefnet_iou={birefnet_iou} < 0.98");

    let layered = engine
        .reconstruct_layered(
            &seg,
            &seg.mask,
            &MaskSettings::default(),
            1_000_000,
            &|ev| eprintln!("[layered] {ev:?}"),
            &cancel,
        )
        .expect("live reconstruct_layered");
    eprintln!(
        "LIVE_LAYERED: device={:?} splats={} merged={} center_depth={:.4} timings={:?}",
        layered.device,
        layered.packed.splat_count,
        layered.merged.len(),
        layered.packed.center_depth,
        layered.timings
    );
    assert_eq!(layered.device, ExecutionDevice::platform_gpu());
    assert!(layered.packed.splat_count > 100_000);
    assert!(layered.packed.center_depth.is_finite() && layered.packed.center_depth > 0.0);

    let full = engine
        .reconstruct_full(
            &webp_path,
            1_000_000,
            &|ev| eprintln!("[full] {ev:?}"),
            &cancel,
        )
        .expect("live reconstruct_full");
    eprintln!(
        "LIVE_FULL: device={:?} splats={} merged={} center_depth={:.4} timings={:?}",
        full.device,
        full.packed.splat_count,
        full.merged.len(),
        full.packed.center_depth,
        full.timings
    );
    assert_eq!(full.device, ExecutionDevice::platform_gpu());
    assert!(full.packed.splat_count > 100_000);
    assert!(full.packed.center_depth.is_finite() && full.packed.center_depth > 0.0);

    let _ = fs::remove_dir_all(&store_root);
}

#[test]
fn force_cpu_never_attempts_directml_across_all_pipelines() {
    let root = make_temp_dir("force_cpu");
    let store = make_dummy_store(&root);
    let img_path = root.join("photo.png");
    write_test_png(&img_path, 64, 48);

    // `fail_all_dml = true` guarantees any attempt to open or run a DirectML session fails immediately.
    let runner = Arc::new(FakeRunner::new(FakeConfig {
        fail_all_dml: true,
        ..Default::default()
    }));
    let engine = InferenceEngine::with_runner(store, Arc::new(ArcRunner(Arc::clone(&runner))))
        .with_compute_device(ComputeDevice::Cpu);
    let cancel = AtomicBool::new(false);
    let events = Mutex::new(Vec::<PipelineEvent>::new());

    let seg = engine
        .segment(&img_path, &|ev| events.lock().unwrap().push(ev), &cancel)
        .expect("segment in forced CPU mode must succeed");
    let layered = engine
        .reconstruct_layered(
            &seg,
            &seg.mask,
            &MaskSettings::default(),
            10_000,
            &|ev| events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("reconstruct_layered in forced CPU mode must succeed");
    let full = engine
        .reconstruct_full(
            &img_path,
            10_000,
            &|ev| events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("reconstruct_full in forced CPU mode must succeed");

    assert_eq!(layered.device, ExecutionDevice::CpuForced);
    assert_eq!(full.device, ExecutionDevice::CpuForced);
    let invs = runner.invocations();
    assert!(!invs.is_empty());
    assert!(
        invs.iter().all(|inv| inv.backend == EpBackend::Cpu),
        "forced CPU mode must never invoke DirectML: {invs:?}"
    );
    assert!(
        !events
            .lock()
            .unwrap()
            .iter()
            .any(|ev| matches!(ev, PipelineEvent::DeviceChanged(_))),
        "forced CPU mode must not emit fallback DeviceChanged events"
    );
    assert_eq!(runner.active_sessions(), 0);
    assert_eq!(runner.peak_sessions(), 1);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_platform_gpu_helpers_match_target_os() {
    #[cfg(target_os = "macos")]
    {
        assert_eq!(ExecutionDevice::platform_gpu(), ExecutionDevice::CoreMl);
        assert_eq!(EpBackend::platform_gpu(), EpBackend::CoreMl);
    }
    #[cfg(target_os = "windows")]
    {
        assert_eq!(ExecutionDevice::platform_gpu(), ExecutionDevice::DirectMl);
        assert_eq!(EpBackend::platform_gpu(), EpBackend::DirectMl);
    }
    assert!(ExecutionDevice::DirectMl.is_gpu());
    assert!(ExecutionDevice::CoreMl.is_gpu());
    assert!(!ExecutionDevice::CpuForced.is_gpu());
    assert!(!ExecutionDevice::CpuFallback("err".into()).is_gpu());
    assert!(EpBackend::DirectMl.is_gpu());
    assert!(EpBackend::CoreMl.is_gpu());
    assert!(!EpBackend::Cpu.is_gpu());
}

#[test]
fn test_per_model_force_cpu_policy_isolates_single_model() {
    let root = make_temp_dir("per_model_force_cpu");
    let store = make_dummy_store(&root);
    let img_path = root.join("input.png");
    write_test_png(&img_path, 96, 72);

    let fake = Arc::new(FakeRunner::new(FakeConfig {
        fail_all_dml: false,
        ..Default::default()
    }));
    let engine = InferenceEngine::with_runner(store, Arc::new(ArcRunner(Arc::clone(&fake))))
        .with_model_policy(ModelId::BiRefNet, ModelEpPolicy::ForceCpu);
    let cancel = AtomicBool::new(false);

    let seg_events = Mutex::new(Vec::new());
    let seg = engine
        .segment(
            &img_path,
            &|ev| seg_events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("segment with ForceCpu on BiRefNet should succeed");
    assert_eq!((seg.source_rgb.width, seg.source_rgb.height), (96, 72));
    assert!(
        !seg_events
            .lock()
            .unwrap()
            .iter()
            .any(|ev| matches!(ev, PipelineEvent::DeviceChanged(_))),
        "per-model ForceCpu on BiRefNet must not emit DeviceChanged"
    );
    let seg_invs = fake.invocations();
    assert!(
        seg_invs
            .iter()
            .any(|i| i.model == ModelId::BiRefNet && i.backend == EpBackend::Cpu),
        "BiRefNet must run on EpBackend::Cpu: {seg_invs:?}"
    );
    assert!(
        !seg_invs
            .iter()
            .any(|i| i.model == ModelId::BiRefNet && i.backend.is_gpu()),
        "BiRefNet with ForceCpu must never attempt GPU EP: {seg_invs:?}"
    );

    let full_events = Mutex::new(Vec::new());
    let full = engine
        .reconstruct_full(
            &img_path,
            20_000,
            &|ev| full_events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("reconstruct_full should succeed on platform GPU");
    assert_eq!(full.device, ExecutionDevice::platform_gpu());
    assert!(
        !full_events
            .lock()
            .unwrap()
            .iter()
            .any(|ev| matches!(ev, PipelineEvent::DeviceChanged(_))),
        "reconstruct_full should not emit DeviceChanged when GPU succeeds"
    );
    let all_invs = fake.invocations();
    assert!(
        all_invs
            .iter()
            .any(|i| i.model == ModelId::MoGe2 && i.backend == EpBackend::platform_gpu()),
        "MoGe2 must run on EpBackend::platform_gpu(): {all_invs:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_per_model_force_cpu_on_moge2_isolates_and_avoids_fallback() {
    let root = make_temp_dir("moge2_force_cpu");
    let store = make_dummy_store(&root);
    let img_path = root.join("input.png");
    write_test_png(&img_path, 96, 72);

    // MoGe2 ForceCpu must run MoGe2 on Cpu while LaMa still runs on platform_gpu(), without DeviceChanged.
    let fake = Arc::new(FakeRunner::new(FakeConfig::default()));
    let engine =
        InferenceEngine::with_runner(store.clone(), Arc::new(ArcRunner(Arc::clone(&fake))))
            .with_model_policy(ModelId::MoGe2, ModelEpPolicy::ForceCpu);
    let cancel = AtomicBool::new(false);
    let events = Mutex::new(Vec::new());

    let full = engine
        .reconstruct_full(
            &img_path,
            20_000,
            &|ev| events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect("reconstruct_full with ForceCpu on MoGe2 should succeed");
    assert_eq!(full.device, ExecutionDevice::platform_gpu());
    assert!(
        !events
            .lock()
            .unwrap()
            .iter()
            .any(|ev| matches!(ev, PipelineEvent::DeviceChanged(_))),
        "ForceCpu on MoGe2 must not emit DeviceChanged"
    );
    let invs = fake.invocations();
    assert!(
        invs.iter()
            .any(|i| i.model == ModelId::MoGe2 && i.backend == EpBackend::Cpu),
        "MoGe2 must run on Cpu: {invs:?}"
    );
    assert!(
        !invs
            .iter()
            .any(|i| i.model == ModelId::MoGe2 && i.backend.is_gpu()),
        "MoGe2 with ForceCpu must never attempt GPU EP: {invs:?}"
    );

    // If MoGe2 is ForceCpu and produces NaN on CPU, it must fail directly without emitting DeviceChanged.
    let fake_nan = Arc::new(FakeRunner::new(FakeConfig {
        nan_cpu: vec![ModelId::MoGe2],
        ..Default::default()
    }));
    let engine_nan =
        InferenceEngine::with_runner(store, Arc::new(ArcRunner(Arc::clone(&fake_nan))))
            .with_model_policy(ModelId::MoGe2, ModelEpPolicy::ForceCpu);
    let nan_events = Mutex::new(Vec::new());
    let err = engine_nan
        .reconstruct_full(
            &img_path,
            20_000,
            &|ev| nan_events.lock().unwrap().push(ev),
            &cancel,
        )
        .expect_err("NaN on ForceCpu MoGe2 must return InvalidOutput");
    assert!(matches!(err, InferError::InvalidOutput(_)), "got {err:?}");
    assert!(
        !nan_events
            .lock()
            .unwrap()
            .iter()
            .any(|ev| matches!(ev, PipelineEvent::DeviceChanged(_))),
        "ForceCpu MoGe2 failure must not emit DeviceChanged(CpuFallback)"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_unsupported_os_gpu_backend_returns_runtime_error() {
    let root = make_temp_dir("unsupported_os_backend");
    let dummy_path = root.join("dummy.onnx");
    fs::write(&dummy_path, b"").unwrap();
    let runner = OrtSessionRunner::default();

    #[cfg(target_os = "macos")]
    {
        let err = match runner.open_session(ModelId::BiRefNet, &dummy_path, EpBackend::DirectMl) {
            Ok(_) => panic!("DirectML must fail on macOS"),
            Err(err) => err,
        };
        assert!(matches!(err, InferError::Runtime(_)), "got {err:?}");
    }
    #[cfg(target_os = "windows")]
    {
        let err = match runner.open_session(ModelId::BiRefNet, &dummy_path, EpBackend::CoreMl) {
            Ok(_) => panic!("CoreML must fail on Windows"),
            Err(err) => err,
        };
        assert!(matches!(err, InferError::Runtime(_)), "got {err:?}");
    }

    let _ = fs::remove_dir_all(&root);
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires local models/onnx/*.onnx and macOS CoreML"]
fn test_live_coreml_vs_cpu_benchmark() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..");
    let webp_path = repo_root.join("web").join("assets").join("example.webp");
    assert!(webp_path.is_file(), "missing {}", webp_path.display());

    let (store_root, store) = stage_live_model_store(&repo_root, "tmp_live_coreml_bench_store");
    let cancel = AtomicBool::new(false);

    let coreml_engine =
        InferenceEngine::new(store.clone()).with_compute_device(ComputeDevice::Auto);
    let t_seg_coreml = std::time::Instant::now();
    let seg_coreml = coreml_engine
        .segment(&webp_path, &|_| {}, &cancel)
        .expect("CoreML segment");
    let seg_coreml_s = t_seg_coreml.elapsed().as_secs_f32();

    let t_lay_coreml = std::time::Instant::now();
    let lay_coreml = coreml_engine
        .reconstruct_layered(
            &seg_coreml,
            &seg_coreml.mask,
            &MaskSettings::default(),
            1_000_000,
            &|_| {},
            &cancel,
        )
        .expect("CoreML reconstruct_layered");
    let lay_coreml_s = t_lay_coreml.elapsed().as_secs_f32();

    let t_full_coreml = std::time::Instant::now();
    let full_coreml = coreml_engine
        .reconstruct_full(&webp_path, 1_000_000, &|_| {}, &cancel)
        .expect("CoreML reconstruct_full");
    let full_coreml_s = t_full_coreml.elapsed().as_secs_f32();

    let cpu_engine = InferenceEngine::new(store).with_compute_device(ComputeDevice::Cpu);
    let t_seg_cpu = std::time::Instant::now();
    let seg_cpu = cpu_engine
        .segment(&webp_path, &|_| {}, &cancel)
        .expect("CPU segment");
    let seg_cpu_s = t_seg_cpu.elapsed().as_secs_f32();

    let t_lay_cpu = std::time::Instant::now();
    let lay_cpu = cpu_engine
        .reconstruct_layered(
            &seg_cpu,
            &seg_cpu.mask,
            &MaskSettings::default(),
            1_000_000,
            &|_| {},
            &cancel,
        )
        .expect("CPU reconstruct_layered");
    let lay_cpu_s = t_lay_cpu.elapsed().as_secs_f32();

    let t_full_cpu = std::time::Instant::now();
    let full_cpu = cpu_engine
        .reconstruct_full(&webp_path, 1_000_000, &|_| {}, &cancel)
        .expect("CPU reconstruct_full");
    let full_cpu_s = t_full_cpu.elapsed().as_secs_f32();

    eprintln!("=== CoreML vs CPU Benchmark (example.webp) ===");
    eprintln!(
        "{:<22} | {:>10} | {:>10} | {:>8}",
        "Pipeline", "CoreML (s)", "CPU (s)", "Speedup"
    );
    eprintln!(
        "{:<22} | {:>10.3} | {:>10.3} | {:>7.2}x",
        "segment",
        seg_coreml_s,
        seg_cpu_s,
        cpu_speedup(seg_cpu_s, seg_coreml_s)
    );
    eprintln!(
        "{:<22} | {:>10.3} | {:>10.3} | {:>7.2}x",
        "reconstruct_layered",
        lay_coreml_s,
        lay_cpu_s,
        cpu_speedup(lay_cpu_s, lay_coreml_s)
    );
    eprintln!(
        "{:<22} | {:>10.3} | {:>10.3} | {:>7.2}x",
        "reconstruct_full",
        full_coreml_s,
        full_cpu_s,
        cpu_speedup(full_cpu_s, full_coreml_s)
    );
    eprintln!(
        "CoreML layered device={:?} timings={:?}",
        lay_coreml.device, lay_coreml.timings
    );
    eprintln!(
        "CoreML full    device={:?} timings={:?}",
        full_coreml.device, full_coreml.timings
    );
    eprintln!(
        "CPU    layered device={:?} timings={:?}",
        lay_cpu.device, lay_cpu.timings
    );
    eprintln!(
        "CPU    full    device={:?} timings={:?}",
        full_cpu.device, full_cpu.timings
    );

    assert!(lay_coreml.packed.splat_count > 100_000);
    assert!(full_coreml.packed.splat_count > 100_000);
    assert_eq!(lay_cpu.device, ExecutionDevice::CpuForced);
    assert_eq!(full_cpu.device, ExecutionDevice::CpuForced);

    let _ = fs::remove_dir_all(&store_root);
}

#[cfg(target_os = "macos")]
fn cpu_speedup(cpu_s: f32, gpu_s: f32) -> f32 {
    if gpu_s > 0.0 {
        cpu_s / gpu_s
    } else {
        0.0
    }
}
