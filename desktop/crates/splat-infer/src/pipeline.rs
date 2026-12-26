//! Sequential ONNX pipeline orchestrating BiRefNet, LaMa, MoGe-2, and `splat-core`.

use std::borrow::Cow;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use splat_core::{
    align_moge_background, clean_foreground_edge_depth, compute_coverage,
    compute_edge_weight_from_depth_rgb, compute_tilt_border_pad, decontaminate_edge_colors,
    dilate_inpaint_mask, dilate_mask_ellipse, erode_mask_ellipse, gaussian_blur_sigma_f32,
    is_no_subject, lift_gaussians, merge_gaussians, moge_postprocess, moge_preprocess,
    pack_budgeted_scene, pack_gaussians_to_spv1, pack_scene, pad_for_outpaint,
    pad_to_multiple_8_gray, pad_to_multiple_8_rgb, postprocess_mask, push_in_hole_bg_behind_fg,
    read_image, unpad_rgb, CoreError, Gaussians3D, GrayImage, LiftConfig, MaskF32, MaskSettings,
    NormalMap, PackedScene, PointCloudData, PointCloudPoint, PointMap, RgbImage, Spv1Scene,
    DEFAULT_SPV1_LIMIT, FG_BUDGET_FRACTION, MOGE_DEFAULT_TOKENS,
};
use splat_models::{ComputeDevice, ModelId, ModelStore};

use crate::session::{
    validate_birefnet_output, validate_lama_output, validate_moge_output, EpBackend,
    ExecutionDevice, InferError, LamaEpPolicy, ModelEpPolicy, ModelSession, OrtSessionRunner,
    SessionRunner,
};

const BIREFNET_INPUT_SIZE: u32 = 1024;
const MAX_INPAINT_DIM: u32 = 1536;
const POINTCLOUD_MIN_EDGE: u32 = 256;
const POINTCLOUD_MAX_EDGE: u32 = 1536;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Wall-clock duration recorded for a completed pipeline stage.
#[derive(Debug, Clone, PartialEq)]
pub struct StageTiming {
    pub stage: String,
    pub seconds: f32,
}

/// Live progress and status notifications emitted by [`InferenceEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PipelineEvent {
    StageStarted(String),
    Progress(u8),
    DeviceChanged(ExecutionDevice),
    Completed,
    Cancelled,
    Error(String),
}

/// Output from Phase 1 BiRefNet subject segmentation.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentResult {
    pub source_rgb: RgbImage,
    pub focal: f32,
    pub mask: GrayImage,
    pub coverage: f32,
    pub no_subject_detected: bool,
    pub elapsed_s: f32,
}

/// Output from Phase 2 layered or full-scene 3D Gaussian reconstruction.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneResult {
    pub packed: PackedScene,
    pub spv1: Arc<Spv1Scene>,
    pub merged: Gaussians3D,
    pub timings: Vec<StageTiming>,
    pub device: ExecutionDevice,
}

struct PlatformPolicies {
    birefnet: ModelEpPolicy,
    lama: ModelEpPolicy,
    moge2: ModelEpPolicy,
}

fn default_platform_policies() -> PlatformPolicies {
    #[cfg(target_os = "macos")]
    {
        // Apple M4 Pro (macOS 26.5.2) CoreML MLProgram benchmarks:
        // - BiRefNet: CPU EP 7.24s vs CoreML >60s cold compile stall (70+ subgraphs; 10+ min on ANE)
        // - LaMa:     CPU EP 1.36s vs CoreML 11.55s cold / 7.07s warm (5.2-8.5x slower)
        // - MoGe-2:   CPU EP 6.66s vs CoreML SIGABRT in MPSGraphExecutable
        PlatformPolicies {
            birefnet: ModelEpPolicy::ForceCpu,
            lama: ModelEpPolicy::ForceCpu,
            moge2: ModelEpPolicy::ForceCpu,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        PlatformPolicies {
            birefnet: ModelEpPolicy::GpuWithCpuFallback,
            lama: ModelEpPolicy::GpuWithCpuFallback,
            moge2: ModelEpPolicy::GpuWithCpuFallback,
        }
    }
}

/// Sequential ONNX Runtime inference engine keeping at most one model loaded in VRAM at a time.
pub struct InferenceEngine {
    store: ModelStore,
    runner: Arc<dyn SessionRunner>,
    birefnet_policy: ModelEpPolicy,
    lama_policy: ModelEpPolicy,
    moge2_policy: ModelEpPolicy,
    compute_device: ComputeDevice,
}

impl InferenceEngine {
    /// Create a production inference engine backed by [`OrtSessionRunner`] and [`ModelStore`].
    pub fn new(store: ModelStore) -> Self {
        #[cfg(target_os = "macos")]
        let runner = OrtSessionRunner::with_coreml_cache_dir(
            store
                .data_dir()
                .join("coreml-cache")
                .join("cpu-and-gpu-mlprogram"),
        );
        #[cfg(not(target_os = "macos"))]
        let runner = OrtSessionRunner::default();
        Self::with_runner(store, Arc::new(runner))
    }

    /// Create an inference engine with an injected [`SessionRunner`] (used for mock fallback tests).
    pub fn with_runner(store: ModelStore, runner: Arc<dyn SessionRunner>) -> Self {
        let policies = default_platform_policies();
        Self {
            store,
            runner,
            birefnet_policy: policies.birefnet,
            lama_policy: policies.lama,
            moge2_policy: policies.moge2,
            compute_device: ComputeDevice::Auto,
        }
    }

    /// Override the Execution Provider routing policy used for a specific ONNX model.
    pub fn with_model_policy(mut self, model: ModelId, policy: ModelEpPolicy) -> Self {
        match model {
            ModelId::BiRefNet => self.birefnet_policy = policy,
            ModelId::LaMa => self.lama_policy = policy,
            ModelId::MoGe2 => self.moge2_policy = policy,
        }
        self
    }

    /// Override the Execution Provider routing policy used for LaMa inpainting.
    pub fn with_lama_policy(self, policy: LamaEpPolicy) -> Self {
        self.with_model_policy(ModelId::LaMa, policy)
    }

    /// Configure whether inference attempts GPU acceleration (`Auto`) or stays strictly on CPU (`Cpu`).
    pub fn with_compute_device(mut self, device: ComputeDevice) -> Self {
        self.compute_device = device;
        self
    }

    fn initial_device(&self) -> ExecutionDevice {
        match self.compute_device {
            ComputeDevice::Auto => {
                if self.birefnet_policy == ModelEpPolicy::ForceCpu
                    && self.lama_policy == ModelEpPolicy::ForceCpu
                    && self.moge2_policy == ModelEpPolicy::ForceCpu
                {
                    ExecutionDevice::CpuDefault
                } else {
                    ExecutionDevice::platform_gpu()
                }
            }
            ComputeDevice::Cpu => ExecutionDevice::CpuForced,
        }
    }

    fn policy_for(&self, model: ModelId) -> ModelEpPolicy {
        match model {
            ModelId::BiRefNet => self.birefnet_policy,
            ModelId::LaMa => self.lama_policy,
            ModelId::MoGe2 => self.moge2_policy,
        }
    }

    fn effective_backend(&self, model: ModelId, device: &ExecutionDevice) -> EpBackend {
        match self.policy_for(model) {
            ModelEpPolicy::ForceCpu => EpBackend::Cpu,
            ModelEpPolicy::GpuWithCpuFallback => backend_for(device),
        }
    }

    /// Borrow the underlying [`ModelStore`].
    pub fn store(&self) -> &ModelStore {
        &self.store
    }

    /// Borrow the active [`SessionRunner`].
    pub fn runner(&self) -> &dyn SessionRunner {
        self.runner.as_ref()
    }

    /// Run Phase 1 BiRefNet matting on `image_path`.
    pub fn segment(
        &self,
        image_path: &Path,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
    ) -> Result<SegmentResult, InferError> {
        match self.segment_inner(image_path, on_event, cancel) {
            Ok(res) => Ok(res),
            Err(err @ InferError::Cancelled) => {
                on_event(PipelineEvent::Cancelled);
                Err(err)
            }
            Err(err) => {
                on_event(PipelineEvent::Error(err.to_string()));
                Err(err)
            }
        }
    }

    fn segment_inner(
        &self,
        image_path: &Path,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
    ) -> Result<SegmentResult, InferError> {
        check_cancel(cancel)?;
        let t0 = Instant::now();
        let (source_rgb, focal) = read_image(image_path)?;
        check_cancel(cancel)?;

        on_event(PipelineEvent::StageStarted("segment".to_string()));
        on_event(PipelineEvent::Progress(15));
        check_cancel(cancel)?;

        let input_chw = prepare_birefnet_input(&source_rgb, BIREFNET_INPUT_SIZE);
        let mut active_device = self.initial_device();
        let model_path = self.store.model_path(ModelId::BiRefNet);
        let expected_logits = (BIREFNET_INPUT_SIZE as usize) * (BIREFNET_INPUT_SIZE as usize);
        let logits = self.run_stage_with_fallback(
            ModelId::BiRefNet,
            &model_path,
            &mut active_device,
            on_event,
            cancel,
            |sess, cancel| {
                let out = sess.run_birefnet(
                    &input_chw,
                    BIREFNET_INPUT_SIZE,
                    BIREFNET_INPUT_SIZE,
                    cancel,
                )?;
                validate_birefnet_output(&out, expected_logits)?;
                Ok(out)
            },
        )?;
        check_cancel(cancel)?;

        let mask = postprocess_birefnet_logits(
            &logits,
            BIREFNET_INPUT_SIZE,
            BIREFNET_INPUT_SIZE,
            source_rgb.width,
            source_rgb.height,
        );
        let coverage = compute_coverage(&mask);
        let no_subject_detected = is_no_subject(&mask);
        let elapsed_s = round_ms(t0.elapsed().as_secs_f32());

        on_event(PipelineEvent::Progress(100));
        on_event(PipelineEvent::Completed);
        Ok(SegmentResult {
            source_rgb,
            focal,
            mask,
            coverage,
            no_subject_detected,
            elapsed_s,
        })
    }

    /// Rerun BiRefNet tightly on a fixed subject mask for fine hair and garment edge matting.
    ///
    /// Exact port of `splat_studio/layered/matting.py::refine_mask_with_birefnet`.
    pub fn refine_mask_with_birefnet(
        &self,
        source_rgb: &RgbImage,
        current_mask: &GrayImage,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
    ) -> Result<GrayImage, InferError> {
        match self.refine_mask_inner(source_rgb, current_mask, on_event, cancel) {
            Ok(res) => Ok(res),
            Err(err @ InferError::Cancelled) => {
                on_event(PipelineEvent::Cancelled);
                Err(err)
            }
            Err(err) => {
                on_event(PipelineEvent::Error(err.to_string()));
                Err(err)
            }
        }
    }

    fn refine_mask_inner(
        &self,
        source_rgb: &RgbImage,
        current_mask: &GrayImage,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
    ) -> Result<GrayImage, InferError> {
        check_cancel(cancel)?;
        let width = source_rgb.width;
        let height = source_rgb.height;
        if width == 0 || height == 0 {
            return Err(CoreError::InvalidInput("source_rgb has zero dimensions".into()).into());
        }
        let sized_mask = resize_gray_bilinear(current_mask, width, height);
        let w_u = width as usize;
        let h_u = height as usize;

        let mut min_x = w_u;
        let mut min_y = h_u;
        let mut max_x = 0usize;
        let mut max_y = 0usize;
        let mut has_fg = false;
        for y in 0..h_u {
            let row = y * w_u;
            for x in 0..w_u {
                if sized_mask.data[row + x] >= 128 {
                    has_fg = true;
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
            }
        }
        if !has_fg {
            return Err(
                CoreError::InvalidInput("mask has no foreground pixels to refine".into()).into(),
            );
        }

        let span = (max_x - min_x + 1).max(max_y - min_y + 1);
        let pad = ((span as f64 * 0.12).round() as usize).max(24);
        let x0 = min_x.saturating_sub(pad);
        let y0 = min_y.saturating_sub(pad);
        let x1 = (max_x + 1 + pad).min(w_u);
        let y1 = (max_y + 1 + pad).min(h_u);
        let crop_w = x1 - x0;
        let crop_h = y1 - y0;

        let mut bin_crop = vec![false; crop_w * crop_h];
        for y in 0..crop_h {
            let src_row = (y0 + y) * w_u + x0;
            let dst_row = y * crop_w;
            for x in 0..crop_w {
                bin_crop[dst_row + x] = sized_mask.data[src_row + x] >= 128;
            }
        }

        let band = ((crop_w.max(crop_h) as f64 * 0.01).round() as usize).clamp(8, 18);
        let env_sigma = (band as f32 * 0.25).max(2.0);
        let outer_bin: Vec<f32> = dilate_mask_ellipse(&bin_crop, crop_w, crop_h, band)
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect();
        let inner_bin: Vec<f32> = erode_mask_ellipse(&bin_crop, crop_w, crop_h, band)
            .into_iter()
            .map(|b| if b { 1.0 } else { 0.0 })
            .collect();
        let outer_soft = gaussian_blur_sigma_f32(&outer_bin, crop_w, crop_h, env_sigma);
        let inner_soft = gaussian_blur_sigma_f32(&inner_bin, crop_w, crop_h, env_sigma);

        // Suppress far background distractors outside dilated subject envelope.
        let rgb_crop = crop_rgb(
            source_rgb,
            x0 as u32,
            y0 as u32,
            crop_w as u32,
            crop_h as u32,
        );
        let distractor_sigma = (band as f32 * 0.75).max(8.0);
        let n_crop = crop_w * crop_h;
        let mut ch_planes = [
            vec![0.0_f32; n_crop],
            vec![0.0_f32; n_crop],
            vec![0.0_f32; n_crop],
        ];
        for i in 0..n_crop {
            let base = i * 3;
            ch_planes[0][i] = f32::from(rgb_crop.data[base]);
            ch_planes[1][i] = f32::from(rgb_crop.data[base + 1]);
            ch_planes[2][i] = f32::from(rgb_crop.data[base + 2]);
        }
        let blurred_planes = [
            gaussian_blur_sigma_f32(&ch_planes[0], crop_w, crop_h, distractor_sigma),
            gaussian_blur_sigma_f32(&ch_planes[1], crop_w, crop_h, distractor_sigma),
            gaussian_blur_sigma_f32(&ch_planes[2], crop_w, crop_h, distractor_sigma),
        ];
        let mut suppressed_data = vec![0u8; n_crop * 3];
        for i in 0..n_crop {
            let wt = (outer_soft[i] * 1.2).clamp(0.0, 1.0);
            let inv = 1.0 - wt;
            let base = i * 3;
            for c in 0..3 {
                suppressed_data[base + c] = (ch_planes[c][i] * wt + blurred_planes[c][i] * inv)
                    .clamp(0.0, 255.0)
                    .round_ties_even() as u8;
            }
        }
        let suppressed_rgb = RgbImage {
            width: crop_w as u32,
            height: crop_h as u32,
            data: suppressed_data,
        };

        check_cancel(cancel)?;
        on_event(PipelineEvent::StageStarted("refine_edges".to_string()));
        on_event(PipelineEvent::Progress(25));
        let input_chw = prepare_birefnet_input(&suppressed_rgb, BIREFNET_INPUT_SIZE);
        let mut active_device = self.initial_device();
        let model_path = self.store.model_path(ModelId::BiRefNet);
        let expected_logits = (BIREFNET_INPUT_SIZE as usize) * (BIREFNET_INPUT_SIZE as usize);
        let logits = self.run_stage_with_fallback(
            ModelId::BiRefNet,
            &model_path,
            &mut active_device,
            on_event,
            cancel,
            |sess, cancel| {
                let out = sess.run_birefnet(
                    &input_chw,
                    BIREFNET_INPUT_SIZE,
                    BIREFNET_INPUT_SIZE,
                    cancel,
                )?;
                validate_birefnet_output(&out, expected_logits)?;
                Ok(out)
            },
        )?;
        check_cancel(cancel)?;

        let raw_crop = postprocess_birefnet_logits(
            &logits,
            BIREFNET_INPUT_SIZE,
            BIREFNET_INPUT_SIZE,
            crop_w as u32,
            crop_h as u32,
        );
        let mut out_data = vec![0u8; w_u * h_u];
        for y in 0..crop_h {
            let dst_row = (y0 + y) * w_u + x0;
            let src_row = y * crop_w;
            for x in 0..crop_w {
                let i = src_row + x;
                let biref_f = f32::from(raw_crop.data[i]) / 255.0;
                let gated = (biref_f * outer_soft[i]).max(inner_soft[i]);
                out_data[dst_row + x] = (gated * 255.0).clamp(0.0, 255.0).round_ties_even() as u8;
            }
        }
        on_event(PipelineEvent::Progress(100));
        on_event(PipelineEvent::Completed);
        Ok(GrayImage {
            width,
            height,
            data: out_data,
        })
    }

    /// Run Phase 2 layered reconstruction from a prior [`SegmentResult`] and edited grayscale mask.
    pub fn reconstruct_layered(
        &self,
        seg: &SegmentResult,
        edited_mask: &GrayImage,
        settings: &MaskSettings,
        splat_limit: usize,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
    ) -> Result<SceneResult, InferError> {
        match self.reconstruct_layered_inner(
            seg,
            edited_mask,
            settings,
            splat_limit,
            on_event,
            cancel,
        ) {
            Ok(res) => Ok(res),
            Err(err @ InferError::Cancelled) => {
                on_event(PipelineEvent::Cancelled);
                Err(err)
            }
            Err(err) => {
                on_event(PipelineEvent::Error(err.to_string()));
                Err(err)
            }
        }
    }

    fn reconstruct_layered_inner(
        &self,
        seg: &SegmentResult,
        edited_mask: &GrayImage,
        settings: &MaskSettings,
        splat_limit: usize,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
    ) -> Result<SceneResult, InferError> {
        check_cancel(cancel)?;

        let rgb = &seg.source_rgb;
        let width = rgb.width;
        let height = rgb.height;
        if width == 0 || height == 0 {
            return Err(CoreError::InvalidInput("source_rgb has zero dimensions".into()).into());
        }
        let expected_rgb_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| CoreError::InvalidInput("source_rgb dimensions overflow".into()))?;
        if rgb.data.len() != expected_rgb_len {
            return Err(CoreError::InvalidInput(format!(
                "source_rgb buffer length {} does not match {}x{}x3",
                rgb.data.len(),
                width,
                height
            ))
            .into());
        }
        if edited_mask.width == 0 || edited_mask.height == 0 {
            return Err(CoreError::InvalidInput("edited_mask has zero dimensions".into()).into());
        }
        let expected_mask_len = (edited_mask.width as usize)
            .checked_mul(edited_mask.height as usize)
            .ok_or_else(|| CoreError::InvalidInput("edited_mask dimensions overflow".into()))?;
        if edited_mask.data.len() != expected_mask_len {
            return Err(CoreError::InvalidInput(format!(
                "edited_mask buffer length {} does not match {}x{}",
                edited_mask.data.len(),
                edited_mask.width,
                edited_mask.height
            ))
            .into());
        }
        let focal = seg.focal;

        let resized_mask = resize_gray_bilinear(edited_mask, width, height);
        let alpha = postprocess_mask(resized_mask.as_ref(), settings);
        let hole_mask = dilate_inpaint_mask(&alpha);

        let mut timings = Vec::new();
        let mut device = self.initial_device();

        let (bg_rgb, cutout_mask) = if settings.inpaint_bg {
            on_event(PipelineEvent::StageStarted("inpaint".to_string()));
            on_event(PipelineEvent::Progress(15));
            check_cancel(cancel)?;

            let t_inpaint = Instant::now();
            let pad = compute_tilt_border_pad(width, height, focal);
            let (work_rgb, work_mask) = pad_for_outpaint(rgb, &hole_mask, pad);
            let inpainted = self.run_lama_inpaint(&work_rgb, &work_mask, &device, cancel)?;
            timings.push(StageTiming {
                stage: "inpaint".to_string(),
                seconds: round_ms(t_inpaint.elapsed().as_secs_f32()),
            });
            check_cancel(cancel)?;
            (inpainted, None)
        } else {
            let (blackout_rgb, cutout) = blackout_subject(rgb, &alpha);
            (blackout_rgb, Some(cutout))
        };

        let (fg_g, mut bg_g) = self.run_moge_bg_and_fg(
            rgb,
            &alpha,
            &hole_mask,
            &bg_rgb,
            cutout_mask.as_ref(),
            focal,
            splat_limit,
            &mut device,
            &mut timings,
            on_event,
            cancel,
        )?;

        let camera_xy = (
            width as f32 / (2.0 * focal.max(1e-3)),
            height as f32 / (2.0 * focal.max(1e-3)),
        );
        if cutout_mask.is_none() {
            push_in_hole_bg_behind_fg(&mut bg_g, &fg_g, &hole_mask, camera_xy);
        }

        check_cancel(cancel)?;
        on_event(PipelineEvent::StageStarted("merge".to_string()));
        on_event(PipelineEvent::Progress(80));
        check_cancel(cancel)?;
        let t_merge = Instant::now();
        let merged = merge_gaussians(&fg_g, &bg_g);
        timings.push(StageTiming {
            stage: "merge".to_string(),
            seconds: round_ms(t_merge.elapsed().as_secs_f32()),
        });

        check_cancel(cancel)?;
        on_event(PipelineEvent::StageStarted("pack".to_string()));
        on_event(PipelineEvent::Progress(90));
        check_cancel(cancel)?;
        let t_pack = Instant::now();
        let packed =
            pack_budgeted_scene(&fg_g, &bg_g, splat_limit, camera_xy, (width, height, focal));
        let spv1 = Arc::new(
            pack_gaussians_to_spv1(&merged, width, height, focal, DEFAULT_SPV1_LIMIT)
                .map_err(InferError::Core)?,
        );
        timings.push(StageTiming {
            stage: "pack".to_string(),
            seconds: round_ms(t_pack.elapsed().as_secs_f32()),
        });

        on_event(PipelineEvent::Progress(100));
        on_event(PipelineEvent::Completed);
        Ok(SceneResult {
            packed,
            spv1,
            merged,
            timings,
            device,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moge_bg_and_fg(
        &self,
        rgb: &RgbImage,
        alpha: &MaskF32,
        hole_mask: &GrayImage,
        bg_rgb: &RgbImage,
        cutout_mask: Option<&GrayImage>,
        focal: f32,
        splat_limit: usize,
        device: &mut ExecutionDevice,
        timings: &mut Vec<StageTiming>,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
    ) -> Result<(Gaussians3D, Gaussians3D), InferError> {
        let width = rgb.width;
        let height = rgb.height;
        let fov_x_deg = fov_x_from_focal(width, focal);
        let fg_frac = ((splat_limit as f64) * FG_BUDGET_FRACTION).round_ties_even() as usize;
        let bg_budget = splat_limit.saturating_sub(fg_frac).max(1);

        let (bg_pts, bg_nrm, fg_pts, fg_nrm, bg_alpha, t_fg_start) = if let Some(cutout) =
            cutout_mask
        {
            check_cancel(cancel)?;
            on_event(PipelineEvent::StageStarted("predict_bg".to_string()));
            on_event(PipelineEvent::Progress(40));
            check_cancel(cancel)?;

            let t_bg = Instant::now();
            let (fg_pts, fg_nrm) = {
                let mut sess = Some(self.open_moge_session(device, on_event, cancel)?);
                let res = self
                    .predict_moge_with_sess(&mut sess, rgb, fov_x_deg, device, on_event, cancel)?;
                drop(sess);
                res
            };
            timings.push(StageTiming {
                stage: "predict_bg".to_string(),
                seconds: round_ms(t_bg.elapsed().as_secs_f32()),
            });

            check_cancel(cancel)?;
            on_event(PipelineEvent::StageStarted("predict_fg".to_string()));
            on_event(PipelineEvent::Progress(65));
            check_cancel(cancel)?;

            let t_fg = Instant::now();
            let bg_alpha = MaskF32 {
                width,
                height,
                data: cutout
                    .data
                    .iter()
                    .map(|&v| if v == 0 { 1.0 } else { 0.0 })
                    .collect(),
            };
            (
                fg_pts.clone(),
                fg_nrm.clone(),
                fg_pts,
                fg_nrm,
                bg_alpha,
                t_fg,
            )
        } else {
            let pad = infer_border_pad(bg_rgb.width, bg_rgb.height, width, height);
            let bg_inner = crop_rgb(bg_rgb, pad, pad, width, height);

            check_cancel(cancel)?;
            on_event(PipelineEvent::StageStarted("predict_bg".to_string()));
            on_event(PipelineEvent::Progress(40));
            check_cancel(cancel)?;

            let t_bg = Instant::now();
            let mut moge_sess = Some(self.open_moge_session(device, on_event, cancel)?);
            let (bg_pts_inner, bg_nrm_inner) = self.predict_moge_with_sess(
                &mut moge_sess,
                bg_inner.as_ref(),
                fov_x_deg,
                device,
                on_event,
                cancel,
            )?;
            timings.push(StageTiming {
                stage: "predict_bg".to_string(),
                seconds: round_ms(t_bg.elapsed().as_secs_f32()),
            });

            if check_cancel(cancel).is_err() {
                drop(moge_sess);
                return Err(InferError::Cancelled);
            }
            on_event(PipelineEvent::StageStarted("predict_fg".to_string()));
            on_event(PipelineEvent::Progress(65));
            if check_cancel(cancel).is_err() {
                drop(moge_sess);
                return Err(InferError::Cancelled);
            }

            let t_fg = Instant::now();
            let (fg_pts, fg_nrm) = self.predict_moge_with_sess(
                &mut moge_sess,
                rgb,
                fov_x_deg,
                device,
                on_event,
                cancel,
            )?;
            drop(moge_sess);
            check_cancel(cancel)?;

            let (aligned_pts, aligned_nrm) = align_moge_background(
                &bg_pts_inner,
                &bg_nrm_inner,
                &fg_pts,
                &fg_nrm,
                hole_mask,
                pad,
            );
            let bg_alpha = MaskF32 {
                width: bg_rgb.width,
                height: bg_rgb.height,
                data: vec![1.0; (bg_rgb.width as usize) * (bg_rgb.height as usize)],
            };
            (aligned_pts, aligned_nrm, fg_pts, fg_nrm, bg_alpha, t_fg)
        };

        let bg_cfg = LiftConfig::default_bg(bg_budget, (bg_rgb.height, bg_rgb.width));
        let bg_g = lift_gaussians(
            bg_rgb,
            &bg_alpha,
            &bg_pts,
            &bg_nrm,
            focal,
            Some((width as f32, height as f32)),
            &bg_cfg,
        );

        let (clean_pts, clean_nrm) = clean_foreground_edge_depth(&fg_pts, &fg_nrm, alpha);
        let fg_rgb = decontaminate_edge_colors(rgb, alpha);
        let fg_budget = splat_limit.min(fg_frac.max(splat_limit.saturating_sub(bg_g.len())));
        let fg_cfg = LiftConfig::default_fg().budget_fg(alpha, fg_budget.max(1));
        let fg_g = lift_gaussians(&fg_rgb, alpha, &clean_pts, &clean_nrm, focal, None, &fg_cfg);
        timings.push(StageTiming {
            stage: "predict_fg".to_string(),
            seconds: round_ms(t_fg_start.elapsed().as_secs_f32()),
        });

        Ok((fg_g, bg_g))
    }

    /// Run single-pass MoGe-2 full-scene reconstruction with tilt-aware LaMa border outpainting.
    pub fn reconstruct_full(
        &self,
        image_path: &Path,
        splat_limit: usize,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
    ) -> Result<SceneResult, InferError> {
        match self.reconstruct_full_inner(image_path, splat_limit, on_event, cancel) {
            Ok(res) => Ok(res),
            Err(err @ InferError::Cancelled) => {
                on_event(PipelineEvent::Cancelled);
                Err(err)
            }
            Err(err) => {
                on_event(PipelineEvent::Error(err.to_string()));
                Err(err)
            }
        }
    }

    fn reconstruct_full_inner(
        &self,
        image_path: &Path,
        splat_limit: usize,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
    ) -> Result<SceneResult, InferError> {
        check_cancel(cancel)?;
        on_event(PipelineEvent::StageStarted("prepare".to_string()));
        on_event(PipelineEvent::Progress(20));
        check_cancel(cancel)?;

        let t_prepare = Instant::now();
        let (rgb, focal) = read_image(image_path)?;
        let (width, height) = (rgb.width, rgb.height);
        let fov_x_deg = fov_x_from_focal(width, focal);

        let mut timings = vec![StageTiming {
            stage: "prepare".to_string(),
            seconds: round_ms(t_prepare.elapsed().as_secs_f32()),
        }];
        let mut device = self.initial_device();

        check_cancel(cancel)?;
        on_event(PipelineEvent::StageStarted("predict".to_string()));
        on_event(PipelineEvent::Progress(35));
        check_cancel(cancel)?;

        let t_pred = Instant::now();
        let (pts, nrm) = {
            let mut sess = Some(self.open_moge_session(&mut device, on_event, cancel)?);
            let res = self.predict_moge_with_sess(
                &mut sess,
                &rgb,
                fov_x_deg,
                &mut device,
                on_event,
                cancel,
            )?;
            drop(sess);
            res
        };
        timings.push(StageTiming {
            stage: "predict".to_string(),
            seconds: round_ms(t_pred.elapsed().as_secs_f32()),
        });

        let pad = compute_tilt_border_pad(width, height, focal);
        let (work_rgb, work_pts, work_nrm) = if pad > 0 {
            check_cancel(cancel)?;
            on_event(PipelineEvent::StageStarted("inpaint".to_string()));
            on_event(PipelineEvent::Progress(60));
            check_cancel(cancel)?;

            let t_inp = Instant::now();
            let zero_mask = GrayImage {
                width,
                height,
                data: vec![0; (width as usize) * (height as usize)],
            };
            let (padded_rgb, padded_mask) = pad_for_outpaint(&rgb, &zero_mask, pad);
            let ext_rgb = self.run_lama_inpaint(&padded_rgb, &padded_mask, &device, cancel)?;
            check_cancel(cancel)?;
            let (ext_pts, ext_nrm) = align_moge_background(&pts, &nrm, &pts, &nrm, &zero_mask, pad);
            timings.push(StageTiming {
                stage: "inpaint".to_string(),
                seconds: round_ms(t_inp.elapsed().as_secs_f32()),
            });
            (ext_rgb, ext_pts, ext_nrm)
        } else {
            (rgb, pts, nrm)
        };

        check_cancel(cancel)?;
        on_event(PipelineEvent::StageStarted("pack".to_string()));
        on_event(PipelineEvent::Progress(82));
        check_cancel(cancel)?;

        let t_pack = Instant::now();
        let work_alpha = MaskF32 {
            width: work_rgb.width,
            height: work_rgb.height,
            data: vec![1.0; (work_rgb.width as usize) * (work_rgb.height as usize)],
        };
        let cfg = LiftConfig::full_scene((work_rgb.height, work_rgb.width), splat_limit);
        let gaussians = lift_gaussians(
            &work_rgb,
            &work_alpha,
            &work_pts,
            &work_nrm,
            focal,
            Some((width as f32, height as f32)),
            &cfg,
        );
        let camera_xy = (
            width as f32 / (2.0 * focal.max(1e-3)),
            height as f32 / (2.0 * focal.max(1e-3)),
        );
        let packed = pack_scene(&gaussians, splat_limit, camera_xy, (width, height, focal));
        let spv1 = Arc::new(
            pack_gaussians_to_spv1(&gaussians, width, height, focal, DEFAULT_SPV1_LIMIT)
                .map_err(InferError::Core)?,
        );
        timings.push(StageTiming {
            stage: "pack".to_string(),
            seconds: round_ms(t_pack.elapsed().as_secs_f32()),
        });

        on_event(PipelineEvent::Progress(100));
        on_event(PipelineEvent::Completed);
        Ok(SceneResult {
            packed,
            spv1,
            merged: gaussians,
            timings,
            device,
        })
    }

    /// Extract a single-pass MoGe-2 point cloud from an RGB image using local ONNX inference.
    ///
    /// Downscales images exceeding `max_edge` (clamped to `256..=1536`) preserving aspect ratio
    /// and scales `focal_px` to keep EXIF horizontal FOV invariant. Reuses the engine's
    /// `ModelEpPolicy` and GPU-to-CPU fallback path.
    pub fn extract_moge2_point_cloud(
        &self,
        rgb: &RgbImage,
        focal_px: f32,
        max_edge: u32,
        cancel: &AtomicBool,
    ) -> Result<PointCloudData, InferError> {
        check_cancel(cancel)?;
        validate_rgb_image(rgb)?;
        if !focal_px.is_finite() || focal_px <= 0.0 {
            return Err(
                CoreError::InvalidInput("focal_px must be finite and positive".into()).into(),
            );
        }

        let work_rgb = resize_rgb_for_max_edge(rgb, max_edge);
        let scaled_focal = focal_px * (work_rgb.width as f32 / rgb.width as f32);
        let fov_x_deg = fov_x_from_focal(work_rgb.width, scaled_focal);

        let mut device = self.initial_device();
        let noop = |_ev: PipelineEvent| {};
        let mut sess = Some(self.open_moge_session(&mut device, &noop, cancel)?);
        let res = self.predict_moge_with_sess(
            &mut sess,
            work_rgb.as_ref(),
            fov_x_deg,
            &mut device,
            &noop,
            cancel,
        );
        drop(sess);
        let (pts, nrm) = res?;
        check_cancel(cancel)?;
        build_point_cloud_from_moge_output(&pts, &nrm, work_rgb.as_ref(), scaled_focal)
    }

    fn run_stage_with_fallback<T, F>(
        &self,
        model: ModelId,
        model_path: &Path,
        device: &mut ExecutionDevice,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
        mut exec: F,
    ) -> Result<T, InferError>
    where
        F: FnMut(&mut dyn ModelSession, &AtomicBool) -> Result<T, InferError>,
    {
        check_cancel(cancel)?;
        let backend = self.effective_backend(model, device);
        let attempt = (|| -> Result<T, InferError> {
            let mut sess = self
                .runner
                .open_session(model, model_path, backend, cancel)?;
            check_cancel(cancel)?;
            let out = exec(sess.as_mut(), cancel);
            drop(sess);
            out
        })();

        match attempt {
            Ok(val) => Ok(val),
            Err(err) if backend.is_gpu() && err.is_fallback_eligible() => {
                check_cancel(cancel)?;
                let reason = err.to_string();
                *device = ExecutionDevice::CpuFallback(reason.clone());
                on_event(PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(
                    reason,
                )));
                let mut cpu_sess =
                    self.runner
                        .open_session(model, model_path, EpBackend::Cpu, cancel)?;
                check_cancel(cancel)?;
                let out = exec(cpu_sess.as_mut(), cancel);
                drop(cpu_sess);
                out
            }
            Err(err) => Err(err),
        }
    }

    fn open_moge_session(
        &self,
        device: &mut ExecutionDevice,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
    ) -> Result<Box<dyn ModelSession>, InferError> {
        check_cancel(cancel)?;
        let model_path = self.store.model_path(ModelId::MoGe2);
        let backend = self.effective_backend(ModelId::MoGe2, device);
        match self
            .runner
            .open_session(ModelId::MoGe2, &model_path, backend, cancel)
        {
            Ok(sess) => {
                check_cancel(cancel)?;
                Ok(sess)
            }
            Err(err) if backend.is_gpu() && err.is_fallback_eligible() => {
                check_cancel(cancel)?;
                let reason = err.to_string();
                *device = ExecutionDevice::CpuFallback(reason.clone());
                on_event(PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(
                    reason,
                )));
                let sess = self.runner.open_session(
                    ModelId::MoGe2,
                    &model_path,
                    EpBackend::Cpu,
                    cancel,
                )?;
                check_cancel(cancel)?;
                Ok(sess)
            }
            Err(err) => Err(err),
        }
    }

    fn predict_moge_with_sess(
        &self,
        sess: &mut Option<Box<dyn ModelSession>>,
        rgb: &RgbImage,
        fov_x_deg: f32,
        device: &mut ExecutionDevice,
        on_event: &(dyn Fn(PipelineEvent) + Sync),
        cancel: &AtomicBool,
    ) -> Result<(PointMap, NormalMap), InferError> {
        check_cancel(cancel)?;
        let inp = moge_preprocess(rgb, MOGE_DEFAULT_TOKENS);
        let mut active = sess
            .take()
            .ok_or_else(|| InferError::Runtime("MoGe-2 session not open".to_string()))?;
        let attempt = active
            .run_moge2(
                &inp.tensor_chw,
                inp.height,
                inp.width,
                inp.num_tokens,
                cancel,
            )
            .and_then(|raw| {
                validate_moge_output(&raw)?;
                Ok(raw)
            });
        let can_fallback = self.effective_backend(ModelId::MoGe2, device).is_gpu();
        let raw = match attempt {
            Ok(raw) => {
                *sess = Some(active);
                raw
            }
            Err(err) if can_fallback && err.is_fallback_eligible() => {
                // Release the failing GPU session before checking cancel / opening the CPU fallback session.
                drop(active);
                check_cancel(cancel)?;
                let reason = err.to_string();
                *device = ExecutionDevice::CpuFallback(reason.clone());
                on_event(PipelineEvent::DeviceChanged(ExecutionDevice::CpuFallback(
                    reason,
                )));
                let model_path = self.store.model_path(ModelId::MoGe2);
                let mut cpu_sess = self.runner.open_session(
                    ModelId::MoGe2,
                    &model_path,
                    EpBackend::Cpu,
                    cancel,
                )?;
                check_cancel(cancel)?;
                let raw = cpu_sess.run_moge2(
                    &inp.tensor_chw,
                    inp.height,
                    inp.width,
                    inp.num_tokens,
                    cancel,
                )?;
                validate_moge_output(&raw)?;
                *sess = Some(cpu_sess);
                raw
            }
            Err(err) => return Err(err),
        };

        Ok(moge_postprocess(
            &raw.points,
            &raw.normals,
            &raw.mask,
            raw.raw_hw,
            raw.metric_scale,
            (rgb.height, rgb.width),
            fov_x_deg,
        ))
    }

    fn run_lama_inpaint(
        &self,
        work_rgb: &RgbImage,
        hole_mask: &GrayImage,
        active_device: &ExecutionDevice,
        cancel: &AtomicBool,
    ) -> Result<RgbImage, InferError> {
        check_cancel(cancel)?;
        if !hole_mask.data.iter().any(|&v| v > 0) {
            return Ok(work_rgb.clone());
        }

        let orig_w = work_rgb.width;
        let orig_h = work_rgb.height;
        let (resized_rgb, resized_mask) = resize_for_lama(work_rgb, hole_mask);
        let (pad_rgb, work_hw) = pad_to_multiple_8_rgb(resized_rgb.as_ref());
        let (pad_mask, _) = pad_to_multiple_8_gray(resized_mask.as_ref());

        let (img_nchw, msk_nchw) = pack_lama_tensors(&pad_rgb, &pad_mask);
        let model_path = self.store.model_path(ModelId::LaMa);
        let initial_backend = self.effective_backend(ModelId::LaMa, active_device);

        let expected_lama = 3 * (pad_rgb.width as usize) * (pad_rgb.height as usize);
        let pred_nchw = {
            let attempt = (|| -> Result<Vec<f32>, InferError> {
                let mut sess = self.runner.open_session(
                    ModelId::LaMa,
                    &model_path,
                    initial_backend,
                    cancel,
                )?;
                check_cancel(cancel)?;
                let res =
                    sess.run_lama(&img_nchw, &msk_nchw, pad_rgb.height, pad_rgb.width, cancel);
                drop(sess);
                let out = res?;
                validate_lama_output(&out, expected_lama)?;
                Ok(out)
            })();

            match attempt {
                Ok(out) => out,
                Err(err) if initial_backend.is_gpu() && err.is_fallback_eligible() => {
                    check_cancel(cancel)?;
                    let mut cpu_sess = self.runner.open_session(
                        ModelId::LaMa,
                        &model_path,
                        EpBackend::Cpu,
                        cancel,
                    )?;
                    check_cancel(cancel)?;
                    let res = cpu_sess.run_lama(
                        &img_nchw,
                        &msk_nchw,
                        pad_rgb.height,
                        pad_rgb.width,
                        cancel,
                    );
                    drop(cpu_sess);
                    let out = res?;
                    validate_lama_output(&out, expected_lama)?;
                    out
                }
                Err(err) => return Err(err),
            }
        };
        let inpainted_padded = unpack_lama_output(&pred_nchw, pad_rgb.width, pad_rgb.height);
        let inpainted_work = unpad_rgb(&inpainted_padded, work_hw);
        let inpainted_full = if inpainted_work.width != orig_w || inpainted_work.height != orig_h {
            resize_rgb_bilinear(&inpainted_work, orig_w, orig_h)
        } else {
            inpainted_work
        };

        let mut out_data = work_rgb.data.clone();
        for (i, &m) in hole_mask.data.iter().enumerate() {
            if m > 0 {
                let base = i * 3;
                out_data[base..base + 3].copy_from_slice(&inpainted_full.data[base..base + 3]);
            }
        }
        Ok(RgbImage {
            width: orig_w,
            height: orig_h,
            data: out_data,
        })
    }
}

fn backend_for(device: &ExecutionDevice) -> EpBackend {
    match device {
        ExecutionDevice::DirectMl => EpBackend::DirectMl,
        ExecutionDevice::CoreMl => EpBackend::CoreMl,
        ExecutionDevice::CpuDefault
        | ExecutionDevice::CpuForced
        | ExecutionDevice::CpuFallback(_) => EpBackend::Cpu,
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), InferError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(InferError::Cancelled);
    }
    Ok(())
}

fn round_ms(seconds: f32) -> f32 {
    (seconds * 1000.0).round_ties_even() / 1000.0
}

fn fov_x_from_focal(width: u32, focal: f32) -> f32 {
    let denom = 2.0 * f64::from(focal.max(1e-3));
    (2.0 * (f64::from(width) / denom).atan().to_degrees()) as f32
}

fn infer_border_pad(bg_w: u32, bg_h: u32, orig_w: u32, orig_h: u32) -> u32 {
    let dw = bg_w.saturating_sub(orig_w);
    let dh = bg_h.saturating_sub(orig_h);
    if dh > 0 && dh == dw && dh.is_multiple_of(2) {
        dh / 2
    } else {
        0
    }
}

fn crop_rgb(img: &RgbImage, x0: u32, y0: u32, w: u32, h: u32) -> Cow<'_, RgbImage> {
    if x0 == 0 && y0 == 0 && w == img.width && h == img.height {
        return Cow::Borrowed(img);
    }
    let src_w = img.width as usize;
    let dst_w = w as usize;
    let dst_h = h as usize;
    let mut data = vec![0u8; dst_w * dst_h * 3];
    for y in 0..dst_h {
        let src_start = ((y0 as usize + y) * src_w + x0 as usize) * 3;
        let dst_start = y * dst_w * 3;
        data[dst_start..dst_start + dst_w * 3]
            .copy_from_slice(&img.data[src_start..src_start + dst_w * 3]);
    }
    Cow::Owned(RgbImage {
        width: w,
        height: h,
        data,
    })
}

fn blackout_subject(rgb: &RgbImage, alpha: &MaskF32) -> (RgbImage, GrayImage) {
    let mut bg_data = rgb.data.clone();
    let mut cutout = Vec::with_capacity(alpha.data.len());
    for (i, &a) in alpha.data.iter().enumerate() {
        if a > 0.5 {
            cutout.push(255u8);
            let base = i * 3;
            bg_data[base] = 0;
            bg_data[base + 1] = 0;
            bg_data[base + 2] = 0;
        } else {
            cutout.push(0u8);
        }
    }
    (
        RgbImage {
            width: rgb.width,
            height: rgb.height,
            data: bg_data,
        },
        GrayImage {
            width: rgb.width,
            height: rgb.height,
            data: cutout,
        },
    )
}

fn prepare_birefnet_input(rgb: &RgbImage, size: u32) -> Vec<f32> {
    let resized = resize_rgb_bilinear(rgb, size, size);
    let n = (size as usize) * (size as usize);
    let mut chw = vec![0.0_f32; 3 * n];
    let (r_plane, rest) = chw.split_at_mut(n);
    let (g_plane, b_plane) = rest.split_at_mut(n);
    for i in 0..n {
        let base = i * 3;
        r_plane[i] = (f32::from(resized.data[base]) / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
        g_plane[i] =
            (f32::from(resized.data[base + 1]) / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
        b_plane[i] =
            (f32::from(resized.data[base + 2]) / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }
    chw
}

fn postprocess_birefnet_logits(
    logits: &[f32],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> GrayImage {
    let prob: Vec<f32> = logits
        .iter()
        .map(|&l| 1.0_f32 / (1.0_f32 + (-l).exp()))
        .collect();
    let resized = resize_linear_f32(
        &prob,
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
        1,
    );
    let data = resized
        .into_iter()
        .map(|p| (p * 255.0).clamp(0.0, 255.0).round_ties_even() as u8)
        .collect();
    GrayImage {
        width: dst_w,
        height: dst_h,
        data,
    }
}

fn resize_gray_bilinear(mask: &GrayImage, dst_w: u32, dst_h: u32) -> Cow<'_, GrayImage> {
    if mask.width == dst_w && mask.height == dst_h {
        return Cow::Borrowed(mask);
    }
    let src_f: Vec<f32> = mask.data.iter().map(|&v| f32::from(v)).collect();
    let dst_f = resize_linear_f32(
        &src_f,
        mask.width as usize,
        mask.height as usize,
        dst_w as usize,
        dst_h as usize,
        1,
    );
    let data = dst_f
        .into_iter()
        .map(|v| v.clamp(0.0, 255.0).round_ties_even() as u8)
        .collect();
    Cow::Owned(GrayImage {
        width: dst_w,
        height: dst_h,
        data,
    })
}

fn resize_rgb_bilinear(rgb: &RgbImage, dst_w: u32, dst_h: u32) -> RgbImage {
    if rgb.width == dst_w && rgb.height == dst_h {
        return rgb.clone();
    }
    let src_f: Vec<f32> = rgb.data.iter().map(|&v| f32::from(v)).collect();
    let dst_f = resize_linear_f32(
        &src_f,
        rgb.width as usize,
        rgb.height as usize,
        dst_w as usize,
        dst_h as usize,
        3,
    );
    let data = dst_f
        .into_iter()
        .map(|v| v.clamp(0.0, 255.0).round_ties_even() as u8)
        .collect();
    RgbImage {
        width: dst_w,
        height: dst_h,
        data,
    }
}

fn resize_linear_f32(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Vec<f32> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    if src_w == dst_w && src_h == dst_h {
        return src[..src_w * src_h * channels].to_vec();
    }
    let mut x_coords = Vec::with_capacity(dst_w);
    let sx_scale = src_w as f64 / dst_w as f64;
    for dx in 0..dst_w {
        let sx = (dx as f64 + 0.5) * sx_scale - 0.5;
        let ix = sx.floor() as isize;
        let fx = (sx - ix as f64) as f32;
        let x0 = ix.clamp(0, src_w as isize - 1) as usize;
        let x1 = (ix + 1).clamp(0, src_w as isize - 1) as usize;
        x_coords.push((x0, x1, fx));
    }

    let mut dst = vec![0.0_f32; dst_w * dst_h * channels];
    let sy_scale = src_h as f64 / dst_h as f64;
    for dy in 0..dst_h {
        let sy = (dy as f64 + 0.5) * sy_scale - 0.5;
        let iy = sy.floor() as isize;
        let fy = (sy - iy as f64) as f32;
        let wy0 = 1.0 - fy;
        let y0 = iy.clamp(0, src_h as isize - 1) as usize;
        let y1 = (iy + 1).clamp(0, src_h as isize - 1) as usize;
        let row0 = y0 * src_w * channels;
        let row1 = y1 * src_w * channels;
        let dst_row = dy * dst_w * channels;
        for (dx, &(x0, x1, fx)) in x_coords.iter().enumerate() {
            let wx0 = 1.0 - fx;
            let i00 = row0 + x0 * channels;
            let i01 = row0 + x1 * channels;
            let i10 = row1 + x0 * channels;
            let i11 = row1 + x1 * channels;
            let out_base = dst_row + dx * channels;
            for c in 0..channels {
                let top = src[i00 + c] * wx0 + src[i01 + c] * fx;
                let bot = src[i10 + c] * wx0 + src[i11 + c] * fx;
                dst[out_base + c] = top * wy0 + bot * fy;
            }
        }
    }
    dst
}

fn resize_for_lama<'a>(
    rgb: &'a RgbImage,
    hole_mask: &'a GrayImage,
) -> (Cow<'a, RgbImage>, Cow<'a, GrayImage>) {
    let max_dim = rgb.width.max(rgb.height);
    if max_dim <= MAX_INPAINT_DIM {
        return (Cow::Borrowed(rgb), Cow::Borrowed(hole_mask));
    }
    let scale = f64::from(MAX_INPAINT_DIM) / f64::from(max_dim);
    let work_w = ((f64::from(rgb.width) * scale).round_ties_even() as u32).max(1);
    let work_h = ((f64::from(rgb.height) * scale).round_ties_even() as u32).max(1);
    (
        Cow::Owned(resize_rgb_area(rgb, work_w, work_h)),
        Cow::Owned(resize_gray_nearest(hole_mask, work_w, work_h)),
    )
}

fn resize_rgb_area(rgb: &RgbImage, dst_w: u32, dst_h: u32) -> RgbImage {
    let src_w = rgb.width as usize;
    let src_h = rgb.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let sx = src_w as f64 / dw as f64;
    let sy = src_h as f64 / dh as f64;

    let mut tmp = vec![0.0_f64; src_h * dw * 3];
    for dx in 0..dw {
        let x0 = dx as f64 * sx;
        let x1 = (dx + 1) as f64 * sx;
        let ix0 = (x0.floor() as usize).min(src_w - 1);
        let ix1 = (x1.ceil() as usize).min(src_w);
        let mut w_sum = 0.0_f64;
        for ix in ix0..ix1 {
            let w_x = x1.min((ix + 1) as f64) - x0.max(ix as f64);
            if w_x <= 0.0 {
                continue;
            }
            w_sum += w_x;
            for y in 0..src_h {
                let s = (y * src_w + ix) * 3;
                let d = (y * dw + dx) * 3;
                for c in 0..3 {
                    tmp[d + c] += f64::from(rgb.data[s + c]) * w_x;
                }
            }
        }
        if w_sum > 0.0 {
            let inv = 1.0 / w_sum;
            for y in 0..src_h {
                let d = (y * dw + dx) * 3;
                for c in 0..3 {
                    tmp[d + c] *= inv;
                }
            }
        }
    }

    let mut data = vec![0u8; dw * dh * 3];
    for dy in 0..dh {
        let y0 = dy as f64 * sy;
        let y1 = (dy + 1) as f64 * sy;
        let iy0 = (y0.floor() as usize).min(src_h - 1);
        let iy1 = (y1.ceil() as usize).min(src_h);
        let mut acc = vec![0.0_f64; dw * 3];
        let mut w_sum = 0.0_f64;
        for iy in iy0..iy1 {
            let w_y = y1.min((iy + 1) as f64) - y0.max(iy as f64);
            if w_y <= 0.0 {
                continue;
            }
            w_sum += w_y;
            let row = iy * dw * 3;
            for k in 0..(dw * 3) {
                acc[k] += tmp[row + k] * w_y;
            }
        }
        let inv = if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 };
        let dst_row = dy * dw * 3;
        for k in 0..(dw * 3) {
            data[dst_row + k] = (acc[k] * inv).clamp(0.0, 255.0).round_ties_even() as u8;
        }
    }

    RgbImage {
        width: dst_w,
        height: dst_h,
        data,
    }
}

fn resize_gray_nearest(mask: &GrayImage, dst_w: u32, dst_h: u32) -> GrayImage {
    let sw = mask.width as usize;
    let sh = mask.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut data = Vec::with_capacity(dw * dh);
    for dy in 0..dh {
        let sy = ((dy * sh) / dh).min(sh - 1);
        let row = sy * sw;
        for dx in 0..dw {
            let sx = ((dx * sw) / dw).min(sw - 1);
            data.push(mask.data[row + sx]);
        }
    }
    GrayImage {
        width: dst_w,
        height: dst_h,
        data,
    }
}

fn pack_lama_tensors(rgb: &RgbImage, mask: &GrayImage) -> (Vec<f32>, Vec<f32>) {
    let n = (rgb.width as usize) * (rgb.height as usize);
    let mut img_chw = vec![0.0_f32; 3 * n];
    let (r_plane, rest) = img_chw.split_at_mut(n);
    let (g_plane, b_plane) = rest.split_at_mut(n);
    for i in 0..n {
        let base = i * 3;
        r_plane[i] = f32::from(rgb.data[base]) / 255.0;
        g_plane[i] = f32::from(rgb.data[base + 1]) / 255.0;
        b_plane[i] = f32::from(rgb.data[base + 2]) / 255.0;
    }
    let msk_chw = mask
        .data
        .iter()
        .map(|&v| if v > 0 { 1.0_f32 } else { 0.0_f32 })
        .collect();
    (img_chw, msk_chw)
}

fn unpack_lama_output(pred_nchw: &[f32], width: u32, height: u32) -> RgbImage {
    let n = (width as usize) * (height as usize);
    let r_plane = &pred_nchw[..n];
    let g_plane = &pred_nchw[n..2 * n];
    let b_plane = &pred_nchw[2 * n..3 * n];
    let mut data = vec![0u8; 3 * n];
    for i in 0..n {
        let base = i * 3;
        data[base] = (r_plane[i] * 255.0).clamp(0.0, 255.0).round_ties_even() as u8;
        data[base + 1] = (g_plane[i] * 255.0).clamp(0.0, 255.0).round_ties_even() as u8;
        data[base + 2] = (b_plane[i] * 255.0).clamp(0.0, 255.0).round_ties_even() as u8;
    }
    RgbImage {
        width,
        height,
        data,
    }
}

/// Pack MoGe-2 camera-space points, normals, and RGB into a [`PointCloudData`] (`model_tag = 2`).
///
/// Filters non-finite and non-positive-depth pixels, computes silhouette `edge_weight` from
/// depth discontinuities and RGB luminance gradients, and rejects clouds with no valid depths.
pub fn build_point_cloud_from_moge_output(
    pts: &PointMap,
    nrm: &NormalMap,
    rgb: &RgbImage,
    focal_px: f32,
) -> Result<PointCloudData, InferError> {
    validate_rgb_image(rgb)?;
    if !focal_px.is_finite() || focal_px <= 0.0 {
        return Err(CoreError::InvalidInput("focal_px must be finite and positive".into()).into());
    }
    let width = rgb.width;
    let height = rgb.height;
    let pixels = (width as usize) * (height as usize);
    if pts.width != width || pts.height != height || pts.xyz.len() != pixels {
        return Err(CoreError::InvalidInput(format!(
            "PointMap ({}x{}, {} elems) does not match RGB ({width}x{height})",
            pts.width,
            pts.height,
            pts.xyz.len()
        ))
        .into());
    }
    if nrm.width != width || nrm.height != height || nrm.nrm.len() != pixels {
        return Err(CoreError::InvalidInput(format!(
            "NormalMap ({}x{}, {} elems) does not match RGB ({width}x{height})",
            nrm.width,
            nrm.height,
            nrm.nrm.len()
        ))
        .into());
    }

    let mut depths = vec![0.0_f32; pixels];
    let mut valid_count = 0usize;
    for (i, p) in pts.xyz.iter().enumerate() {
        if is_valid_point_xyz(*p) {
            depths[i] = p[2];
            valid_count += 1;
        }
    }
    if valid_count == 0 {
        return Err(CoreError::InvalidInput(
            "MoGe-2 point cloud has no valid positive-depth points".into(),
        )
        .into());
    }

    let edge_weights = compute_edge_weight_from_depth_rgb(&depths, rgb);
    let mut points = Vec::with_capacity(valid_count);
    let mut valid_depths = Vec::with_capacity(valid_count);
    for i in 0..pixels {
        let p = pts.xyz[i];
        if !is_valid_point_xyz(p) {
            continue;
        }
        let base = i * 3;
        valid_depths.push(p[2]);
        points.push(PointCloudPoint {
            pos: p,
            rgb: [rgb.data[base], rgb.data[base + 1], rgb.data[base + 2]],
            edge_weight: edge_weights[i],
            normal: quantize_normal_i8(nrm.nrm[i]),
        });
    }

    let center_depth_m = median_positive_depth(&mut valid_depths);
    if !center_depth_m.is_finite() || center_depth_m <= 0.0 {
        return Err(CoreError::InvalidInput(
            "MoGe-2 point cloud median depth must be finite and positive".into(),
        )
        .into());
    }

    Ok(PointCloudData {
        width,
        height,
        focal_px,
        center_depth_m,
        model_tag: 2,
        flags: 0,
        points,
    })
}

fn validate_rgb_image(rgb: &RgbImage) -> Result<(), InferError> {
    if rgb.width == 0 || rgb.height == 0 {
        return Err(CoreError::InvalidInput("rgb image has zero dimensions".into()).into());
    }
    let expected = (rgb.width as usize)
        .checked_mul(rgb.height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| CoreError::InvalidInput("rgb image dimensions overflow".into()))?;
    if rgb.data.len() != expected {
        return Err(CoreError::InvalidInput(format!(
            "rgb buffer length {} does not match {}x{}x3",
            rgb.data.len(),
            rgb.width,
            rgb.height
        ))
        .into());
    }
    Ok(())
}

fn resize_rgb_for_max_edge(rgb: &RgbImage, max_edge: u32) -> Cow<'_, RgbImage> {
    let target_max = max_edge.clamp(POINTCLOUD_MIN_EDGE, POINTCLOUD_MAX_EDGE);
    let src_max = rgb.width.max(rgb.height);
    if src_max <= target_max {
        return Cow::Borrowed(rgb);
    }
    let scale = f64::from(target_max) / f64::from(src_max);
    let work_w = ((f64::from(rgb.width) * scale).round_ties_even() as u32).max(1);
    let work_h = ((f64::from(rgb.height) * scale).round_ties_even() as u32).max(1);
    Cow::Owned(resize_rgb_area(rgb, work_w, work_h))
}

fn is_valid_point_xyz(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite() && p[2] > 0.0
}

fn quantize_normal_i8(n: [f32; 3]) -> [i8; 3] {
    if !n[0].is_finite() || !n[1].is_finite() || !n[2].is_finite() {
        return [0, 0, -127];
    }
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if !len.is_finite() || len <= 1e-6 {
        return [0, 0, -127];
    }
    let inv = 1.0 / len;
    [
        (n[0] * inv * 127.0).clamp(-127.0, 127.0).round_ties_even() as i8,
        (n[1] * inv * 127.0).clamp(-127.0, 127.0).round_ties_even() as i8,
        (n[2] * inv * 127.0).clamp(-127.0, 127.0).round_ties_even() as i8,
    ]
}

fn median_positive_depth(depths: &mut [f32]) -> f32 {
    depths.sort_unstable_by(f32::total_cmp);
    let mid = depths.len() / 2;
    if depths.len().is_multiple_of(2) {
        0.5 * (depths[mid - 1] + depths[mid])
    } else {
        depths[mid]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_moge2_point_cloud_filters_invalid_z_and_sets_model_tag_2() {
        let rgb = RgbImage {
            width: 2,
            height: 2,
            data: vec![
                10, 20, 30, // (0,0) valid z=2.0
                40, 50, 60, // (1,0) invalid z<=0
                200, 210, 220, // (0,1) valid z=4.0
                70, 80, 90, // (1,1) valid z=6.0
            ],
        };
        let pts = PointMap {
            width: 2,
            height: 2,
            xyz: vec![
                [-0.5, -0.5, 2.0],
                [0.0, 0.0, 0.0],
                [-1.0, 1.0, 4.0],
                [1.5, 1.5, 6.0],
            ],
        };
        let nrm = NormalMap {
            width: 2,
            height: 2,
            nrm: vec![
                [0.0, 0.0, -1.0],
                [f32::NAN, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
            ],
        };

        let cloud = build_point_cloud_from_moge_output(&pts, &nrm, &rgb, 800.0).unwrap();
        assert_eq!(cloud.model_tag, 2);
        assert_eq!(cloud.width, 2);
        assert_eq!(cloud.height, 2);
        assert!((cloud.focal_px - 800.0).abs() < 1e-5);
        assert!((cloud.center_depth_m - 4.0).abs() < 1e-5);
        assert_eq!(cloud.points.len(), 3);
        assert_eq!(cloud.points[0].pos, [-0.5, -0.5, 2.0]);
        assert_eq!(cloud.points[0].rgb, [10, 20, 30]);
        assert_eq!(cloud.points[0].normal, [0, 0, -127]);
        // Neighboring invalid pixel (1,0) forces silhouette edge weight to 255.
        assert_eq!(cloud.points[0].edge_weight, 255);
        assert_eq!(cloud.points[1].pos, [-1.0, 1.0, 4.0]);
        assert_eq!(cloud.points[1].normal, [127, 0, 0]);
        assert_eq!(cloud.points[2].pos, [1.5, 1.5, 6.0]);
        assert_eq!(cloud.points[2].normal, [0, 127, 0]);
    }

    #[test]
    fn test_build_moge2_point_cloud_rejects_all_invalid_depths() {
        let rgb = RgbImage {
            width: 2,
            height: 1,
            data: vec![0; 6],
        };
        let pts = PointMap {
            width: 2,
            height: 1,
            xyz: vec![[0.0, 0.0, -1.0], [f32::NAN, 0.0, 2.0]],
        };
        let nrm = NormalMap {
            width: 2,
            height: 1,
            nrm: vec![[0.0, 0.0, 1.0]; 2],
        };

        assert!(build_point_cloud_from_moge_output(&pts, &nrm, &rgb, 500.0).is_err());
    }

    #[test]
    fn test_extract_moge2_point_cloud_resizes_scales_focal_and_falls_back() {
        struct RecordingRunner {
            attempts: Arc<std::sync::Mutex<Vec<(EpBackend, u32, u32)>>>,
        }
        struct RecordingSession {
            attempts: Arc<std::sync::Mutex<Vec<(EpBackend, u32, u32)>>>,
            backend: EpBackend,
        }
        impl ModelSession for RecordingSession {
            fn run_birefnet(
                &mut self,
                _: &[f32],
                _: u32,
                _: u32,
                _: &AtomicBool,
            ) -> Result<Vec<f32>, InferError> {
                Err(InferError::Runtime("unused".into()))
            }
            fn run_lama(
                &mut self,
                _: &[f32],
                _: &[f32],
                _: u32,
                _: u32,
                _: &AtomicBool,
            ) -> Result<Vec<f32>, InferError> {
                Err(InferError::Runtime("unused".into()))
            }
            fn run_moge2(
                &mut self,
                _: &[f32],
                height: u32,
                width: u32,
                _: u32,
                _: &AtomicBool,
            ) -> Result<crate::session::MogeRawOutput, InferError> {
                self.attempts
                    .lock()
                    .unwrap()
                    .push((self.backend, width, height));
                if self.backend.is_gpu() {
                    return Err(InferError::Runtime("simulated GPU error".into()));
                }
                let n = (width * height) as usize;
                let mut points = Vec::with_capacity(n * 3);
                let mut normals = Vec::with_capacity(n * 3);
                for y in 0..height {
                    let py = ((y as f32 + 0.5) - height as f32 * 0.5) * (3.0 / 250.0);
                    for x in 0..width {
                        let px = ((x as f32 + 0.5) - width as f32 * 0.5) * (3.0 / 250.0);
                        points.extend_from_slice(&[px, py, 3.0]);
                        normals.extend_from_slice(&[0.0, 0.0, -1.0]);
                    }
                }
                Ok(crate::session::MogeRawOutput {
                    points,
                    normals,
                    mask: vec![1.0; n],
                    raw_hw: (height, width),
                    metric_scale: 1.0,
                })
            }
        }
        impl SessionRunner for RecordingRunner {
            fn open_session(
                &self,
                model: ModelId,
                _: &Path,
                backend: EpBackend,
                _: &AtomicBool,
            ) -> Result<Box<dyn ModelSession>, InferError> {
                assert_eq!(model, ModelId::MoGe2);
                Ok(Box::new(RecordingSession {
                    attempts: Arc::clone(&self.attempts),
                    backend,
                }))
            }
        }

        let attempts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let runner = Arc::new(RecordingRunner {
            attempts: Arc::clone(&attempts),
        });
        let tmp_dir =
            std::env::temp_dir().join(format!("splat_infer_pc_test_{}", std::process::id()));
        let install_dir = tmp_dir.join("install");
        let data_dir = tmp_dir.join("data");
        std::fs::create_dir_all(&install_dir).unwrap();
        std::fs::create_dir_all(data_dir.join("models")).unwrap();
        let manifest = r#"{
  "version": 1,
  "models": [
    {"id": "birefnet", "filename": "birefnet.onnx", "bytes": 0, "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "url": ""},
    {"id": "lama", "filename": "lama.onnx", "bytes": 0, "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "url": ""},
    {"id": "moge2", "filename": "moge2.onnx", "bytes": 0, "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "url": ""}
  ]
}"#;
        std::fs::write(install_dir.join("manifest.json"), manifest).unwrap();
        std::fs::write(data_dir.join("models/moge2.onnx"), b"").unwrap();
        let store = ModelStore::new(install_dir, data_dir).unwrap();
        let engine = InferenceEngine::with_runner(store, runner)
            .with_model_policy(ModelId::MoGe2, ModelEpPolicy::GpuWithCpuFallback)
            .with_compute_device(ComputeDevice::Auto);

        let rgb = RgbImage {
            width: 600,
            height: 300,
            data: vec![120; 600 * 300 * 3],
        };
        let cancel = AtomicBool::new(false);
        let cloud = engine
            .extract_moge2_point_cloud(&rgb, 500.0, 300, &cancel)
            .unwrap();

        assert_eq!(cloud.model_tag, 2);
        assert_eq!(cloud.width, 300);
        assert_eq!(cloud.height, 150);
        assert!((cloud.focal_px - 250.0).abs() < 1e-4);
        assert!((cloud.center_depth_m - 3.0).abs() < 1e-3);
        assert_eq!(cloud.points.len(), 300 * 150);

        let recorded = attempts.lock().unwrap().clone();
        if EpBackend::platform_gpu().is_gpu() {
            assert_eq!(
                recorded,
                vec![
                    (EpBackend::platform_gpu(), 300, 150),
                    (EpBackend::Cpu, 300, 150),
                ]
            );
        } else {
            assert_eq!(recorded, vec![(EpBackend::Cpu, 300, 150)]);
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_quantize_normal_i8_fallback_for_degenerate_and_overflow_inputs() {
        assert_eq!(quantize_normal_i8([0.0, 0.0, 0.0]), [0, 0, -127]);
        assert_eq!(quantize_normal_i8([f32::NAN, 0.0, 0.0]), [0, 0, -127]);
        assert_eq!(quantize_normal_i8([1e20, 0.0, 0.0]), [0, 0, -127]);
    }
}
