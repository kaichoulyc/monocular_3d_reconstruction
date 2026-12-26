//! Pure-Rust optional HTTP client connecting Splat Studio Desktop to a local Python/CUDA
//! Splat Studio server (`http://127.0.0.1:8765`), unlocking SAM 3, Full Scene `gs-refine`,
//! SAM 3D Objects, UV PNG meshes, multi-item 3D props, and AI Water Flow without adding any
//! prerequisites to standalone installs.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use reqwest::blocking::{multipart, Body, Client};
use serde::{Deserialize, Serialize};
use splat_core::{parse_mgp1_bytes, PointCloudData};
use splat_render::{HybridSceneManifest, SceneEffects};
use thiserror::Error;

const PROBE_TIMEOUT: Duration = Duration::from_millis(1500);
const OP_TIMEOUT: Duration = Duration::from_secs(30);
const LONG_TIMEOUT: Duration = Duration::from_secs(600);
const POINTCLOUD_MIN_EDGE: u32 = 256;
const POINTCLOUD_MAX_EDGE: u32 = 1536;

const ALLOWED_TOP_LEVEL_AUTOSAVE_FILES: &[&str] = &[
    "metadata.json",
    "mask.png",
    "scene.splat",
    "scene.spv1",
    "scene.ply",
    "source.jpg",
    "source.jpeg",
    "source.png",
    "source.webp",
    "source.img",
];
const ALLOWED_HYBRID_EXTENSIONS: &[&str] = &[
    "json", "glb", "gltf", "bin", "ply", "png", "jpg", "jpeg", "webp",
];

/// Errors emitted by [`BridgeClient`].
#[derive(Debug, Error)]
pub enum BridgeError {
    #[error("local Python backend unreachable: {0}")]
    Offline(String),
    #[error("HTTP {status}: {detail}")]
    HttpStatus { status: u16, detail: String },
    #[error("invalid bridge response: {0}")]
    InvalidResponse(String),
    #[error("unsafe asset path rejected: {0}")]
    UnsafePath(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("HTTP client error: {0}")]
    Http(#[from] reqwest::Error),
}

/// Capabilities reported by `GET /api/status`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeStatus {
    #[serde(default)]
    pub ready: bool,
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default)]
    pub gs_refine_available: bool,
    #[serde(default)]
    pub sam3d_available: bool,
    #[serde(default)]
    pub sam3_available: bool,
    #[serde(default)]
    pub sam3_detail: Option<String>,
    #[serde(default)]
    pub ai_water_flow_available: bool,
}

/// Options forwarded to `POST /api/jobs` for CUDA/PyTorch `Full Scene` reconstruction.
#[derive(Debug, Clone)]
pub struct BridgeJobOptions {
    pub mode: String,
    pub quality: String,
    pub auto_objects: bool,
    pub export_meshes: bool,
    pub object_preset: String,
    pub filename: String,
}

impl Default for BridgeJobOptions {
    fn default() -> Self {
        Self {
            mode: "full".to_string(),
            quality: "high".to_string(),
            auto_objects: true,
            export_meshes: true,
            object_preset: "vehicles".to_string(),
            filename: "photo.jpg".to_string(),
        }
    }
}

/// Job status snapshot returned by `POST /api/jobs` and `GET /api/jobs/{id}`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BridgeJob {
    pub id: String,
    #[serde(default)]
    pub phase: String,
    #[serde(default)]
    pub progress: Option<f32>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub mask_url: Option<String>,
    #[serde(default)]
    pub mask_meta: Option<serde_json::Value>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub scene: Option<serde_json::Value>,
    #[serde(default)]
    pub workflow: Option<serde_json::Value>,
}

/// Response envelope returned by `GET /api/scenes/{scene_ref}/effects`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EffectsEnvelope {
    #[serde(flatten)]
    pub effects: SceneEffects,
    #[serde(default)]
    pub ai_water_flow_available: bool,
    #[serde(default)]
    pub ai_water_flow_detail: Option<String>,
}

/// Detected instance entry returned by `POST /api/jobs/{id}/sam-text`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SamTextInstance {
    pub index: usize,
    #[serde(default)]
    pub score: f32,
    #[serde(default)]
    pub mask_url: Option<String>,
}

/// Response returned by `POST /api/jobs/{id}/sam-text`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SamTextResponse {
    #[serde(default)]
    pub instances: Vec<SamTextInstance>,
}

/// Autosave entry listed by `GET /api/autosaves`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ServerAutosaveItem {
    pub folder: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub saved_at: String,
    #[serde(default)]
    pub splats: Option<usize>,
    #[serde(default)]
    pub has_hybrid: bool,
}

/// Payload for `POST /api/scenes/{ref}/effects/extract-props`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractPropsRequest {
    pub prompts: Vec<String>,
    pub mode: String,
    pub heroes: u32,
    pub max_per_prompt: u32,
    pub cutout_inpaint: bool,
}

/// Pure-Rust blocking client for the optional local Python/CUDA Splat Studio server.
#[derive(Debug, Clone)]
pub struct BridgeClient {
    base_url: String,
    probe_http: Client,
    op_http: Client,
    long_http: Client,
}

impl BridgeClient {
    /// Create a client targeting `base_url` (e.g. `http://127.0.0.1:8765`).
    pub fn new(base_url: &str) -> Result<Self, BridgeError> {
        let trimmed = base_url.trim().trim_end_matches('/');
        if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
            return Err(BridgeError::InvalidResponse(format!(
                "bridge URL must start with http:// or https://, got {trimmed:?}"
            )));
        }
        let probe_http = Client::builder().timeout(PROBE_TIMEOUT).build()?;
        let op_http = Client::builder().timeout(OP_TIMEOUT).build()?;
        let long_http = Client::builder().timeout(LONG_TIMEOUT).build()?;
        Ok(Self {
            base_url: trimmed.to_string(),
            probe_http,
            op_http,
            long_http,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn url(&self, path: &str) -> String {
        if path.starts_with("http://") || path.starts_with("https://") {
            path.to_string()
        } else {
            format!("{}/{}", self.base_url, path.trim_start_matches('/'))
        }
    }

    /// Quick 1.5s health probe against `GET /api/status`.
    pub fn check_status(&self) -> Result<BridgeStatus, BridgeError> {
        let resp = self
            .probe_http
            .get(self.url("/api/status"))
            .send()
            .map_err(|e| BridgeError::Offline(e.to_string()))?;
        parse_json(resp)
    }

    /// Upload `photo_path` to `POST /api/jobs` and return the created [`BridgeJob`].
    pub fn create_job(
        &self,
        photo_path: &Path,
        opts: &BridgeJobOptions,
    ) -> Result<BridgeJob, BridgeError> {
        let bytes = fs::read(photo_path)?;
        let query = if opts.mode == "full" {
            format!(
                "/api/jobs?mode=full&quality={}&auto_objects={}&export_meshes={}&object_preset={}&filename={}",
                urlencode(&opts.quality),
                opts.auto_objects,
                opts.export_meshes,
                urlencode(&opts.object_preset),
                urlencode(&opts.filename),
            )
        } else {
            format!(
                "/api/jobs?mode={}&filename={}",
                urlencode(&opts.mode),
                urlencode(&opts.filename),
            )
        };
        let resp = self.long_http.post(self.url(&query)).body(bytes).send()?;
        parse_json(resp)
    }

    /// Poll `GET /api/jobs/{job_id}`.
    pub fn poll_job(&self, job_id: &str) -> Result<BridgeJob, BridgeError> {
        let id = validate_segment(job_id)?;
        let resp = self
            .op_http
            .get(self.url(&format!("/api/jobs/{id}")))
            .send()?;
        parse_json(resp)
    }

    /// Delete a paused, finished, or errored job via `DELETE /api/jobs/{job_id}`.
    pub fn delete_job(&self, job_id: &str) -> Result<(), BridgeError> {
        let id = validate_segment(job_id)?;
        let resp = self
            .op_http
            .delete(self.url(&format!("/api/jobs/{id}")))
            .send()?;
        let _ = parse_bytes(resp)?;
        Ok(())
    }

    /// Download the subject mask PNG from `GET /api/jobs/{job_id}/mask`.
    pub fn fetch_job_mask(&self, job_id: &str) -> Result<Vec<u8>, BridgeError> {
        let id = validate_segment(job_id)?;
        let resp = self
            .op_http
            .get(self.url(&format!("/api/jobs/{id}/mask")))
            .send()?;
        parse_bytes(resp)
    }

    /// Resume a paused job in layered mode (`POST /api/jobs/{job_id}/reconstruct`).
    pub fn reconstruct_job_layered(
        &self,
        job_id: &str,
        mask_png: Option<Vec<u8>>,
        edge_grow: i32,
        edge_feather: i32,
        inpaint_bg: bool,
    ) -> Result<BridgeJob, BridgeError> {
        let id = validate_segment(job_id)?;
        let url = self.url(&format!("/api/jobs/{id}/reconstruct"));
        let resp = match mask_png {
            Some(bytes) => {
                let form = multipart::Form::new()
                    .text("mode", "layered")
                    .text("edge_grow", edge_grow.to_string())
                    .text("edge_feather", edge_feather.to_string())
                    .text("inpaint_bg", if inpaint_bg { "true" } else { "false" })
                    .part("mask", png_mask_part(bytes)?);
                self.long_http.post(url).multipart(form).send()?
            }
            None => self
                .long_http
                .post(url)
                .json(&serde_json::json!({
                    "mode": "layered",
                    "edge_grow": edge_grow,
                    "edge_feather": edge_feather,
                    "inpaint_bg": inpaint_bg,
                }))
                .send()?,
        };
        parse_json(resp)
    }

    /// Resume a paused job in full-scene mode (`POST /api/jobs/{job_id}/reconstruct`).
    pub fn reconstruct_job_full(
        &self,
        job_id: &str,
        opts: &BridgeJobOptions,
    ) -> Result<BridgeJob, BridgeError> {
        let id = validate_segment(job_id)?;
        let resp = self
            .long_http
            .post(self.url(&format!("/api/jobs/{id}/reconstruct")))
            .json(&serde_json::json!({
                "mode": "full",
                "quality": opts.quality,
                "auto_objects": opts.auto_objects,
                "export_meshes": opts.export_meshes,
                "object_preset": opts.object_preset,
            }))
            .send()?;
        parse_json(resp)
    }

    /// Submit SAM 3 point prompts (`(x, y, label)`) returning mask PNG bytes.
    pub fn predict_sam_points(
        &self,
        job_id: &str,
        points: &[(f32, f32, i32)],
    ) -> Result<Vec<u8>, BridgeError> {
        let id = validate_segment(job_id)?;
        let payload = serde_json::json!({
            "points": points.iter().map(|&(x, y, _)| [x, y]).collect::<Vec<_>>(),
            "labels": points.iter().map(|&(_, _, l)| l).collect::<Vec<_>>(),
        });
        let resp = self
            .long_http
            .post(self.url(&format!("/api/jobs/{id}/sam-points")))
            .json(&payload)
            .send()?;
        parse_bytes(resp)
    }

    /// Submit SAM 3 text concept prompt returning detected instance descriptors.
    pub fn predict_sam_text(
        &self,
        job_id: &str,
        prompt: &str,
    ) -> Result<SamTextResponse, BridgeError> {
        let id = validate_segment(job_id)?;
        let resp = self
            .long_http
            .post(self.url(&format!("/api/jobs/{id}/sam-text")))
            .json(&serde_json::json!({ "text": prompt }))
            .send()?;
        parse_json(resp)
    }

    /// Download a single SAM 3 text instance mask PNG.
    pub fn fetch_sam_instance_mask(
        &self,
        job_id: &str,
        index: usize,
    ) -> Result<Vec<u8>, BridgeError> {
        let id = validate_segment(job_id)?;
        let resp = self
            .op_http
            .get(self.url(&format!("/api/jobs/{id}/sam-instances/{index}")))
            .send()?;
        parse_bytes(resp)
    }

    /// Refine a paused job's subject mask with BiRefNet, returning raw PNG bytes.
    pub fn refine_birefnet(
        &self,
        job_id: &str,
        mask_png: Option<Vec<u8>>,
    ) -> Result<Vec<u8>, BridgeError> {
        let id = validate_segment(job_id)?;
        let path = format!("/api/jobs/{id}/refine-birefnet");
        match mask_png {
            Some(bytes) => self.post_mask_multipart_bytes(&path, bytes),
            None => {
                let resp = self.long_http.post(self.url(&path)).send()?;
                parse_bytes(resp)
            }
        }
    }

    /// Render a subject-in-focus PNG (`POST /api/jobs/{job_id}/focus-image`).
    pub fn focus_image(
        &self,
        job_id: &str,
        mask_png: Option<Vec<u8>>,
        defocus_strength: f32,
        edge_grow: i32,
        edge_feather: i32,
    ) -> Result<Vec<u8>, BridgeError> {
        let id = validate_segment(job_id)?;
        let url = self.url(&format!("/api/jobs/{id}/focus-image"));
        let resp = match mask_png {
            Some(bytes) => {
                let form = multipart::Form::new()
                    .text("defocus_strength", defocus_strength.to_string())
                    .text("edge_grow", edge_grow.to_string())
                    .text("edge_feather", edge_feather.to_string())
                    .part("mask", png_mask_part(bytes)?);
                self.long_http.post(url).multipart(form).send()?
            }
            None => self
                .long_http
                .post(url)
                .json(&serde_json::json!({
                    "defocus_strength": defocus_strength,
                    "edge_grow": edge_grow,
                    "edge_feather": edge_feather,
                }))
                .send()?,
        };
        parse_bytes(resp)
    }

    /// Download a raw binary asset relative to the bridge origin.
    pub fn download_bytes(&self, rel_or_url: &str) -> Result<Vec<u8>, BridgeError> {
        let resp = self.long_http.get(self.url(rel_or_url)).send()?;
        parse_bytes(resp)
    }

    fn download_optional_file(
        &self,
        base_url: &str,
        dest_dir: &Path,
        rel: &str,
    ) -> Result<Option<Vec<u8>>, BridgeError> {
        let target = resolve_safe_dest(dest_dir, rel)?;
        let url = format!("{base_url}/{}", rel.trim_start_matches('/'));
        match self.download_bytes(&url) {
            Ok(data) => {
                write_atomic(&target, &data)?;
                Ok(Some(data))
            }
            Err(BridgeError::HttpStatus { status: 404, .. }) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Download a full `hybrid/` bundle locally so the native `wgpu` Hybrid 3D renderer displays it offline.
    pub fn download_hybrid_bundle(
        &self,
        scene_json_url: &str,
        dest_dir: &Path,
    ) -> Result<PathBuf, BridgeError> {
        fs::create_dir_all(dest_dir)?;
        let scene_bytes = self.download_bytes(scene_json_url)?;
        let manifest: HybridSceneManifest = serde_json::from_slice(&scene_bytes)
            .map_err(|e| BridgeError::InvalidResponse(format!("invalid scene.json: {e}")))?;
        let scene_path = dest_dir.join("scene.json");
        write_atomic(&scene_path, &scene_bytes)?;

        let base_url = scene_json_url
            .rsplit_once('/')
            .map(|(prefix, _)| prefix)
            .unwrap_or(scene_json_url);

        let mut core_files: Vec<String> = Vec::new();
        let mut optional_files: Vec<String> = Vec::new();
        if let Some(s) = manifest.street_ply {
            core_files.push(s);
        }
        if let Some(f) = manifest.fused_ply {
            core_files.push(f);
        }
        for obj in manifest.objects {
            if let Some(g) = obj.glb {
                core_files.push(g);
            }
            if let Some(p) = obj.splat_ply {
                core_files.push(p);
            }
            if let Some(m) = obj.mask_file {
                optional_files.push(m);
            }
        }
        for inst in manifest.instances {
            if let Some(g) = inst.glb {
                core_files.push(g);
            }
            if let Some(p) = inst.splat_ply {
                core_files.push(p);
            }
            if let Some(m) = inst.mask_file {
                optional_files.push(m);
            }
        }
        core_files.sort();
        core_files.dedup();

        // Download optional effects.json (skip only on 404).
        if let Some(fx_bytes) = self.download_optional_file(base_url, dest_dir, "effects.json")? {
            if let Ok(fx) = serde_json::from_slice::<SceneEffects>(&fx_bytes) {
                if let Some(flow) = fx.water.flow_map_file {
                    optional_files.push(flow);
                }
                if let Some(mask) = fx.water.mask_file {
                    optional_files.push(mask);
                }
                if let Some(phase_b) = fx.water.phase_b_ply {
                    optional_files.push(phase_b);
                }
            }
        }
        optional_files.sort();
        optional_files.dedup();
        optional_files.retain(|rel| !core_files.contains(rel));

        for rel in core_files {
            let target = resolve_safe_dest(dest_dir, &rel)?;
            let data =
                self.download_bytes(&format!("{base_url}/{}", rel.trim_start_matches('/')))?;
            write_atomic(&target, &data)?;
        }

        for rel in optional_files {
            let _ = self.download_optional_file(base_url, dest_dir, &rel)?;
        }

        Ok(scene_path)
    }

    pub fn list_server_autosaves(&self) -> Result<Vec<ServerAutosaveItem>, BridgeError> {
        let resp = self.op_http.get(self.url("/api/autosaves")).send()?;
        let val: serde_json::Value = parse_json(resp)?;
        let items = val
            .get("items")
            .cloned()
            .unwrap_or(serde_json::Value::Array(Vec::new()));
        serde_json::from_value(items).map_err(|e| BridgeError::InvalidResponse(e.to_string()))
    }

    /// Fetch a full scene descriptor for one server autosave folder (`GET /api/autosaves/{folder}`).
    pub fn load_server_autosave(&self, folder: &str) -> Result<serde_json::Value, BridgeError> {
        let safe = validate_segment(folder)?;
        let resp = self
            .op_http
            .get(self.url(&format!("/api/autosaves/{}", urlencode(safe))))
            .send()?;
        parse_json(resp)
    }

    /// Upload a local autosave (or standalone `hybrid/`) folder to `POST /api/autosaves/import`.
    pub fn import_autosave_folder(
        &self,
        folder_name: &str,
        files: &[(String, PathBuf)],
    ) -> Result<serde_json::Value, BridgeError> {
        if files.is_empty() {
            return Err(BridgeError::InvalidResponse(
                "no autosave files provided for import".to_string(),
            ));
        }
        let mut form = multipart::Form::new();
        for (rel, path) in files {
            let file_name = Path::new(rel)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("file")
                .to_string();
            let part = multipart::Part::file(path)
                .map_err(BridgeError::Io)?
                .file_name(file_name);
            form = form.text("paths", rel.clone()).part("files", part);
        }
        let resp = self
            .long_http
            .post(self.url(&format!(
                "/api/autosaves/import?folder={}",
                urlencode(folder_name)
            )))
            .multipart(form)
            .send()?;
        parse_json(resp)
    }

    /// Stream an exported `.ply`, `.splat`, or `.spv1` file to `POST /api/scenes/import`.
    pub fn import_scene_file(&self, path: &Path, filename: &str) -> Result<BridgeJob, BridgeError> {
        let file = fs::File::open(path)?;
        let len = file.metadata()?.len();
        let body = Body::sized(file, len);
        let resp = self
            .long_http
            .post(self.url(&format!(
                "/api/scenes/import?filename={}",
                urlencode(filename)
            )))
            .body(body)
            .send()?;
        parse_json(resp)
    }

    /// Extract a single-pass MoGe-3 point cloud from raw image bytes via the local Python/CUDA bridge.
    ///
    /// Clamps `max_edge` to `256..=1536`, posts raw bytes to
    /// `POST /api/pointcloud/moge3?max_edge={clamped}&moge_version=3` (with optional `filename`)
    /// using [`LONG_TIMEOUT`], and validates the returned `MGP1` binary payload.
    pub fn extract_moge3_point_cloud(
        &self,
        image_bytes: Vec<u8>,
        filename: &str,
        max_edge: u32,
    ) -> Result<PointCloudData, BridgeError> {
        let path = pointcloud_moge3_url(max_edge, filename);
        let resp = self
            .long_http
            .post(self.url(&path))
            .body(image_bytes)
            .send()?;
        let bytes = parse_bytes(resp)?;
        parse_mgp1_bytes(&bytes)
            .map_err(|e| BridgeError::InvalidResponse(format!("invalid MGP1 response: {e}")))
    }

    pub fn get_effects(&self, scene_ref: &str) -> Result<EffectsEnvelope, BridgeError> {
        let sr = scene_ref_path_segment(scene_ref)?;
        let resp = self
            .op_http
            .get(self.url(&format!("/api/scenes/{sr}/effects")))
            .send()?;
        parse_json(resp)
    }

    pub fn save_effects(
        &self,
        scene_ref: &str,
        effects: &SceneEffects,
    ) -> Result<SceneEffects, BridgeError> {
        let sr = scene_ref_path_segment(scene_ref)?;
        let resp = self
            .op_http
            .put(self.url(&format!("/api/scenes/{sr}/effects")))
            .json(effects)
            .send()?;
        parse_json(resp)
    }

    pub fn auto_lights(&self, scene_ref: &str) -> Result<SceneEffects, BridgeError> {
        let sr = scene_ref_path_segment(scene_ref)?;
        let resp = self
            .long_http
            .post(self.url(&format!("/api/scenes/{sr}/effects/auto-lights")))
            .send()?;
        parse_json(resp)
    }

    pub fn extract_props(
        &self,
        scene_ref: &str,
        req: &ExtractPropsRequest,
    ) -> Result<serde_json::Value, BridgeError> {
        let sr = scene_ref_path_segment(scene_ref)?;
        let resp = self
            .long_http
            .post(self.url(&format!("/api/scenes/{sr}/effects/extract-props")))
            .json(req)
            .send()?;
        parse_json(resp)
    }

    pub fn patch_props_visibility(
        &self,
        scene_ref: &str,
        updates: &HashMap<String, String>,
    ) -> Result<serde_json::Value, BridgeError> {
        let sr = scene_ref_path_segment(scene_ref)?;
        let resp = self
            .op_http
            .patch(self.url(&format!("/api/scenes/{sr}/props/visibility")))
            .json(&serde_json::json!({ "updates": updates }))
            .send()?;
        parse_json(resp)
    }

    pub fn remove_props(
        &self,
        scene_ref: &str,
        prompt: Option<&str>,
        ids: &[String],
    ) -> Result<serde_json::Value, BridgeError> {
        let sr = scene_ref_path_segment(scene_ref)?;
        let mut body = serde_json::Map::new();
        if let Some(p) = prompt.map(str::trim).filter(|p| !p.is_empty()) {
            body.insert(
                "prompt".to_string(),
                serde_json::Value::String(p.to_string()),
            );
        }
        if !ids.is_empty() {
            body.insert("ids".to_string(), serde_json::json!(ids));
        }
        if body.is_empty() {
            return Err(BridgeError::InvalidResponse(
                "remove_props requires a non-empty prompt or at least one id".to_string(),
            ));
        }
        let resp = self
            .op_http
            .post(self.url(&format!("/api/scenes/{sr}/props/remove")))
            .json(&serde_json::Value::Object(body))
            .send()?;
        parse_json(resp)
    }

    pub fn cutout_inpaint_props(&self, scene_ref: &str) -> Result<serde_json::Value, BridgeError> {
        let sr = scene_ref_path_segment(scene_ref)?;
        let resp = self
            .long_http
            .post(self.url(&format!("/api/scenes/{sr}/props/cutout-inpaint")))
            .json(&serde_json::json!({}))
            .send()?;
        parse_json(resp)
    }

    pub fn restore_street(&self, scene_ref: &str) -> Result<serde_json::Value, BridgeError> {
        let sr = scene_ref_path_segment(scene_ref)?;
        let resp = self
            .op_http
            .post(self.url(&format!("/api/scenes/{sr}/props/restore-street")))
            .send()?;
        parse_json(resp)
    }

    pub fn auto_water(&self, scene_ref: &str) -> Result<SceneEffects, BridgeError> {
        let sr = scene_ref_path_segment(scene_ref)?;
        let resp = self
            .long_http
            .post(self.url(&format!("/api/scenes/{sr}/effects/auto-water")))
            .send()?;
        parse_json(resp)
    }

    pub fn ai_water_flow(&self, scene_ref: &str) -> Result<SceneEffects, BridgeError> {
        let sr = scene_ref_path_segment(scene_ref)?;
        let resp = self
            .long_http
            .post(self.url(&format!("/api/scenes/{sr}/effects/ai-water-flow")))
            .send()?;
        parse_json(resp)
    }

    pub fn upload_flow_map_png(
        &self,
        scene_ref: &str,
        png_bytes: &[u8],
    ) -> Result<(), BridgeError> {
        let sr = scene_ref_path_segment(scene_ref)?;
        let resp = self
            .op_http
            .put(self.url(&format!("/api/scenes/{sr}/effects/flow-map")))
            .header("Content-Type", "image/png")
            .body(png_bytes.to_vec())
            .send()?;
        let _ = parse_bytes(resp)?;
        Ok(())
    }

    /// Multipart PNG mask upload returning raw response bytes.
    pub fn post_mask_multipart_bytes(
        &self,
        path: &str,
        mask_png: Vec<u8>,
    ) -> Result<Vec<u8>, BridgeError> {
        let form = multipart::Form::new().part("mask", png_mask_part(mask_png)?);
        let resp = self.long_http.post(self.url(path)).multipart(form).send()?;
        parse_bytes(resp)
    }
}

/// Validate a scene reference (either a single job ID segment or `autosave:<folder>`).
pub fn validate_scene_ref(raw: &str) -> Result<&str, BridgeError> {
    if let Some(folder) = raw.strip_prefix("autosave:") {
        validate_segment(folder)?;
        Ok(raw)
    } else {
        validate_segment(raw)
    }
}

/// Return the bridge URL path for a scene's `hybrid/scene.json` from a `scene_ref`.
pub fn hybrid_scene_json_url_for_ref(scene_ref: &str) -> Result<String, BridgeError> {
    validate_scene_ref(scene_ref)?;
    if let Some(folder) = scene_ref.strip_prefix("autosave:") {
        Ok(format!(
            "/api/autosaves/{}/hybrid/scene.json",
            urlencode(folder)
        ))
    } else {
        Ok(format!(
            "/api/jobs/{}/hybrid/scene.json",
            urlencode(scene_ref)
        ))
    }
}

/// Collect allowed local autosave files (or standalone `hybrid/` files) for multipart upload.
pub fn collect_local_autosave_files(dir: &Path) -> Result<Vec<(String, PathBuf)>, BridgeError> {
    let mut out = Vec::new();
    let is_standalone_hybrid =
        dir.join("scene.json").is_file() && !dir.join("hybrid").join("scene.json").is_file();
    if is_standalone_hybrid {
        collect_hybrid_dir(dir, "", &mut out)?;
    } else {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let ft = entry.file_type()?;
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            let lower = name_str.to_ascii_lowercase();
            if ft.is_file() && ALLOWED_TOP_LEVEL_AUTOSAVE_FILES.contains(&lower.as_str()) {
                out.push((lower, entry.path()));
            } else if ft.is_dir() && lower == "hybrid" {
                collect_hybrid_dir(&entry.path(), "", &mut out)?;
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn collect_hybrid_dir(
    dir: &Path,
    prefix: &str,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), BridgeError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let ft = entry.file_type()?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let rel = if prefix.is_empty() {
            name_str.into_owned()
        } else {
            format!("{prefix}/{name_str}")
        };
        if ft.is_dir() {
            collect_hybrid_dir(&entry.path(), &rel, out)?;
        } else if ft.is_file() && has_allowed_hybrid_ext(&entry.path()) {
            out.push((format!("hybrid/{rel}"), entry.path()));
        }
    }
    Ok(())
}

fn has_allowed_hybrid_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ALLOWED_HYBRID_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

fn scene_ref_path_segment(scene_ref: &str) -> Result<String, BridgeError> {
    validate_scene_ref(scene_ref)?;
    if let Some(folder) = scene_ref.strip_prefix("autosave:") {
        Ok(format!("autosave:{}", urlencode(folder)))
    } else {
        Ok(urlencode(scene_ref))
    }
}

fn png_mask_part(bytes: Vec<u8>) -> Result<multipart::Part, BridgeError> {
    multipart::Part::bytes(bytes)
        .file_name("mask.png")
        .mime_str("image/png")
        .map_err(|e| BridgeError::InvalidResponse(e.to_string()))
}

fn write_atomic(dest: &Path, bytes: &[u8]) -> Result<(), BridgeError> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut tmp_os = dest.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp = PathBuf::from(tmp_os);
    let write_res = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    if let Err(err) = fs::rename(&tmp, dest) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

fn validate_segment(raw: &str) -> Result<&str, BridgeError> {
    if raw.is_empty()
        || raw == "."
        || raw == ".."
        || raw.contains('/')
        || raw.contains('\\')
        || raw.contains(':')
        || raw.chars().any(|c| (c as u32) < 32)
    {
        return Err(BridgeError::UnsafePath(raw.to_string()));
    }
    Ok(raw)
}

/// Strictly reject absolute paths, `..`, and drive-relative paths when downloading hybrid bundles.
pub fn resolve_safe_dest(base_dir: &Path, rel: &str) -> Result<PathBuf, BridgeError> {
    if rel.is_empty()
        || rel.contains(':')
        || rel.starts_with('/')
        || rel.starts_with('\\')
        || rel.contains("..")
    {
        return Err(BridgeError::UnsafePath(rel.to_string()));
    }
    let norm = rel.replace('\\', "/");
    let rel_path = Path::new(&norm);
    for comp in rel_path.components() {
        if !matches!(comp, Component::Normal(_)) {
            return Err(BridgeError::UnsafePath(rel.to_string()));
        }
    }
    Ok(base_dir.join(rel_path))
}

fn pointcloud_moge3_url(max_edge: u32, filename: &str) -> String {
    let clamped = max_edge.clamp(POINTCLOUD_MIN_EDGE, POINTCLOUD_MAX_EDGE);
    let trimmed = filename.trim();
    if trimmed.is_empty() {
        format!("/api/pointcloud/moge3?max_edge={clamped}&moge_version=3")
    } else {
        format!(
            "/api/pointcloud/moge3?max_edge={clamped}&moge_version=3&filename={}",
            urlencode(trimmed)
        )
    }
}

fn urlencode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn parse_json<T: serde::de::DeserializeOwned>(
    resp: reqwest::blocking::Response,
) -> Result<T, BridgeError> {
    let status = resp.status();
    let bytes = resp.bytes()?;
    if !status.is_success() {
        let detail = serde_json::from_slice::<serde_json::Value>(&bytes)
            .ok()
            .and_then(|v| v.get("detail").and_then(|d| d.as_str()).map(String::from))
            .unwrap_or_else(|| String::from_utf8_lossy(&bytes).to_string());
        return Err(BridgeError::HttpStatus {
            status: status.as_u16(),
            detail,
        });
    }
    serde_json::from_slice(&bytes).map_err(|e| BridgeError::InvalidResponse(e.to_string()))
}

fn parse_bytes(resp: reqwest::blocking::Response) -> Result<Vec<u8>, BridgeError> {
    let status = resp.status();
    let bytes = resp.bytes()?;
    if !status.is_success() {
        let detail = String::from_utf8_lossy(&bytes).to_string();
        return Err(BridgeError::HttpStatus {
            status: status.as_u16(),
            detail,
        });
    }
    Ok(bytes.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    fn spawn_mock(
        max_reqs: usize,
        resp_fn: fn(&str) -> (&'static str, &'static str, Vec<u8>),
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            for _ in 0..max_reqs {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first_line = req.lines().next().unwrap_or("");
                let target = first_line.split_whitespace().nth(1).unwrap_or("/");
                let (status, ct, body) = resp_fn(target);
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body);
            }
        });
        (format!("http://{addr}"), handle)
    }

    #[test]
    fn test_bridge_status_sam_and_effects_mock() {
        let (base, srv) = spawn_mock(3, |target| {
            match target {
            "/api/status" => (
                "200 OK",
                "application/json",
                br#"{"ready":true,"device":"cuda","gs_refine_available":true,"sam3d_available":true,"sam3_available":true,"ai_water_flow_available":false}"#.to_vec(),
            ),
            "/api/jobs/abc123/sam-points" => (
                "200 OK",
                "image/png",
                b"\x89PNG\r\n\x1a\nMASK".to_vec(),
            ),
            "/api/scenes/abc123/effects" => (
                "200 OK",
                "application/json",
                br#"{"schema_version":1,"loop_duration_s":4.0,"lights":[]}"#.to_vec(),
            ),
            _ => ("404 Not Found", "application/json", br#"{"detail":"missing"}"#.to_vec()),
        }
        });

        let client = BridgeClient::new(&base).unwrap();
        let st = client.check_status().unwrap();
        assert!(st.ready && st.gs_refine_available && st.sam3_available);
        assert_eq!(st.device.as_deref(), Some("cuda"));

        let mask = client
            .predict_sam_points("abc123", &[(10.0, 20.0, 1)])
            .unwrap();
        assert!(mask.starts_with(b"\x89PNG\r\n\x1a\n"));

        let fx = client.get_effects("abc123").unwrap();
        assert_eq!(fx.effects.schema_version, 1);

        srv.join().unwrap();
    }

    #[derive(Debug, Clone)]
    struct CapturedRequest {
        method: String,
        target: String,
        content_type: String,
        body: Vec<u8>,
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> Option<CapturedRequest> {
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
        let first_line = lines.next()?;
        let mut parts = first_line.split_whitespace();
        let method = parts.next()?.to_string();
        let target = parts.next()?.to_string();
        let mut content_length = 0usize;
        let mut content_type = String::new();
        let mut is_chunked = false;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                if key == "content-length" {
                    content_length = val.parse().unwrap_or(0);
                } else if key == "content-type" {
                    content_type = val.to_string();
                } else if key == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked")
                {
                    is_chunked = true;
                }
            }
        }
        let mut body = raw[header_end + 4..].to_vec();
        if is_chunked {
            loop {
                if body.ends_with(b"0\r\n\r\n") {
                    break;
                }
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
        Some(CapturedRequest {
            method,
            target,
            content_type,
            body,
        })
    }

    fn spawn_capture_mock(
        max_reqs: usize,
        handler: impl Fn(&CapturedRequest) -> (&'static str, &'static str, Vec<u8>) + Send + 'static,
    ) -> (
        String,
        std::sync::Arc<std::sync::Mutex<Vec<CapturedRequest>>>,
        thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured_bg = std::sync::Arc::clone(&captured);
        let handle = thread::spawn(move || {
            for _ in 0..max_reqs {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let Some(req) = read_http_request(&mut stream) else {
                    break;
                };
                let (status, ct, body) = handler(&req);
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

    fn temp_test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("splat_bridge_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_validate_scene_ref_and_hybrid_url() {
        assert_eq!(
            validate_scene_ref("autosave:street-1234abcd").unwrap(),
            "autosave:street-1234abcd"
        );
        assert!(validate_scene_ref("autosave:../evil").is_err());
        assert!(validate_scene_ref("autosave:a:b").is_err());
        assert!(validate_scene_ref("autosave:a/b").is_err());
        assert!(validate_scene_ref("autosave:").is_err());
        assert!(validate_scene_ref("foo:bar").is_err());

        assert_eq!(
            hybrid_scene_json_url_for_ref("job123").unwrap(),
            "/api/jobs/job123/hybrid/scene.json"
        );
        assert_eq!(
            hybrid_scene_json_url_for_ref("autosave:street-1234abcd").unwrap(),
            "/api/autosaves/street-1234abcd/hybrid/scene.json"
        );
        assert_eq!(
            hybrid_scene_json_url_for_ref("job 1#a").unwrap(),
            "/api/jobs/job%201%23a/hybrid/scene.json"
        );
        assert_eq!(
            hybrid_scene_json_url_for_ref("autosave:my street #1").unwrap(),
            "/api/autosaves/my%20street%20%231/hybrid/scene.json"
        );
        assert!(hybrid_scene_json_url_for_ref("autosave:../evil").is_err());
    }

    #[test]
    fn test_remove_props_body_keys_and_validation() {
        let (base, captured, srv) = spawn_capture_mock(3, |_req| {
            ("200 OK", "application/json", br#"{"removed":1}"#.to_vec())
        });
        let client = BridgeClient::new(&base).unwrap();

        assert!(client
            .remove_props("autosave:street-1", Some("   "), &[])
            .is_err());

        client
            .remove_props("autosave:street-1", Some("red car"), &[])
            .unwrap();
        client
            .remove_props("job42", None, &["obj_1".to_string(), "inst_2".to_string()])
            .unwrap();
        client
            .remove_props("job42", Some("lantern"), &["obj_3".to_string()])
            .unwrap();
        srv.join().unwrap();

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        assert_eq!(reqs[0].method, "POST");
        assert_eq!(reqs[0].target, "/api/scenes/autosave:street-1/props/remove");
        let b0: serde_json::Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(b0, serde_json::json!({ "prompt": "red car" }));
        assert!(b0.get("prompt_slug").is_none());

        let b1: serde_json::Value = serde_json::from_slice(&reqs[1].body).unwrap();
        assert_eq!(b1, serde_json::json!({ "ids": ["obj_1", "inst_2"] }));
        assert!(b1.get("prompt").is_none());

        let b2: serde_json::Value = serde_json::from_slice(&reqs[2].body).unwrap();
        assert_eq!(
            b2,
            serde_json::json!({ "prompt": "lantern", "ids": ["obj_3"] })
        );
    }

    #[test]
    fn test_get_effects_parses_envelope() {
        let (base, captured, srv) = spawn_capture_mock(1, |_req| {
            (
                "200 OK",
                "application/json",
                br#"{"schema_version":1,"loop_duration_s":6.0,"lights":[],"ai_water_flow_available":true,"ai_water_flow_detail":"ready via LTX"}"#.to_vec(),
            )
        });
        let client = BridgeClient::new(&base).unwrap();
        let env: EffectsEnvelope = client.get_effects("autosave:river view").unwrap();
        srv.join().unwrap();

        assert_eq!(env.effects.schema_version, 1);
        assert!((env.effects.loop_duration_s - 6.0).abs() < 1e-5);
        assert!(env.ai_water_flow_available);
        assert_eq!(env.ai_water_flow_detail.as_deref(), Some("ready via LTX"));

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs[0].target, "/api/scenes/autosave:river%20view/effects");
    }

    #[test]
    fn test_refine_birefnet_and_focus_image_return_png_bytes() {
        let fake_png = b"\x89PNG\r\n\x1a\nOUT".to_vec();
        let resp_png = fake_png.clone();
        let (base, captured, srv) =
            spawn_capture_mock(4, move |_req| ("200 OK", "image/png", resp_png.clone()));
        let client = BridgeClient::new(&base).unwrap();

        assert_eq!(client.refine_birefnet("job1", None).unwrap(), fake_png);
        assert_eq!(
            client
                .refine_birefnet("job1", Some(b"MASK_IN".to_vec()))
                .unwrap(),
            fake_png
        );
        assert_eq!(
            client.focus_image("job1", None, 0.75, 2, 3).unwrap(),
            fake_png
        );
        assert_eq!(
            client
                .focus_image("job1", Some(b"MASK_FOCUS".to_vec()), 0.5, 1, 4)
                .unwrap(),
            fake_png
        );
        srv.join().unwrap();

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs[0].target, "/api/jobs/job1/refine-birefnet");
        assert!(reqs[0].body.is_empty());

        assert_eq!(reqs[1].target, "/api/jobs/job1/refine-birefnet");
        assert!(reqs[1].content_type.contains("multipart/form-data"));
        let r1 = String::from_utf8_lossy(&reqs[1].body);
        assert!(r1.contains("name=\"mask\"") && r1.contains("MASK_IN"));

        assert_eq!(reqs[2].target, "/api/jobs/job1/focus-image");
        let b2: serde_json::Value = serde_json::from_slice(&reqs[2].body).unwrap();
        assert_eq!(b2["defocus_strength"], 0.75);
        assert_eq!(b2["edge_grow"], 2);
        assert_eq!(b2["edge_feather"], 3);

        assert_eq!(reqs[3].target, "/api/jobs/job1/focus-image");
        assert!(reqs[3].content_type.contains("multipart/form-data"));
        let r3 = String::from_utf8_lossy(&reqs[3].body);
        assert!(r3.contains("name=\"defocus_strength\"") && r3.contains("0.5"));
        assert!(r3.contains("name=\"edge_grow\"") && r3.contains("1"));
        assert!(r3.contains("name=\"edge_feather\"") && r3.contains("4"));
        assert!(r3.contains("name=\"mask\"") && r3.contains("MASK_FOCUS"));
    }

    #[test]
    fn test_reconstruct_job_layered_and_full_parse_extended_job() {
        let (base, captured, srv) = spawn_capture_mock(3, |_req| {
            (
                "202 OK",
                "application/json",
                br#"{"id":"j9","phase":"queued","progress":12.0,"mode":"layered","mask_url":"/api/jobs/j9/mask","mask_meta":{"width":640,"height":480}}"#.to_vec(),
            )
        });
        let client = BridgeClient::new(&base).unwrap();

        let j0 = client
            .reconstruct_job_layered("j9", None, 2, 1, true)
            .unwrap();
        assert_eq!(j0.mode.as_deref(), Some("layered"));
        assert_eq!(j0.mask_url.as_deref(), Some("/api/jobs/j9/mask"));
        assert_eq!(j0.mask_meta.as_ref().unwrap()["width"], 640);

        let _ = client
            .reconstruct_job_layered("j9", Some(b"PNGDATA".to_vec()), 3, 2, false)
            .unwrap();

        let opts = BridgeJobOptions::default();
        let _ = client.reconstruct_job_full("j9", &opts).unwrap();
        srv.join().unwrap();

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs[0].target, "/api/jobs/j9/reconstruct");
        let b0: serde_json::Value = serde_json::from_slice(&reqs[0].body).unwrap();
        assert_eq!(
            b0,
            serde_json::json!({
                "mode": "layered",
                "edge_grow": 2,
                "edge_feather": 1,
                "inpaint_bg": true,
            })
        );

        assert!(reqs[1].content_type.contains("multipart/form-data"));
        let r1 = String::from_utf8_lossy(&reqs[1].body);
        assert!(r1.contains("name=\"mode\"") && r1.contains("layered"));
        assert!(r1.contains("name=\"edge_grow\"") && r1.contains("3"));
        assert!(r1.contains("name=\"edge_feather\"") && r1.contains("2"));
        assert!(r1.contains("name=\"inpaint_bg\"") && r1.contains("false"));
        assert!(r1.contains("name=\"mask\"") && r1.contains("PNGDATA"));

        let b2: serde_json::Value = serde_json::from_slice(&reqs[2].body).unwrap();
        assert_eq!(
            b2,
            serde_json::json!({
                "mode": "full",
                "quality": "high",
                "auto_objects": true,
                "export_meshes": true,
                "object_preset": "vehicles",
            })
        );
    }

    #[test]
    fn test_delete_job_and_fetch_job_mask() {
        let mask_png = b"\x89PNG\r\n\x1a\nJOBMASK".to_vec();
        let mask_resp = mask_png.clone();
        let (base, captured, srv) = spawn_capture_mock(2, move |req| {
            if req.method == "DELETE" {
                (
                    "200 OK",
                    "application/json",
                    br#"{"deleted":true}"#.to_vec(),
                )
            } else {
                ("200 OK", "image/png", mask_resp.clone())
            }
        });
        let client = BridgeClient::new(&base).unwrap();

        assert_eq!(client.fetch_job_mask("job7").unwrap(), mask_png);
        client.delete_job("job7").unwrap();
        srv.join().unwrap();

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs[0].method, "GET");
        assert_eq!(reqs[0].target, "/api/jobs/job7/mask");
        assert_eq!(reqs[1].method, "DELETE");
        assert_eq!(reqs[1].target, "/api/jobs/job7");
    }

    #[test]
    fn test_load_import_autosave_and_import_scene_file() {
        let autosave_dir = temp_test_dir("autosave_collect");
        fs::write(autosave_dir.join("metadata.json"), b"{}").unwrap();
        fs::write(autosave_dir.join("source.png"), b"PNG").unwrap();
        fs::write(autosave_dir.join("ignore.txt"), b"NO").unwrap();
        fs::create_dir_all(autosave_dir.join("hybrid/objects")).unwrap();
        fs::write(autosave_dir.join("hybrid/scene.json"), b"{}").unwrap();
        fs::write(autosave_dir.join("hybrid/objects/car.glb"), b"GLB").unwrap();
        fs::write(autosave_dir.join("hybrid/objects/mesh.bin"), b"BIN").unwrap();
        fs::write(autosave_dir.join("hybrid/objects/notes.txt"), b"NO").unwrap();

        let collected = collect_local_autosave_files(&autosave_dir).unwrap();
        let rels: Vec<&str> = collected.iter().map(|(r, _)| r.as_str()).collect();
        assert_eq!(
            rels,
            vec![
                "hybrid/objects/car.glb",
                "hybrid/objects/mesh.bin",
                "hybrid/scene.json",
                "metadata.json",
                "source.png",
            ]
        );

        let standalone_dir = temp_test_dir("standalone_hybrid");
        fs::write(standalone_dir.join("scene.json"), b"{}").unwrap();
        fs::create_dir_all(standalone_dir.join("prop_masks")).unwrap();
        fs::write(standalone_dir.join("prop_masks/car.png"), b"MASK").unwrap();
        fs::write(standalone_dir.join("street.ply"), b"PLY").unwrap();
        fs::write(standalone_dir.join("junk.exe"), b"NO").unwrap();

        let standalone_collected = collect_local_autosave_files(&standalone_dir).unwrap();
        let standalone_rels: Vec<&str> = standalone_collected
            .iter()
            .map(|(r, _)| r.as_str())
            .collect();
        assert_eq!(
            standalone_rels,
            vec![
                "hybrid/prop_masks/car.png",
                "hybrid/scene.json",
                "hybrid/street.ply",
            ]
        );

        let scene_file = autosave_dir.join("import.ply");
        fs::write(&scene_file, b"PLY_BYTES").unwrap();

        let (base, captured, srv) = spawn_capture_mock(3, |req| {
            if req.target.starts_with("/api/scenes/import") {
                (
                    "200 OK",
                    "application/json",
                    br#"{"id":"imp1","phase":"ready","mode":"import"}"#.to_vec(),
                )
            } else {
                (
                    "200 OK",
                    "application/json",
                    br#"{"id":"auto1","mode":"full"}"#.to_vec(),
                )
            }
        });
        let client = BridgeClient::new(&base).unwrap();
        let loaded = client.load_server_autosave("my street").unwrap();
        assert_eq!(loaded["id"], "auto1");

        let imported_auto = client
            .import_autosave_folder("my folder", &standalone_collected)
            .unwrap();
        assert_eq!(imported_auto["id"], "auto1");

        let imported_scene = client
            .import_scene_file(&scene_file, "my scene.ply")
            .unwrap();
        assert_eq!(imported_scene.id, "imp1");
        assert_eq!(imported_scene.mode.as_deref(), Some("import"));
        srv.join().unwrap();

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs[0].method, "GET");
        assert_eq!(reqs[0].target, "/api/autosaves/my%20street");

        assert_eq!(reqs[1].method, "POST");
        assert_eq!(reqs[1].target, "/api/autosaves/import?folder=my%20folder");
        assert!(reqs[1].content_type.contains("multipart/form-data"));
        let r1 = String::from_utf8_lossy(&reqs[1].body);
        assert!(r1.contains("name=\"paths\"") && r1.contains("hybrid/prop_masks/car.png"));
        assert!(r1.contains("name=\"files\"") && r1.contains("MASK"));

        assert_eq!(reqs[2].method, "POST");
        assert_eq!(reqs[2].target, "/api/scenes/import?filename=my%20scene.ply");
        assert_eq!(reqs[2].body, b"PLY_BYTES");

        let _ = fs::remove_dir_all(&autosave_dir);
        let _ = fs::remove_dir_all(&standalone_dir);
    }

    #[test]
    fn test_download_hybrid_bundle_sidecars_404_skip_and_500_error() {
        let scene_json = br#"{
            "street_ply": "street.ply",
            "objects": [{"id": "car_01", "glb": "objects/car_01.glb", "mask_file": "prop_masks/car_01.png"}],
            "instances": [{"id": "lamp_01", "glb": "objects/lamp_01.glb", "mask_file": "prop_masks/missing_mask.png"}]
        }"#
        .to_vec();
        let effects_json = br#"{
            "schema_version": 1,
            "water": {
                "enabled": true,
                "flow_map_file": "flow_map.png",
                "mask_file": "water_mask.png",
                "phase_b_ply": "water_splats_b.ply"
            }
        }"#
        .to_vec();

        let dest_ok = temp_test_dir("hybrid_ok");
        let sj_ok = scene_json.clone();
        let fx_ok = effects_json.clone();
        let (base_ok, _cap_ok, srv_ok) =
            spawn_capture_mock(10, move |req| match req.target.as_str() {
                "/api/jobs/j1/hybrid/scene.json" => ("200 OK", "application/json", sj_ok.clone()),
                "/api/jobs/j1/hybrid/effects.json" => ("200 OK", "application/json", fx_ok.clone()),
                "/api/jobs/j1/hybrid/street.ply" => {
                    ("200 OK", "application/octet-stream", b"STREET".to_vec())
                }
                "/api/jobs/j1/hybrid/objects/car_01.glb" => {
                    ("200 OK", "model/gltf-binary", b"CARGLB".to_vec())
                }
                "/api/jobs/j1/hybrid/objects/lamp_01.glb" => {
                    ("200 OK", "model/gltf-binary", b"LAMPGLB".to_vec())
                }
                "/api/jobs/j1/hybrid/flow_map.png" => ("200 OK", "image/png", b"FLOW".to_vec()),
                "/api/jobs/j1/hybrid/water_mask.png" => ("200 OK", "image/png", b"WMASK".to_vec()),
                "/api/jobs/j1/hybrid/water_splats_b.ply" => {
                    ("200 OK", "application/octet-stream", b"WPLY".to_vec())
                }
                "/api/jobs/j1/hybrid/prop_masks/car_01.png" => {
                    ("200 OK", "image/png", b"CARMASK".to_vec())
                }
                _ => (
                    "404 Not Found",
                    "application/json",
                    br#"{"detail":"missing"}"#.to_vec(),
                ),
            });
        let client_ok = BridgeClient::new(&base_ok).unwrap();
        let manifest_path = client_ok
            .download_hybrid_bundle("/api/jobs/j1/hybrid/scene.json", &dest_ok)
            .unwrap();
        srv_ok.join().unwrap();
        assert_eq!(manifest_path, dest_ok.join("scene.json"));
        assert_eq!(
            fs::read(dest_ok.join("effects.json")).unwrap(),
            effects_json
        );
        assert_eq!(fs::read(dest_ok.join("flow_map.png")).unwrap(), b"FLOW");
        assert_eq!(fs::read(dest_ok.join("water_mask.png")).unwrap(), b"WMASK");
        assert_eq!(
            fs::read(dest_ok.join("water_splats_b.ply")).unwrap(),
            b"WPLY"
        );
        assert_eq!(
            fs::read(dest_ok.join("prop_masks/car_01.png")).unwrap(),
            b"CARMASK"
        );
        assert!(!dest_ok.join("prop_masks/missing_mask.png").exists());
        let _ = fs::remove_dir_all(&dest_ok);

        let dest_err = temp_test_dir("hybrid_500");
        let sj_err = scene_json.clone();
        let fx_err = effects_json.clone();
        let (base_err, _cap_err, srv_err) =
            spawn_capture_mock(6, move |req| match req.target.as_str() {
                "/api/jobs/j1/hybrid/scene.json" => ("200 OK", "application/json", sj_err.clone()),
                "/api/jobs/j1/hybrid/effects.json" => {
                    ("200 OK", "application/json", fx_err.clone())
                }
                "/api/jobs/j1/hybrid/street.ply" => {
                    ("200 OK", "application/octet-stream", b"STREET".to_vec())
                }
                "/api/jobs/j1/hybrid/objects/car_01.glb" => {
                    ("200 OK", "model/gltf-binary", b"CARGLB".to_vec())
                }
                "/api/jobs/j1/hybrid/objects/lamp_01.glb" => {
                    ("200 OK", "model/gltf-binary", b"LAMPGLB".to_vec())
                }
                "/api/jobs/j1/hybrid/flow_map.png" => (
                    "500 Internal Server Error",
                    "application/json",
                    br#"{"detail":"boom"}"#.to_vec(),
                ),
                _ => (
                    "404 Not Found",
                    "application/json",
                    br#"{"detail":"missing"}"#.to_vec(),
                ),
            });
        let client_err = BridgeClient::new(&base_err).unwrap();
        let err = client_err
            .download_hybrid_bundle("/api/jobs/j1/hybrid/scene.json", &dest_err)
            .unwrap_err();
        assert!(matches!(err, BridgeError::HttpStatus { status: 500, .. }));
        let _ = srv_err.join();
        let _ = fs::remove_dir_all(&dest_err);
    }

    #[test]
    fn test_bridge_rejects_traversal_and_handles_offline() {
        let base = Path::new("safe_root");
        assert!(resolve_safe_dest(base, "../secret.ply").is_err());
        assert!(resolve_safe_dest(base, "C:drive.glb").is_err());
        assert!(resolve_safe_dest(base, "/abs/path.png").is_err());
        assert!(resolve_safe_dest(base, "objects/car_01.glb").is_ok());
        assert!(validate_segment("../bad").is_err());

        let offline = BridgeClient::new("http://127.0.0.1:1").unwrap();
        assert!(matches!(
            offline.check_status(),
            Err(BridgeError::Offline(_))
        ));
    }

    #[test]
    fn test_pointcloud_moge3_url_clamps_max_edge() {
        assert_eq!(
            pointcloud_moge3_url(0, ""),
            "/api/pointcloud/moge3?max_edge=256&moge_version=3"
        );
        assert_eq!(
            pointcloud_moge3_url(128, "   "),
            "/api/pointcloud/moge3?max_edge=256&moge_version=3"
        );
        assert_eq!(
            pointcloud_moge3_url(1024, "photo.jpg"),
            "/api/pointcloud/moge3?max_edge=1024&moge_version=3&filename=photo.jpg"
        );
        assert_eq!(
            pointcloud_moge3_url(4096, "door way #1.jpg"),
            "/api/pointcloud/moge3?max_edge=1536&moge_version=3&filename=door%20way%20%231.jpg"
        );
    }

    #[test]
    fn test_pointcloud_moge3_roundtrip_and_truncated_response() {
        let sample = splat_core::PointCloudData {
            width: 2,
            height: 1,
            focal_px: 500.0,
            center_depth_m: 3.5,
            model_tag: 3,
            flags: 0,
            points: vec![
                splat_core::PointCloudPoint {
                    pos: [-0.2, 0.1, 3.0],
                    rgb: [10, 20, 30],
                    edge_weight: 128,
                    normal: [0, 0, -127],
                },
                splat_core::PointCloudPoint {
                    pos: [0.3, -0.1, 4.0],
                    rgb: [200, 210, 220],
                    edge_weight: 255,
                    normal: [64, 0, -110],
                },
            ],
        };
        let valid_bytes = splat_core::serialize_mgp1_bytes(&sample).unwrap();
        let valid_resp = valid_bytes.clone();
        let truncated_resp = valid_bytes[..valid_bytes.len() - 5].to_vec();

        let call_idx = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let call_idx_bg = std::sync::Arc::clone(&call_idx);
        let (base, captured, srv) = spawn_capture_mock(2, move |_req| {
            let idx = call_idx_bg.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if idx == 0 {
                ("200 OK", "application/octet-stream", valid_resp.clone())
            } else {
                ("200 OK", "application/octet-stream", truncated_resp.clone())
            }
        });

        let client = BridgeClient::new(&base).unwrap();
        let raw_img = b"\xff\xd8\xff\xe0MOCKJPEG".to_vec();
        let decoded = client
            .extract_moge3_point_cloud(raw_img.clone(), "door way.jpg", 4096)
            .unwrap();
        assert_eq!(decoded, sample);

        let err = client
            .extract_moge3_point_cloud(raw_img.clone(), "", 100)
            .unwrap_err();
        assert!(matches!(err, BridgeError::InvalidResponse(_)));
        srv.join().unwrap();

        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].method, "POST");
        assert_eq!(
            reqs[0].target,
            "/api/pointcloud/moge3?max_edge=1536&moge_version=3&filename=door%20way.jpg"
        );
        assert_eq!(reqs[0].body, raw_img);
        assert_eq!(reqs[1].method, "POST");
        assert_eq!(
            reqs[1].target,
            "/api/pointcloud/moge3?max_edge=256&moge_version=3"
        );
        assert_eq!(reqs[1].body, raw_img);
    }

    #[test]
    fn test_parse_headless_bridge_status() {
        let json = r#"{
            "ready": true,
            "backend": "torch",
            "device": "cuda",
            "detail": null,
            "max_bytes": 52428800,
            "max_import_bytes": 2147483648,
            "gs_refine_available": true,
            "gs_refine_detail": "ok",
            "sam3d_available": false,
            "sam3d_detail": "not installed",
            "sam3_available": true,
            "sam3_detail": "ok",
            "blender_available": false,
            "blender_path": null,
            "blender_detail": "not found"
        }"#;
        let st: BridgeStatus = serde_json::from_str(json).expect("parse headless /api/status");
        assert!(st.ready);
        assert_eq!(st.device.as_deref(), Some("cuda"));
        assert!(st.gs_refine_available);
        assert!(!st.sam3d_available);
        assert!(st.sam3_available);
        assert_eq!(st.sam3_detail.as_deref(), Some("ok"));
        assert!(!st.ai_water_flow_available);
    }
}
