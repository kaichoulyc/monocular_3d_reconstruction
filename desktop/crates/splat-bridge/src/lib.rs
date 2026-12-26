//! Pure-Rust optional HTTP client connecting Splat Studio Desktop to a local Python/CUDA
//! Splat Studio server (`http://127.0.0.1:8765`), unlocking SAM 3, Full Scene `gs-refine`,
//! SAM 3D Objects, UV PNG meshes, multi-item 3D props, and AI Water Flow without adding any
//! prerequisites to standalone installs.

use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use reqwest::blocking::{multipart, Client};
use serde::{Deserialize, Serialize};
use splat_render::{HybridSceneManifest, SceneEffects};
use thiserror::Error;

const PROBE_TIMEOUT: Duration = Duration::from_millis(1500);
const OP_TIMEOUT: Duration = Duration::from_secs(30);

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
    #[serde(default)]
    pub ffmpeg_available: bool,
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
    pub error: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub scene: Option<serde_json::Value>,
    #[serde(default)]
    pub workflow: Option<serde_json::Value>,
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
        Ok(Self {
            base_url: trimmed.to_string(),
            probe_http,
            op_http,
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
        let resp = self.op_http.post(self.url(&query)).body(bytes).send()?;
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
            .op_http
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
            .op_http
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

    /// Download a raw binary asset relative to the bridge origin.
    pub fn download_bytes(&self, rel_or_url: &str) -> Result<Vec<u8>, BridgeError> {
        let resp = self.op_http.get(self.url(rel_or_url)).send()?;
        parse_bytes(resp)
    }

    /// Download a full `hybrid/` bundle locally so the native `wgpu` Hybrid 3D renderer displays it offline.
    pub fn download_hybrid_bundle(
        &self,
        scene_json_url: &str,
        dest_dir: &Path,
    ) -> Result<PathBuf, BridgeError> {
        fs::create_dir_all(dest_dir)?;
        let scene_bytes = self.download_bytes(scene_json_url)?;
        let scene_path = dest_dir.join("scene.json");
        fs::write(&scene_path, &scene_bytes)?;

        let manifest: HybridSceneManifest = serde_json::from_slice(&scene_bytes)
            .map_err(|e| BridgeError::InvalidResponse(format!("invalid scene.json: {e}")))?;

        let base_url = scene_json_url
            .rsplit_once('/')
            .map(|(prefix, _)| prefix)
            .unwrap_or(scene_json_url);

        let mut rel_files: Vec<String> = Vec::new();
        if let Some(s) = manifest.street_ply {
            rel_files.push(s);
        }
        if let Some(f) = manifest.fused_ply {
            rel_files.push(f);
        }
        for obj in manifest.objects {
            if let Some(g) = obj.glb {
                rel_files.push(g);
            }
            if let Some(p) = obj.splat_ply {
                rel_files.push(p);
            }
        }
        for inst in manifest.instances {
            if let Some(g) = inst.glb {
                rel_files.push(g);
            }
            if let Some(p) = inst.splat_ply {
                rel_files.push(p);
            }
        }
        rel_files.sort();
        rel_files.dedup();

        // Download optional effects.json silently if present.
        if let Ok(fx_bytes) = self.download_bytes(&format!("{base_url}/effects.json")) {
            let _ = fs::write(dest_dir.join("effects.json"), fx_bytes);
        }

        for rel in rel_files {
            let target = resolve_safe_dest(dest_dir, &rel)?;
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            let data =
                self.download_bytes(&format!("{base_url}/{}", rel.trim_start_matches('/')))?;
            fs::write(target, data)?;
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

    pub fn get_effects(&self, scene_ref: &str) -> Result<SceneEffects, BridgeError> {
        let sr = validate_segment(scene_ref)?;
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
        let sr = validate_segment(scene_ref)?;
        let resp = self
            .op_http
            .put(self.url(&format!("/api/scenes/{sr}/effects")))
            .json(effects)
            .send()?;
        parse_json(resp)
    }

    pub fn auto_lights(&self, scene_ref: &str) -> Result<SceneEffects, BridgeError> {
        let sr = validate_segment(scene_ref)?;
        let resp = self
            .op_http
            .post(self.url(&format!("/api/scenes/{sr}/effects/auto-lights")))
            .send()?;
        parse_json(resp)
    }

    pub fn extract_props(
        &self,
        scene_ref: &str,
        req: &ExtractPropsRequest,
    ) -> Result<serde_json::Value, BridgeError> {
        let sr = validate_segment(scene_ref)?;
        let resp = self
            .op_http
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
        let sr = validate_segment(scene_ref)?;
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
        prompt_slug: &str,
    ) -> Result<serde_json::Value, BridgeError> {
        let sr = validate_segment(scene_ref)?;
        let resp = self
            .op_http
            .post(self.url(&format!("/api/scenes/{sr}/props/remove")))
            .json(&serde_json::json!({ "prompt_slug": prompt_slug }))
            .send()?;
        parse_json(resp)
    }

    pub fn cutout_inpaint_props(&self, scene_ref: &str) -> Result<serde_json::Value, BridgeError> {
        let sr = validate_segment(scene_ref)?;
        let resp = self
            .op_http
            .post(self.url(&format!("/api/scenes/{sr}/props/cutout-inpaint")))
            .json(&serde_json::json!({}))
            .send()?;
        parse_json(resp)
    }

    pub fn restore_street(&self, scene_ref: &str) -> Result<serde_json::Value, BridgeError> {
        let sr = validate_segment(scene_ref)?;
        let resp = self
            .op_http
            .post(self.url(&format!("/api/scenes/{sr}/props/restore-street")))
            .send()?;
        parse_json(resp)
    }

    pub fn auto_water(&self, scene_ref: &str) -> Result<SceneEffects, BridgeError> {
        let sr = validate_segment(scene_ref)?;
        let resp = self
            .op_http
            .post(self.url(&format!("/api/scenes/{sr}/effects/auto-water")))
            .send()?;
        parse_json(resp)
    }

    pub fn ai_water_flow(&self, scene_ref: &str) -> Result<SceneEffects, BridgeError> {
        let sr = validate_segment(scene_ref)?;
        let resp = self
            .op_http
            .post(self.url(&format!("/api/scenes/{sr}/effects/ai-water-flow")))
            .send()?;
        parse_json(resp)
    }

    pub fn upload_flow_map_png(
        &self,
        scene_ref: &str,
        png_bytes: &[u8],
    ) -> Result<(), BridgeError> {
        let sr = validate_segment(scene_ref)?;
        let resp = self
            .op_http
            .put(self.url(&format!("/api/scenes/{sr}/effects/flow-map")))
            .header("Content-Type", "image/png")
            .body(png_bytes.to_vec())
            .send()?;
        let _ = parse_bytes(resp)?;
        Ok(())
    }

    /// Optional multipart mask upload helper for future bridge endpoints.
    pub fn post_mask_multipart(
        &self,
        path: &str,
        mask_png: Vec<u8>,
    ) -> Result<serde_json::Value, BridgeError> {
        let part = multipart::Part::bytes(mask_png)
            .file_name("mask.png")
            .mime_str("image/png")
            .map_err(|e| BridgeError::InvalidResponse(e.to_string()))?;
        let form = multipart::Form::new().part("mask", part);
        let resp = self.op_http.post(self.url(path)).multipart(form).send()?;
        parse_json(resp)
    }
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
                br#"{"ready":true,"device":"cuda","gs_refine_available":true,"sam3d_available":true,"sam3_available":true,"ai_water_flow_available":false,"ffmpeg_available":true}"#.to_vec(),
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
        assert!(st.ready && st.gs_refine_available && st.sam3_available && st.ffmpeg_available);
        assert_eq!(st.device.as_deref(), Some("cuda"));

        let mask = client
            .predict_sam_points("abc123", &[(10.0, 20.0, 1)])
            .unwrap();
        assert!(mask.starts_with(b"\x89PNG\r\n\x1a\n"));

        let fx = client.get_effects("abc123").unwrap();
        assert_eq!(fx.schema_version, 1);

        srv.join().unwrap();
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
}
