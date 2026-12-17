use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};
use splat_models::{DownloadProgress, Manifest, ModelError, ModelId, ModelState, ModelStore};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "splat_models_test_{prefix}_{}_{}_{}",
            std::process::id(),
            nanos,
            id
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

struct HttpRequest {
    target: String,
    headers: HashMap<String, String>,
}

struct HttpResponse {
    status: &'static str,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut std::net::TcpStream) -> Option<HttpRequest> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            Err(_) => return None,
        }
    }
    let raw = String::from_utf8_lossy(&buf);
    let mut lines = raw.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split_whitespace();
    let _method = parts.next()?;
    let target = parts.next()?.to_string();
    let mut headers = HashMap::new();
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    Some(HttpRequest { target, headers })
}

fn spawn_mock_server<F>(max_requests: usize, handler: F) -> (SocketAddr, thread::JoinHandle<()>)
where
    F: Fn(usize, HttpRequest) -> HttpResponse + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let addr = listener.local_addr().expect("local addr");
    let handler = Arc::new(handler);
    let handle = thread::spawn(move || {
        for idx in 0..max_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if let Some(req) = read_http_request(&mut stream) {
                let resp = handler(idx, req);
                let mut head = format!(
                    "HTTP/1.1 {}\r\nContent-Length: {}\r\nConnection: close\r\n",
                    resp.status,
                    resp.body.len()
                );
                for (k, v) in resp.headers {
                    head.push_str(&format!("{k}: {v}\r\n"));
                }
                head.push_str("\r\n");
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&resp.body);
                let _ = stream.flush();
            }
        }
    });
    (addr, handle)
}

fn write_manifest(install_dir: &Path, entries: &[(&str, &str, &[u8], &str)]) {
    let models_json: Vec<serde_json::Value> = entries
        .iter()
        .map(|(id, filename, payload, gdrive_id)| {
            serde_json::json!({
                "id": id,
                "filename": filename,
                "bytes": payload.len() as u64,
                "sha256": sha256_hex(payload),
                "gdrive_file_id": gdrive_id,
                "mirror_urls": [],
                "inputs": ["input"],
                "outputs": ["output"]
            })
        })
        .collect();
    let manifest = serde_json::json!({
        "version": 1,
        "models": models_json
    });
    std::fs::write(
        install_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).expect("serialize manifest"),
    )
    .expect("write manifest.json");
}

#[test]
fn test_gdrive_confirmation_redirect_succeeds_and_verifies_sha256() {
    let temp = TempDir::new("confirm_ok");
    let install_dir = temp.path().join("install");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(&install_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();

    let biref_bytes = b"BIREFNET_ONNX_PAYLOAD_BYTES_1234567890".to_vec();
    let lama_bytes = b"LAMA_ONNX_PAYLOAD_BYTES_ABCDEFGHIJ".to_vec();
    let moge_bytes = b"MOGE2_ONNX_PAYLOAD_BYTES_ZYXWVUTSRQ".to_vec();

    write_manifest(
        &install_dir,
        &[
            ("birefnet", "birefnet.onnx", &biref_bytes, "fid_biref"),
            ("lama", "lama.onnx", &lama_bytes, "fid_lama"),
            ("moge2", "moge2.onnx", &moge_bytes, "fid_moge"),
        ],
    );

    let payloads: HashMap<String, Vec<u8>> = HashMap::from([
        ("fid_biref".to_string(), biref_bytes.clone()),
        ("fid_lama".to_string(), lama_bytes.clone()),
        ("fid_moge".to_string(), moge_bytes.clone()),
    ]);

    let (addr, server) = spawn_mock_server(6, move |_idx, req| {
        if req.target.starts_with("/uc?") {
            let file_id = req
                .target
                .split("id=")
                .nth(1)
                .unwrap_or("")
                .split('&')
                .next()
                .unwrap_or("")
                .to_string();
            let html = format!(
                r#"<!DOCTYPE html><html><body>
                <form id="download-form" action="/download" method="get">
                    <input type="hidden" name="id" value="{file_id}">
                    <input type="hidden" name="export" value="download">
                    <input type="hidden" name="confirm" value="t">
                    <input type="hidden" name="uuid" value="123">
                </form>
                </body></html>"#
            );
            HttpResponse {
                status: "200 OK",
                headers: vec![
                    ("Content-Type".into(), "text/html; charset=utf-8".into()),
                    ("Set-Cookie".into(), "download_warning=ok; Path=/".into()),
                ],
                body: html.into_bytes(),
            }
        } else if req.target.starts_with("/download?") {
            assert!(
                req.target.contains("confirm=t"),
                "missing confirm=t in {}",
                req.target
            );
            assert!(
                req.target.contains("uuid=123"),
                "missing uuid=123 in {}",
                req.target
            );
            let file_id = req
                .target
                .split("id=")
                .nth(1)
                .unwrap_or("")
                .split('&')
                .next()
                .unwrap_or("");
            let body = payloads.get(file_id).cloned().expect("known file id");
            HttpResponse {
                status: "200 OK",
                headers: vec![("Content-Type".into(), "application/octet-stream".into())],
                body,
            }
        } else {
            HttpResponse {
                status: "404 Not Found",
                headers: vec![],
                body: Vec::new(),
            }
        }
    });

    let store = ModelStore::new(install_dir, data_dir)
        .expect("create store")
        .with_gdrive_base_url(format!("http://{addr}"));

    let progress_events = std::sync::Mutex::new(Vec::<DownloadProgress>::new());
    let cancel = AtomicBool::new(false);
    store
        .download_missing(
            |ev| {
                progress_events.lock().unwrap().push(ev);
            },
            &cancel,
        )
        .expect("download_missing should succeed");

    server.join().expect("server thread");

    let status = store.status();
    assert_eq!(status.len(), 3);
    for (entry, state) in status {
        assert_eq!(
            state,
            ModelState::Ready,
            "model {:?} should be Ready",
            entry.id
        );
    }
    assert_eq!(
        std::fs::read(store.model_path(ModelId::BiRefNet)).unwrap(),
        biref_bytes
    );
    assert!(!progress_events.lock().unwrap().is_empty());
}

#[test]
fn test_gdrive_html_quota_page_rejected_without_corrupting_part() {
    let temp = TempDir::new("quota_html");
    let install_dir = temp.path().join("install");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(&install_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();

    let payload = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    write_manifest(
        &install_dir,
        &[("birefnet", "birefnet.onnx", payload, "fid_quota")],
    );

    let (addr, server) = spawn_mock_server(1, |_idx, _req| HttpResponse {
        status: "200 OK",
        headers: vec![("Content-Type".into(), "text/html; charset=utf-8".into())],
        body: b"<html><body>Download quota exceeded for this file.</body></html>".to_vec(),
    });

    let store = ModelStore::new(install_dir, data_dir)
        .expect("create store")
        .with_gdrive_base_url(format!("http://{addr}"));

    let final_path = store.model_path(ModelId::BiRefNet);
    std::fs::create_dir_all(final_path.parent().unwrap()).unwrap();
    let part_path = PathBuf::from(format!("{}.part", final_path.display()));
    let existing_part = b"0123456789";
    std::fs::write(&part_path, existing_part).unwrap();

    let cancel = AtomicBool::new(false);
    let err = store
        .download_missing(|_| {}, &cancel)
        .expect_err("quota html page must fail");
    server.join().expect("server thread");

    assert!(
        matches!(err, ModelError::DriveQuotaOrHtml(_)),
        "expected DriveQuotaOrHtml, got {err:?}"
    );
    assert_eq!(
        std::fs::read(&part_path).unwrap(),
        existing_part,
        ".part must NOT be overwritten with HTML"
    );
    assert!(!final_path.exists(), "final .onnx must NOT be created");
}

#[test]
fn test_gdrive_part_resume_with_range_header() {
    let temp = TempDir::new("part_resume");
    let install_dir = temp.path().join("install");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(&install_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();

    let full_payload = b"HEADER_PART_00001111222233334444_TAIL_PART_5555666677778888";
    let split = 20usize;
    let first_half = full_payload[..split].to_vec();
    let second_half = full_payload[split..].to_vec();

    write_manifest(
        &install_dir,
        &[("lama", "lama.onnx", full_payload, "fid_resume")],
    );

    let expected_total = full_payload.len();
    let (addr, server) = spawn_mock_server(1, move |_idx, req| {
        let range = req
            .headers
            .get("range")
            .cloned()
            .expect("Range header must be sent when .part exists");
        assert_eq!(range, format!("bytes={split}-"));
        HttpResponse {
            status: "206 Partial Content",
            headers: vec![
                ("Content-Type".into(), "application/octet-stream".into()),
                (
                    "Content-Range".into(),
                    format!("bytes {split}-{}/{expected_total}", expected_total - 1),
                ),
            ],
            body: second_half.clone(),
        }
    });

    let store = ModelStore::new(install_dir, data_dir)
        .expect("create store")
        .with_gdrive_base_url(format!("http://{addr}"));

    let final_path = store.model_path(ModelId::LaMa);
    std::fs::create_dir_all(final_path.parent().unwrap()).unwrap();
    let part_path = PathBuf::from(format!("{}.part", final_path.display()));
    std::fs::write(&part_path, &first_half).unwrap();

    let cancel = AtomicBool::new(false);
    store
        .download_missing(|_| {}, &cancel)
        .expect("resumed download should succeed");
    server.join().expect("server thread");

    assert_eq!(std::fs::read(&final_path).unwrap(), full_payload);
    assert!(!part_path.exists(), ".part should be renamed on completion");
    assert_eq!(store.status()[0].1, ModelState::Ready);
}

#[test]
fn test_import_local_folder_validates_sha256_and_copies_ready() {
    let temp = TempDir::new("local_import");
    let install_dir = temp.path().join("install");
    let data_dir = temp.path().join("data");
    let import_dir = temp.path().join("import");
    std::fs::create_dir_all(&install_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(&import_dir).unwrap();

    let biref_bytes = b"VALID_BIREFNET_ONNX_DATA";
    let lama_bytes = b"VALID_LAMA_ONNX_DATA";
    let moge_bytes = b"VALID_MOGE2_ONNX_DATA";

    write_manifest(
        &install_dir,
        &[
            (
                "birefnet",
                "birefnet.onnx",
                biref_bytes,
                "REPLACE_WITH_BIREF",
            ),
            ("lama", "lama.onnx", lama_bytes, "REPLACE_WITH_LAMA"),
            ("moge2", "moge2.onnx", moge_bytes, "REPLACE_WITH_MOGE"),
        ],
    );

    std::fs::write(import_dir.join("birefnet.onnx"), biref_bytes).unwrap();
    std::fs::write(import_dir.join("lama.onnx"), lama_bytes).unwrap();
    std::fs::write(import_dir.join("moge2.onnx"), b"CORRUPTED_MOGE2_ONNX!").unwrap();

    let store = ModelStore::new(install_dir, data_dir).expect("create store");
    let err = store
        .import_local_folder(&import_dir)
        .expect_err("corrupted moge2 must trigger ChecksumMismatch");
    assert!(
        matches!(
            err,
            ModelError::ChecksumMismatch {
                model: ModelId::MoGe2,
                ..
            }
        ),
        "expected ChecksumMismatch for MoGe2, got {err:?}"
    );

    let statuses: HashMap<ModelId, ModelState> =
        store.status().into_iter().map(|(e, s)| (e.id, s)).collect();
    assert_eq!(statuses.get(&ModelId::BiRefNet), Some(&ModelState::Ready));
    assert_eq!(statuses.get(&ModelId::LaMa), Some(&ModelState::Ready));
    assert_eq!(statuses.get(&ModelId::MoGe2), Some(&ModelState::Missing));

    std::fs::write(import_dir.join("moge2.onnx"), moge_bytes).unwrap();
    let imported = store
        .import_local_folder(&import_dir)
        .expect("import should succeed once all present files match sha256");
    assert_eq!(
        imported,
        vec![ModelId::BiRefNet, ModelId::LaMa, ModelId::MoGe2]
    );
    for (_entry, state) in store.status() {
        assert_eq!(state, ModelState::Ready);
    }
}

#[test]
fn test_manifest_config_override_and_placeholder_id_rejected() {
    let temp = TempDir::new("config_override");
    let install_dir = temp.path().join("install");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(&install_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();

    let payload = b"OVERRIDDEN_BIREFNET_PAYLOAD";
    write_manifest(
        &install_dir,
        &[(
            "birefnet",
            "birefnet.onnx",
            payload,
            "REPLACE_WITH_GDRIVE_FILE_ID_BIREFNET",
        )],
    );

    // Without config.json override, download_missing rejects placeholder IDs clearly.
    let store_no_cfg = ModelStore::new(install_dir.clone(), data_dir.clone()).unwrap();
    let cancel = AtomicBool::new(false);
    let err = store_no_cfg
        .download_missing(|_| {}, &cancel)
        .expect_err("placeholder gdrive_file_id must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("import_local_folder") || msg.contains("manifest.local.json"),
        "placeholder error should guide user to local import or manifest.local.json, got: {msg}"
    );

    // With data_dir/config.json overriding gdrive_file_id, download succeeds via mock server.
    let (addr, server) = spawn_mock_server(1, move |_idx, req| {
        assert!(req.target.contains("id=real_custom_id"));
        HttpResponse {
            status: "200 OK",
            headers: vec![("Content-Type".into(), "application/octet-stream".into())],
            body: payload.to_vec(),
        }
    });

    let config = serde_json::json!({
        "models": {
            "birefnet": {
                "gdrive_file_id": "real_custom_id"
            }
        }
    });
    std::fs::write(
        data_dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let store_with_cfg = ModelStore::new(install_dir, data_dir)
        .unwrap()
        .with_gdrive_base_url(format!("http://{addr}"));
    assert_eq!(
        store_with_cfg.browser_download_url(ModelId::BiRefNet),
        format!("http://{addr}/uc?export=download&id=real_custom_id")
    );
    store_with_cfg
        .download_missing(|_| {}, &cancel)
        .expect("config.json override should enable download");
    server.join().expect("server thread");
    assert_eq!(store_with_cfg.status()[0].1, ModelState::Ready);

    // Verify Manifest deserialization matches exact manifest.example.json enum lowercase ruling.
    let parsed: Manifest = serde_json::from_str(
        r#"{"version":1,"models":[{"id":"moge2","filename":"moge2.onnx","bytes":1,"sha256":"00","gdrive_file_id":"abc","mirror_urls":[]}]}"#,
    )
    .unwrap();
    assert_eq!(parsed.models[0].id, ModelId::MoGe2);
}

#[test]
fn test_download_cancellation_returns_cancelled_and_keeps_part() {
    let temp = TempDir::new("cancel");
    let install_dir = temp.path().join("install");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(&install_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();

    let payload = vec![b'X'; 65_536];
    write_manifest(
        &install_dir,
        &[("birefnet", "birefnet.onnx", &payload, "fid_cancel")],
    );

    let (addr, server) = spawn_mock_server(1, move |_idx, _req| HttpResponse {
        status: "200 OK",
        headers: vec![("Content-Type".into(), "application/octet-stream".into())],
        body: payload.clone(),
    });

    let store = ModelStore::new(install_dir, data_dir)
        .unwrap()
        .with_gdrive_base_url(format!("http://{addr}"));

    let cancel = AtomicBool::new(false);
    let err = store
        .download_missing(
            |_ev| {
                cancel.store(true, Ordering::Relaxed);
            },
            &cancel,
        )
        .expect_err("cancelled download must return Err(Cancelled)");
    server.join().expect("server thread");

    assert!(matches!(err, ModelError::Cancelled), "got {err:?}");
    let final_path = store.model_path(ModelId::BiRefNet);
    let part_path = PathBuf::from(format!("{}.part", final_path.display()));
    assert!(!final_path.exists());
    assert!(
        part_path.exists(),
        ".part should be preserved for resume after cancel"
    );
}

#[test]
fn test_gdrive_checksum_mismatch_rejected_without_creating_final_file() {
    let temp = TempDir::new("bad_sha");
    let install_dir = temp.path().join("install");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(&install_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();

    let expected_payload = b"EXPECTED_ONNX_BYTES_1234";
    let corrupt_payload = b"CORRUPTD_ONNX_BYTES_9999";
    write_manifest(
        &install_dir,
        &[("moge2", "moge2.onnx", expected_payload, "fid_badsha")],
    );

    let (addr, server) = spawn_mock_server(1, move |_idx, _req| HttpResponse {
        status: "200 OK",
        headers: vec![("Content-Type".into(), "application/octet-stream".into())],
        body: corrupt_payload.to_vec(),
    });

    let store = ModelStore::new(install_dir, data_dir)
        .unwrap()
        .with_gdrive_base_url(format!("http://{addr}"));
    let cancel = AtomicBool::new(false);
    let err = store
        .download_missing(|_| {}, &cancel)
        .expect_err("corrupted download must return ChecksumMismatch");
    server.join().expect("server thread");

    assert!(
        matches!(
            err,
            ModelError::ChecksumMismatch {
                model: ModelId::MoGe2,
                ..
            }
        ),
        "got {err:?}"
    );
    let final_path = store.model_path(ModelId::MoGe2);
    assert!(!final_path.exists());
    assert_eq!(store.model_state(ModelId::MoGe2), ModelState::Missing);
}

#[test]
fn test_parses_repo_manifest_example_json_schema() {
    let example_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("installer")
        .join("manifest.example.json");
    let raw = std::fs::read_to_string(&example_path).expect("read manifest.example.json");
    let parsed: Manifest = serde_json::from_str(&raw).expect("deserialize manifest.example.json");
    assert_eq!(parsed.version, 1);
    assert_eq!(parsed.models.len(), 3);
    assert_eq!(parsed.models[0].id, ModelId::BiRefNet);
    assert_eq!(parsed.models[1].id, ModelId::LaMa);
    assert_eq!(parsed.models[2].id, ModelId::MoGe2);
    assert!(!parsed.models[2].inputs.is_empty());
    assert!(!parsed.models[2].outputs.is_empty());
}

#[test]
fn test_manifest_rejects_drive_relative_and_invalid_filenames() {
    let payload = b"MODEL_BYTES";
    for bad_name in [
        "C:foo.onnx",
        "c:birefnet.onnx",
        "C:\\foo.onnx",
        "sub/foo.onnx",
        "sub\\foo.onnx",
        "..",
        ".",
        "",
        "foo.onnx:ads",
    ] {
        let temp = TempDir::new("bad_filename");
        let install_dir = temp.path().join("install");
        let data_dir = temp.path().join("data");
        std::fs::create_dir_all(&install_dir).unwrap();
        std::fs::create_dir_all(&data_dir).unwrap();

        write_manifest(
            &install_dir,
            &[("birefnet", bad_name, payload, "fid_bad_name")],
        );
        let err = ModelStore::new(install_dir, data_dir)
            .expect_err(&format!("expected filename {bad_name:?} to be rejected"));
        assert!(
            matches!(err, ModelError::InvalidManifest(_)),
            "expected InvalidManifest for {bad_name:?}, got {err:?}"
        );
    }

    // Also verify config.json filename override cannot inject C:foo.onnx.
    let temp = TempDir::new("bad_cfg_filename");
    let install_dir = temp.path().join("install");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(&install_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();
    write_manifest(
        &install_dir,
        &[("birefnet", "birefnet.onnx", payload, "fid_ok")],
    );
    let config = serde_json::json!({
        "models": {
            "birefnet": {
                "filename": "C:foo.onnx"
            }
        }
    });
    std::fs::write(
        data_dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();
    let err = ModelStore::new(install_dir, data_dir)
        .expect_err("expected config.json C:foo.onnx override to be rejected");
    assert!(
        matches!(err, ModelError::InvalidManifest(_)),
        "expected InvalidManifest for config.json override, got {err:?}"
    );
}

#[test]
fn test_user_config_compute_device_roundtrip_preserves_overrides() {
    let temp = TempDir::new("compute_device_cfg");
    let install_dir = temp.path().join("install");
    let data_dir = temp.path().join("data");
    std::fs::create_dir_all(&install_dir).unwrap();
    std::fs::create_dir_all(&data_dir).unwrap();

    write_manifest(
        &install_dir,
        &[("birefnet", "birefnet.onnx", b"MODEL", "fid_ok")],
    );

    // 1. Missing config.json defaults to ComputeDevice::Auto.
    let initial = splat_models::UserConfig::load(&data_dir).expect("load missing config");
    assert_eq!(initial.compute_device, splat_models::ComputeDevice::Auto);

    // 2. Existing config without compute_device also defaults to Auto and preserves overrides.
    let existing = serde_json::json!({
        "models": {
            "birefnet": {
                "gdrive_file_id": "custom_override_id"
            }
        }
    });
    std::fs::write(
        data_dir.join("config.json"),
        serde_json::to_vec_pretty(&existing).unwrap(),
    )
    .unwrap();

    let store = ModelStore::new(install_dir, data_dir.clone()).expect("open store");
    assert_eq!(
        store.load_user_config().unwrap().compute_device,
        splat_models::ComputeDevice::Auto
    );

    // 3. Saving Cpu persists "compute_device": "cpu" and keeps model override intact.
    store
        .save_compute_device(splat_models::ComputeDevice::Cpu)
        .expect("save Cpu preference");
    let raw_cfg = std::fs::read_to_string(data_dir.join("config.json")).unwrap();
    assert!(
        raw_cfg.contains(r#""compute_device": "cpu""#),
        "expected compute_device=cpu in {raw_cfg}"
    );
    let reloaded = store.load_user_config().unwrap();
    assert_eq!(reloaded.compute_device, splat_models::ComputeDevice::Cpu);
    assert_eq!(
        reloaded
            .models
            .get(&ModelId::BiRefNet)
            .and_then(|o| o.gdrive_file_id.as_deref()),
        Some("custom_override_id")
    );
    assert!(!data_dir.join("config.json.tmp").exists());

    // 4. Switching back to Auto round-trips cleanly.
    store
        .save_compute_device(splat_models::ComputeDevice::Auto)
        .expect("save Auto preference");
    assert_eq!(
        store.load_user_config().unwrap().compute_device,
        splat_models::ComputeDevice::Auto
    );
}
