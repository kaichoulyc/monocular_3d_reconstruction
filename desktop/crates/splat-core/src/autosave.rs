//! Disk-compatible autosave library matching `splat_studio/autosave.py`.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::image_io::CoreError;

const MAX_STEM_LENGTH: usize = 64;
const WINDOWS_RESERVED: &[&str] = &[
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];
const SOURCE_CANDIDATES: &[&str] = &[
    "source.jpg",
    "source.jpeg",
    "source.png",
    "source.webp",
    "source.img",
];

/// Summary entry for the LeftDock Saved Scenes browser.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutosaveSummary {
    pub folder: String,
    pub path: PathBuf,
    pub name: String,
    pub mode: String,
    pub saved_at: String,
    pub splats: Option<usize>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub source_path: Option<PathBuf>,
    pub has_mask: bool,
    pub has_splat: bool,
    pub has_spv1: bool,
    pub has_ply: bool,
    pub has_hybrid: bool,
}

/// Resolved paths and metadata for loading an autosaved scene folder.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedAutosave {
    pub folder: String,
    pub dir: PathBuf,
    pub name: String,
    pub mode: String,
    pub saved_at: Option<String>,
    pub source_path: Option<PathBuf>,
    pub mask_path: Option<PathBuf>,
    pub spv1_path: Option<PathBuf>,
    pub splat_path: Option<PathBuf>,
    pub ply_path: Option<PathBuf>,
    pub hybrid_scene_json: Option<PathBuf>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub focal: Option<f32>,
    pub depth: Option<f32>,
    pub focus_center: Option<[f32; 3]>,
    pub orbit_distance: Option<f32>,
    pub max_tilt_deg: Option<f32>,
    pub ewa_filter: Option<f32>,
    pub antialiased: Option<bool>,
    pub is_lifted: Option<bool>,
    pub default_camera_mode: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct AutosaveMetadata {
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    source_filename: Option<String>,
    #[serde(default)]
    saved_at: Option<String>,
    #[serde(default)]
    scene: AutosaveSceneMeta,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct AutosaveSceneMeta {
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    splats: Option<usize>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    focal: Option<f32>,
    #[serde(default)]
    depth: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    focus_center: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    orbit_distance: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_tilt_deg: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ewa_filter: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    antialiased: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    is_lifted: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_camera_mode: Option<String>,
}

fn basename(filename: &str) -> &str {
    filename.rsplit(['/', '\\']).next().unwrap_or(filename)
}

/// Convert an arbitrary filename into a safe Windows/POSIX folder stem.
pub fn sanitize_filename_stem(filename: &str) -> String {
    let base = basename(filename);
    let stem = Path::new(base)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("scene");
    let mut collapsed = String::with_capacity(stem.len());
    let mut last_us = false;
    for ch in stem.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' || ch == '-' {
            collapsed.push(ch);
            last_us = false;
        } else if !last_us {
            collapsed.push('_');
            last_us = true;
        }
    }
    let trimmed = collapsed
        .trim_matches(['.', '_', '-'])
        .chars()
        .take(MAX_STEM_LENGTH)
        .collect::<String>();
    let trimmed = trimmed.trim_end_matches(['.', '_', '-']).to_string();
    if trimmed.is_empty() {
        return "scene".to_string();
    }
    let low = trimmed.to_ascii_lowercase();
    if WINDOWS_RESERVED.contains(&low.as_str()) {
        format!("{trimmed}_asset")
    } else {
        trimmed
    }
}

/// Build a unique `<stem>-<8-hex>` folder name matching `splat_studio/autosave.py`.
pub fn build_autosave_folder_name(filename: &str) -> String {
    let hex = Uuid::new_v4().simple().to_string();
    format!("{}-{}", sanitize_filename_stem(filename), &hex[..8])
}

/// Validate that `folder` is a single safe directory name with no traversal or drive prefix.
pub fn validate_autosave_folder_name(folder: &str) -> Result<&str, CoreError> {
    if folder.is_empty()
        || folder == "."
        || folder == ".."
        || folder.contains('/')
        || folder.contains('\\')
        || folder.contains(':')
        || folder.chars().any(|c| (c as u32) < 32)
    {
        return Err(CoreError::InvalidInput(format!(
            "invalid autosave folder name: {folder:?}"
        )));
    }
    Ok(folder)
}

fn find_source_file(dir: &Path) -> Option<PathBuf> {
    SOURCE_CANDIDATES
        .iter()
        .map(|name| dir.join(name))
        .find(|p| p.is_file())
}

/// Format Unix epoch seconds as UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`) using
/// Howard Hinnant's `civil_from_days` algorithm with zero external date crates.
pub fn format_unix_iso8601_utc(unix_secs: u64) -> String {
    let days = unix_secs / 86_400;
    let rem = unix_secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    let z = days as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

pub(crate) fn resolve_autosave_dir_from(
    default_root: &Path,
    env_val: Option<&str>,
) -> Option<PathBuf> {
    let Some(raw) = env_val else {
        return Some(default_root.to_path_buf());
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some(default_root.to_path_buf());
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "off" | "none" | "false" | "0" => None,
        _ => Some(PathBuf::from(trimmed)),
    }
}

/// Resolve the local autosave directory, honoring `SPLAT_AUTOSAVE_DIR`.
///
/// Unset or empty returns `Some(default_root.to_path_buf())`; case-insensitive
/// `"off"`, `"none"`, `"false"`, or `"0"` disables autosaves (`None`); any other
/// value overrides the root directory path.
pub fn resolve_autosave_dir(default_root: &Path) -> Option<PathBuf> {
    let val = std::env::var("SPLAT_AUTOSAVE_DIR").ok();
    resolve_autosave_dir_from(default_root, val.as_deref())
}

/// Return a sortable `(YYYY-MM-DDTHH:MM:SS, trimmed_fractional)` key for ISO-8601 UTC timestamps.
pub fn saved_at_sort_key(s: &str) -> (&str, &str) {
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

fn summarize_dir(dir: &Path) -> Option<AutosaveSummary> {
    let has_spv1 = dir.join("scene.spv1").is_file();
    let has_splat = dir.join("scene.splat").is_file();
    let has_ply = dir.join("scene.ply").is_file();
    let has_hybrid =
        dir.join("hybrid").join("scene.json").is_file() || dir.join("scene.json").is_file();
    if !(has_spv1 || has_splat || has_ply || has_hybrid) {
        return None;
    }
    let folder = dir.file_name()?.to_str()?.to_string();
    let meta: AutosaveMetadata = fs::read_to_string(dir.join("metadata.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let name = meta
        .source_filename
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| folder.clone());
    let mode = meta
        .mode
        .or(meta.scene.mode)
        .unwrap_or_else(|| "full".to_string());
    let saved_at = meta.saved_at.filter(|s| !s.is_empty()).unwrap_or_else(|| {
        fs::metadata(dir)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| format_unix_iso8601_utc(d.as_secs()))
            .unwrap_or_else(|| format_unix_iso8601_utc(0))
    });

    Some(AutosaveSummary {
        folder,
        path: dir.to_path_buf(),
        name,
        mode,
        saved_at,
        splats: meta.scene.splats,
        width: meta.scene.width,
        height: meta.scene.height,
        source_path: find_source_file(dir),
        has_mask: dir.join("mask.png").is_file(),
        has_splat,
        has_spv1,
        has_ply,
        has_hybrid,
    })
}

/// List valid autosaved scenes under `autosave_root`, sorted newest-first.
pub fn list_autosaves(autosave_root: &Path) -> Vec<AutosaveSummary> {
    let Ok(entries) = fs::read_dir(autosave_root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if let Some(summary) = summarize_dir(&p) {
                out.push(summary);
            }
        }
    }
    out.sort_by(|a, b| {
        saved_at_sort_key(&b.saved_at)
            .cmp(&saved_at_sort_key(&a.saved_at))
            .then_with(|| b.folder.cmp(&a.folder))
    });
    out
}

/// Load metadata and asset paths from an autosave folder directory.
pub fn load_autosave_folder(dir: &Path) -> Result<LoadedAutosave, CoreError> {
    if !dir.is_dir() {
        return Err(CoreError::InvalidInput(format!(
            "autosave folder does not exist: {}",
            dir.display()
        )));
    }
    let spv1_path = Some(dir.join("scene.spv1")).filter(|p| p.is_file());
    let splat_path = Some(dir.join("scene.splat")).filter(|p| p.is_file());
    let ply_path = Some(dir.join("scene.ply")).filter(|p| p.is_file());
    let hybrid_scene_json = Some(dir.join("hybrid").join("scene.json"))
        .filter(|p| p.is_file())
        .or_else(|| Some(dir.join("scene.json")).filter(|p| p.is_file()));
    if spv1_path.is_none()
        && splat_path.is_none()
        && ply_path.is_none()
        && hybrid_scene_json.is_none()
    {
        return Err(CoreError::InvalidInput(
            "folder does not contain scene.spv1, scene.splat, scene.ply, hybrid/scene.json, or scene.json"
                .into(),
        ));
    }

    let folder = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("autosave")
        .to_string();
    let meta: AutosaveMetadata = fs::read_to_string(dir.join("metadata.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let name = meta
        .source_filename
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| folder.clone());
    let mode = meta
        .mode
        .or(meta.scene.mode)
        .unwrap_or_else(|| "full".to_string());

    Ok(LoadedAutosave {
        folder,
        dir: dir.to_path_buf(),
        name,
        mode,
        saved_at: meta.saved_at,
        source_path: find_source_file(dir),
        mask_path: Some(dir.join("mask.png")).filter(|p| p.is_file()),
        spv1_path,
        splat_path,
        ply_path,
        hybrid_scene_json,
        width: meta.scene.width,
        height: meta.scene.height,
        focal: meta.scene.focal,
        depth: meta.scene.depth,
        focus_center: meta.scene.focus_center,
        orbit_distance: meta.scene.orbit_distance,
        max_tilt_deg: meta.scene.max_tilt_deg,
        ewa_filter: meta.scene.ewa_filter,
        antialiased: meta.scene.antialiased,
        is_lifted: meta.scene.is_lifted,
        default_camera_mode: meta.scene.default_camera_mode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_fixture_scene(dir: &Path, metadata_json: &str) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("scene.spv1"), b"SPV1").unwrap();
        fs::write(dir.join("scene.splat"), b"0").unwrap();
        fs::write(dir.join("scene.ply"), b"ply\n").unwrap();
        fs::write(dir.join("metadata.json"), metadata_json).unwrap();
    }

    #[test]
    fn test_sanitize_and_validate_folder_name() {
        assert_eq!(sanitize_filename_stem("CON.png"), "CON_asset");
        assert_eq!(sanitize_filename_stem("my photo (1).jpg"), "my_photo_1");
        assert_eq!(sanitize_filename_stem("..."), "scene");
        assert!(validate_autosave_folder_name("../evil").is_err());
        assert!(validate_autosave_folder_name("C:evil").is_err());
        assert!(validate_autosave_folder_name("a/b").is_err());
        assert!(validate_autosave_folder_name("photo-1234abcd").is_ok());
    }

    #[test]
    fn test_autosave_list_and_load_roundtrip() {
        let root = std::env::temp_dir().join(format!("splat_autosave_test_{}", Uuid::new_v4()));
        let saved_dir = root.join(build_autosave_folder_name("portrait.jpg"));
        write_fixture_scene(
            &saved_dir,
            r#"{
                "job_id": "portrait-1234",
                "mode": "layered",
                "source_filename": "portrait.jpg",
                "saved_at": "2025-05-01T12:00:00Z",
                "files": ["scene.spv1", "scene.splat", "scene.ply", "metadata.json"],
                "scene": {
                    "mode": "layered",
                    "splats": 1,
                    "predicted": 1,
                    "width": 64,
                    "height": 64,
                    "focal": 64.0,
                    "depth": 2.0,
                    "ewa_filter": 0.1,
                    "antialiased": false,
                    "is_lifted": true
                },
                "workflow": { "seconds": { "segment": 1.2 } }
            }"#,
        );

        let listed = list_autosaves(&root);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "portrait.jpg");
        assert_eq!(listed[0].mode, "layered");
        assert!(listed[0].has_spv1 && listed[0].has_splat && listed[0].has_ply);

        let loaded = load_autosave_folder(&saved_dir).unwrap();
        assert_eq!(loaded.name, "portrait.jpg");
        assert!(loaded.spv1_path.is_some());
        assert_eq!(loaded.ewa_filter, Some(0.1));
        assert_eq!(loaded.antialiased, Some(false));
        assert_eq!(loaded.is_lifted, Some(true));
        assert_eq!(loaded.focus_center, None);
        assert_eq!(loaded.orbit_distance, None);
        assert_eq!(loaded.max_tilt_deg, None);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_autosave_framing_metadata_and_legacy_defaults() {
        let root =
            std::env::temp_dir().join(format!("splat_autosave_meta_test_{}", Uuid::new_v4()));
        let saved_dir = root.join(build_autosave_folder_name("street.jpg"));
        write_fixture_scene(
            &saved_dir,
            r#"{
                "mode": "full",
                "source_filename": "street.jpg",
                "saved_at": "2025-05-01T12:00:00Z",
                "scene": {
                    "width": 64,
                    "height": 64,
                    "focal": 64.0,
                    "depth": 2.0,
                    "focus_center": [0.2, -0.1, 3.5],
                    "orbit_distance": 5.25,
                    "max_tilt_deg": 14.5,
                    "ewa_filter": 0.2,
                    "antialiased": true,
                    "is_lifted": false
                }
            }"#,
        );

        let loaded = load_autosave_folder(&saved_dir).unwrap();
        assert_eq!(loaded.focus_center, Some([0.2, -0.1, 3.5]));
        assert_eq!(loaded.orbit_distance, Some(5.25));
        assert_eq!(loaded.max_tilt_deg, Some(14.5));
        assert_eq!(loaded.ewa_filter, Some(0.2));
        assert_eq!(loaded.antialiased, Some(true));
        assert_eq!(loaded.is_lifted, Some(false));

        // Older metadata.json without framing/AA keys still deserializes cleanly.
        let legacy_json = r#"{"source_filename":"old.jpg","scene":{"width":32,"height":32,"focal":40.0,"depth":2.0}}"#;
        fs::write(saved_dir.join("metadata.json"), legacy_json).unwrap();
        let legacy_loaded = load_autosave_folder(&saved_dir).unwrap();
        assert_eq!(legacy_loaded.focus_center, None);
        assert_eq!(legacy_loaded.orbit_distance, None);
        assert_eq!(legacy_loaded.max_tilt_deg, None);
        assert_eq!(legacy_loaded.ewa_filter, None);
        assert_eq!(legacy_loaded.antialiased, None);
        assert_eq!(legacy_loaded.is_lifted, None);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_standalone_hybrid_dir_discovered_and_loaded() {
        let root = std::env::temp_dir().join(format!("splat_standalone_hybrid_{}", Uuid::new_v4()));
        let hybrid_dir = root.join("my_hybrid_scene");
        fs::create_dir_all(&hybrid_dir).unwrap();
        fs::write(
            hybrid_dir.join("scene.json"),
            r#"{"schema_version":1,"objects":[],"instances":[]}"#,
        )
        .unwrap();

        let listed = list_autosaves(&root);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].folder, "my_hybrid_scene");
        assert!(listed[0].has_hybrid);
        assert!(!listed[0].has_spv1 && !listed[0].has_splat && !listed[0].has_ply);

        let loaded = load_autosave_folder(&hybrid_dir).unwrap();
        assert_eq!(
            loaded.hybrid_scene_json,
            Some(hybrid_dir.join("scene.json"))
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_format_unix_iso8601_utc_epochs_and_leap_day() {
        assert_eq!(format_unix_iso8601_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(
            format_unix_iso8601_utc(1_735_689_600),
            "2025-01-01T00:00:00Z"
        );
        assert_eq!(
            format_unix_iso8601_utc(1_709_164_800),
            "2024-02-29T00:00:00Z"
        );
        assert_eq!(
            format_unix_iso8601_utc(1_709_251_199),
            "2024-02-29T23:59:59Z"
        );
    }

    #[test]
    fn test_list_autosaves_sorts_iso8601_z_and_python_offset_chronologically() {
        let root = std::env::temp_dir().join(format!("splat_autosave_sort_{}", Uuid::new_v4()));
        let entries = [
            ("older_z", "2025-01-01T12:00:00Z"),
            ("newer_py_same_sec", "2025-01-01T12:00:00.500000+00:00"),
            ("newest_z", "2025-01-01T12:00:01Z"),
            ("oldest_py", "2024-12-31T23:59:59.999999+00:00"),
        ];
        for (folder, saved_at) in entries {
            let dir = root.join(folder);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("scene.splat"), b"0").unwrap();
            fs::write(
                dir.join("metadata.json"),
                format!(r#"{{"source_filename":"{folder}.jpg","saved_at":"{saved_at}"}}"#),
            )
            .unwrap();
        }
        let listed = list_autosaves(&root);
        let folders: Vec<&str> = listed.iter().map(|s| s.folder.as_str()).collect();
        assert_eq!(
            folders,
            vec!["newest_z", "newer_py_same_sec", "older_z", "oldest_py"]
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_resolve_autosave_dir_from_values() {
        let default = Path::new("/tmp/default_autosaves");
        assert_eq!(
            resolve_autosave_dir_from(default, None),
            Some(default.to_path_buf())
        );
        assert_eq!(
            resolve_autosave_dir_from(default, Some("")),
            Some(default.to_path_buf())
        );
        assert_eq!(
            resolve_autosave_dir_from(default, Some("   ")),
            Some(default.to_path_buf())
        );
        assert_eq!(
            resolve_autosave_dir_from(default, Some(" /custom/dir ")),
            Some(PathBuf::from("/custom/dir"))
        );
        for disabled in ["off", "OFF", "none", "None", "false", "FALSE", "0", " 0 "] {
            assert_eq!(
                resolve_autosave_dir_from(default, Some(disabled)),
                None,
                "expected {disabled:?} to disable autosave"
            );
        }
    }

    #[test]
    fn test_default_camera_mode_load() {
        let root = std::env::temp_dir().join(format!("splat_autosave_cam_mode_{}", Uuid::new_v4()));
        let free_dir = root.join(build_autosave_folder_name("free.jpg"));
        write_fixture_scene(
            &free_dir,
            r#"{
                "mode": "full",
                "source_filename": "free.jpg",
                "saved_at": "2025-05-01T12:00:00Z",
                "scene": { "default_camera_mode": "free" }
            }"#,
        );
        let free_loaded = load_autosave_folder(&free_dir).unwrap();
        assert_eq!(free_loaded.default_camera_mode.as_deref(), Some("free"));

        let framed_dir = root.join(build_autosave_folder_name("framed.jpg"));
        write_fixture_scene(
            &framed_dir,
            r#"{
                "mode": "layered",
                "source_filename": "framed.jpg",
                "saved_at": "2025-05-01T12:00:00Z",
                "scene": { "default_camera_mode": "framed" }
            }"#,
        );
        let framed_loaded = load_autosave_folder(&framed_dir).unwrap();
        assert_eq!(framed_loaded.default_camera_mode.as_deref(), Some("framed"));

        let _ = fs::remove_dir_all(&root);
    }
}
