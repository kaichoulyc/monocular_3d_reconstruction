//! Disk-compatible autosave library matching `splat_studio/autosave.py`.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::image_io::{CoreError, GrayImage};
use crate::lifting::Gaussians3D;
use crate::pack::PackedScene;
use crate::ply::export_metric_ply;
use crate::spv1::{write_spv1_atomic, Spv1Scene};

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
}

/// Inputs for persisting a completed generation to the local autosave root.
pub struct AutosaveWriteRequest<'a> {
    pub autosave_root: &'a Path,
    pub mode: &'a str,
    pub source_filename: &'a str,
    pub source_path: Option<&'a Path>,
    pub mask: Option<&'a GrayImage>,
    pub packed: &'a PackedScene,
    pub spv1: &'a Spv1Scene,
    pub merged: &'a Gaussians3D,
    pub stage_timings: &'a [(String, f32)],
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct AutosaveMetadata {
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    source_filename: Option<String>,
    #[serde(default)]
    saved_at: Option<String>,
    #[serde(default)]
    files: Vec<String>,
    #[serde(default)]
    scene: AutosaveSceneMeta,
    #[serde(default)]
    workflow: Option<AutosaveWorkflowMeta>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct AutosaveSceneMeta {
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    splats: Option<usize>,
    #[serde(default)]
    predicted: Option<usize>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    focal: Option<f32>,
    #[serde(default)]
    depth: Option<f32>,
    #[serde(default)]
    sh_degree: Option<u8>,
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
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct AutosaveWorkflowMeta {
    #[serde(default)]
    seconds: std::collections::BTreeMap<String, f32>,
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

fn safe_source_ext(filename: &str, src: &Path) -> String {
    let ext = Path::new(basename(filename))
        .extension()
        .or_else(|| src.extension())
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "jpg" | "jpeg" | "png" | "webp" => format!(".{ext}"),
        _ => ".img".to_string(),
    }
}

fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<(), CoreError> {
    let tmp = path.with_extension("tmp");
    let res = (|| -> Result<(), std::io::Error> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(CoreError::Io(e));
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(CoreError::Io(e));
    }
    Ok(())
}

fn now_unix_string() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs:012}")
}

/// Persist a completed generation into `<autosave_root>/<stem>-<8hex>/`.
pub fn autosave_scene(req: &AutosaveWriteRequest<'_>) -> Result<PathBuf, CoreError> {
    fs::create_dir_all(req.autosave_root)?;
    let folder = build_autosave_folder_name(req.source_filename);
    let dest = req.autosave_root.join(&folder);
    fs::create_dir_all(&dest)?;

    let mut files = Vec::new();
    if let Some(src) = req.source_path {
        if src.is_file() {
            let ext = safe_source_ext(req.source_filename, src);
            let name = format!("source{ext}");
            fs::copy(src, dest.join(&name))?;
            files.push(name);
        }
    }

    if let Some(mask) = req.mask {
        if mask.width > 0
            && mask.height > 0
            && mask.data.len() == (mask.width as usize) * (mask.height as usize)
        {
            let mask_path = dest.join("mask.png");
            let mut png_bytes = Vec::new();
            let enc = image::codecs::png::PngEncoder::new(std::io::Cursor::new(&mut png_bytes));
            use image::ImageEncoder;
            enc.write_image(
                &mask.data,
                mask.width,
                mask.height,
                image::ExtendedColorType::L8,
            )
            .map_err(|e| CoreError::InvalidInput(format!("mask PNG encode failed: {e}")))?;
            write_atomic_bytes(&mask_path, &png_bytes)?;
            files.push("mask.png".to_string());
        }
    }

    if !req.packed.splat_bytes.is_empty() {
        write_atomic_bytes(&dest.join("scene.splat"), &req.packed.splat_bytes)?;
        files.push("scene.splat".to_string());
    }
    if req.spv1.count > 0 {
        write_spv1_atomic(req.spv1, &dest.join("scene.spv1"))?;
        files.push("scene.spv1".to_string());
    }
    if !req.merged.is_empty() {
        export_metric_ply(
            req.merged,
            req.packed.focal,
            req.packed.width,
            req.packed.height,
            &dest.join("scene.ply"),
        )?;
        files.push("scene.ply".to_string());
    }

    files.push("metadata.json".to_string());
    let mut seconds = std::collections::BTreeMap::new();
    for (k, v) in req.stage_timings {
        seconds.insert(k.clone(), *v);
    }
    let meta = AutosaveMetadata {
        job_id: Some(folder.clone()),
        mode: Some(req.mode.to_string()),
        source_filename: Some(req.source_filename.to_string()),
        saved_at: Some(now_unix_string()),
        files,
        scene: AutosaveSceneMeta {
            mode: Some(req.mode.to_string()),
            splats: Some(req.spv1.count.max(req.packed.splat_count)),
            predicted: Some(req.merged.len()),
            width: Some(req.packed.width),
            height: Some(req.packed.height),
            focal: Some(req.packed.focal),
            depth: Some(req.spv1.center_depth),
            sh_degree: Some(req.spv1.sh_degree),
            focus_center: req.spv1.focus_center,
            orbit_distance: req.spv1.orbit_distance,
            max_tilt_deg: req.spv1.max_tilt_deg,
            ewa_filter: Some(req.spv1.ewa_filter),
            antialiased: Some(req.spv1.antialiased),
            is_lifted: Some(req.spv1.is_lifted),
        },
        workflow: Some(AutosaveWorkflowMeta { seconds }),
    };
    let json = serde_json::to_vec_pretty(&meta)
        .map_err(|e| CoreError::InvalidInput(format!("autosave metadata encode failed: {e}")))?;
    write_atomic_bytes(&dest.join("metadata.json"), &json)?;
    Ok(dest)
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
            .map(|d| format!("{:012}", d.as_secs()))
            .unwrap_or_else(|| "0".to_string())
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
        b.saved_at
            .cmp(&a.saved_at)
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
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lifting::Gaussians3D;
    use crate::pack::pack_scene;
    use crate::spv1::{pack_gaussians_to_spv1, DEFAULT_SPV1_LIMIT};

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
    fn test_autosave_write_list_load_roundtrip() {
        let root = std::env::temp_dir().join(format!("splat_autosave_test_{}", Uuid::new_v4()));
        let g = Gaussians3D {
            means: vec![[0.0, 0.0, 2.0]],
            scales: vec![[0.05, 0.05, 0.01]],
            quats: vec![[1.0, 0.0, 0.0, 0.0]],
            colors_lin: vec![[0.5, 0.5, 0.5]],
            opacities: vec![0.9],
        };
        let packed = pack_scene(&g, 100, (0.5, 0.5), (64, 64, 64.0));
        let spv1 = pack_gaussians_to_spv1(&g, 64, 64, 64.0, DEFAULT_SPV1_LIMIT).unwrap();
        let saved_dir = autosave_scene(&AutosaveWriteRequest {
            autosave_root: &root,
            mode: "layered",
            source_filename: "portrait.jpg",
            source_path: None,
            mask: None,
            packed: &packed,
            spv1: &spv1,
            merged: &g,
            stage_timings: &[("segment".to_string(), 1.2)],
        })
        .unwrap();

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
    fn test_autosave_framing_metadata_roundtrip_and_legacy_defaults() {
        let root =
            std::env::temp_dir().join(format!("splat_autosave_meta_test_{}", Uuid::new_v4()));
        let g = Gaussians3D {
            means: vec![[0.0, 0.0, 2.0]],
            scales: vec![[0.05, 0.05, 0.01]],
            quats: vec![[1.0, 0.0, 0.0, 0.0]],
            colors_lin: vec![[0.5, 0.5, 0.5]],
            opacities: vec![0.9],
        };
        let packed = pack_scene(&g, 100, (0.5, 0.5), (64, 64, 64.0));
        let mut spv1 = pack_gaussians_to_spv1(&g, 64, 64, 64.0, DEFAULT_SPV1_LIMIT).unwrap();
        spv1.focus_center = Some([0.2, -0.1, 3.5]);
        spv1.orbit_distance = Some(5.25);
        spv1.max_tilt_deg = Some(14.5);
        spv1.ewa_filter = 0.2;
        spv1.antialiased = true;
        spv1.is_lifted = false;

        let saved_dir = autosave_scene(&AutosaveWriteRequest {
            autosave_root: &root,
            mode: "full",
            source_filename: "street.jpg",
            source_path: None,
            mask: None,
            packed: &packed,
            spv1: &spv1,
            merged: &g,
            stage_timings: &[],
        })
        .unwrap();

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
}
