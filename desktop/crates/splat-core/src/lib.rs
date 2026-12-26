//! Core headless image, mask, defocus, config, autosave, and SPV1 primitives for Splat Studio.

pub mod autosave;
pub mod config;
pub mod defocus;
pub mod image_io;
#[cfg(target_os = "macos")]
mod macos_image;
pub mod mask;
pub mod math;
pub mod ply_import;
pub mod spv1;

pub use autosave::{
    build_autosave_folder_name, format_unix_iso8601_utc, list_autosaves, load_autosave_folder,
    resolve_autosave_dir, sanitize_filename_stem, saved_at_sort_key, validate_autosave_folder_name,
    AutosaveSummary, LoadedAutosave,
};
pub use config::{AccentPreset, ConfigError, ThemeMode, UserConfig, DEFAULT_PYTHON_BRIDGE_URL};
pub use defocus::{
    apply_background_defocus, compute_defocus_sigma, compute_defocused_background,
    render_focus_png_bytes, DefocusSettings,
};
pub use image_io::{
    read_image, read_image_bytes, validate_image_header, CoreError, GrayImage, RgbImage,
};
pub use mask::{
    compute_coverage, gaussian_blur_sigma_f32, is_no_subject, postprocess_mask, MaskF32,
    MaskSettings, MAX_EDGE_FEATHER,
};
pub use ply_import::{import_ply_bytes_to_spv1, import_scene_file};
pub use spv1::{
    center_depth_metric, convert_splat_bytes_to_spv1, decode_smallest_three_quat,
    encode_smallest_three_quat, import_splat_bytes_to_spv1, merge_spv1_layers, parse_spv1_bytes,
    serialize_spv1_bytes, write_spv1_atomic, Spv1Scene, DEFAULT_SPV1_LIMIT, MAX_COMPOSED_SPLATS,
    SPV1_FLAG_ANTIALIASED, SPV1_FLAG_METRIC, SPV1_HEADER_BYTES, SPV1_MAGIC, SPV1_TEX_WIDTH,
    SPV1_VERSION,
};

/// Returns the crate version string for smoke-checking workspace linkage.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::crate_version;

    #[test]
    fn workspace_smoke() {
        assert!(!crate_version().is_empty());
    }
}
