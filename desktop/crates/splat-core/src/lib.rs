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
pub mod point_cloud;
pub mod splat_morph;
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
pub use point_cloud::{
    compute_edge_weight_from_depth_rgb, lookup_cached_mgp1, normalize_point_cloud,
    pair_point_clouds, parse_mgp1_bytes, point_cloud_cache_hash, serialize_mgp1_bytes,
    write_mgp1_atomic, GpuPointVertex, MorphTarget, PairedPointClouds, PairingStrategy,
    PointCloudData, PointCloudPoint, CANONICAL_STAGE_DEPTH_M, MGP1_HEADER_BYTES, MGP1_MAGIC,
    MGP1_POINT_STRIDE, MGP1_VERSION,
};
pub use splat_morph::{
    normalize_spv1_for_morph, pair_spv1_scene_ref, pair_spv1_scenes, NormalizedSpv1,
    PairedSplatScenes, SplatMorphTarget, DEFAULT_SPLAT_MORPH_BUDGET, MAX_SPLAT_MORPH_BUDGET,
    MIN_SPLAT_MORPH_BUDGET,
};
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
