//! Core headless image, mask, depth, lifting, and export primitives for Splat Studio.

pub mod autosave;
pub mod bg_align;
pub mod defocus;
pub mod image_io;
pub mod lifting;
#[cfg(target_os = "macos")]
mod macos_image;
pub mod mask;
pub mod moge_post;
pub mod pack;
pub mod ply;
pub mod ply_import;
pub mod point_cloud;
pub mod spv1;

pub use autosave::{
    autosave_scene, build_autosave_folder_name, format_unix_iso8601_utc, list_autosaves,
    load_autosave_folder, resolve_autosave_dir, sanitize_filename_stem, saved_at_sort_key,
    validate_autosave_folder_name, AutosaveSummary, AutosaveWriteRequest, LoadedAutosave,
};
pub use bg_align::{align_moge_background, extrapolate_border_inv_depth};
pub use defocus::{
    apply_background_defocus, compute_defocus_sigma, compute_defocused_background,
    render_focus_png_bytes, DefocusSettings,
};
pub use image_io::{
    read_image, read_image_bytes, validate_image_header, CoreError, GrayImage, RgbImage,
};
pub use lifting::{
    clean_foreground_edge_depth, decontaminate_edge_colors, lift_gaussians, Gaussians3D, LiftConfig,
};
pub use mask::{
    compute_coverage, compute_tilt_border_pad, dilate_inpaint_mask, dilate_mask_ellipse,
    erode_mask_ellipse, gaussian_blur_sigma_f32, is_no_subject, pad_for_outpaint,
    pad_to_multiple_8_gray, pad_to_multiple_8_rgb, postprocess_mask, unpad_gray, unpad_rgb,
    MaskF32, MaskSettings, MAX_EDGE_FEATHER,
};
pub use moge_post::{
    moge_postprocess, moge_preprocess, MogeInput, NormalMap, PointMap, MOGE_DEFAULT_TOKENS,
};
pub use pack::{
    center_depth, fg_far_bounds, merge_gaussians, pack_budgeted_scene, pack_scene,
    push_in_hole_bg_behind_fg, resolve_fg_budget, PackedScene, FG_BUDGET_FRACTION,
};
pub use ply::export_metric_ply;
pub use ply_import::{import_ply_bytes_to_spv1, import_scene_file};
pub use point_cloud::{
    compute_edge_weight_from_depth_rgb, lookup_cached_mgp1, normalize_point_cloud,
    pair_point_clouds, parse_mgp1_bytes, point_cloud_cache_hash, serialize_mgp1_bytes,
    write_mgp1_atomic, GpuPointVertex, MorphTarget, PairedPointClouds, PairingStrategy,
    PointCloudData, PointCloudPoint, CANONICAL_STAGE_DEPTH_M, MGP1_HEADER_BYTES, MGP1_MAGIC,
    MGP1_POINT_STRIDE, MGP1_VERSION,
};
pub use spv1::{
    center_depth_metric, convert_packed_splat_to_spv1, convert_splat_bytes_to_spv1,
    decode_smallest_three_quat, encode_smallest_three_quat, pack_gaussians_to_spv1,
    parse_spv1_bytes, serialize_spv1_bytes, write_spv1_atomic, Spv1Scene, DEFAULT_SPV1_LIMIT,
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
