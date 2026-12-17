//! Core headless image, mask, depth, lifting, and export primitives for Splat Studio.

pub mod bg_align;
pub mod image_io;
pub mod mask;
pub mod moge_post;

pub use bg_align::{align_moge_background, extrapolate_border_inv_depth};
pub use image_io::{read_image, read_image_bytes, CoreError, GrayImage, RgbImage};
pub use mask::{
    compute_coverage, compute_tilt_border_pad, dilate_inpaint_mask, is_no_subject,
    pad_for_outpaint, pad_to_multiple_8_gray, pad_to_multiple_8_rgb, postprocess_mask, unpad_gray,
    unpad_rgb, MaskF32, MaskSettings,
};
pub use moge_post::{
    moge_postprocess, moge_preprocess, MogeInput, NormalMap, PointMap, MOGE_DEFAULT_TOKENS,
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
