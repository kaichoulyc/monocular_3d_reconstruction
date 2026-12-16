# 3D Scene Zoom & Pan Design

- **Date**: 2026-12-16
- **Status**: Approved

## Intent
Allow users to zoom both in and out (`0.5x` to `4.0x`, default `1.0x`) on any part of the reconstructed 3D Gaussian Splatting scene while preserving the existing left-drag 3D depth parallax.

## Approach Chosen
**Zoom toward cursor + pan**:
- Scrolling the mouse wheel zooms smoothly toward the point under the cursor so the detail being inspected stays in place.
- Panning uses right-drag, middle-drag, or `Shift`+left-drag (plus two-finger pinch-zoom and pan on touchscreens).
- Left-drag continues to tilt the 3D view for depth parallax.
- On-screen `-`, `100%`, and `+` buttons in the preview footer provide explicit zoom controls and a live zoom readout (clicking `100%` resets zoom and pan).

### Alternatives Not Chosen
- **Double-click to recenter only**: simpler on one-button trackpads, but less fluid than continuous zoom-to-cursor and panning.
- **Full 3D camera dolly + pan**: stronger 3D parallax, but moving the camera far off-axis in a single-photo reconstruction exposes occluded gaps and stretched background splats.

## Behavior & Constraints
- **Zoom limits**: `0.5x` (50%) to `4.0x` (400%); default/reset is `1.0x` (100%).
- **Pan clamping**: Each axis is clamped to `±max(0, (zoom - 1) * 0.5)` normalized frame units so corners are reachable when zoomed in and the view smoothly recenters when zooming out to `<= 1.0x`.
- **Non-goals**: No changes to the ML-SHARP model, `.splat` binary format, or FastAPI backend.
