# Subject 360° (`360°` / `mode="subject360"`)

Verified against: `b06eb85`

## Purpose

**Subject 360°** (`mode="subject360"`) reconstructs a full 360° volumetric 3D Gaussian subject from a single photograph while keeping the original photo's background context visible from the front. Users can orbit freely around the subject, fade the background out smoothly past ~90°, toggle between `Scene` and `Subject only` layers, export `.ply` files for either layer, and render a seamless 6-second 360° turntable H.264 MP4.

## End-to-End Pipeline & Data Flow

1. **Phase 1 — Matting (`POST /api/jobs?mode=subject360`):** Shares BiRefNet segmentation and pauses at `awaiting_mask` with the same Mask Editor as Subject Focus.
2. **Engine Selection (`#mask-360-engine`):** In the Mask Preview bar, users pick one of three engines:
   - **`LHM++ (Human)` (`lhmpp`, default when available):** Public, ungated pure-PyTorch human reconstruction with photo-distilled front fidelity.
   - **`Body (MHR)` (`body`):** Meta's gated `facebook/sam-3d-body-dinov3` full-body mesh + 100% native MoGe-3 front preservation.
   - **`General (Objects)` (`objects`):** Meta's gated `facebook/sam-3d-objects` 4-checkpoint 3DGS inference for general objects, animals, or props.
   - When `engine` is omitted in `POST /api/jobs/{id}/reconstruct`, `server.py` defaults with priority `lhmpp -> body -> objects`.
3. **Phase 2 — Shared 360° Orchestration (`splat_studio/layered/subject360.py`):**
   - Skips outer border outpainting (`pad=0`), keeping **LaMa** strictly for behind-subject hole inpainting when `inpaint_bg=True`.
   - Runs **MoGe-3** metric geometry on the foreground (and inpainted background when enabled).
   - Dispatches the selected 360° engine and fuses the completed subject into the MoGe-3 metric frame.
   - Pushes in-hole background splats behind the 360° subject (with an empty-background guard).
   - Retains unbudgeted `.pt` tensors (recording `retained_subject_splats`) so sequential `?layer=all` and `?layer=subject` `.ply` exports work without re-running inference.
   - Packs `.splat` and `SPV1` contiguously as `[subject_slice, bg_slice]` and returns `orbit_mode="360"`, `focus_center`, `subject_splats`, and `engine`.

## How Each Engine Works

### 1. LHM++ (Human) — `lhmpp*.py`

Pure-PyTorch port of `aigc3d/LHM-plusplus` (`Damo_XR_Lab/LHMPP-700M-PixelShuffle` from ModelScope + selective `3DAIGC/LHMPP-Prior` files from Hugging Face, including `multiHMR_896_L.pt` and `SMPLX_NEUTRAL.npz`) with zero compiled CUDA/MSVC extensions.

- **Pose Estimation (`lhmpp_pose.py`):** Pure-PyTorch **Multi-HMR-896-L** predicts 53 SMPL-X joints (`body=0:21`, `lhand=21:36`, `rhand=36:51`, `jaw=51`, `leye/reye=0`), falling back cleanly to a neutral A-pose when detection fails.
- **Reconstruction (`lhmpp_sonata.py`, `lhmpp_skinning.py`, `lhmpp_models.py`, `lhmpp.py`):** Runs Sonata Point Transformer V3 (Z-order/Hilbert serialization, SDPA `SerializedAttention`, `SonataCPE` wrapping `sam3d_sparse.SparseSubmanifoldConv3d`), FITE diffused voxel SMPL-X LBS skinning, and `LHMPPNet` (raw `[0, 1]` DINOv2 reference features, omitting `neural_renderer`) to output ~160K posed 3D Gaussians.
- **Alignment & Photo Distillation (`lhmpp_fuse.py`, `lhmpp_distill.py`):**
  - Filters low-opacity dust (`opacity < 0.02`), converts sRGB → linear RGB, aligns to the MoGe-3 silhouette/bbox via bounded 9-DoF `align_gaussians_to_silhouette`, and intentionally **skips** `warp_gaussians_to_moge` to preserve LHM++'s natural 3D face/nose/chin profile.
  - Trims Gaussians projecting below the image bottom (`v > height + 2.0`) when the mask touches the bottom rows (`alpha[-5:, :] >= 0.5`).
  - On CUDA, runs `distill_lhmpp_multiview`: energy-preserving `2×2` front subdivision with soft opacity (`1 - (1 - α)^0.55`), 1-pass sparse transmittance assembly `W_v` (interior-only `(alpha >= 0.90) & (trans <= 0.15)` mask on photo rows to avoid dark silhouette rim ghosts), and Jacobi-preconditioned Conjugate Gradient (`35` iters, `lam=0.25`) solving global colors against the `0°` photo (`wt=3.0`), an auto-framed closeup crop (`wt=5.0`), and untouched orbit views `(-135°, -90°, -55°, 55°, 90°, 135°, 180°)` (`wt=1.0`).
  - On CPU, skips distillation and returns the aligned raw LHM++ Gaussians.

### 2. Body (MHR) — `sam3d_body*.py`, `person360_fuse.py`

Pure-PyTorch port of Meta's gated `facebook/sam-3d-body-dinov3` (`model_config.yaml`, `model.ckpt`, TorchScript `assets/mhr_model.pt` outputting `18,439` vertices, `36,874` faces, 70 MHR keypoints, and 127 joints) using `timm`'s `vit_huge_plus_patch16_dinov3_qkvb` and custom Euler/quaternion math (`sam3d_body_math.py`, zero `roma`/`detectron2`).

- **Alignment & Sculpting (`person360_fuse.py`):** Aligns MHR to MoGe-3 via bounded 7-DoF Powell similarity optimization (`align_mhr_to_moge`), expands the front silhouette with interior-pinned TPS XY deformation (`_expand_silhouette_xy`), and solves a sparse SPD screened Laplacian (`0.45 * L + diags(w_anc + 1e-4)` via `scipy.sparse.linalg.spsolve`) so front anatomy matches MoGe-3 depth smoothly while back vertices retain volumetric body depth.
- **100% Native Front Preservation:** Filters telephoto MoGe-3 Z-jump silhouette streaks with a per-row Z-envelope (`_gate_moge_outliers`) and keeps **native-resolution MoGe-3 Gaussians untouched** for the front (`~65%` of the splat budget).
- **Anatomical Keypoint Back Texturing (`color_back_mesh_anatomical`):** Generates stratified barycentric side/back MHR Gaussians in `< 0.5 s` using MHR-70 keypoints — sampling crown hair above the forehead (no face mirroring), blending cheek/ear tones along side rims, interpolating 20 vertical torso outer-flank bands (avoiding chest badges/medals/lapels), and matching limb colors via 2D `(X, Y)` projection.

### 3. General (Objects) — `sam3d*.py`, `subject360_adapt.py`, `subject360_fuse.py`

Pure-PyTorch port of Meta's gated `facebook/sam-3d-objects` 4-checkpoint 3DGS inference (`ss_generator`, `ss_decoder`, `slat_generator`, `slat_decoder_gs`/`slat_decoder_gs_4`) reusing `NeighborCache` (`sam3d_sparse.py`) with sequential `bf16`/`fp16` stage unloading (zero `spconv`/`pytorch3d`/`kaolin`/`nvdiffrast`/`flash-attn`).

- Aligns to the foreground silhouette and MoGe-3 depth via bounded 9-DoF Chamfer/depth optimization (`scale ∈ [1/1.8, 1.8]`, axis anisotropy `<= 1.25`, `rot <= 25°`, optional `occluder_mask` support for multi-object extraction).
- Warps contour dimensions via bidirectional TPS and low-frequency ray-aligned MoGe depth anchoring (`warp_gaussians_to_moge`).
- Subdivides front-visible Gaussians on local tangent planes and projects crisp photo RGB through a watertight front Z-buffer (`densify_and_retexture_front_gaussians`), then subsamples by importance (`subsample_gaussians_by_importance`).

## Key Invariants & Edge Cases

- Contiguous `[subject_slice, bg_slice]` ordering is preserved in both `.splat` and `SPV1` so the viewer's `Subject only` toggle and background auto-fade (`smoothstep` `1 -> 0` across `|yaw| ∈ [75°, 105°]`) slice without re-uploading buffers.
- `subject360_adapt.py` falls back cleanly to identity/safe transforms when `< 8` valid splats or pixels exist.
- `web/sort_worker.js` guards async sort replies with monotonic `sortEpoch` / `inFlightEpoch` and falls back permanently to synchronous `sortSync()` if `worker.onerror` fires.

## Controls, API & Environment Variables

- **UI:** `360°` mode toggle, `#mask-360-engine` (`LHM++ (Human) | Body (MHR) | General (Objects)`), `Scene` / `Subject only` layer toggle in the 3D viewer footer, `-subject.ply` download label when `Subject only` is active, 6-second turntable MP4 export.
- **API:** `GET /api/status` reports `lhmpp_available`, `sam3d_body_available`, `sam3d_available` (and detail strings); `POST /api/jobs/{id}/reconstruct` accepts `engine=lhmpp|body|objects`; `POST`/`GET /api/jobs/{id}/scene.ply?layer=all|subject`.
- **Env vars:** `SPLAT_LHMPP_DIR` (defaults to `%LOCALAPPDATA%\splat-studio\lhmpp\`), `SPLAT_SAM3D_BODY_DIR`, `SPLAT_SAM3D_DIR`, `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`.

## Fallbacks & Failure Modes

- Missing Hugging Face credentials for gated `facebook/sam-3d-body-dinov3` or `facebook/sam-3d-objects` never prevent server startup, `Subject Focus`, `Full Scene`, or `LHM++ (Human)`; they surface lazily in `GET /api/status` and raise `Sam3DAuthError` only if that gated engine is invoked.
- **Licensing note:** While LHM++ weights/code are Apache-2.0, its selective `3DAIGC/LHMPP-Prior` downloads include `Multi-HMR` (NAVER Non-Commercial Research License) and `SMPL-X` (Max Planck Non-Commercial Scientific Research License).
