# Phase 5: Mask Editor, Bridge-First Focus/SAM 3, Autosave, Python Bridge & UI State Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task.

**Goal:** Deliver full Phase 5 parity across `splat-bridge`, Mask Editor/Defocus/SAM 3, local & server Autosaves, bridge-first Focus mode, UI state hygiene, shortcuts, telemetry, docs sync, and Windows installer size verification.

**Branch:** `fix_rust_windows_scene` (Phase 5 base HEAD: `eb97cd4`).
**Spec:** `docs/superpowers/specs/2026-12-26-desktop-rust-full-parity-design.md` (Phase 5 section + Decisions vs. Designer Calls).

## Global Constraints
- Pure native Rust (`eframe`/`egui` + `egui-wgpu`, `ort`, `gltf`, `reqwest`, Windows Media Foundation, macOS AVFoundation) — zero new third-party crates that bloat the Windows installer (`< 35 MB` target; use zero-dep UTC calendar math for ISO-8601).
- Preserve all `#[cfg(target_os = "macos")]` and `#[cfg(target_os = "windows")]` guards untouched.
- Shell is Windows PowerShell 5.1 (no `&&`/`||`, use `;` and check `$LASTEXITCODE`).
- Intermediate task commits may use `DOCS_SYNC_SKIP=1` when Task 5 syncs `docs/kb/features/desktop-app.md`, `docs/kb/run-history.md`, `docs/kb/decisions.md` (and `README.md` if user-facing behavior changed).
- Workspace quality gates:
  - `cargo fmt --manifest-path desktop/Cargo.toml --all --check`
  - `cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings`
  - `cargo test --workspace --manifest-path desktop/Cargo.toml` (if parallel `camera_and_offscreen` hits transient Windows DX12 `0xc0000005`, verify with `--test camera_and_offscreen -- --test-threads=1`).
- Never spawn subagents inside `sdd-implementer`. Keep `progress.md` rulings and deferred minors exhaustive.

## Review Focus
1. `autosave:` `scene_ref` validation: `validate_scene_ref("autosave:street-1234abcd")` succeeds; `autosave:../evil`, `autosave:a:b`, `autosave:a/b`, `autosave:`, and bare `foo:bar` are rejected. (Task 1)
2. Mask Editor click/SAM edge cases: single primary click in Brush mode pushes 1 undo step and dabs; right-click in SAM mode adds Trim pin (`label=0`); clicking an existing pin removes it; `apply_sam_preview` and `reset()` clear pins/instances and recompute `show_no_subject_banner`; single-pass Defocus preview avoids double-composite halos. (Task 2)
3. Autosave ISO-8601 & opt-out: Rust `saved_at` (`YYYY-MM-DDTHH:MM:SSZ`) sorts chronologically alongside Python ISO-8601 (`+00:00`); `autosave_enabled = false` skips disk write; `SPLAT_AUTOSAVE_DIR=off` returns `None`. (Task 3)
4. Mid-session bridge failure in Focus mode: after `BridgeLayeredSegmentFinished` enters `StageView::MaskEditor`, a failed `BridgeReconstructLayered` / `BridgeRefineBiRefNet` / `BridgeSamPoints` keeps `StageView::MaskEditor` and `ViewTab::Mask` intact with painted mask preserved and shows `error_banner`. (Task 4)
5. State-reset leak hygiene & shortcut guards: `reset_scene_state()` clears `bridge_job_id`, `hybrid_ui.bridge_scene_ref`, `hybrid_ui.scene_json_path`, `sam_instances`, `selected_instance_ids`, and `mask_editor` across source switches/removals; imported `.ply`/`.splat` has `has_photo() == false` and blocks `ViewTab::Photo`; `Ctrl`/`Cmd`/`Alt` modifiers block single-key shortcuts (`1–4`, `[`, `]`, `R`, `C`, `W`, `F`, `M`, `S`, `H`), `Ctrl+Z` only undoes on `ViewTab::Mask`, and `Escape` clears SAM preview first. (Task 5)

---

## Tasks
1. **Task 1:** `splat-bridge` Protocol Overhaul & Complete Endpoint Coverage
2. **Task 2:** Mask Editor Single-Click Dab, Single-Pass Bilinear Defocus Preview & SAM 3 Parity
3. **Task 3:** Autosaves Parity (`splat-core` ISO-8601, `SPLAT_AUTOSAVE_DIR`, Focus Metadata, Server Autosaves & Auto-Import)
4. **Task 4:** Bridge-First Focus Mode, Full Scene Bridge Hardening & Cache Re-Download
5. **Task 5:** UI State Hygiene, Shortcuts, Drop Handling, Telemetry, Docs Sync & Packaging Verification
