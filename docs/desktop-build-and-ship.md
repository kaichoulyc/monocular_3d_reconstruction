# Splat Studio Desktop — Build, Model Hosting & Ship Guide

This guide covers everything needed to build **Splat Studio Desktop** (`splat-studio.exe` on Windows x64 and `Splat Studio.app` on macOS Apple Silicon `arm64`), export and host the ONNX models on Hugging Face, package the platform installers (`.exe` / `.dmg`), and ship them to end users.

---

## 1. Build Machine Prerequisites

### 1.1 Windows 10/11 x86-64

End users need **no** prerequisites beyond Windows 10 (1903+) or Windows 11 x86-64. On your **build/release machine**, install:

1. **Rust toolchain (`x86_64-pc-windows-msvc`):**
   ```powershell
   winget install -e --id Rustlang.Rustup
   ```
2. **Visual Studio 2022 Build Tools** (MSVC linker `link.exe` + Windows SDK for native crates and Media Foundation):
   ```powershell
   winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
   ```
3. **NSIS 3.x** (`makensis.exe` for building the single-file `.exe` installer):
   ```powershell
   winget install -e --id NSIS.NSIS
   ```
4. **`uv`** *(only required if re-exporting ONNX models from PyTorch or running Python checks)*:
   ```powershell
   winget install -e --id astral-sh.uv
   ```

Verify the toolchain in a fresh PowerShell terminal:

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;C:\Program Files (x86)\NSIS;$env:PATH"
rustc --version
cargo --version
makensis /VERSION
```

### 1.2 macOS Apple Silicon (`aarch64-apple-darwin`, M1–M4)

End users need **no** prerequisites beyond **macOS 13.0 (Ventura) or newer** on an Apple Silicon Mac (M1, M2, M3, or M4) — no Python, Node.js, Homebrew, `ffmpeg`, Rosetta 2, or Xcode Command Line Tools are required at runtime. On your **build/release machine**, install:

1. **Xcode Command Line Tools** (provides Apple Clang, Objective-C ARC compiler, Apple system frameworks `CoreML`/`AVFoundation`/`CoreMedia`/`CoreVideo`/`Foundation`, and packaging tools `hdiutil`, `codesign`, `plutil`, `lipo`, `install_name_tool`):
   ```bash
   xcode-select --install
   ```
2. **Rust toolchain (`aarch64-apple-darwin`):**
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   rustup target add aarch64-apple-darwin
   ```
3. **`uv`** *(only required if re-exporting ONNX models or running Python checks)*:
   ```bash
   brew install uv
   ```

Verify the toolchain in a fresh Terminal (`zsh` / `bash`):

```bash
rustc --version
cargo --version
rustup target list --installed
xcode-select -p
hdiutil info >/dev/null && echo "hdiutil OK"
```

---

## 2. Export & Verify ONNX Models (One-Time or When Models Change)

If `models/onnx/` does not exist yet (or after updating model weights), export **BiRefNet**, **LaMa**, and **MoGe-2** from PyTorch and verify DirectML/CPU parity against `splat_studio`:

```powershell
uv run --no-sync --with onnx==1.18.0 --with onnxscript --with onnxruntime-directml `
  python -u -m tools.export_desktop_onnx `
  --out models/onnx `
  --verify `
  --emit-fixtures desktop/crates/splat-core/tests/fixtures `
  --manifest desktop/installer/manifest.json
```

This generates three FP32 opset-17 ONNX files inside `models/onnx/` (gitignored) and refreshes byte counts, SHA-256 checksums, and Hugging Face resolve URLs in `desktop/installer/manifest.json`:

| Model ID | Filename | Size (Bytes) | SHA-256 |
| --- | --- | ---: | --- |
| `birefnet` | `birefnet.onnx` | `939,128,418` | `e3cedc747390f952691d61bb12228336706592fee9eb6dd43251c4f9926c26ec` |
| `lama` | `lama.onnx` | `204,767,117` | `81e7c0e451b63582f21c7e8eb072479c8a9fa281051d240e8ca0edeb2535d8e9` |
| `moge2` | `moge2.onnx` | `1,324,268,895` | `6a9caee4053c596f9514f89ffc15cf9ddd53c28f774a17b867a7a4d525b3adbc` |

Total model payload: ~2.30 GiB (`2,468,164,430` bytes). To re-run parity checks without re-exporting, pass `--skip-export`.

---

## 3. Host Models on Hugging Face & Maintain `manifest.json`

The desktop app downloads ONNX weights anonymously over HTTPS from the public, non-gated Hugging Face repository [`Kaichoulyc/splat-studio-onnx`](https://huggingface.co/Kaichoulyc/splat-studio-onnx) (using direct `resolve/main/<filename>?download=true` URLs with HTTP `Range` `.part` resume and SHA-256 verification).

### Upstream Model Licenses & Attribution

The Hugging Face repository card (`README.md`) and `LICENSES/` folder preserve upstream licenses, citations, and dataset notices for all three models:

- **`birefnet.onnx`** ([`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet)) — **MIT License**
- **`lama.onnx`** ([`advimman/lama`](https://github.com/advimman/lama) / [`enesmsahin/simple-lama-inpainting`](https://github.com/enesmsahin/simple-lama-inpainting)) — **Apache License 2.0** (exported with DFT `MatMul` spectral decomposition)
- **`moge2.onnx`** ([`microsoft/moge-2-vitl-normal`](https://huggingface.co/microsoft/moge-2-vitl-normal)) — **CC BY-NC-SA 4.0** (non-commercial, share-alike) + upstream dataset & Waymo Open Dataset attribution notices

### Updating Model Weights

If you re-export any ONNX model:

1. Upload the updated `.onnx` file(s) to [`Kaichoulyc/splat-studio-onnx`](https://huggingface.co/Kaichoulyc/splat-studio-onnx) via `huggingface_hub`.
2. Re-run `python -m tools.export_desktop_onnx --skip-export --manifest desktop/installer/manifest.json` (or pass `--hf-repo <owner>/<repo>` to target a custom fork) so `desktop/installer/manifest.json` has the updated byte counts and SHA-256 digests.
3. Commit the updated `desktop/installer/manifest.json`.

> [!TIP]
> To test against an alternative mirror or local HTTP server without rebuilding the installer, set `"url"` or `"mirror_urls"` in `%LOCALAPPDATA%\SplatStudio\config.json` (Windows) or `~/Library/Application Support/SplatStudio/config.json` (macOS)—the downloader tries `"url"` first and falls back to `"mirror_urls"` in order.

---

## 4. Build, Run & Test Locally

### Quality Gates (Windows & macOS)

> [!NOTE]
> `desktop/Cargo.toml` is a virtual workspace manifest, so pass `--all` to `cargo fmt` (`--all --check`).

**Windows (PowerShell):**

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;C:\Program Files (x86)\NSIS;$env:PATH"

cargo fmt --manifest-path desktop/Cargo.toml --all --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
```

**macOS Apple Silicon (`zsh` / `bash`):**

```bash
cargo fmt --manifest-path desktop/Cargo.toml --all --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
```

Run the live DirectML (Windows) or CoreML (macOS) end-to-end test (requires `models/onnx/*.onnx` and `desktop/crates/splat-core/tests/fixtures/*.bin`):

```bash
cargo test -p splat-infer --manifest-path desktop/Cargo.toml -- --ignored --nocapture
```

### Run or Build the Release Binary

**Windows (PowerShell):**

```powershell
# Launch directly in release mode
cargo run --release --bin splat-studio --manifest-path desktop/Cargo.toml

# Or compile release artifacts only
cargo build --release -p splat-app --manifest-path desktop/Cargo.toml
```

Windows release outputs land in `desktop/target/release/`:
- `splat-studio.exe` (`WINDOWS_GUI` subsystem, statically links `onnxruntime.lib`)
- `DirectML.dll` (required next to `splat-studio.exe`; no `onnxruntime.dll` is needed)

**macOS Apple Silicon (`zsh` / `bash`):**

```bash
# Launch directly in release mode (minimum macOS 13.0)
MACOSX_DEPLOYMENT_TARGET=13.0 cargo run --release --bin splat-studio --manifest-path desktop/Cargo.toml

# Or compile release arm64 binary only
MACOSX_DEPLOYMENT_TARGET=13.0 cargo build --release --target aarch64-apple-darwin -p splat-app --manifest-path desktop/Cargo.toml
```

macOS release output lands at `desktop/target/aarch64-apple-darwin/release/splat-studio` (statically links ONNX Runtime with the CoreML EP).

---

## 5. Package Installers

### 5.1 Windows Single-File Installer (`.exe`)

Run `desktop/installer/build_installer.ps1`:

```powershell
# Build release binary + bundle tracked desktop/installer/manifest.json
powershell -ExecutionPolicy Bypass -File .\desktop\installer\build_installer.ps1
```

#### `build_installer.ps1` Parameters

| Flag | Default | Purpose |
| --- | --- | --- |
| `-SkipBuild` | Off | Skip `cargo build --release -p splat-app` and reuse existing `desktop/target/release/` artifacts |
| `-Version <semver>` | Workspace `version` in `desktop/Cargo.toml` | Override the installer output filename and Windows Uninstall `DisplayVersion` |
| `-ManifestPath <path>` | `desktop/installer/manifest.json` | Optional override path to stage a custom `manifest.json` |

#### Windows Installer Output & Installed Layout

- **Output file:** `desktop/installer/SplatStudio-Setup-<version>-x64.exe` (~19.2 MB LZMA-compressed, enforced `< 35 MB`, gitignored).
- **Install directory (per-user, no UAC admin prompt):** `%LOCALAPPDATA%\Programs\SplatStudio\`
  - `splat-studio.exe`
  - `DirectML.dll` (plus `onnxruntime.dll` if present)
  - `manifest.json`
  - `Uninstall.exe`
- **Shortcuts & registration:** Start Menu (`Splat Studio`), Desktop (`Splat Studio`), and `HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\SplatStudio`.
- **Model & config storage:** `%LOCALAPPDATA%\SplatStudio\models\` and optional `%LOCALAPPDATA%\SplatStudio\config.json`.
- **Uninstall behavior:** Preserves downloaded ONNX models by default; the interactive uninstaller includes an opt-in checkbox to delete `%LOCALAPPDATA%\SplatStudio\models\`.

### 5.2 macOS Apple Silicon Bundle & `.dmg` (`arm64`)

Run `desktop/installer/build_dmg.sh` on an Apple Silicon Mac:

```bash
# Build arm64 release binary (macOS 13.0+), assemble Splat Studio.app, and package .dmg
./desktop/installer/build_dmg.sh
```

#### `build_dmg.sh` Parameters

| Flag | Default | Purpose |
| --- | --- | --- |
| `--skip-build` | Off | Skip `cargo build --release --target aarch64-apple-darwin -p splat-app` and reuse existing binary |
| `--version <semver>` | `[workspace.package].version` in `desktop/Cargo.toml` | Override bundle `CFBundleShortVersionString` / `CFBundleVersion` and `.dmg` filename |
| `--manifest-path <path>` | `desktop/installer/manifest.json` | Override path to `manifest.json` staged into `Contents/Resources/manifest.json` |
| `--skip-sign` | Off | Skip ad-hoc `codesign --force --deep --sign -` step |
| `-h`, `--help` | — | Show usage and exit |

#### macOS `.dmg` Output & `.app` Bundle Layout

- **Output file:** `desktop/installer/SplatStudio-<version>-arm64.dmg` (observed `0.1.0`: `17.45 MB` / `18,293,963` bytes, `UDZO`-compressed, enforced `< 50 MB` / `52,428,800` bytes, gitignored alongside `desktop/installer/*.app/`).
- **DMG contents:** `Splat Studio.app` + `Applications` symlink (`/Applications`) for drag-and-drop install.
- **Bundle layout (`Splat Studio.app/`):**
  - `Contents/Info.plist` (`CFBundleIdentifier = com.splatstudio.desktop`, `CFBundleInfoDictionaryVersion = 6.0`, `NSPrincipalClass = NSApplication`, `LSApplicationCategoryType = public.app-category.graphics-design`, `LSMinimumSystemVersion = 13.0`, `NSHighResolutionCapable = true`, validated with `plutil -lint`)
  - `Contents/MacOS/splat-studio` (`arm64` Mach-O binary verified via `lipo -archs`, statically links ONNX Runtime)
  - `Contents/Resources/manifest.json`
  - `Contents/Frameworks/` *(only created if `libonnxruntime*.dylib` is present in the release directory, with `@executable_path/../Frameworks` rpath fixup via `install_name_tool`; omitted when statically linked)*
- **Code signature:** Ad-hoc signed via `codesign --force --deep --sign -` and verified with `codesign --verify --deep --strict` (unless `--skip-sign`).
- **Model, CoreML cache & config storage:** `~/Library/Application Support/SplatStudio/models/`, `~/Library/Application Support/SplatStudio/coreml-cache/`, and optional `~/Library/Application Support/SplatStudio/config.json`.
- **Uninstall behavior:** Drag `Splat Studio.app` from `/Applications` to Trash; `~/Library/Application Support/SplatStudio/models/` is preserved unless manually deleted.

---

## 6. Versioning, Pre-Ship Checklist & End-User Notes

### Releasing a New Version

1. Bump `version` under `[workspace.package]` in `desktop/Cargo.toml`.
2. Re-run all Rust, Python, and JS quality gates on Windows and macOS (plus the `--ignored` DirectML / CoreML E2E test when ONNX fixtures are present).
3. Update `docs/kb/` (`run-history.md`, `Verified against:`) and `README.md` if user-facing behavior changed.
4. Build `SplatStudio-Setup-<version>-x64.exe` via `desktop/installer/build_installer.ps1` (Windows) and `SplatStudio-<version>-arm64.dmg` via `desktop/installer/build_dmg.sh` (macOS).

### Clean-Profile Pre-Ship Verification Checklist (Windows)

Before distributing `SplatStudio-Setup-<version>-x64.exe`:

1. Install on a clean Windows user profile (or sandboxed `%LOCALAPPDATA%` profile) and confirm Start Menu/Desktop shortcuts launch `splat-studio.exe` with no terminal window.
2. Verify first-run model download from Hugging Face (`Kaichoulyc/splat-studio-onnx`) completes all 3 models with passing SHA-256 verification (and test **Import local models folder** as the offline fallback).
3. Test **Subject Focus** (`Try Sample` or photo open -> paint/erase + `Edge grow`/`Edge softness` -> `Reconstruct 3D`) and **Full Scene**.
4. Export `.splat`, `.ply`, and **Download loop video** (`.mp4`) and confirm the `.mp4` plays cleanly in Windows Media Player / VLC.
5. Run `Uninstall.exe` and confirm clean removal.

### Clean-Profile Pre-Ship Verification Checklist (macOS Apple Silicon)

Before distributing `SplatStudio-<version>-arm64.dmg`:

1. Build `desktop/installer/SplatStudio-<version>-arm64.dmg` via `./desktop/installer/build_dmg.sh` and confirm the size check passes (`< 50 MB`).
2. Mount the `.dmg`, drag `Splat Studio.app` to `/Applications`, and launch it on a clean macOS user profile (or clean `~/Library/Application Support/SplatStudio/`) using the Gatekeeper first-launch instructions below.
3. Verify first-run model download from Hugging Face (`Kaichoulyc/splat-studio-onnx`) completes all 3 models into `~/Library/Application Support/SplatStudio/models/` with passing SHA-256 verification (and test **Import local models folder** as the offline fallback).
4. Test **Subject Focus** (`Try Sample` or photo open -> mask painting with Retina cursor accuracy + `Cmd+Z` undo + `Edge grow`/`Edge softness` -> `Reconstruct 3D`) and **Full Scene**.
5. Verify smooth Metal 3D viewport interaction (tilt, cursor-anchored zoom, pan) and test the **Compute Device** toggle (**Auto (GPU → CPU)** vs **CPU Only**).
6. Export `.splat`, `.ply`, and **Download loop video** (`.mp4`) and confirm the `.mp4` plays cleanly in QuickTime Player and VLC with upright framing and accurate colors.

### End-User Shipping & Troubleshooting Notes

- **Windows SmartScreen:** Because the Windows installer is currently unsigned, Windows Defender SmartScreen may display *"Windows protected your PC"*. Instruct recipients to click **More info → Run anyway** (or sign `splat-studio.exe`, `Uninstall.exe`, and `SplatStudio-Setup-*.exe` with an Authenticode certificate before broad public release).
- **macOS Gatekeeper (Ad-hoc Signed App):** Because `Splat Studio.app` and `SplatStudio-*-arm64.dmg` are currently ad-hoc signed without an Apple Developer ID certificate or notarization, macOS Gatekeeper may block first launch with *"Splat Studio.app cannot be opened because the developer cannot be verified"* (or *"Apple could not verify Splat Studio.app is free of malware"*). Recipients can open the app via any of these options:
  1. **Finder shortcut:** Right-click (or Control-click) `Splat Studio.app` in `/Applications` → **Open** → click **Open** in the confirmation dialog.
  2. **System Settings:** Attempt to launch once, then open **System Settings → Privacy & Security**, scroll down to the security notice, click **Open Anyway**, and authenticate.
  3. **Terminal quarantine removal:**
     ```bash
     xattr -dr com.apple.quarantine "/Applications/Splat Studio.app"
     ```
- **First-run download & offline fallback:** First launch downloads ~2.30 GiB once from Hugging Face (`Kaichoulyc/splat-studio-onnx`) into `%LOCALAPPDATA%\SplatStudio\models\` (Windows) or `~/Library/Application Support/SplatStudio/models/` (macOS) using resumable `.part` transfers (no Hugging Face account or token required). The setup view also exposes clickable **Download in Browser** links and an **Import local models folder** button for offline machines.
- **Custom model URL override & CPU-only config without rebuilding:** Advanced users or admins can edit `config.json` inside `%LOCALAPPDATA%\SplatStudio\` (Windows) or `~/Library/Application Support/SplatStudio/` (macOS) and click **Check / Retry Download** in the UI to override `url`, `mirror_urls`, or `compute_device` (`"auto"` or `"cpu"`, also editable via the **Compute Device** toggle in the sidebar):
  ```json
  {
    "compute_device": "auto",
    "models": {
      "birefnet": { "url": "https://...", "mirror_urls": ["https://..."] },
      "lama": { "url": "https://...", "mirror_urls": ["https://..."] },
      "moge2": { "url": "https://...", "mirror_urls": ["https://..."] }
    }
  }
  ```
- **GPU acceleration, CoreML/DirectML fallback & Windows N editions:**
  - **Windows:** Runs on NVIDIA, AMD, and Intel GPUs via DirectML and falls back automatically to CPU execution if DirectML fails or yields non-finite outputs (`CPU fallback — DirectML unavailable`).
  - **macOS Apple Silicon:** Runs on Apple Silicon CPU/GPU/Neural Engine via CoreML (`ComputeUnits::All`, `MLProgram`, cached under `~/Library/Application Support/SplatStudio/coreml-cache/`), falling back automatically to CPU execution per stage if CoreML is unavailable, fails, or produces non-finite outputs (`CPU fallback — CoreML unavailable`).
  - **Manual CPU Only toggle:** On either OS, users can switch **Compute Device** in the sidebar between **Auto (GPU → CPU)** and **CPU Only** (persisted in `config.json` as `"compute_device": "cpu"`).
  - **Windows N editions:** On Windows 10/11 **N** editions missing the Media Feature Pack, H.264 `.mp4` export surfaces an actionable message while `.splat` and `.ply` exports continue working normally.
