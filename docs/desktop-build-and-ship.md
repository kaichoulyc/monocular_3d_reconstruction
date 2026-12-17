# Splat Studio Desktop — Build, Model Hosting & Ship Guide (Windows)

This guide covers everything needed to build **Splat Studio Desktop** (`splat-studio.exe`), export and host the ONNX models, package the single-file per-user Windows `.exe` installer, and ship it to end users.

---

## 1. Build Machine Prerequisites (Windows 10/11 x86-64)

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

---

## 2. Export & Verify ONNX Models (One-Time or When Models Change)

If `models/onnx/` does not exist yet (or after updating model weights), export **BiRefNet**, **LaMa**, and **MoGe-2** from PyTorch and verify DirectML/CPU parity against `splat_studio`:

```powershell
uv run --no-sync --with onnx==1.18.0 --with onnxscript --with onnxruntime-directml `
  python -u -m tools.export_desktop_onnx `
  --out models/onnx `
  --verify `
  --emit-fixtures desktop/crates/splat-core/tests/fixtures `
  --manifest desktop/installer/manifest.example.json
```

This generates three FP32 opset-17 ONNX files inside `models/onnx/` (gitignored) and refreshes byte counts and SHA-256 checksums in `desktop/installer/manifest.example.json`:

| Model ID | Filename | Size (Bytes) | SHA-256 |
| --- | --- | ---: | --- |
| `birefnet` | `birefnet.onnx` | `939,128,418` | `e3cedc747390f952691d61bb12228336706592fee9eb6dd43251c4f9926c26ec` |
| `lama` | `lama.onnx` | `204,767,117` | `81e7c0e451b63582f21c7e8eb072479c8a9fa281051d240e8ca0edeb2535d8e9` |
| `moge2` | `moge2.onnx` | `1,324,268,895` | `6a9caee4053c596f9514f89ffc15cf9ddd53c28f774a17b867a7a4d525b3adbc` |

Total model payload: ~2.30 GiB (`2,468,164,430` bytes). To re-run parity checks without re-exporting, pass `--skip-export`.

---

## 3. Host Models on Google Drive & Create `manifest.local.json`

To keep Google Drive file IDs private and preserve download quotas, **never commit real Google Drive file IDs or URLs to GitHub**.

1. Upload `models/onnx/birefnet.onnx`, `models/onnx/lama.onnx`, and `models/onnx/moge2.onnx` to your Google Drive.
2. Share each file with **Anyone with the link → Viewer** and extract `<FILE_ID>` from the share URL:
   `https://drive.google.com/file/d/<FILE_ID>/view?usp=sharing`
3. Copy `desktop/installer/manifest.example.json` to `desktop/installer/manifest.local.json` (gitignored) and replace the three `REPLACE_WITH_GDRIVE_FILE_ID_*` placeholders:

```json
{
  "version": 1,
  "models": [
    {
      "id": "birefnet",
      "filename": "birefnet.onnx",
      "bytes": 939128418,
      "sha256": "e3cedc747390f952691d61bb12228336706592fee9eb6dd43251c4f9926c26ec",
      "gdrive_file_id": "<YOUR_BIREFNET_DRIVE_FILE_ID>",
      "mirror_urls": []
    },
    {
      "id": "lama",
      "filename": "lama.onnx",
      "bytes": 204767117,
      "sha256": "81e7c0e451b63582f21c7e8eb072479c8a9fa281051d240e8ca0edeb2535d8e9",
      "gdrive_file_id": "<YOUR_LAMA_DRIVE_FILE_ID>",
      "mirror_urls": []
    },
    {
      "id": "moge2",
      "filename": "moge2.onnx",
      "bytes": 1324268895,
      "sha256": "6a9caee4053c596f9514f89ffc15cf9ddd53c28f774a17b867a7a4d525b3adbc",
      "gdrive_file_id": "<YOUR_MOGE2_DRIVE_FILE_ID>",
      "mirror_urls": []
    }
  ]
}
```

> [!TIP]
> If you later migrate weights to Hugging Face, Cloudflare R2, or S3, populate `"mirror_urls": ["https://..."]` in `manifest.local.json`—the downloader tries Google Drive first and falls back to `mirror_urls` (or vice versa via local overrides).

---

## 4. Build, Run & Test Locally

### Quality Gates

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;C:\Program Files (x86)\NSIS;$env:PATH"

cargo fmt --manifest-path desktop/Cargo.toml --check
cargo clippy --workspace --all-targets --manifest-path desktop/Cargo.toml -- -D warnings
cargo test --workspace --manifest-path desktop/Cargo.toml
```

Run the live DirectML end-to-end test (requires `models/onnx/*.onnx` and `desktop/crates/splat-core/tests/fixtures/`):

```powershell
cargo test -p splat-infer --manifest-path desktop/Cargo.toml -- --ignored --nocapture
```

### Run or Build the Release Binary

```powershell
# Launch directly in release mode
cargo run --release --bin splat-studio --manifest-path desktop/Cargo.toml

# Or compile release artifacts only
cargo build --release -p splat-app --manifest-path desktop/Cargo.toml
```

Release outputs land in `desktop/target/release/`:
- `splat-studio.exe` (`WINDOWS_GUI` subsystem, statically links `onnxruntime.lib`)
- `DirectML.dll` (required next to `splat-studio.exe`; no `onnxruntime.dll` is needed)

---

## 5. Build the Single-File Windows Installer (`.exe`)

Run `desktop/installer/build_installer.ps1`:

```powershell
# Production installer (bundles gitignored desktop/installer/manifest.local.json as manifest.json)
powershell -ExecutionPolicy Bypass -File .\desktop\installer\build_installer.ps1

# Local smoke-test installer (uses placeholder manifest.example.json; use "Import local models folder" in app)
powershell -ExecutionPolicy Bypass -File .\desktop\installer\build_installer.ps1 -UseExampleManifest
```

### `build_installer.ps1` Parameters

| Flag | Default | Purpose |
| --- | --- | --- |
| `-UseExampleManifest` | Off | Stage `manifest.example.json` instead of `manifest.local.json` (checked before `manifest.local.json`) |
| `-SkipBuild` | Off | Skip `cargo build --release -p splat-app` and reuse existing `desktop/target/release/` artifacts |
| `-Version <semver>` | Workspace `version` in `desktop/Cargo.toml` | Override the installer output filename and Windows Uninstall `DisplayVersion` |

### Installer Output & Installed Layout

- **Output file:** `desktop/installer/SplatStudio-Setup-<version>-x64.exe` (~19.2 MB LZMA-compressed, enforced `< 35 MB`, gitignored).
- **Install directory (per-user, no UAC admin prompt):** `%LOCALAPPDATA%\Programs\SplatStudio\`
  - `splat-studio.exe`
  - `DirectML.dll` (plus `onnxruntime.dll` if present)
  - `manifest.json`
  - `Uninstall.exe`
- **Shortcuts & registration:** Start Menu (`Splat Studio`), Desktop (`Splat Studio`), and `HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\SplatStudio`.
- **Model & config storage:** `%LOCALAPPDATA%\SplatStudio\models\` and optional `%LOCALAPPDATA%\SplatStudio\config.json`.
- **Uninstall behavior:** Preserves downloaded ONNX models by default; the interactive uninstaller includes an opt-in checkbox to delete `%LOCALAPPDATA%\SplatStudio\models\`.

---

## 6. Versioning, Pre-Ship Checklist & End-User Notes

### Releasing a New Version

1. Bump `version` under `[workspace.package]` in `desktop/Cargo.toml`.
2. Re-run all Rust, Python, and JS quality gates (plus the `--ignored` DirectML E2E test).
3. Update `docs/kb/` (`run-history.md`, `Verified against:`) and `README.md` if user-facing behavior changed.
4. Build `SplatStudio-Setup-<version>-x64.exe` using `desktop/installer/build_installer.ps1` (with real `manifest.local.json`).

### Clean-Profile Pre-Ship Verification Checklist

Before distributing `SplatStudio-Setup-<version>-x64.exe`:

1. Install on a clean Windows user profile (or sandboxed `%LOCALAPPDATA%` profile) and confirm Start Menu/Desktop shortcuts launch `splat-studio.exe` with no terminal window.
2. Verify first-run model download from Google Drive completes all 3 models with passing SHA-256 verification (and test **Import local models folder** as the offline fallback).
3. Test **Subject Focus** (`Try Sample` or photo open -> paint/erase + `Edge grow`/`Edge softness` -> `Reconstruct 3D`) and **Full Scene**.
4. Export `.splat`, `.ply`, and **Download loop video** (`.mp4`) and confirm the `.mp4` plays cleanly in Windows Media Player / VLC.
5. Run `Uninstall.exe` and confirm clean removal.

### End-User Shipping & Troubleshooting Notes

- **Windows SmartScreen:** Because the installer is currently unsigned, Windows Defender SmartScreen may display *"Windows protected your PC"*. Instruct recipients to click **More info → Run anyway** (or sign `splat-studio.exe`, `Uninstall.exe`, and `SplatStudio-Setup-*.exe` with an Authenticode certificate before broad public release).
- **First-run download & Google Drive quotas:** First launch downloads ~2.30 GiB once into `%LOCALAPPDATA%\SplatStudio\models\` using resumable `.part` transfers. If Google Drive hits a temporary per-file quota limit, the app shows clickable browser download links and an **Import local models folder** button so users can supply the `.onnx` files manually.
- **Custom model URL override & CPU-only config without rebuilding:** Advanced users or admins can place `%LOCALAPPDATA%\SplatStudio\config.json` and click **Check / Retry Download** in the UI to override `gdrive_file_id`, `mirror_urls`, or `compute_device` (`"auto"` or `"cpu"`, also editable via the **Compute Device** toggle in the sidebar):
  ```json
  {
    "compute_device": "auto",
    "models": {
      "birefnet": { "gdrive_file_id": "...", "mirror_urls": ["https://..."] },
      "lama": { "gdrive_file_id": "...", "mirror_urls": ["https://..."] },
      "moge2": { "gdrive_file_id": "...", "mirror_urls": ["https://..."] }
    }
  }
  ```
- **GPU fallback & Windows N editions:** Runs on NVIDIA, AMD, and Intel GPUs via DirectML and falls back automatically to CPU execution if DirectML is unavailable (or users on low-VRAM / weak GPUs can switch **Compute Device** to **CPU Only** manually in the sidebar). On Windows 10/11 **N** editions missing the Media Feature Pack, H.264 `.mp4` export surfaces an actionable message while `.splat` and `.ply` exports continue working normally.
