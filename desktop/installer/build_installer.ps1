<#
.SYNOPSIS
Builds the per-user Splat Studio NSIS Windows installer.

.DESCRIPTION
Compiles splat-studio.exe in release mode, stages the executable, DirectML.dll
(and onnxruntime.dll if present), and manifest.json (from manifest.local.json,
or manifest.example.json when -UseExampleManifest is passed), runs makensis,
and asserts the final installer size is under 35 MB.
#>
[CmdletBinding()]
param(
    [switch]$UseExampleManifest,
    [switch]$SkipBuild,
    [string]$Version = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$InstallerDir = $PSScriptRoot
$DesktopDir = Split-Path -Parent $InstallerDir
$CargoToml = Join-Path $DesktopDir "Cargo.toml"

if (-not (Test-Path $CargoToml)) {
    throw "Could not find Cargo workspace manifest at $CargoToml"
}

if ([string]::IsNullOrWhiteSpace($Version)) {
    $CargoText = Get-Content -Path $CargoToml -Raw
    if ($CargoText -match '(?m)^version\s*=\s*"([^"]+)"') {
        $Version = $Matches[1]
    } else {
        throw "Could not determine workspace version from $CargoToml"
    }
}

$LocalManifest = Join-Path $InstallerDir "manifest.local.json"
$ExampleManifest = Join-Path $InstallerDir "manifest.example.json"

if (Test-Path $LocalManifest) {
    $ManifestSource = $LocalManifest
    Write-Host "Using manifest: $LocalManifest"
} elseif ($UseExampleManifest) {
    if (-not (Test-Path $ExampleManifest)) {
        throw "Example manifest not found at $ExampleManifest"
    }
    $ManifestSource = $ExampleManifest
    Write-Warning "Using placeholder manifest.example.json (-UseExampleManifest). First-run Google Drive download will require manual local folder import or config.json overrides."
} else {
    throw @"
Missing $LocalManifest.
Create desktop/installer/manifest.local.json by copying manifest.example.json and filling in the real Google Drive file IDs for birefnet.onnx, lama.onnx, and moge2.onnx.
For local smoke-test builds without Google Drive IDs, re-run with -UseExampleManifest.
"@
}

if (-not $SkipBuild) {
    Write-Host "Building splat-app release binary..."
    $CargoExe = Get-Command cargo -ErrorAction SilentlyContinue
    if (-not $CargoExe) {
        $FallbackCargo = Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe"
        if (Test-Path $FallbackCargo) {
            $env:PATH = "$(Split-Path -Parent $FallbackCargo);$env:PATH"
        } else {
            throw "cargo executable not found on PATH or at $FallbackCargo"
        }
    }
    & cargo build --release -p splat-app --manifest-path $CargoToml
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build --release -p splat-app failed with exit code $LASTEXITCODE"
    }
}

$ReleaseDir = Join-Path $DesktopDir "target\release"
$ExePath = Join-Path $ReleaseDir "splat-studio.exe"
$DirectMlDll = Join-Path $ReleaseDir "DirectML.dll"
$OrtDll = Join-Path $ReleaseDir "onnxruntime.dll"

if (-not (Test-Path $ExePath)) {
    throw "Expected release binary not found: $ExePath"
}
if (-not (Test-Path $DirectMlDll)) {
    throw "Expected DirectML.dll not found in release output: $DirectMlDll"
}

$MakeNsisCmd = Get-Command makensis -ErrorAction SilentlyContinue
if (-not $MakeNsisCmd) {
    $NsisCandidates = @(
        "C:\Program Files (x86)\NSIS\makensis.exe",
        "C:\Program Files\NSIS\makensis.exe"
    )
    $FoundNsis = $NsisCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $FoundNsis) {
        throw "makensis.exe not found on PATH or in standard NSIS installation directories."
    }
    $MakeNsisExe = $FoundNsis
} else {
    $MakeNsisExe = $MakeNsisCmd.Source
}

$StageDir = Join-Path $InstallerDir ".staging"
$NsiScript = Join-Path $InstallerDir "splat-studio.nsi"
$OutExeName = "SplatStudio-Setup-$Version-x64.exe"
$OutExePath = Join-Path $InstallerDir $OutExeName

if (Test-Path $StageDir) {
    Remove-Item -Path $StageDir -Recurse -Force
}
New-Item -ItemType Directory -Path $StageDir | Out-Null

try {
    Copy-Item -Path $ExePath -Destination (Join-Path $StageDir "splat-studio.exe") -Force
    Copy-Item -Path $DirectMlDll -Destination (Join-Path $StageDir "DirectML.dll") -Force
    if (Test-Path $OrtDll) {
        Copy-Item -Path $OrtDll -Destination (Join-Path $StageDir "onnxruntime.dll") -Force
    } else {
        Write-Host "Note: onnxruntime.dll not present (statically linked by ort); staging splat-studio.exe + DirectML.dll."
    }
    Copy-Item -Path $ManifestSource -Destination (Join-Path $StageDir "manifest.json") -Force

    if (Test-Path $OutExePath) {
        Remove-Item -Path $OutExePath -Force
    }

    Write-Host "Running NSIS compiler: $MakeNsisExe"
    & $MakeNsisExe "/DVERSION=$Version" "/DSTAGE_DIR=$StageDir" "/DOUT_EXE=$OutExePath" $NsiScript
    if ($LASTEXITCODE -ne 0) {
        throw "makensis failed with exit code $LASTEXITCODE"
    }
} finally {
    if (Test-Path $StageDir) {
        Remove-Item -Path $StageDir -Recurse -Force
    }
}

if (-not (Test-Path $OutExePath)) {
    throw "Installer was not produced at $OutExePath"
}

$SizeBytes = (Get-Item -Path $OutExePath).Length
$SizeMb = [Math]::Round($SizeBytes / 1MB, 2)
$MaxBytes = 35 * 1024 * 1024

Write-Host "Built installer: $OutExePath ($SizeMb MB / $SizeBytes bytes)"

if ($SizeBytes -ge $MaxBytes) {
    throw "Installer size ($SizeMb MB) meets or exceeds the 35 MB limit ($MaxBytes bytes)."
}
