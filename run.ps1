[CmdletBinding()]
param(
    [switch]$Cpu,
    [switch]$SetupOnly,
    [string]$BindHost = "",
    [int]$Port = 0
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

function Assert-Command {
    param([string]$Name, [string]$Hint)
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Missing '$Name'. $Hint"
    }
}

function Get-FrontendHash {
    $files = New-Object System.Collections.Generic.List[string]
    foreach ($rel in @(
        "frontend\package.json",
        "frontend\package-lock.json",
        "frontend\index.html",
        "frontend\vite.config.js"
    )) {
        $full = Join-Path $Root $rel
        if (Test-Path $full -PathType Leaf) { $files.Add($full) }
    }
    $srcDir = Join-Path $Root "frontend\src"
    if (Test-Path $srcDir -PathType Container) {
        Get-ChildItem -Path $srcDir -Recurse -File | ForEach-Object { $files.Add($_.FullName) }
    }
    $webDir = Join-Path $Root "web"
    if (Test-Path $webDir -PathType Container) {
        Get-ChildItem -Path $webDir -Filter "*.js" -File | ForEach-Object { $files.Add($_.FullName) }
    }
    $lines = foreach ($file in ($files | Sort-Object)) {
        $relPath = $file.Substring($Root.Length + 1).Replace("\", "/")
        $hash = (Get-FileHash -Path $file -Algorithm SHA256).Hash.ToLowerInvariant()
        "$hash  $relPath"
    }
    $joined = [string]::Join("`n", $lines)
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($joined)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $digest = $sha.ComputeHash($bytes)
        return ([System.BitConverter]::ToString($digest) -replace "-", "").ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
}

Assert-Command "uv" "Install uv from https://docs.astral.sh/uv/."
Assert-Command "node" "Install Node.js 22 or newer from https://nodejs.org/."
Assert-Command "npm" "Install Node.js 22 or newer from https://nodejs.org/."

& node -e "process.exit(Number(process.versions.node.split('.')[0]) < 22 ? 1 : 0)"
if ($LASTEXITCODE -ne 0) {
    throw "Install Node.js 22 or newer."
}

$useCpu = $Cpu.IsPresent -or ($env:SHARP_TORCH_DEVICE -eq "cpu")
if (-not $useCpu) {
    $nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
    if ($null -eq $nvidiaSmi) {
        $useCpu = $true
    } else {
        & nvidia-smi --query-gpu=name --format=csv,noheader *> $null
        if ($LASTEXITCODE -ne 0) {
            $useCpu = $true
        }
    }
}
$extra = if ($useCpu) { "cpu" } else { "cu128" }

Write-Host "Syncing Python 3.12 environment with uv (extra: $extra)..."
& uv sync --python 3.12 --extra $extra
if ($LASTEXITCODE -ne 0) {
    throw "uv sync failed with exit code $LASTEXITCODE."
}

$checkpoint = if ($env:SHARP_CHECKPOINT) {
    $env:SHARP_CHECKPOINT
} else {
    Join-Path $Root "models\sharp_2572gikvuh.pt"
}

if (-not (Test-Path $checkpoint -PathType Leaf) -or (Get-Item $checkpoint).Length -eq 0) {
    $modelDir = Split-Path -Parent $checkpoint
    New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
    $partFile = "$checkpoint.part"
    $modelUrl = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
    Write-Host "Downloading Apple ML-SHARP checkpoint to $checkpoint..."
    if (Get-Command "curl.exe" -ErrorAction SilentlyContinue) {
        & curl.exe -fL --retry 2 -C - $modelUrl -o $partFile
        if ($LASTEXITCODE -ne 0) {
            throw "Checkpoint download failed with exit code $LASTEXITCODE."
        }
    } else {
        $ProgressPreference = "SilentlyContinue"
        Invoke-WebRequest -Uri $modelUrl -OutFile $partFile -UseBasicParsing
    }
    Move-Item -Force $partFile $checkpoint
}

$lamaCheckpoint = Join-Path $Root "models\big-lama.pt"
if (-not (Test-Path $lamaCheckpoint -PathType Leaf) -or (Get-Item $lamaCheckpoint).Length -eq 0) {
    $lamaDir = Split-Path -Parent $lamaCheckpoint
    New-Item -ItemType Directory -Force -Path $lamaDir | Out-Null
    $lamaPart = "$lamaCheckpoint.part"
    $lamaUrl = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
    Write-Host "Downloading LaMa inpainting checkpoint to $lamaCheckpoint..."
    if (Get-Command "curl.exe" -ErrorAction SilentlyContinue) {
        & curl.exe -fL --retry 2 -C - $lamaUrl -o $lamaPart
        if ($LASTEXITCODE -ne 0) {
            throw "LaMa checkpoint download failed with exit code $LASTEXITCODE."
        }
    } else {
        $ProgressPreference = "SilentlyContinue"
        Invoke-WebRequest -Uri $lamaUrl -OutFile $lamaPart -UseBasicParsing
    }
    Move-Item -Force $lamaPart $lamaCheckpoint
}

$cacheDir = Join-Path $Root ".cache\sharp-studio"
New-Item -ItemType Directory -Force -Path $cacheDir | Out-Null
$frontendStamp = Join-Path $cacheDir "frontend.sha256"
$frontendHash = Get-FrontendHash
$webIndex = Join-Path $Root "web\index.html"
$webUi = Join-Path $Root "web\ui"
$savedHash = if (Test-Path $frontendStamp -PathType Leaf) {
    (Get-Content -Raw $frontendStamp).Trim()
} else {
    ""
}

if (-not (Test-Path $webIndex -PathType Leaf) -or -not (Test-Path $webUi -PathType Container) -or ($savedHash -ne $frontendHash)) {
    Write-Host "Building the web UI..."
    & npm --prefix frontend ci --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) { throw "npm ci failed." }
    & npm --prefix frontend run build
    if ($LASTEXITCODE -ne 0) { throw "npm run build failed." }
    New-Item -ItemType Directory -Force -Path $webUi | Out-Null
    Copy-Item -Path (Join-Path $Root "frontend\dist\ui\*") -Destination $webUi -Recurse -Force
    Copy-Item -Path (Join-Path $Root "frontend\dist\index.html") -Destination $webIndex -Force
    Set-Content -Path $frontendStamp -Value $frontendHash -NoNewline
}

if ($SetupOnly.IsPresent) {
    Write-Host "Setup complete."
    exit 0
}

$env:SHARP_BACKEND = "torch"
$env:SHARP_CHECKPOINT = $checkpoint
if ($useCpu -and -not $env:SHARP_TORCH_DEVICE) {
    $env:SHARP_TORCH_DEVICE = "cpu"
}

$serverHost = if ($BindHost) {
    $BindHost
} elseif ($env:SHARP_HOST) {
    $env:SHARP_HOST
} else {
    "127.0.0.1"
}

$serverPort = if ($Port -gt 0) {
    $Port
} elseif ($env:SHARP_PORT) {
    [int]$env:SHARP_PORT
} else {
    8765
}

Write-Host "Starting SHARP Studio at http://${serverHost}:${serverPort}/"
& uv run --no-sync python -m uvicorn sharp_studio.server:app --host $serverHost --port $serverPort
exit $LASTEXITCODE
