#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")"

if [[ "$(uname -s)" != Linux || "$(uname -m)" != aarch64 ]]; then
    printf 'Run this script on a Linux ARM64 RK3588 board.\n' >&2
    exit 1
fi

system_python=${SHARP_PYTHON:-python3}
for command in "$system_python" node npm curl sha256sum flock; do
    if ! command -v "$command" >/dev/null; then
        printf 'Missing %s. Install the prerequisites in the README.\n' "$command" >&2
        exit 1
    fi
done
if ! "$system_python" -c 'import sys; sys.exit(sys.version_info[:2] not in {(3, 11), (3, 12)})'; then
    printf 'Use Python 3.11 or 3.12, or set SHARP_PYTHON to select one.\n' >&2
    exit 1
fi
if ! node -e 'process.exit(Number(process.versions.node.split(".")[0]) < 22 ? 1 : 0)'; then
    printf 'Install Node.js 22 or newer.\n' >&2
    exit 1
fi

setup_cache=.cache/sharp-studio
mkdir -p "$setup_cache"
exec 9>"$setup_cache/setup.lock"
flock 9

python=.venv/bin/python
if [[ ! -x "$python" ]]; then
    printf 'Creating the Python environment...\n'
    "$system_python" -m venv .venv
fi
requirements_stamp="$setup_cache/requirements.sha256"
requirements_hash=$(sha256sum requirements.txt)
if [[ ! -x .venv/bin/hf || ! -f "$requirements_stamp" || "$(<"$requirements_stamp")" != "$requirements_hash" ]]; then
    printf 'Installing Python dependencies...\n'
    "$python" -m pip install -r requirements.txt
    printf '%s\n' "$requirements_hash" > "$requirements_stamp"
fi

models_ready() {
    "$python" - <<'PY'
import json
from pathlib import Path

bundle = Path("models/rknn")
try:
    manifest = json.loads((bundle / "manifest.json").read_text())
    stages = manifest["stages"]
    files = [Path("models/runtime.pt")]
    for kind in ("patch", "image"):
        if len(stages[kind]) != 4:
            raise ValueError("Expected four RKNN stages per encoder")
        files.extend(bundle / f"{stage['name']}.rknn" for stage in stages[kind])
    ready = manifest["target"] == "rk3588" and all(
        file.is_file() and file.stat().st_size > 0 for file in files
    )
except (OSError, ValueError, KeyError, TypeError):
    ready = False
raise SystemExit(0 if ready else 1)
PY
}

if ! models_ready; then
    printf 'Downloading the RK3588 models from Hugging Face...\n'
    .venv/bin/hf download HanzoHuang/sharp-studio-rk3588 --revision v0.1.1 --include 'models/*' --local-dir .
    if ! models_ready; then
        printf 'The RK3588 model bundle is incomplete.\n' >&2
        exit 1
    fi
fi

runtime_revision=2c723177a94fac65cbc036d722907ddbc91980cf
runtime_sha=4b6cc575bedf8952b13db4b1190fa3b3d2ac213f00be774ff6ccd19d651970c0
runtime=vendor/librknnrt.so
verify_runtime() {
    printf '%s  %s\n' "$runtime_sha" "$1" | sha256sum -c --status
}

if [[ ! -s "$runtime" ]] || ! verify_runtime "$runtime"; then
    printf 'Downloading the RKNN runtime from Rockchip...\n'
    mkdir -p vendor
    trap 'rm -f -- "$runtime.part"' EXIT
    curl -fsSL --retry 2 \
        "https://raw.githubusercontent.com/airockchip/rknn-toolkit2/$runtime_revision/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so" \
        -o "$runtime.part"
    if ! verify_runtime "$runtime.part"; then
        printf 'The RKNN runtime failed checksum verification.\n' >&2
        exit 1
    fi
    mv -f -- "$runtime.part" "$runtime"
    trap - EXIT
fi

frontend_stamp="$setup_cache/frontend.sha256"
frontend_hash=$(
    sha256sum frontend/package.json frontend/package-lock.json frontend/index.html frontend/vite.config.js
    find frontend/src web -type f \( -path 'frontend/src/*' -o -name '*.js' \) ! -path 'web/ui/*' -print0 \
        | sort -z | xargs -0 -r sha256sum
)
if [[ ! -s web/index.html || ! -d web/ui || ! -f "$frontend_stamp" || "$(<"$frontend_stamp")" != "$frontend_hash" ]]; then
    printf 'Building the web UI...\n'
    npm --prefix frontend ci --no-audit --no-fund
    npm --prefix frontend run build
    mkdir -p web/ui
    cp frontend/dist/ui/* web/ui/
    cp frontend/dist/index.html web/index.html.tmp
    mv -f -- web/index.html.tmp web/index.html
    printf '%s\n' "$frontend_hash" > "$frontend_stamp"
fi

flock -u 9
exec 9>&-
export SHARP_BACKEND=rknn SHARP_CHECKPOINT=models/runtime.pt
export SHARP_NPU_CORE=${SHARP_NPU_CORE:-parallel}
exec "$python" -m uvicorn sharp_studio.server:app --host "${SHARP_HOST:-0.0.0.0}" --port "${SHARP_PORT:-8765}"
