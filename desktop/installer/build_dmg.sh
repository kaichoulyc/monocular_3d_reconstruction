#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALLER_DIR="$SCRIPT_DIR"
DESKTOP_DIR="$(cd "$INSTALLER_DIR/.." && pwd)"
CARGO_TOML="$DESKTOP_DIR/Cargo.toml"
TARGET_TRIPLE="aarch64-apple-darwin"
MAX_DMG_BYTES=52428800 # 50 MB (50 * 1024 * 1024)

SKIP_BUILD=0
SKIP_SIGN=0
VERSION=""
MANIFEST_PATH="$INSTALLER_DIR/manifest.json"

usage() {
    cat <<'EOF'
Usage: build_dmg.sh [OPTIONS]

Builds the macOS Apple Silicon (arm64) Splat Studio .app bundle and .dmg installer.

Options:
  --skip-build             Skip cargo release build and package existing binary
  --version <semver>       Override bundle/DMG version (default: workspace.package.version)
  --manifest-path <path>   Path to manifest.json (default: desktop/installer/manifest.json)
  --skip-sign              Skip ad-hoc codesign step
  -h, --help               Show this help message and exit
EOF
}

require_arg() {
    if [[ $# -lt 2 || -z "$2" ]]; then
        echo "Error: Option '$1' requires a non-empty value." >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-build)
            SKIP_BUILD=1
            shift
            ;;
        --skip-sign)
            SKIP_SIGN=1
            shift
            ;;
        --version)
            require_arg "$1" "${2-}"
            VERSION="$2"
            shift 2
            ;;
        --version=*)
            VERSION="${1#*=}"
            if [[ -z "$VERSION" ]]; then
                echo "Error: Option '--version' requires a non-empty value." >&2
                exit 1
            fi
            shift
            ;;
        --manifest-path)
            require_arg "$1" "${2-}"
            MANIFEST_PATH="$2"
            shift 2
            ;;
        --manifest-path=*)
            MANIFEST_PATH="${1#*=}"
            if [[ -z "$MANIFEST_PATH" ]]; then
                echo "Error: Option '--manifest-path' requires a non-empty value." >&2
                exit 1
            fi
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "Error: build_dmg.sh must be run on macOS (Darwin)." >&2
    exit 1
fi

require_tool() {
    local tool="$1"
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Error: Required tool '$tool' not found on PATH." >&2
        exit 1
    fi
}

require_tool hdiutil
require_tool plutil
require_tool lipo
require_tool install_name_tool

if [[ "$SKIP_SIGN" -eq 0 ]]; then
    require_tool codesign
fi

if [[ "$SKIP_BUILD" -eq 0 ]]; then
    if ! command -v cargo >/dev/null 2>&1; then
        if [[ -x "$HOME/.cargo/bin/cargo" ]]; then
            export PATH="$HOME/.cargo/bin:$PATH"
        else
            echo "Error: Required tool 'cargo' not found on PATH or at $HOME/.cargo/bin/cargo." >&2
            exit 1
        fi
    fi
fi

if [[ ! -f "$CARGO_TOML" ]]; then
    echo "Error: Could not find Cargo workspace manifest at $CARGO_TOML" >&2
    exit 1
fi

if [[ ! -f "$MANIFEST_PATH" ]]; then
    echo "Error: Manifest not found at $MANIFEST_PATH" >&2
    exit 1
fi

if [[ -z "$VERSION" ]]; then
    VERSION="$(
        awk '
            /^\[workspace\.package\]/ { in_section = 1; next }
            /^\[/ { in_section = 0 }
            in_section && /^[[:space:]]*version[[:space:]]*=[[:space:]]*"[^"]+"/ {
                sub(/^[[:space:]]*version[[:space:]]*=[[:space:]]*"/, "")
                sub(/".*$/, "")
                print
                exit
            }
        ' "$CARGO_TOML"
    )"
    if [[ -z "$VERSION" ]]; then
        echo "Error: Could not determine [workspace.package] version from $CARGO_TOML" >&2
        exit 1
    fi
fi

echo "Packaging Splat Studio v$VERSION ($TARGET_TRIPLE)"
echo "Using manifest: $MANIFEST_PATH"

if [[ "$SKIP_BUILD" -eq 0 ]]; then
    echo "Building splat-app release binary..."
    MACOSX_DEPLOYMENT_TARGET=13.0 cargo build \
        --release \
        --target "$TARGET_TRIPLE" \
        -p splat-app \
        --manifest-path "$CARGO_TOML"
fi

RELEASE_DIR="$DESKTOP_DIR/target/$TARGET_TRIPLE/release"
BIN_PATH="$RELEASE_DIR/splat-studio"

if [[ ! -f "$BIN_PATH" ]]; then
    echo "Error: Expected release binary not found: $BIN_PATH" >&2
    exit 1
fi

ARCHS="$(lipo -archs "$BIN_PATH")"
if [[ " $ARCHS " != *" arm64 "* ]]; then
    echo "Error: Release binary '$BIN_PATH' is not arm64 (found architectures: $ARCHS)" >&2
    exit 1
fi
echo "Verified binary architecture: $ARCHS ($BIN_PATH)"

STAGE_ROOT="$(mktemp -d)"
cleanup() {
    rm -rf "$STAGE_ROOT"
}
trap cleanup EXIT

DMG_STAGE="$STAGE_ROOT/dmg"
APP_DIR="$DMG_STAGE/Splat Studio.app"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"
FRAMEWORKS_DIR="$CONTENTS_DIR/Frameworks"

mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

cp "$BIN_PATH" "$MACOS_DIR/splat-studio"
chmod +x "$MACOS_DIR/splat-studio"

cp "$MANIFEST_PATH" "$RESOURCES_DIR/manifest.json"

cat > "$CONTENTS_DIR/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Splat Studio</string>
    <key>CFBundleDisplayName</key>
    <string>Splat Studio</string>
    <key>CFBundleIdentifier</key>
    <string>com.splatstudio.desktop</string>
    <key>CFBundleExecutable</key>
    <string>splat-studio</string>
    <key>CFBundleShortVersionString</key>
    <string>$VERSION</string>
    <key>CFBundleVersion</key>
    <string>$VERSION</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.graphics-design</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
</dict>
</plist>
EOF

plutil -lint "$CONTENTS_DIR/Info.plist"

shopt -s nullglob
ORT_DYLIBS=("$RELEASE_DIR"/libonnxruntime*.dylib)
shopt -u nullglob

if [[ ${#ORT_DYLIBS[@]} -gt 0 ]]; then
    mkdir -p "$FRAMEWORKS_DIR"
    for dylib in "${ORT_DYLIBS[@]}"; do
        dylib_name="$(basename "$dylib")"
        cp "$dylib" "$FRAMEWORKS_DIR/$dylib_name"
        install_name_tool -id "@rpath/$dylib_name" "$FRAMEWORKS_DIR/$dylib_name"
    done
    install_name_tool -add_rpath "@executable_path/../Frameworks" "$MACOS_DIR/splat-studio"
    echo "Bundled ${#ORT_DYLIBS[@]} ONNX Runtime dylib(s) in Contents/Frameworks/."
else
    echo "Note: No libonnxruntime*.dylib in $RELEASE_DIR (ORT is statically linked); omitting Contents/Frameworks/."
fi

if [[ "$SKIP_SIGN" -eq 0 ]]; then
    echo "Ad-hoc signing Splat Studio.app..."
    codesign --force --deep --sign - "$APP_DIR"
    codesign --verify --deep --strict "$APP_DIR"
    echo "Verified code signature on Splat Studio.app"
else
    echo "Skipping code signing (--skip-sign)."
fi

ln -s /Applications "$DMG_STAGE/Applications"

OUT_DMG="$INSTALLER_DIR/SplatStudio-$VERSION-arm64.dmg"
rm -f "$OUT_DMG"

echo "Creating DMG at $OUT_DMG..."
hdiutil create \
    -volname "Splat Studio" \
    -srcfolder "$DMG_STAGE" \
    -ov \
    -format UDZO \
    "$OUT_DMG"

if [[ ! -f "$OUT_DMG" ]]; then
    echo "Error: DMG was not produced at $OUT_DMG" >&2
    exit 1
fi

DMG_BYTES="$(stat -f%z "$OUT_DMG")"
DMG_MB="$(awk -v b="$DMG_BYTES" 'BEGIN { printf "%.2f", b / (1024 * 1024) }')"

echo "Built DMG: $OUT_DMG ($DMG_MB MB / $DMG_BYTES bytes)"

if [[ "$DMG_BYTES" -ge "$MAX_DMG_BYTES" ]]; then
    echo "Error: DMG size ($DMG_MB MB / $DMG_BYTES bytes) meets or exceeds the 50 MB limit ($MAX_DMG_BYTES bytes)." >&2
    exit 1
fi
