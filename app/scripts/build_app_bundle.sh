#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${APP_DIR}/.." && pwd)"

CONFIG="debug"
OUT_APP="${APP_DIR}/build/Pip.app"
PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --release)
      CONFIG="release"
      shift
      ;;
    --debug)
      CONFIG="debug"
      shift
      ;;
    --output)
      OUT_APP="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

echo "[Pip] Building PipApp (${CONFIG})..."
swift build --package-path "${APP_DIR}" -c "${CONFIG}" --product PipApp

BIN_DIR="$(swift build --package-path "${APP_DIR}" -c "${CONFIG}" --show-bin-path)"
EXECUTABLE="${BIN_DIR}/PipApp"
if [[ ! -x "${EXECUTABLE}" ]]; then
  echo "[Pip] Built binary not found at ${EXECUTABLE}" >&2
  exit 1
fi

echo "[Pip] Assembling ${OUT_APP}..."
rm -rf "${OUT_APP}"
mkdir -p "${OUT_APP}/Contents/MacOS" "${OUT_APP}/Contents/Resources"
cp "${EXECUTABLE}" "${OUT_APP}/Contents/MacOS/PipApp"
chmod +x "${OUT_APP}/Contents/MacOS/PipApp"

# Copy SwiftPM resource bundles if present.
for bundle in "${BIN_DIR}"/*.bundle; do
  if [[ -e "${bundle}" && "${bundle}" != *Tests.bundle ]]; then
    cp -R "${bundle}" "${OUT_APP}/Contents/Resources/"
  fi
done

# Generate crisp macOS AppIcon.icns in Pip's editorial warm-paper + charcoal + vermilion palette.
ICONSET_DIR="$(mktemp -d)/AppIcon.iconset"
mkdir -p "${ICONSET_DIR}"
if [[ -x "${PYTHON_BIN}" ]]; then
  "${PYTHON_BIN}" - "${ICONSET_DIR}" <<'PY'
import math
import sys
from pathlib import Path
from PIL import Image, ImageDraw

out_dir = Path(sys.argv[1])

def render_icon(size: int) -> Image.Image:
    # Render at 2x supersampling for crisp anti-aliased edges.
    s = max(size * 2, 128)
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = int(s * 0.08)
    radius = int(s * 0.22)
    # Warm paper squircle base with subtle charcoal border.
    draw.rounded_rectangle(
        [pad, pad, s - pad, s - pad],
        radius=radius,
        fill=(245, 243, 236, 255),
        outline=(32, 35, 31, 42),
        width=max(2, s // 128),
    )

    cx, cy = s / 2.0, s / 2.0
    # Outer precision reticle ring (charcoal).
    r_outer = s * 0.27
    stroke = max(3, int(s * 0.042))
    draw.ellipse(
        [cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer],
        outline=(32, 35, 31, 255),
        width=stroke,
    )

    # Four cardinal reticle ticks.
    tick_inner = r_outer * 0.72
    tick_outer = r_outer * 1.24
    tick_w = max(3, int(s * 0.036))
    for angle_deg in (0, 90, 180, 270):
        rad = math.radians(angle_deg)
        x0 = cx + math.cos(rad) * tick_inner
        y0 = cy + math.sin(rad) * tick_inner
        x1 = cx + math.cos(rad) * tick_outer
        y1 = cy + math.sin(rad) * tick_outer
        draw.line([(x0, y0), (x1, y1)], fill=(32, 35, 31, 255), width=tick_w)

    # Center vermilion-orange grounding dot (#A53C12).
    r_dot = s * 0.095
    draw.ellipse(
        [cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot],
        fill=(165, 60, 18, 255),
    )

    return img.resize((size, size), Image.Resampling.LANCZOS)

specs = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]
for filename, px in specs:
    render_icon(px).save(out_dir / filename, format="PNG")
PY
  iconutil -c icns "${ICONSET_DIR}" -o "${OUT_APP}/Contents/Resources/AppIcon.icns"
fi
rm -rf "$(dirname "${ICONSET_DIR}")"

cat <<'PLIST' > "${OUT_APP}/Contents/Info.plist"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>Pip</string>
  <key>CFBundleExecutable</key>
  <string>PipApp</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>com.pip.desktop</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Pip</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.3.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSPrincipalClass</key>
  <string>NSApplication</string>
  <!--
    No privacy usage descriptions: the Agentic Chat app never captures the screen,
    posts synthetic input or sends Apple Events, so it declares no Screen
    Recording / Accessibility / Automation purpose strings.
  -->
</dict>
</plist>
PLIST

# Launch configuration read by PipChatEngineManager: where to find the repo and
# the interpreter that runs `python -m pip_chat.daemon`, plus the provider endpoint
# that seeds the runtime config on a first launch (the Settings pane's persisted
# value wins from the second launch onwards).
cat <<JSON > "${OUT_APP}/Contents/Resources/pip-config.json"
{
  "repo_root": "${REPO_ROOT}",
  "python_path": "${PYTHON_BIN}",
  "chat_base_url": "http://127.0.0.1:11434/v1"
}
JSON

echo "[Pip] Ad-hoc signing ${OUT_APP}..."
codesign --force --deep --sign - --identifier "com.pip.desktop" "${OUT_APP}" >/dev/null 2>&1 || true

echo "[Pip] Built bundle: ${OUT_APP}"
