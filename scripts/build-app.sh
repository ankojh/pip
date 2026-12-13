#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
swift build
out="$(swift build --show-bin-path)"
app="$PWD/.build/Pip.app"
mkdir -p "$app/Contents/MacOS"
install -m 755 "$out/Pip" "$app/Contents/MacOS/Pip"
install -m 755 "$out/PipSurface" "$app/Contents/MacOS/PipSurface"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>dev.ankojh.pip</string>
    <key>CFBundleName</key><string>Pip</string>
    <key>CFBundleExecutable</key><string>Pip</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>CFBundleShortVersionString</key><string>0.1</string>
    <key>LSMinimumSystemVersion</key><string>15.0</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSPrincipalClass</key><string>NSApplication</string>
</dict>
</plist>
PLIST
plutil -lint "$app/Contents/Info.plist"
codesign --force --sign - "$app/Contents/MacOS/PipSurface"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
printf '%s\n' "$app"
