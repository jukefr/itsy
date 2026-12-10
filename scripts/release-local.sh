#!/usr/bin/env bash
# Build portable Linux (static musl) and Windows (static-CRT MSVC via cargo-xwin)
# release archives locally in Podman without GitHub Actions, generate a unified
# SHA256SUMS.txt, and optionally upload them to a GitHub Release.
#
# Usage:
#   ./scripts/release-local.sh              # build both targets into /tmp/itsy-release-vX.Y.Z
#   ./scripts/release-local.sh --publish    # build and upload assets to GitHub Release vX.Y.Z
set -euo pipefail

REPO="jukefr/itsy"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PUBLISH=0
OUT_DIR=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --publish) PUBLISH=1; shift ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,9p' "$0" | sed 's/^# \?//'
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

VERSION="v$(awk -F'"' '/^version =/{print $2; exit}' Cargo.toml)"
OUT_DIR="${OUT_DIR:-/tmp/itsy-release-${VERSION}}"
mkdir -p "$OUT_DIR" "$HOME/.cargo/registry" "$HOME/.cache/cargo-xwin"

LINUX_ASSET="itsy-${VERSION}-x86_64-unknown-linux-musl.tar.gz"
WIN_ASSET="itsy-${VERSION}-x86_64-pc-windows-msvc.zip"

echo "==> Building static Linux musl binary (${VERSION})..."
podman run --rm \
    -v "$ROOT:/src:Z" -w /src \
    -v "$HOME/.cargo/registry:/usr/local/cargo/registry:Z" \
    docker.io/library/rust:alpine \
    sh -c 'apk add --no-cache musl-dev gcc >/dev/null && RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target x86_64-unknown-linux-musl'

LINUX_BIN="$ROOT/target/x86_64-unknown-linux-musl/release/itsy"
file "$LINUX_BIN"
"$LINUX_BIN" --version
tar -czf "${OUT_DIR}/${LINUX_ASSET}" -C "$(dirname "$LINUX_BIN")" itsy

echo "==> Building static-CRT Windows MSVC binary (${VERSION})..."
podman run --rm \
    -v "$ROOT:/src:Z" -w /src \
    -v "$HOME/.cargo/registry:/usr/local/cargo/registry:Z" \
    -v "$HOME/.cache/cargo-xwin:/root/.cache/cargo-xwin:Z" \
    ghcr.io/rust-cross/cargo-xwin:latest \
    sh -c 'RUSTFLAGS="-C target-feature=+crt-static" cargo xwin build --release --target x86_64-pc-windows-msvc'

WIN_BIN="$ROOT/target/x86_64-pc-windows-msvc/release/itsy.exe"
file "$WIN_BIN"
rm -f "${OUT_DIR}/${WIN_ASSET}"
(cd "$(dirname "$WIN_BIN")" && zip -q -9 "${OUT_DIR}/${WIN_ASSET}" itsy.exe)

echo "==> Writing unified SHA256SUMS.txt..."
(
    cd "$OUT_DIR"
    sha256sum "${LINUX_ASSET}" "${WIN_ASSET}" > SHA256SUMS.txt
    sha256sum -c SHA256SUMS.txt
    cat SHA256SUMS.txt
)

if [ "$PUBLISH" -eq 1 ]; then
    echo "==> Publishing assets to GitHub Release ${VERSION} (${REPO})..."
    if gh release view "${VERSION}" -R "${REPO}" >/dev/null 2>&1; then
        gh release upload "${VERSION}" -R "${REPO}" --clobber \
            "${OUT_DIR}/${LINUX_ASSET}" \
            "${OUT_DIR}/${WIN_ASSET}" \
            "${OUT_DIR}/SHA256SUMS.txt"
    else
        gh release create "${VERSION}" -R "${REPO}" \
            --title "${VERSION}" \
            --generate-notes \
            "${OUT_DIR}/${LINUX_ASSET}" \
            "${OUT_DIR}/${WIN_ASSET}" \
            "${OUT_DIR}/SHA256SUMS.txt"
    fi
fi

echo "==> Done: ${OUT_DIR}"
