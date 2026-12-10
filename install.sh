#!/usr/bin/env sh
set -eu

REPO="jukefr/itsy"
INSTALL_DIR="${ITSY_INSTALL_DIR:-${HOME}/.local/bin}"

os="$(uname -s)"
arch="$(uname -m)"

if [ "$os" != "Linux" ]; then
    case "$os" in
        MINGW*|MSYS*|CYGWIN*)
            echo "Detected Windows ($os). Run the PowerShell installer instead:" >&2
            echo "  irm https://raw.githubusercontent.com/${REPO}/main/install.ps1 | iex" >&2
            exit 1
            ;;
    esac
    echo "itsy install.sh supports Linux only (detected: $os)." >&2
    echo "Build from source instead:" >&2
    echo "  cargo install --git https://github.com/${REPO}.git --root ~/.local" >&2
    exit 1
fi

case "$arch" in
    x86_64|amd64)
        primary_target="x86_64-unknown-linux-musl"
        fallback_target="x86_64-unknown-linux-gnu"
        ;;
    aarch64|arm64)
        primary_target="aarch64-unknown-linux-musl"
        fallback_target="aarch64-unknown-linux-gnu"
        ;;
    *)
        echo "No prebuilt binary for $arch yet. Build from source instead:" >&2
        echo "  cargo install --git https://github.com/${REPO}.git --root ~/.local" >&2
        exit 1
        ;;
esac

if ! command -v curl >/dev/null 2>&1; then
    echo "error: curl is required to install itsy" >&2
    exit 1
fi

echo "Finding latest itsy release for ${arch}..."
releases_json="$(curl -fsSL -H "Accept: application/vnd.github+json" "https://api.github.com/repos/${REPO}/releases")"

find_asset() {
    printf '%s\n' "$releases_json" \
        | grep -o "https://github.com/${REPO}/releases/download/[^\"]*${1}\.tar\.gz" \
        | head -n 1 || true
}

asset_url="$(find_asset "$primary_target")"
if [ -z "$asset_url" ]; then
    asset_url="$(find_asset "$fallback_target")"
fi

if [ -z "$asset_url" ]; then
    echo "error: could not find a prebuilt release asset for ${arch} on GitHub" >&2
    exit 1
fi

tag="$(printf '%s' "$asset_url" | sed -n "s|.*/download/\([^/]*\)/.*|\1|p")"
tarball_name="$(basename "$asset_url")"
sums_url="$(dirname "$asset_url")/SHA256SUMS.txt"

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT INT TERM

echo "Downloading itsy ${tag}..."
curl -fL --progress-bar "$asset_url" -o "${tmp_dir}/${tarball_name}"

if command -v sha256sum >/dev/null 2>&1 && curl -fsSL "$sums_url" -o "${tmp_dir}/SHA256SUMS.txt" 2>/dev/null; then
    (cd "$tmp_dir" && grep " ${tarball_name}\$" SHA256SUMS.txt | sha256sum -c - >/dev/null)
fi

tar -xzf "${tmp_dir}/${tarball_name}" -C "$tmp_dir"
bin_src="$(find "$tmp_dir" -maxdepth 2 -type f -name itsy | head -n 1)"
if [ -z "$bin_src" ]; then
    echo "error: itsy binary not found inside archive" >&2
    exit 1
fi

mkdir -p "$INSTALL_DIR"
# Atomic rename avoids ETXTBSY if an older itsy process is currently open.
tmp_dest="${INSTALL_DIR}/.itsy.new.$$"
cp "$bin_src" "$tmp_dest"
chmod 755 "$tmp_dest"
mv -f "$tmp_dest" "${INSTALL_DIR}/itsy"

echo "Installed $("${INSTALL_DIR}/itsy" --version) to ${INSTALL_DIR}/itsy"

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo ""
        echo "Add ${INSTALL_DIR} to your PATH to run \`itsy\` from anywhere:"
        echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
        ;;
esac
