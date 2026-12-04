---
name: static-musl-release
description: >-
  Build the portable static Linux `x86_64-unknown-linux-musl` itsy binary in
  Podman (`rust:alpine`) and package GitHub Release tarballs with
  `SHA256SUMS.txt`. Use when preparing a Linux release, testing `install.sh` or
  `crates/itsy/src/updater.rs`, or building a container-portable binary.
---

# Static Linux musl Build and Release Packaging

Build a fully static `x86_64-unknown-linux-musl` binary so `itsy` runs across arbitrary Linux distros and older container glibc environments (including Terminal-Bench 2.1).

## Build Static musl Binary
Run inside rootless Podman against `rust:alpine` (reuses `$HOME/.cargo/registry`):

```bash
podman run --rm \
  -v "$PWD:/src:Z" -w /src \
  -v "$HOME/.cargo/registry:/usr/local/cargo/registry:Z" \
  docker.io/library/rust:alpine \
  sh -c 'apk add --no-cache musl-dev gcc && RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target x86_64-unknown-linux-musl'
```

Output binary: `target/x86_64-unknown-linux-musl/release/itsy`.

## Release Asset Contract
Both `install.sh` and `crates/itsy/src/updater.rs` (`select_newer_release`, `verify_sha256`) expect GitHub Release assets named:
- Tarball: `itsy-v<X.Y.Z>-x86_64-unknown-linux-musl.tar.gz` containing the `itsy` binary.
- Checksums: `SHA256SUMS.txt` in GNU `sha256sum` format (`<hex>  <tarball_name>`).

Package locally before attaching to a release:
```bash
VERSION="v$(awk -F'"' '/^version =/{print $2; exit}' Cargo.toml)"
ASSET="itsy-${VERSION}-x86_64-unknown-linux-musl.tar.gz"
tar -czf "/tmp/${ASSET}" -C target/x86_64-unknown-linux-musl/release itsy
(cd /tmp && sha256sum "${ASSET}" > SHA256SUMS.txt)
```

## Verification
- Confirm static linking and CLI smoke check:
  ```bash
  file target/x86_64-unknown-linux-musl/release/itsy
  ./target/x86_64-unknown-linux-musl/release/itsy --version
  ```
- Run updater tests: `cargo test -p itsy updater`
