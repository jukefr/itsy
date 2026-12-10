//! Self-updater backed by GitHub Releases.
//!
//! Checks `jukefr/itsy` releases for a newer SemVer tag with a matching
//! prebuilt Linux tarball or Windows zip archive, verifies its SHA-256 digest
//! against `SHA256SUMS.txt` and ELF/PE header, smoke-tests `--version`, and
//! atomically swaps the installed binary via a sibling temp file + `rename`
//! (avoiding `ETXTBSY` on Linux and locked-exe replacement errors on Windows).

use std::cmp::Ordering;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokio::process::Command;

const DEFAULT_RELEASES_API: &str = "https://api.github.com/repos/jukefr/itsy/releases";

/// Metadata about an available newer release on GitHub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateInfo {
    pub current_version: String,
    pub latest_version: String,
    pub tag: String,
    pub asset_url: String,
    pub asset_name: String,
    pub sha256_url: Option<String>,
    pub release_url: String,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre: Vec<PreIdent>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreIdent {
    Num(u64),
    Str(String),
}

impl Ord for PreIdent {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (PreIdent::Num(a), PreIdent::Num(b)) => a.cmp(b),
            (PreIdent::Num(_), PreIdent::Str(_)) => Ordering::Less,
            (PreIdent::Str(_), PreIdent::Num(_)) => Ordering::Greater,
            (PreIdent::Str(a), PreIdent::Str(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for PreIdent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        self.major
            .cmp(&other.major)
            .then_with(|| self.minor.cmp(&other.minor))
            .then_with(|| self.patch.cmp(&other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => self.pre.cmp(&other.pre),
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl SemVer {
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let no_prefix = trimmed
            .strip_prefix('v')
            .or_else(|| trimmed.strip_prefix('V'))
            .unwrap_or(trimmed);
        let no_build = no_prefix.split('+').next()?;
        let (core, pre_str) = match no_build.split_once('-') {
            Some((c, p)) => (c, Some(p)),
            None => (no_build, None),
        };
        let mut parts = core.split('.');
        let major = parts.next()?.parse::<u64>().ok()?;
        let minor = parts.next()?.parse::<u64>().ok()?;
        let patch = parts.next()?.parse::<u64>().ok()?;
        if parts.next().is_some() {
            return None;
        }
        let pre = match pre_str {
            None => Vec::new(),
            Some(p) => {
                if p.is_empty() {
                    return None;
                }
                let mut idents = Vec::new();
                for ident in p.split('.') {
                    if ident.is_empty() {
                        return None;
                    }
                    if let Ok(n) = ident.parse::<u64>() {
                        idents.push(PreIdent::Num(n));
                    } else {
                        idents.push(PreIdent::Str(ident.to_string()));
                    }
                }
                idents
            }
        };
        Some(Self {
            major,
            minor,
            patch,
            pre,
        })
    }
}

#[derive(Debug, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

#[derive(Debug, Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
}

/// Ordered candidate target triples for the running platform. Prefers static
/// `musl` binaries on Linux (falling back to `gnu`) and `msvc` on Windows
/// (falling back to `gnu`).
pub fn preferred_target_triples() -> &'static [&'static str] {
    if cfg!(target_os = "linux") {
        match std::env::consts::ARCH {
            "x86_64" => &["x86_64-unknown-linux-musl", "x86_64-unknown-linux-gnu"],
            "aarch64" => &["aarch64-unknown-linux-musl", "aarch64-unknown-linux-gnu"],
            _ => &[],
        }
    } else if cfg!(target_os = "windows") {
        match std::env::consts::ARCH {
            "x86_64" => &["x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu"],
            "aarch64" => &["aarch64-pc-windows-msvc"],
            _ => &[],
        }
    } else {
        &[]
    }
}

/// Parse GitHub Releases JSON and select the highest non-draft release newer
/// than `current_version` that carries an asset matching any triple in `targets`.
pub fn select_newer_release(
    releases_json: &str,
    current_version: &str,
    targets: &[&str],
) -> Result<Option<UpdateInfo>> {
    if targets.is_empty() {
        return Ok(None);
    }
    let current = SemVer::parse(current_version)
        .with_context(|| format!("invalid current itsy version '{current_version}'"))?;
    let releases: Vec<GitHubRelease> =
        serde_json::from_str(releases_json).context("failed to parse GitHub releases JSON")?;

    let mut newer_releases: Vec<(SemVer, GitHubRelease)> = releases
        .into_iter()
        .filter_map(|rel| {
            if rel.draft {
                return None;
            }
            let ver = SemVer::parse(&rel.tag_name)?;
            if ver <= current {
                return None;
            }
            Some((ver, rel))
        })
        .collect();

    newer_releases.sort_by(|a, b| b.0.cmp(&a.0));

    fn find_matching_asset<'a>(rel: &'a GitHubRelease, targets: &[&str]) -> Option<&'a GitHubAsset> {
        for target in targets {
            let exts: &[&str] = if target.contains("windows") {
                &[".zip", ".tar.gz"]
            } else {
                &[".tar.gz"]
            };
            for ext in exts {
                let suffix = format!("{target}{ext}");
                if let Some(a) = rel
                    .assets
                    .iter()
                    .find(|a| a.name.ends_with(&suffix) && !a.browser_download_url.is_empty())
                {
                    return Some(a);
                }
            }
        }
        None
    }

    let Some(idx) = newer_releases
        .iter()
        .position(|(_, rel)| find_matching_asset(rel, targets).is_some())
    else {
        return Ok(None);
    };

    let (best_ver, best_rel) = &newer_releases[idx];
    let asset = find_matching_asset(best_rel, targets).expect("asset checked above");

    let sha256_url = best_rel
        .assets
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("SHA256SUMS.txt"))
        .map(|a| a.browser_download_url.clone());

    let latest_version = best_rel
        .tag_name
        .strip_prefix('v')
        .or_else(|| best_rel.tag_name.strip_prefix('V'))
        .unwrap_or(&best_rel.tag_name)
        .to_string();

    let included: Vec<&GitHubRelease> = newer_releases
        .iter()
        .filter(|(v, _)| v <= best_ver)
        .map(|(_, r)| r)
        .collect();
    let multi_release = included.len() > 1;
    let mut notes = Vec::new();
    for rel in included {
        let mut items = extract_release_notes(rel.body.as_deref().unwrap_or_default());
        if multi_release {
            items.truncate(2);
            let short_tag = rel.tag_name.trim_start_matches(['v', 'V']);
            for item in items {
                notes.push(format!("[v{short_tag}] {item}"));
            }
        } else {
            notes.extend(items);
        }
        if notes.len() >= 8 {
            notes.truncate(8);
            break;
        }
    }

    Ok(Some(UpdateInfo {
        current_version: current_version.trim_start_matches(['v', 'V']).to_string(),
        latest_version,
        tag: best_rel.tag_name.clone(),
        asset_url: asset.browser_download_url.clone(),
        asset_name: asset.name.clone(),
        sha256_url,
        release_url: best_rel.html_url.clone(),
        notes,
    }))
}

fn extract_release_notes(body: &str) -> Vec<String> {
    let mut bullets = Vec::new();
    let mut fallback = Vec::new();
    let mut in_code_block = false;
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.starts_with("```") {
            in_code_block = !in_code_block;
            continue;
        }
        if in_code_block
            || line.is_empty()
            || line.starts_with('#')
            || line.starts_with("---")
            || line.starts_with('>')
            || line.starts_with("curl ")
        {
            continue;
        }
        let is_bullet =
            line.starts_with("- ") || line.starts_with("* ") || line.starts_with("• ");
        let stripped = line
            .strip_prefix("- ")
            .or_else(|| line.strip_prefix("* "))
            .or_else(|| line.strip_prefix("• "))
            .unwrap_or(line)
            .trim();
        let cleaned = clean_markdown_inline(stripped);
        if cleaned.is_empty() || cleaned.to_ascii_lowercase().starts_with("full changelog:") {
            continue;
        }
        let concise = first_sentence_if_long(&cleaned, 110);
        if is_bullet {
            bullets.push(concise);
        } else {
            fallback.push(concise);
        }
    }
    let mut out = if !bullets.is_empty() { bullets } else { fallback };
    out.truncate(8);
    out
}

fn clean_markdown_inline(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(open_br) = rest.find('[') {
        out.push_str(&rest[..open_br]);
        let after_br = &rest[open_br + 1..];
        if let Some(mid) = after_br.find("](") {
            if let Some(close_par) = after_br[mid + 2..].find(')') {
                out.push_str(&after_br[..mid]);
                rest = &after_br[mid + 2 + close_par + 1..];
                continue;
            }
        }
        out.push('[');
        rest = after_br;
    }
    out.push_str(rest);
    out.replace("**", "")
        .replace("__", "")
        .replace('`', "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn first_sentence_if_long(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    if let Some(idx) = s.find(". ") {
        if idx >= 18 {
            return s[..idx].to_string();
        }
    }
    s.to_string()
}

fn http_client(timeout_secs: u64) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(timeout_secs))
        .user_agent(format!("itsy/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .context("failed to initialize HTTP client for updater")
}

/// Query GitHub Releases for a newer version of `itsy`.
pub async fn check_github_releases(current_version: &str) -> Result<Option<UpdateInfo>> {
    let targets = preferred_target_triples();
    if targets.is_empty() {
        return Ok(None);
    }
    let url = std::env::var("ITSY_UPDATE_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_RELEASES_API.to_string());

    let client = http_client(12)?;
    let resp = client
        .get(&url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .context("failed to reach GitHub Releases API")?;

    if !resp.status().is_success() {
        bail!("GitHub Releases API returned HTTP {}", resp.status());
    }
    let body = resp.text().await.context("failed to read releases response")?;
    select_newer_release(&body, current_version, targets)
}

/// Download the release archive, verify its SHA-256 checksum (when published),
/// smoke-test `--version`, and atomically replace `target_exe`.
pub async fn download_and_install_update(info: &UpdateInfo, target_exe: &Path) -> Result<PathBuf> {
    let target_dir = target_exe
        .parent()
        .context("cannot determine install directory of running itsy binary")?;

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let work_tmp = tempfile::Builder::new()
        .prefix("itsy-update-")
        .tempdir()
        .context("failed to create secure update temp dir")?;
    let work_dir = work_tmp.path().to_path_buf();

    let safe_asset_name = Path::new(&info.asset_name)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty() && *n == info.asset_name)
        .with_context(|| format!("invalid release asset name: {:?}", info.asset_name))?;
    let tarball_path = work_dir.join(safe_asset_name);
    download_to_file(&info.asset_url, &tarball_path).await?;

    if let Some(sums_url) = &info.sha256_url {
        let sums_path = work_dir.join("SHA256SUMS.txt");
        download_to_file(sums_url, &sums_path).await?;
        verify_sha256(&tarball_path, &sums_path, safe_asset_name)?;
    }

    let extract_dir = work_dir.join("extract");
    std::fs::create_dir_all(&extract_dir)?;
    extract_release_archive(&tarball_path, safe_asset_name, &extract_dir).await?;

    let extracted_bin = find_extracted_binary(&extract_dir)
        .context("itsy executable not found inside downloaded release archive")?;
    #[cfg(target_os = "windows")]
    verify_pe_executable(&extracted_bin)?;
    #[cfg(not(target_os = "windows"))]
    verify_elf_executable(&extracted_bin)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&extracted_bin, std::fs::Permissions::from_mode(0o755))?;
    }

    // Smoke-test the downloaded binary before replacing the installed executable.
    let mut smoke_cmd = Command::new(&extracted_bin);
    smoke_cmd
        .arg("--version")
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    let smoke = tokio::time::timeout(Duration::from_secs(10), smoke_cmd.output())
        .await
        .context("downloaded itsy binary --version check timed out")?
        .context("failed to verify downloaded itsy executable")?;
    if !smoke.status.success() {
        bail!(
            "downloaded itsy binary failed --version check (status {})",
            smoke.status
        );
    }

    // Atomic replacement via sibling temp file avoids ETXTBSY on Linux; on
    // Windows a running `.exe` cannot be overwritten directly, so rename it to
    // `.old` first and swap the staged binary into place.
    let staged_name = if cfg!(target_os = "windows") {
        format!(".itsy.update.{}.{stamp}.exe", std::process::id())
    } else {
        format!(".itsy.update.{}.{stamp}", std::process::id())
    };
    let staged_path = target_dir.join(staged_name);
    if let Err(e) = std::fs::copy(&extracted_bin, &staged_path) {
        if e.kind() == std::io::ErrorKind::PermissionDenied {
            bail!("Cannot write to {} (permission denied)", target_dir.display());
        }
        return Err(e).with_context(|| {
            format!("failed to stage updated binary in {}", target_dir.display())
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = std::fs::set_permissions(&staged_path, std::fs::Permissions::from_mode(0o755)) {
            let _ = std::fs::remove_file(&staged_path);
            return Err(e.into());
        }
        if let Err(e) = std::fs::rename(&staged_path, target_exe) {
            let _ = std::fs::remove_file(&staged_path);
            if e.kind() == std::io::ErrorKind::PermissionDenied {
                bail!("Cannot overwrite {} (permission denied)", target_exe.display());
            }
            return Err(e).with_context(|| format!("failed to replace {}", target_exe.display()));
        }
    }
    #[cfg(not(unix))]
    {
        let backup_path = target_exe.with_extension("exe.old");
        let _ = std::fs::remove_file(&backup_path);
        let moved_old = target_exe.exists() && std::fs::rename(target_exe, &backup_path).is_ok();
        if let Err(e) = std::fs::rename(&staged_path, target_exe) {
            let _ = std::fs::remove_file(&staged_path);
            if moved_old {
                let _ = std::fs::rename(&backup_path, target_exe);
            }
            if e.kind() == std::io::ErrorKind::PermissionDenied {
                bail!("Cannot overwrite {} (permission denied)", target_exe.display());
            }
            return Err(e).with_context(|| format!("failed to replace {}", target_exe.display()));
        }
        let _ = std::fs::remove_file(&backup_path);
    }

    Ok(target_exe.to_path_buf())
}

async fn extract_release_archive(
    archive_path: &Path,
    asset_name: &str,
    extract_dir: &Path,
) -> Result<()> {
    let is_zip = asset_name.ends_with(".zip");
    let mut tar_cmd = Command::new("tar");
    if is_zip {
        tar_cmd.arg("-xf");
    } else {
        tar_cmd.arg("-xzf");
    }
    tar_cmd
        .arg(archive_path)
        .arg("-C")
        .arg(extract_dir)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    let tar_res = tokio::time::timeout(Duration::from_secs(60), tar_cmd.output()).await;
    match tar_res {
        Ok(Ok(out)) if out.status.success() => return Ok(()),
        Ok(Ok(out)) if !is_zip => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            bail!("failed to extract release archive: {}", stderr.trim());
        }
        Err(_) if !is_zip => bail!("tar extraction timed out"),
        Ok(Err(e)) if !is_zip => {
            return Err(e).context("failed to run tar to unpack release archive");
        }
        _ => {}
    }

    // Fallback for `.zip` when `tar` lacks zip support (e.g. older Windows / GNU tar).
    #[cfg(target_os = "windows")]
    {
        let mut ps_cmd = Command::new("powershell");
        ps_cmd
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Expand-Archive -LiteralPath $args[0] -DestinationPath $args[1] -Force",
            ])
            .arg(archive_path)
            .arg(extract_dir)
            .stdin(std::process::Stdio::null())
            .kill_on_drop(true);
        let ps_out = tokio::time::timeout(Duration::from_secs(60), ps_cmd.output())
            .await
            .context("Expand-Archive extraction timed out")?
            .context("failed to run PowerShell Expand-Archive to unpack release zip")?;
        if !ps_out.status.success() {
            let stderr = String::from_utf8_lossy(&ps_out.stderr);
            bail!("failed to extract release zip: {}", stderr.trim());
        }
        return Ok(());
    }

    #[cfg(not(target_os = "windows"))]
    {
        let mut unzip_cmd = Command::new("unzip");
        unzip_cmd
            .arg("-qo")
            .arg(archive_path)
            .arg("-d")
            .arg(extract_dir)
            .stdin(std::process::Stdio::null())
            .kill_on_drop(true);
        let unzip_out = tokio::time::timeout(Duration::from_secs(60), unzip_cmd.output())
            .await
            .context("unzip extraction timed out")?
            .context("failed to run unzip to unpack release zip")?;
        if !unzip_out.status.success() {
            let stderr = String::from_utf8_lossy(&unzip_out.stderr);
            bail!("failed to extract release zip: {}", stderr.trim());
        }
        Ok(())
    }
}

async fn download_to_file(url: &str, dest: &Path) -> Result<()> {
    let client = http_client(120)?;
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("failed to download {url}"))?;
    if !resp.status().is_success() {
        bail!("download failed with HTTP {} for {url}", resp.status());
    }
    let bytes = resp.bytes().await.context("failed to read download body")?;
    std::fs::write(dest, &bytes)
        .with_context(|| format!("failed to write {}", dest.display()))?;
    Ok(())
}

/// Pure-Rust SHA-256 verification against a GNU-style `SHA256SUMS.txt` file.
pub fn verify_sha256(tarball_path: &Path, sums_path: &Path, asset_name: &str) -> Result<()> {
    let sums_raw = std::fs::read_to_string(sums_path).context("failed to read SHA256SUMS.txt")?;
    let expected = sums_raw.lines().find_map(|line| {
        let mut parts = line.split_whitespace();
        let digest = parts.next()?;
        let name = parts.next()?.trim_start_matches('*');
        if name == asset_name {
            Some(digest.to_ascii_lowercase())
        } else {
            None
        }
    });
    let Some(expected_digest) = expected else {
        bail!("SHA256SUMS.txt does not contain checksum for {asset_name}");
    };

    let mut file = File::open(tarball_path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual_digest = format!("{:x}", hasher.finalize());
    if actual_digest != expected_digest {
        bail!("SHA-256 checksum mismatch for {asset_name}");
    }
    Ok(())
}

fn is_regular_non_symlink_file(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_file())
        .unwrap_or(false)
}

fn find_extracted_binary(dir: &Path) -> Option<PathBuf> {
    let bin_name = if cfg!(target_os = "windows") {
        "itsy.exe"
    } else {
        "itsy"
    };
    let direct = dir.join(bin_name);
    if is_regular_non_symlink_file(&direct) {
        return Some(direct);
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        let is_real_dir = std::fs::symlink_metadata(&path)
            .map(|m| m.file_type().is_dir())
            .unwrap_or(false);
        if is_real_dir {
            let nested = path.join(bin_name);
            if is_regular_non_symlink_file(&nested) {
                return Some(nested);
            }
        }
    }
    None
}

pub fn verify_elf_executable(path: &Path) -> Result<()> {
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() || meta.len() < 64 {
        bail!("downloaded itsy binary is incomplete or invalid");
    }
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    if &magic != b"\x7fELF" {
        bail!("downloaded itsy binary is not a valid Linux ELF executable");
    }
    Ok(())
}

pub fn verify_pe_executable(path: &Path) -> Result<()> {
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() || meta.len() < 64 {
        bail!("downloaded itsy binary is incomplete or invalid");
    }
    let mut f = File::open(path)?;
    let mut magic = [0u8; 2];
    f.read_exact(&mut magic)?;
    if &magic != b"MZ" {
        bail!("downloaded itsy binary is not a valid Windows PE executable");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_ordering_handles_prerelease_and_v_prefix() {
        let a = SemVer::parse("v0.1.0").unwrap();
        let b = SemVer::parse("0.2.0-rc.1").unwrap();
        let c = SemVer::parse("0.2.0").unwrap();
        assert!(a < b);
        assert!(b < c);
        assert!(SemVer::parse("not-a-version").is_none());
    }

    #[test]
    fn select_newer_release_prefers_musl_and_skips_drafts() {
        let json = r###"[
            {
                "tag_name": "v0.3.0",
                "draft": true,
                "html_url": "https://example.com/v0.3.0",
                "body": "- Draft change",
                "assets": [
                    { "name": "itsy-v0.3.0-x86_64-unknown-linux-musl.tar.gz", "browser_download_url": "https://example.com/draft.tar.gz" }
                ]
            },
            {
                "tag_name": "v0.2.0",
                "draft": false,
                "html_url": "https://example.com/v0.2.0",
                "body": "## Changes\n- Modern fullscreen TUI\n- Ollama 32k auto-detection\n",
                "assets": [
                    { "name": "itsy-v0.2.0-x86_64-unknown-linux-gnu.tar.gz", "browser_download_url": "https://example.com/gnu.tar.gz" },
                    { "name": "itsy-v0.2.0-x86_64-unknown-linux-musl.tar.gz", "browser_download_url": "https://example.com/musl.tar.gz" },
                    { "name": "SHA256SUMS.txt", "browser_download_url": "https://example.com/SHA256SUMS.txt" }
                ]
            }
        ]"###;
        let info = select_newer_release(
            json,
            "0.1.0",
            &["x86_64-unknown-linux-musl", "x86_64-unknown-linux-gnu"],
        )
        .unwrap()
        .expect("should find v0.2.0");
        assert_eq!(info.latest_version, "0.2.0");
        assert_eq!(info.asset_url, "https://example.com/musl.tar.gz");
        assert_eq!(info.notes, vec!["Modern fullscreen TUI", "Ollama 32k auto-detection"]);
    }

    #[test]
    fn select_newer_release_returns_none_when_current_is_latest() {
        let json = r#"[{
            "tag_name": "v0.2.0",
            "draft": false,
            "assets": [{ "name": "itsy-v0.2.0-x86_64-unknown-linux-musl.tar.gz", "browser_download_url": "https://example.com/musl.tar.gz" }]
        }]"#;
        let info = select_newer_release(json, "0.2.0", &["x86_64-unknown-linux-musl"]).unwrap();
        assert!(info.is_none());
    }

    #[test]
    fn verify_sha256_accepts_matching_digest_and_rejects_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("itsy.tar.gz");
        std::fs::write(&file, b"hello itsy").unwrap();
        let digest = format!("{:x}", Sha256::digest(b"hello itsy"));
        let sums = dir.path().join("SHA256SUMS.txt");
        std::fs::write(&sums, format!("{digest}  itsy.tar.gz\n")).unwrap();

        assert!(verify_sha256(&file, &sums, "itsy.tar.gz").is_ok());

        std::fs::write(&sums, "0000000000000000  itsy.tar.gz\n").unwrap();
        assert!(verify_sha256(&file, &sums, "itsy.tar.gz").is_err());
    }

    #[test]
    fn verify_elf_executable_checks_magic_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let good = dir.path().join("good");
        let mut bytes = vec![0x7f, b'E', b'L', b'F'];
        bytes.resize(128, 0);
        std::fs::write(&good, bytes).unwrap();
        assert!(verify_elf_executable(&good).is_ok());

        let bad = dir.path().join("bad");
        std::fs::write(&bad, vec![b'N'; 128]).unwrap();
        assert!(verify_elf_executable(&bad).is_err());
    }

    #[test]
    fn verify_pe_executable_checks_mz_magic() {
        let dir = tempfile::tempdir().unwrap();
        let good = dir.path().join("good.exe");
        let mut bytes = vec![b'M', b'Z'];
        bytes.resize(128, 0);
        std::fs::write(&good, bytes).unwrap();
        assert!(verify_pe_executable(&good).is_ok());

        let bad = dir.path().join("bad.exe");
        std::fs::write(&bad, vec![0x7f, b'E', b'L', b'F', 0, 0]).unwrap();
        assert!(verify_pe_executable(&bad).is_err());
    }

    #[test]
    fn select_newer_release_matches_windows_zip_assets() {
        let json = r###"[
            {
                "tag_name": "v0.2.11",
                "draft": false,
                "html_url": "https://example.com/v0.2.11",
                "body": "- Windows prebuilt binary\n",
                "assets": [
                    { "name": "itsy-v0.2.11-x86_64-unknown-linux-musl.tar.gz", "browser_download_url": "https://example.com/linux.tar.gz" },
                    { "name": "itsy-v0.2.11-x86_64-pc-windows-msvc.zip", "browser_download_url": "https://example.com/win.zip" },
                    { "name": "SHA256SUMS.txt", "browser_download_url": "https://example.com/SHA256SUMS.txt" }
                ]
            }
        ]"###;
        let info = select_newer_release(
            json,
            "0.2.10",
            &["x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu"],
        )
        .unwrap()
        .expect("should find Windows zip asset");
        assert_eq!(info.latest_version, "0.2.11");
        assert_eq!(info.asset_name, "itsy-v0.2.11-x86_64-pc-windows-msvc.zip");
        assert_eq!(info.asset_url, "https://example.com/win.zip");
        assert_eq!(
            info.sha256_url.as_deref(),
            Some("https://example.com/SHA256SUMS.txt")
        );
    }

    #[cfg(unix)]
    #[test]
    fn find_extracted_binary_rejects_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("evil");
        std::fs::write(&target, b"\x7fELFdummy").unwrap();
        std::os::unix::fs::symlink(&target, dir.path().join("itsy")).unwrap();
        assert!(
            find_extracted_binary(dir.path()).is_none(),
            "symlinked `itsy` inside release tarball must be rejected"
        );
    }
}
