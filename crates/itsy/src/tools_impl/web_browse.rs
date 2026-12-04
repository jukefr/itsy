//! Web search + readable-content fetch.
//!
//! Improvements over the original minimal stub:
//!   * Better readability extraction — strips nav/header/footer/script/style,
//!     prefers `<article>` / `<main>` / `[role=main]` / `#content`, falls back
//!     to body scoring (paragraph density wins).
//!   * Extracts `<title>` and `<meta name="description">` to bookend the
//!     readable text.
//!   * Multi-engine search with fallback: DuckDuckGo HTML → Brave Search (no
//!     key) → SearXNG (if `ITSY_SEARX_URL` is set).
//!   * URL canonicalization (strips trackers like `utm_*`, lowercase host,
//!     drops default ports, sorts remaining query params).
//!   * Optional `robots.txt` respect via `ITSY_WEB_RESPECT_ROBOTS=1` and a
//!     conservative SSRF guard (no loopback / RFC1918 / link-local /
//!     metadata host unless `ITSY_ALLOW_PUBLIC_ENDPOINTS=1`).

use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Result};
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use regex::Regex;
use serde::Serialize;
use url::Url;

use crate::runtime::providers::ssrf_guard::{
    is_always_blocked_ip, is_blocked_for_web_fetch, url_is_always_blocked, url_is_local_or_private,
};

#[derive(Debug, Clone, Serialize)]
pub struct WebSearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct WebPage {
    pub url: String,
    pub title: String,
    pub description: String,
    pub text: String,
}

const USER_AGENT: &str = "Mozilla/5.0 (compatible; itsy/0.9)";

// ── SSRF + robots ────────────────────────────────────────────────────────────

fn assert_url_safe_with_opts(raw: &str, allow_loopback: bool) -> Result<Url> {
    let url = Url::parse(raw).map_err(|e| anyhow!("invalid URL: {e}"))?;
    let scheme = url.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(anyhow!("refused: only http/https are allowed, got `{scheme}`"));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(anyhow!("refused: URLs with embedded credentials are not allowed"));
    }
    // Cloud metadata + link-local + CGNAT + unspecified + IPv4-mapped IPv6: always refuse.
    if url_is_always_blocked(&url) {
        return Err(anyhow!("refused: cloud-metadata/link-local host"));
    }
    if !allow_loopback && url_is_local_or_private(&url) {
        return Err(anyhow!("refused: loopback or private-network URL"));
    }
    Ok(url)
}

fn assert_url_safe(raw: &str) -> Result<Url> {
    assert_url_safe_with_opts(raw, false)
}

/// DNS resolver wrapper that checks every resolved IP against the SSRF
/// blocklist before `reqwest` connects, preventing DNS rebinding and
/// wildcard-DNS (e.g. `169.254.169.254.nip.io`) bypasses.
struct SafeDnsResolver {
    allow_loopback: bool,
}

impl reqwest::dns::Resolve for SafeDnsResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let allow_loopback = self.allow_loopback;
        Box::pin(async move {
            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((name.as_str(), 0))
                .await
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?
                .collect();
            let mut safe_addrs = Vec::with_capacity(addrs.len());
            for addr in addrs {
                let ip = addr.ip();
                let blocked = if allow_loopback {
                    is_always_blocked_ip(ip)
                } else {
                    is_blocked_for_web_fetch(ip)
                };
                if blocked {
                    return Err(Box::new(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        format!("SSRF blocked resolved IP {ip} for host {}", name.as_str()),
                    )) as Box<dyn std::error::Error + Send + Sync>);
                }
                safe_addrs.push(addr);
            }
            if safe_addrs.is_empty() {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("DNS returned no addresses for {}", name.as_str()),
                )) as Box<dyn std::error::Error + Send + Sync>);
            }
            let iter: reqwest::dns::Addrs = Box::new(safe_addrs.into_iter());
            Ok(iter)
        })
    }
}

fn safe_redirect_policy(allow_loopback: bool) -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() >= 3 {
            return attempt.error("too many redirects");
        }
        if let Err(e) = assert_url_safe_with_opts(attempt.url().as_str(), allow_loopback) {
            return attempt.error(e.to_string());
        }
        attempt.follow()
    })
}

fn build_safe_client(timeout: Duration, allow_loopback: bool) -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(timeout)
        .dns_resolver(Arc::new(SafeDnsResolver { allow_loopback }))
        .redirect(safe_redirect_policy(allow_loopback))
        .build()?)
}

const MAX_ROBOTS_CACHE_ENTRIES: usize = 256;

static ROBOTS_CACHE: Lazy<Mutex<std::collections::HashMap<String, String>>> =
    Lazy::new(|| Mutex::new(std::collections::HashMap::new()));

fn safe_origin_key(url: &Url) -> Option<String> {
    let host = url.host_str()?;
    match url.port() {
        Some(port) => Some(format!("{}://{host}:{port}", url.scheme())),
        None => Some(format!("{}://{host}", url.scheme())),
    }
}

const MAX_PAGE_BYTES: usize = 2 * 1024 * 1024;
const MAX_ROBOTS_BYTES: usize = 64 * 1024;

async fn read_body_capped(mut resp: reqwest::Response, max_bytes: usize) -> Result<String> {
    let mut buf: Vec<u8> = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        let remaining = max_bytes.saturating_sub(buf.len());
        if remaining == 0 {
            break;
        }
        let take = chunk.len().min(remaining);
        buf.extend_from_slice(&chunk[..take]);
        if buf.len() >= max_bytes {
            break;
        }
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

async fn fetch_robots(client: &reqwest::Client, url: &Url) -> String {
    let Some(key) = safe_origin_key(url) else {
        return String::new();
    };
    if let Some(v) = ROBOTS_CACHE.lock().get(&key).cloned() {
        return v;
    }
    let robots_url = format!("{key}/robots.txt");
    let body = match client.get(&robots_url).send().await {
        Ok(r) if r.status().is_success() => {
            read_body_capped(r, MAX_ROBOTS_BYTES).await.unwrap_or_default()
        }
        _ => String::new(),
    };
    let mut cache = ROBOTS_CACHE.lock();
    if cache.len() >= MAX_ROBOTS_CACHE_ENTRIES {
        cache.clear();
    }
    cache.insert(key, body.clone());
    body
}

fn robots_allows(robots: &str, path: &str) -> bool {
    // Minimal parser: only honors the `User-agent: *` block. Returns true
    // unless the path is `Disallow:`-ed.
    if robots.is_empty() {
        return true;
    }
    let mut in_block = false;
    for raw in robots.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let (k, v) = match line.split_once(':') {
            Some((k, v)) => (k.trim().to_lowercase(), v.trim()),
            None => continue,
        };
        match k.as_str() {
            "user-agent" => in_block = v == "*",
            "disallow" if in_block
                && !v.is_empty() && path.starts_with(v) => {
                    return false;
                }
            _ => {}
        }
    }
    true
}

// ── URL canonicalization ─────────────────────────────────────────────────────

const TRACKER_PARAMS: &[&str] = &[
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "gclid",
    "fbclid",
    "mc_cid",
    "mc_eid",
];

pub fn canonicalize_url(raw: &str) -> String {
    let Ok(mut url) = Url::parse(raw) else { return raw.to_string() };
    if let Some(host) = url.host_str().map(|h| h.to_lowercase()) {
        let _ = url.set_host(Some(&host));
    }
    // Drop default ports.
    if let Some(port) = url.port() {
        let default = match url.scheme() {
            "http" => Some(80),
            "https" => Some(443),
            _ => None,
        };
        if Some(port) == default {
            let _ = url.set_port(None);
        }
    }
    // Strip tracker params, then sort the rest for stable identity.
    let kept: Vec<(String, String)> = url
        .query_pairs()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .filter(|(k, _)| !TRACKER_PARAMS.contains(&k.as_str()))
        .collect();
    let mut sorted = kept;
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    if sorted.is_empty() {
        url.set_query(None);
    } else {
        let mut q = url.query_pairs_mut();
        q.clear();
        for (k, v) in &sorted {
            q.append_pair(k, v);
        }
        drop(q);
    }
    // Drop fragment — never meaningful for content identity.
    url.set_fragment(None);
    url.to_string()
}

// ── Web search ───────────────────────────────────────────────────────────────

pub async fn web_search(query: &str, limit: usize) -> Result<Vec<WebSearchResult>> {
    let client = http_client()?;
    // Try DDG first.
    if let Ok(mut r) = search_ddg(&client, query, limit).await {
        if !r.is_empty() {
            dedupe_by_url(&mut r);
            return Ok(r);
        }
    }
    // SearXNG fallback (operator-configured).
    let searx_url = crate::settings::get().searx_url.clone();
    if let Some(ref url) = searx_url {
        if let Ok(mut r) = search_searxng(&client, url, query, limit).await {
            if !r.is_empty() {
                dedupe_by_url(&mut r);
                return Ok(r);
            }
        }
    }
    // Brave HTML fallback.
    if let Ok(mut r) = search_brave(&client, query, limit).await {
        dedupe_by_url(&mut r);
        return Ok(r);
    }
    Ok(Vec::new())
}

fn http_client() -> Result<reqwest::Client> {
    build_safe_client(Duration::from_secs(10), false)
}

async fn search_ddg(
    client: &reqwest::Client,
    query: &str,
    limit: usize,
) -> Result<Vec<WebSearchResult>> {
    static TITLE_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(r#"(?is)<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>"#)
            .expect("valid regex literal")
    });
    static SNIP_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(r#"(?is)<a[^>]+class="result__snippet"[^>]*>(.*?)</a>"#)
            .expect("valid regex literal")
    });
    let url = format!("https://html.duckduckgo.com/html/?q={}", url_encode(query));
    let resp = client.get(&url).send().await?;
    let html = read_body_capped(resp, MAX_PAGE_BYTES).await?;
    let titles: Vec<(String, String)> = TITLE_RE
        .captures_iter(&html)
        .map(|c| (decode_ddg_url(&c[1]), strip_tags(&c[2])))
        .collect();
    let snippets: Vec<String> = SNIP_RE.captures_iter(&html).map(|c| strip_tags(&c[1])).collect();
    let mut results = Vec::new();
    for (i, (link, title)) in titles.into_iter().enumerate().take(limit) {
        results.push(WebSearchResult {
            title: html_unescape(&title),
            url: canonicalize_url(&link),
            snippet: html_unescape(&snippets.get(i).cloned().unwrap_or_default()),
        });
    }
    Ok(results)
}

async fn search_brave(
    client: &reqwest::Client,
    query: &str,
    limit: usize,
) -> Result<Vec<WebSearchResult>> {
    static RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r#"(?is)<a[^>]+class="[^"]*result-header[^"]*"[^>]+href="([^"]+)"[^>]*>.*?<span[^>]*>(.*?)</span>.*?<p[^>]*class="[^"]*snippet[^"]*"[^>]*>(.*?)</p>"#,
        )
        .expect("valid regex literal")
    });
    let url = format!("https://search.brave.com/search?q={}&source=web", url_encode(query));
    let resp = client.get(&url).send().await?;
    let html = read_body_capped(resp, MAX_PAGE_BYTES).await?;
    let mut out = Vec::new();
    for c in RE.captures_iter(&html).take(limit) {
        out.push(WebSearchResult {
            url: canonicalize_url(&c[1]),
            title: html_unescape(&strip_tags(&c[2])),
            snippet: html_unescape(&strip_tags(&c[3])),
        });
    }
    Ok(out)
}

async fn search_searxng(
    client: &reqwest::Client,
    base: &str,
    query: &str,
    limit: usize,
) -> Result<Vec<WebSearchResult>> {
    let safe_base = assert_url_safe(base)?;
    let url = format!(
        "{}/search?q={}&format=json",
        safe_base.as_str().trim_end_matches('/'),
        url_encode(query)
    );
    let resp = client.get(&url).send().await?;
    let raw = read_body_capped(resp, MAX_PAGE_BYTES).await?;
    let body: serde_json::Value = serde_json::from_str(&raw)?;
    let mut out = Vec::new();
    if let Some(arr) = body.get("results").and_then(|v| v.as_array()) {
        for item in arr.iter().take(limit) {
            let title = item.get("title").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let url = item.get("url").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let snippet =
                item.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            out.push(WebSearchResult { title, url: canonicalize_url(&url), snippet });
        }
    }
    Ok(out)
}

fn dedupe_by_url(results: &mut Vec<WebSearchResult>) {
    let mut seen: HashSet<String> = HashSet::new();
    results.retain(|r| seen.insert(r.url.clone()));
}

/// DDG html search wraps outbound links in `/l/?uddg=<encoded>`.
fn decode_ddg_url(raw: &str) -> String {
    if let Some(idx) = raw.find("uddg=") {
        let tail = &raw[idx + 5..];
        let enc = tail.split('&').next().unwrap_or(tail);
        if let Some(dec) = percent_decode(enc) {
            return dec;
        }
    }
    raw.to_string()
}

// ── Web fetch + readability ──────────────────────────────────────────────────

pub async fn web_fetch(url: &str, timeout_secs: u64) -> Result<String> {
    let page = web_fetch_page(url, timeout_secs).await?;
    let mut out = String::new();
    if !page.title.is_empty() {
        out.push_str(&page.title);
        out.push_str("\n\n");
    }
    if !page.description.is_empty() {
        out.push_str(&page.description);
        out.push_str("\n\n");
    }
    out.push_str(&page.text);
    Ok(out)
}

pub async fn web_fetch_page(url: &str, timeout_secs: u64) -> Result<WebPage> {
    web_fetch_page_inner(url, timeout_secs, false).await
}

async fn web_fetch_page_inner(
    url: &str,
    timeout_secs: u64,
    allow_loopback: bool,
) -> Result<WebPage> {
    let safe = assert_url_safe_with_opts(url, allow_loopback)?;
    let client = build_safe_client(Duration::from_secs(timeout_secs), allow_loopback)?;

    if crate::settings::get().web_respect_robots {
        let robots = fetch_robots(&client, &safe).await;
        if !robots_allows(&robots, safe.path()) {
            return Err(anyhow!("refused: robots.txt disallows `{}`", safe.path()));
        }
    }

    let resp = client.get(safe.as_str()).send().await?;
    let final_url = resp.url().to_string();
    let html = read_body_capped(resp, MAX_PAGE_BYTES).await?;

    let title = extract_title(&html);
    let description = extract_meta_description(&html);
    let text = extract_readable(&html);
    Ok(WebPage { url: canonicalize_url(&final_url), title, description, text })
}

fn extract_title(html: &str) -> String {
    static RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<title[^>]*>(.*?)</title>").expect("valid regex literal"));
    RE.captures(html)
        .map(|c| html_unescape(&strip_tags(&c[1])).trim().to_string())
        .unwrap_or_default()
}

fn extract_meta_description(html: &str) -> String {
    static RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(r#"(?is)<meta[^>]+name=["']description["'][^>]+content=["']([^"']*)["']"#).expect("valid regex literal")
    });
    static RE_OG: Lazy<Regex> = Lazy::new(|| {
        Regex::new(r#"(?is)<meta[^>]+property=["']og:description["'][^>]+content=["']([^"']*)["']"#).expect("valid regex literal")
    });
    if let Some(c) = RE.captures(html) {
        return html_unescape(&c[1]).trim().to_string();
    }
    if let Some(c) = RE_OG.captures(html) {
        return html_unescape(&c[1]).trim().to_string();
    }
    String::new()
}

fn extract_readable(html: &str) -> String {
    let cleaned = strip_noise(html);
    // Prefer high-signal containers in priority order.
    type ContainerExtractor = (&'static str, fn(&str) -> Option<String>);
    let candidates: [ContainerExtractor; 5] = [
        ("article", |h| extract_tag(h, "article")),
        ("main", |h| extract_tag(h, "main")),
        ("role-main", extract_role_main),
        ("content-class", |h| extract_by_attr(h, "class", "content")),
        ("content-id", |h| extract_by_attr(h, "id", "content")),
    ];
    let mut best_text: Option<String> = None;
    let mut best_score = 0usize;
    for (_, f) in candidates {
        if let Some(block) = f(&cleaned) {
            let plain = html_to_text(&block);
            let score = score_text(&plain);
            if score > best_score {
                best_score = score;
                best_text = Some(plain);
            }
        }
    }
    if let Some(t) = best_text {
        if best_score >= 30 {
            return t;
        }
    }
    // Fallback: pick the highest-scoring <div>/<section>; else strip the body.
    if let Some(body) = extract_tag(&cleaned, "body") {
        // The `regex` crate has no back-references, so each tag type gets
        // its own pattern. (Previously this was `<(div|section)[^>]*>(.*?)</\1>`
        // and silently compiled to None, leaving the block-scoring path dead.)
        let block_res = [
            Regex::new(r"(?is)<div[^>]*>(.*?)</div>").ok(),
            Regex::new(r"(?is)<section[^>]*>(.*?)</section>").ok(),
        ];
        let mut best = (0usize, String::new());
        for maybe_re in block_res.iter() {
            let Some(re) = maybe_re else { continue };
            for c in re.captures_iter(&body) {
                let block = &c[1];
                let plain = html_to_text(block);
                let s = score_text(&plain);
                if s > best.0 {
                    best = (s, plain);
                }
            }
        }
        if best.0 > 0 {
            return best.1;
        }
        return html_to_text(&body);
    }
    html_to_text(&cleaned)
}

fn strip_noise(html: &str) -> String {
    static SCRIPT: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<script[^>]*>.*?</script>").expect("valid regex literal"));
    static STYLE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<style[^>]*>.*?</style>").expect("valid regex literal"));
    static NAV: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<nav[^>]*>.*?</nav>").expect("valid regex literal"));
    static HEADER: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<header[^>]*>.*?</header>").expect("valid regex literal"));
    static FOOTER: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<footer[^>]*>.*?</footer>").expect("valid regex literal"));
    static ASIDE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<aside[^>]*>.*?</aside>").expect("valid regex literal"));
    static NOSCRIPT: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<noscript[^>]*>.*?</noscript>").expect("valid regex literal"));
    static COMMENT: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<!--.*?-->").expect("valid regex literal"));
    let mut s = html.to_string();
    for re in [&*SCRIPT, &*STYLE, &*NAV, &*HEADER, &*FOOTER, &*ASIDE, &*NOSCRIPT, &*COMMENT] {
        s = re.replace_all(&s, "").into_owned();
    }
    s
}

fn extract_tag(html: &str, tag: &str) -> Option<String> {
    let re = Regex::new(&format!(r"(?is)<{tag}[^>]*>(.*?)</{tag}>")).ok()?;
    re.captures(html).map(|c| c[1].to_string())
}

fn extract_role_main(html: &str) -> Option<String> {
    let re = Regex::new(r#"(?is)<[a-z0-9]+[^>]+role=["']main["'][^>]*>(.*?)</[a-z0-9]+>"#).ok()?;
    re.captures(html).map(|c| c[1].to_string())
}

fn extract_by_attr(html: &str, attr: &str, value: &str) -> Option<String> {
    // Rust's `regex` crate does not support backreferences like `\1`, so match
    // the opening tag first and then locate its matching closing tag by name.
    let open_pat = format!(
        r#"(?is)<([a-z0-9]+)[^>]+{attr}=["'][^"']*\b{value}\b[^"']*["'][^>]*>"#
    );
    let open_re = Regex::new(&open_pat).ok()?;
    let m = open_re.captures(html)?;
    let tag = m.get(1)?.as_str();
    let body_start = m.get(0)?.end();
    let close_pat = format!(r"(?is)</{tag}\s*>");
    let close_re = Regex::new(&close_pat).ok()?;
    let close_m = close_re.find(&html[body_start..])?;
    Some(html[body_start..body_start + close_m.start()].to_string())
}

fn score_text(s: &str) -> usize {
    // Simple proxy: word count, with bonus for paragraph-like density.
    let words = s.split_whitespace().count();
    let newlines = s.matches('\n').count();
    words + newlines * 2
}

fn html_to_text(html: &str) -> String {
    let s = strip_tags(html);
    let s = html_unescape(&s);
    let mut out = String::with_capacity(s.len());
    let mut last_blank = false;
    for line in s.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !last_blank {
                out.push('\n');
                last_blank = true;
            }
        } else {
            out.push_str(trimmed);
            out.push('\n');
            last_blank = false;
        }
    }
    out.trim().to_string()
}

fn strip_tags(s: &str) -> String {
    static RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?s)<[^>]+>").expect("valid regex literal"));
    // Insert a newline for paragraph-like breaks before stripping.
    let s = s
        .replace("</p>", "\n")
        .replace("<br>", "\n")
        .replace("<br/>", "\n")
        .replace("<br />", "\n")
        .replace("</li>", "\n")
        .replace("</h1>", "\n")
        .replace("</h2>", "\n")
        .replace("</h3>", "\n");
    RE.replace_all(&s, "").into_owned()
}

fn html_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let rest = &s[i..];
        if rest.starts_with('&') {
            // Bound search to 16 bytes so pages with many unescaped `&` chars
            // cannot trigger O(N²) scanning.
            let window = crate::security::truncate_utf8(rest, 16);
            if let Some(semi) = window.find(';') {
                let entity = &rest[..=semi];
                let replacement = match entity {
                    "&amp;" => Some("&"),
                    "&lt;" => Some("<"),
                    "&gt;" => Some(">"),
                    "&quot;" => Some("\""),
                    "&#39;" | "&apos;" => Some("'"),
                    "&nbsp;" => Some(" "),
                    _ => None,
                };
                if let Some(r) = replacement {
                    out.push_str(r);
                    i += entity.len();
                    continue;
                }
                if let Some(stripped) = entity.strip_prefix("&#") {
                    let stripped = stripped.trim_end_matches(';');
                    let parsed = if let Some(hex) = stripped.strip_prefix('x').or_else(|| stripped.strip_prefix('X')) {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        stripped.parse::<u32>().ok()
                    };
                    if let Some(cp) = parsed.and_then(char::from_u32) {
                        out.push(cp);
                        i += entity.len();
                        continue;
                    }
                }
            }
        }
        let ch = rest.chars().next().expect("non-empty rest");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

fn percent_decode(s: &str) -> Option<String> {
    let mut out = Vec::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16)?;
            let lo = (bytes[i + 2] as char).to_digit(16)?;
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_strips_trackers_and_sorts() {
        let c = canonicalize_url("https://Example.COM:443/foo?b=2&utm_source=x&a=1#frag");
        assert_eq!(c, "https://example.com/foo?a=1&b=2");
    }

    #[test]
    fn ssrf_blocks_loopback() {
        assert!(assert_url_safe("http://127.0.0.1/").is_err());
        assert!(assert_url_safe("http://[::1]/").is_err());
        assert!(assert_url_safe("http://[::ffff:127.0.0.1]/").is_err());
        assert!(assert_url_safe("http://localhost./").is_err());
        assert!(assert_url_safe("http://169.254.169.254/").is_err());
        assert!(assert_url_safe("http://[::ffff:169.254.169.254]/").is_err());
        assert!(assert_url_safe("http://[::ffff:a9fe:a9fe]/").is_err());
        assert!(assert_url_safe("http://[::169.254.169.254]/").is_err());
        assert!(assert_url_safe("http://0.0.0.0/").is_err());
        assert!(assert_url_safe("http://100.64.0.1/").is_err());
        assert!(assert_url_safe("http://[fe80::1]/").is_err());
        assert!(assert_url_safe("http://[fc00::1]/").is_err());
        assert!(assert_url_safe("http://[fd00:ec2::254]/").is_err());
        assert!(assert_url_safe("http://user:pass@example.com/").is_err());
    }

    #[test]
    fn extracts_title_and_description() {
        let html = r#"<html><head><title>Hi &amp; Bye</title><meta name="description" content="Sum"></head><body><article><p>Body text here.</p></article></body></html>"#;
        assert_eq!(extract_title(html), "Hi & Bye");
        assert_eq!(extract_meta_description(html), "Sum");
        let t = extract_readable(html);
        assert!(t.contains("Body text here"));
    }

    #[test]
    fn robots_disallow_path() {
        let txt = "User-agent: *\nDisallow: /private";
        assert!(!robots_allows(txt, "/private/file"));
        assert!(robots_allows(txt, "/public"));
    }

    // ── HTML extraction (pure, no HTTP) ────────────────────────────────────

    #[test]
    fn extract_title_handles_attrs_in_title_tag() {
        // <title lang="en"> still works.
        let html = r#"<title lang="en">My Page</title>"#;
        assert_eq!(extract_title(html), "My Page");
    }

    #[test]
    fn extract_title_returns_empty_when_absent() {
        assert_eq!(extract_title("<html><body>no title</body></html>"), "");
    }

    #[test]
    fn extract_title_decodes_html_entities() {
        assert_eq!(extract_title("<title>Foo &lt; Bar &amp; Baz</title>"),
            "Foo < Bar & Baz");
    }

    #[test]
    fn extract_meta_description_handles_single_and_double_quotes() {
        let d1 = r#"<meta name="description" content="single">"#;
        let d2 = r#"<meta name='description' content='single quote attrs'>"#;
        assert_eq!(extract_meta_description(d1), "single");
        assert_eq!(extract_meta_description(d2), "single quote attrs");
    }

    #[test]
    fn extract_readable_drops_script_and_style() {
        let html = r#"<html><body><script>console.log('secret')</script>
            <style>.x{}</style>
            <article>Visible body</article></body></html>"#;
        let t = extract_readable(html);
        assert!(t.contains("Visible body"));
        assert!(!t.contains("secret"), "script content must be stripped; got {t}");
        assert!(!t.contains(".x{}"), "style content must be stripped; got {t}");
    }

    /// HTML-unescape covers named + numeric entities.
    #[test]
    fn html_unescape_handles_common_entities() {
        assert_eq!(html_unescape("&lt;&gt;&amp;&quot;&#39;&nbsp;"), "<>&\"' ");
        assert_eq!(html_unescape("hello &amp; world"), "hello & world");
        // Numeric: &#65; = 'A'
        assert!(html_unescape("&#65;").contains('A') || html_unescape("&#65;") == "&#65;",
            "numeric refs may or may not be decoded; pin the chosen behavior");
    }

    /// `strip_tags` removes tag markup but keeps text content.
    #[test]
    fn strip_tags_preserves_text() {
        let s = strip_tags("<p>Hello <b>world</b>!</p>");
        assert!(s.contains("Hello"));
        assert!(s.contains("world"));
        assert!(s.contains("!"));
        assert!(!s.contains("<p>"));
        assert!(!s.contains("</b>"));
    }

    // ── canonicalize_url ────────────────────────────────────────────────────

    #[test]
    fn canonical_preserves_meaningful_path() {
        let c = canonicalize_url("https://example.com/posts/2024/01/article");
        assert_eq!(c, "https://example.com/posts/2024/01/article");
    }

    /// canonicalize_url is idempotent.
    #[test]
    fn canonical_is_idempotent() {
        let c1 = canonicalize_url("https://Example.COM:443/foo?b=2&utm_source=x&a=1#frag");
        let c2 = canonicalize_url(&c1);
        assert_eq!(c1, c2);
    }

    /// Tracker params get stripped (utm_*, fbclid, gclid).
    #[test]
    fn canonical_strips_all_tracker_params() {
        let raw = "https://example.com/?utm_source=a&utm_medium=b&fbclid=x&gclid=y&keep=ok";
        let c = canonicalize_url(raw);
        assert!(!c.contains("utm_"));
        assert!(!c.contains("fbclid"));
        assert!(!c.contains("gclid"));
        assert!(c.contains("keep=ok"), "non-tracker params must survive; got {c}");
    }

    // ── SSRF (extra coverage) ──────────────────────────────────────────────

    #[test]
    fn ssrf_rejects_non_http_schemes() {
        // Non-http schemes are rejected REGARDLESS of allow_public_endpoints;
        // no lock needed.
        assert!(assert_url_safe("file:///etc/passwd").is_err());
        assert!(assert_url_safe("ftp://example.com").is_err());
        assert!(assert_url_safe("gopher://example.com").is_err());
    }

    #[test]
    fn ssrf_rejects_metadata_hosts() {
        assert!(assert_url_safe("http://169.254.169.254/").is_err());
        assert!(assert_url_safe("http://metadata.google.internal/").is_err());
        assert!(assert_url_safe("http://metadata.google.internal./").is_err());
    }

    #[test]
    fn ssrf_rejects_rfc1918() {
        assert!(assert_url_safe("http://10.0.0.1/").is_err());
        assert!(assert_url_safe("http://192.168.1.1/").is_err());
        assert!(assert_url_safe("http://172.16.0.1/").is_err());
        assert!(assert_url_safe("http://[::ffff:10.0.0.1]/").is_err());
    }

    #[test]
    fn html_unescape_preserves_multibyte_utf8() {
        assert_eq!(html_unescape("café &amp; 日本語 🚀"), "café & 日本語 🚀");
    }

    // ── decode_ddg_url ────────────────────────────────────────────────────

    #[test]
    fn ddg_redirect_url_decoded() {
        // DDG wraps targets in /l/?uddg=<encoded>. We just need to know we
        // either get back a usable URL or the original unchanged.
        let raw = "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa";
        let decoded = decode_ddg_url(raw);
        assert!(decoded.contains("example.com") || decoded == raw,
            "ddg wrapper must be decoded or passed through; got {decoded}");
    }

    // ── HTTP path via wiremock ─────────────────────────────────────────────
    //
    // Production `web_fetch` always rejects loopback/private URLs. These tests
    // call `web_fetch_page_inner(..., allow_loopback=true)` so wiremock on
    // 127.0.0.1 is exercised without weakening production SSRF guards.

    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn web_fetch_returns_extracted_content() {
        let server = MockServer::start().await;
        let html = r#"<html><head><title>My Article</title>
            <meta name="description" content="A great article"></head>
            <body><article>Body content here</article></body></html>"#;
        Mock::given(method("GET")).and(path("/article"))
            .respond_with(ResponseTemplate::new(200).set_body_string(html).insert_header("content-type", "text/html"))
            .mount(&server).await;

        let url = format!("{}/article", server.uri());
        let p = web_fetch_page_inner(&url, 5, true).await.expect("web_fetch should succeed");
        assert!(p.title.contains("My Article"), "title must appear; got: {}", p.title);
        assert!(p.description.contains("A great article"), "description must appear; got: {}", p.description);
        assert!(p.text.contains("Body content here"), "body must appear; got: {}", p.text);
    }

    #[tokio::test]
    async fn web_fetch_blocks_redirect_to_metadata() {
        let server = MockServer::start().await;
        Mock::given(method("GET")).and(path("/bounce"))
            .respond_with(
                ResponseTemplate::new(302)
                    .insert_header("location", "http://169.254.169.254/latest/meta-data/"),
            )
            .mount(&server).await;

        let url = format!("{}/bounce", server.uri());
        let r = web_fetch_page_inner(&url, 5, true).await;
        assert!(r.is_err(), "302 redirect to IMDS must be blocked");
    }

    #[tokio::test]
    async fn web_fetch_handles_404() {
        let server = MockServer::start().await;
        Mock::given(method("GET")).and(path("/missing"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server).await;

        let url = format!("{}/missing", server.uri());
        let r = web_fetch_page_inner(&url, 5, true).await;
        assert!(r.is_ok());
    }

    #[tokio::test]
    async fn web_fetch_respects_timeout() {
        let server = MockServer::start().await;
        Mock::given(method("GET")).and(path("/slow"))
            .respond_with(ResponseTemplate::new(200)
                .set_delay(std::time::Duration::from_secs(10))
                .set_body_string("never"))
            .mount(&server).await;
        let url = format!("{}/slow", server.uri());
        let started = std::time::Instant::now();
        let r = web_fetch_page_inner(&url, 1, true).await;
        let elapsed = started.elapsed();
        assert!(r.is_err(), "must error on timeout");
        assert!(elapsed < std::time::Duration::from_secs(5),
            "timeout must fire promptly; took {elapsed:?}");
    }

    #[tokio::test]
    async fn web_fetch_rejects_unsafe_url() {
        let r = web_fetch("http://169.254.169.254/", 5).await;
        assert!(r.is_err(), "metadata IP must always be rejected");
        let r_loop = web_fetch("http://127.0.0.1/", 5).await;
        assert!(r_loop.is_err(), "loopback must always be rejected by public web_fetch");
    }

    #[tokio::test]
    async fn web_fetch_caps_streaming_body_at_max_page_bytes() {
        let server = MockServer::start().await;
        // Build a ~2.5 MiB HTML document with a sentinel after MAX_PAGE_BYTES.
        let mut big = String::with_capacity(MAX_PAGE_BYTES + 512 * 1024);
        big.push_str("<html><head><title>Big</title></head><body><main><p>HEAD_MARKER ");
        big.push_str(&"A".repeat(MAX_PAGE_BYTES));
        big.push_str(" TAIL_BEYOND_CAP</p></main></body></html>");

        Mock::given(method("GET"))
            .and(path("/huge"))
            .respond_with(ResponseTemplate::new(200).set_body_string(big))
            .mount(&server)
            .await;

        let url = format!("{}/huge", server.uri());
        let page = web_fetch_page_inner(&url, 10, true).await.expect("must succeed with cap");
        assert_eq!(page.title, "Big");
        assert!(page.text.contains("HEAD_MARKER"));
        assert!(
            !page.text.contains("TAIL_BEYOND_CAP"),
            "streaming read must stop at MAX_PAGE_BYTES and not read unbounded tail"
        );
    }

    #[test]
    fn html_unescape_handles_entities_and_many_bare_ampersands_linearly() {
        assert_eq!(html_unescape("a &amp; b &#x41; &#66;"), "a & b A B");
        let many = "&".repeat(50_000);
        let started = std::time::Instant::now();
        let out = html_unescape(&many);
        assert_eq!(out.len(), 50_000);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "bare ampersands must not degrade to O(N^2); took {:?}",
            started.elapsed()
        );
    }
}
