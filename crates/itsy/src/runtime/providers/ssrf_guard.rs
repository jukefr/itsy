//! Endpoint and outbound URL SSRF guard.
//!
//! Uses structured [`std::net::IpAddr`] inspection (including IPv4-mapped IPv6
//! `::ffff:0:0/96`, IPv4-compatible `::/96`, NAT64 `64:ff9b::/96`, IPv6
//! link-local `fe80::/10`, ULA `fc00::/7`, CGNAT `100.64.0.0/10`, and AWS
//! IPv6 metadata `fd00:ec2::254`) and origin (scheme + host + port) allowlist
//! comparison. Closes upstream smallcode SSRF bypass #39 (`cec7894`).

use std::env;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use url::{Host, Url};

/// True if `v4` is a metadata, link-local, CGNAT, unspecified, or reserved IP
/// that must never be reached regardless of public-endpoint settings.
pub fn is_always_blocked_v4(v4: Ipv4Addr) -> bool {
    let [a, b, _, _] = v4.octets();
    v4.is_link_local() // 169.254.0.0/16 (includes AWS/GCP/Azure IMDS 169.254.169.254)
        || (a == 100 && (64..=127).contains(&b)) // CGNAT 100.64.0.0/10 (incl. Alibaba IMDS)
        || a == 0 // 0.0.0.0/8 (unspecified / routes to localhost on Linux)
        || v4.is_broadcast()
        || v4.is_multicast()
        || v4.is_documentation()
}

/// Extract an embedded IPv4 address from IPv4-mapped (`::ffff:a.b.c.d`),
/// IPv4-compatible (`::a.b.c.d`, excluding `::` and `::1`), or NAT64
/// well-known prefix (`64:ff9b::a.b.c.d`) IPv6 addresses.
fn embedded_ipv4(v6: Ipv6Addr) -> Option<Ipv4Addr> {
    if let Some(v4) = v6.to_ipv4_mapped() {
        return Some(v4);
    }
    let segs = v6.segments();
    // NAT64 well-known prefix 64:ff9b::/96
    if segs[0] == 0x0064 && segs[1] == 0xff9b && segs[2..6] == [0, 0, 0, 0] {
        return Some(Ipv4Addr::new(
            (segs[6] >> 8) as u8,
            (segs[6] & 0xff) as u8,
            (segs[7] >> 8) as u8,
            (segs[7] & 0xff) as u8,
        ));
    }
    // Deprecated IPv4-compatible `::a.b.c.d` (avoid mapping `::` or `::1` as v4)
    if !v6.is_unspecified() && !v6.is_loopback() {
        if let Some(v4) = v6.to_ipv4() {
            return Some(v4);
        }
    }
    None
}

/// True if `ip` is always blocked (metadata, link-local, unspecified, CGNAT,
/// multicast, or an IPv6 alias wrapping such an IPv4).
pub fn is_always_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_always_blocked_v4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = embedded_ipv4(v6) {
                if is_always_blocked_v4(v4) {
                    return true;
                }
            }
            let segs = v6.segments();
            let is_link_local = (segs[0] & 0xffc0) == 0xfe80; // fe80::/10
            let is_aws_imds_v6 = segs == [0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254];
            v6.is_unspecified() || v6.is_multicast() || is_link_local || is_aws_imds_v6
        }
    }
}

/// True if `ip` is a loopback address (`127.0.0.0/8`, `::1`, or IPv6-wrapped loopback).
pub fn is_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback() || embedded_ipv4(v6).is_some_and(|v4| v4.is_loopback())
        }
    }
}

/// True if `ip` is RFC1918 private IPv4, IPv6 ULA (`fc00::/7`), or IPv6-wrapped RFC1918.
pub fn is_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_private(),
        IpAddr::V6(v6) => {
            let is_ula = (v6.segments()[0] & 0xfe00) == 0xfc00;
            is_ula || embedded_ipv4(v6).is_some_and(|v4| v4.is_private())
        }
    }
}

/// True if `ip` must be blocked for general outbound web fetching (always-blocked,
/// loopback, or private).
pub fn is_blocked_for_web_fetch(ip: IpAddr) -> bool {
    is_always_blocked_ip(ip) || is_loopback_ip(ip) || is_private_ip(ip)
}

fn parse_host_ip(host: &str) -> Option<IpAddr> {
    let trimmed = host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']');
    trimmed.parse::<IpAddr>().ok()
}

fn strip_trailing_dot_lower(host: &str) -> String {
    host.trim().trim_end_matches('.').to_ascii_lowercase()
}

pub fn is_loopback(host: &str) -> bool {
    if let Some(ip) = parse_host_ip(host) {
        return is_loopback_ip(ip);
    }
    let h = strip_trailing_dot_lower(host);
    h == "localhost" || h.ends_with(".localhost")
}

pub fn is_rfc1918(host: &str) -> bool {
    parse_host_ip(host).is_some_and(is_private_ip)
}

pub fn is_always_blocked(host: &str) -> bool {
    if let Some(ip) = parse_host_ip(host) {
        return is_always_blocked_ip(ip);
    }
    let h = strip_trailing_dot_lower(host);
    matches!(
        h.as_str(),
        "metadata.google.internal" | "metadata.goog" | "metadata" | "instance-data"
    )
}

fn origin_of(url: &Url) -> String {
    match (url.scheme(), url.host_str(), url.port()) {
        (scheme, Some(host), Some(port)) => format!("{scheme}://{host}:{port}"),
        (scheme, Some(host), None) => format!("{scheme}://{host}"),
        _ => url.as_str().to_string(),
    }
}

/// Validate a parsed `Url` host against `is_always_blocked`.
pub fn url_is_always_blocked(url: &Url) -> bool {
    match url.host() {
        Some(Host::Ipv4(v4)) => is_always_blocked_ip(IpAddr::V4(v4)),
        Some(Host::Ipv6(v6)) => is_always_blocked_ip(IpAddr::V6(v6)),
        Some(Host::Domain(d)) => is_always_blocked(d),
        None => true,
    }
}

/// Validate a parsed `Url` host as loopback or private (RFC1918 / IPv6 ULA).
pub fn url_is_local_or_private(url: &Url) -> bool {
    match url.host() {
        Some(Host::Ipv4(v4)) => is_loopback_ip(IpAddr::V4(v4)) || is_private_ip(IpAddr::V4(v4)),
        Some(Host::Ipv6(v6)) => is_loopback_ip(IpAddr::V6(v6)) || is_private_ip(IpAddr::V6(v6)),
        Some(Host::Domain(d)) => is_loopback(d) || is_rfc1918(d),
        None => false,
    }
}

pub fn assert_endpoint_allowed(endpoint: &str) -> Result<(), String> {
    let (allow_public, configured_base) = {
        let s = crate::settings::get();
        (s.allow_public_endpoints, s.base_url.clone())
    };
    assert_endpoint_allowed_with_config(endpoint, allow_public, Some(&configured_base))
}

fn assert_endpoint_allowed_with_config(
    endpoint: &str,
    allow_public: bool,
    configured_base_url: Option<&str>,
) -> Result<(), String> {
    let display = crate::config::redact_url_credentials(endpoint);
    let url = Url::parse(endpoint).map_err(|_| format!("Invalid endpoint URL: {display}"))?;
    if url.scheme() != "http" && url.scheme() != "https" {
        return Err(format!("Endpoint must use http(s): {display}"));
    }
    if url_is_always_blocked(&url) {
        return Err(format!(
            "Endpoint {display} targets a metadata/link-local address; refusing."
        ));
    }
    if allow_public || env::var("LLM_ALLOW_PUBLIC_ENDPOINTS").ok().as_deref() == Some("1") {
        return Ok(());
    }
    let want_origin = origin_of(&url);
    // Allow helper/prompt calls targeting the user's explicitly configured
    // primary LLM endpoint origin (metadata/link-local hosts were already
    // rejected unconditionally above).
    if let Some(primary) = configured_base_url {
        let trimmed = primary.trim();
        if !trimmed.is_empty() {
            let norm = crate::config::normalize_base_url(trimmed);
            if let Ok(primary_url) = Url::parse(&norm) {
                if origin_of(&primary_url) == want_origin {
                    return Ok(());
                }
            }
        }
    }
    let allow = env::var("LLM_ENDPOINT_ALLOWLIST").unwrap_or_default();
    for raw in allow.split(',') {
        let entry = raw.trim();
        if entry.is_empty() {
            continue;
        }
        if let Ok(allow_url) = Url::parse(entry) {
            if origin_of(&allow_url) == want_origin {
                return Ok(());
            }
        }
    }
    if url_is_local_or_private(&url) {
        return Ok(());
    }
    Err(format!(
        "Endpoint {display} is not in LLM_ENDPOINT_ALLOWLIST and is not a private host. \
         Set `[security].allow_public_endpoints = true` or LLM_ALLOW_PUBLIC_ENDPOINTS=1 to permit."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aws_metadata_ip_is_always_blocked() {
        assert!(is_always_blocked("169.254.169.254"));
        let r = assert_endpoint_allowed("http://169.254.169.254/latest/meta-data");
        assert!(r.is_err());
        assert!(r.unwrap_err().contains("metadata"));
    }

    #[test]
    fn gcp_metadata_host_is_always_blocked() {
        assert!(is_always_blocked("metadata.google.internal"));
        assert!(is_always_blocked("metadata.google.internal."));
        assert!(is_always_blocked("metadata.goog"));
        assert!(is_always_blocked("metadata"));
        assert!(assert_endpoint_allowed("http://metadata.google.internal/").is_err());
        assert!(assert_endpoint_allowed("http://metadata.google.internal./").is_err());
    }

    #[test]
    fn ipv4_mapped_and_compat_ipv6_metadata_is_always_blocked() {
        for url in [
            "http://[::ffff:169.254.169.254]/latest/meta-data",
            "http://[::ffff:a9fe:a9fe]/latest/meta-data",
            "http://[0:0:0:0:0:ffff:169.254.169.254]/",
            "http://[::169.254.169.254]/",
            "http://[64:ff9b::169.254.169.254]/",
            "http://[::ffff:100.64.0.1]/",
            "http://[::ffff:0.0.0.0]/",
            "http://[::]/",
            "http://[fe80::1]/",
            "http://[fd00:ec2::254]/",
            "http://[fd00:0ec2::254]/",
        ] {
            let r = assert_endpoint_allowed(url);
            assert!(r.is_err(), "expected {url} to be blocked; got {r:?}");
        }
    }

    #[test]
    fn link_local_range_is_blocked() {
        assert!(is_always_blocked("169.254.1.2"));
        assert!(is_always_blocked("169.254.0.0"));
        assert!(is_always_blocked("169.254.255.255"));
    }

    #[test]
    fn cgnat_range_is_blocked() {
        assert!(is_always_blocked("100.64.0.1"));
        assert!(is_always_blocked("100.127.255.255"));
        assert!(!is_always_blocked("100.63.255.255"));
        assert!(!is_always_blocked("100.128.0.1"));
    }

    #[test]
    fn zero_block_is_blocked() {
        assert!(is_always_blocked("0.0.0.0"));
        assert!(is_always_blocked("0.1.2.3"));
    }

    #[test]
    fn loopback_recognition() {
        assert!(is_loopback("127.0.0.1"));
        assert!(is_loopback("127.1.1.1"));
        assert!(is_loopback("localhost"));
        assert!(is_loopback("localhost."));
        assert!(is_loopback("sub.localhost"));
        assert!(is_loopback("::1"));
        assert!(is_loopback("[::1]"));
        assert!(is_loopback("[::ffff:127.0.0.1]"));
        assert!(!is_loopback("128.0.0.1"));
        assert!(!is_loopback("127.example.com"));
    }

    #[test]
    fn rfc1918_recognition() {
        assert!(is_rfc1918("10.0.0.1"));
        assert!(is_rfc1918("10.255.255.255"));
        assert!(is_rfc1918("172.16.0.1"));
        assert!(is_rfc1918("172.31.255.255"));
        assert!(is_rfc1918("192.168.1.1"));
        assert!(is_rfc1918("[::ffff:10.0.0.1]"));
        assert!(is_rfc1918("[fc00::1]"));

        assert!(!is_rfc1918("172.15.0.1"));
        assert!(!is_rfc1918("172.32.0.1"));
        assert!(!is_rfc1918("11.0.0.1"));
        assert!(!is_rfc1918("8.8.8.8"));
    }

    #[test]
    fn loopback_endpoint_allowed_by_default() {
        let r = assert_endpoint_allowed("http://127.0.0.1:8080/v1");
        assert!(r.is_ok(), "IPv4 loopback must be allowed; got {r:?}");
        let r6 = assert_endpoint_allowed("http://[::1]:8080/v1");
        assert!(r6.is_ok(), "IPv6 loopback must be allowed; got {r6:?}");
    }

    #[test]
    fn domain_starting_with_127_is_not_treated_as_loopback() {
        assert!(!is_loopback("127.example.com"));
    }

    #[test]
    fn invalid_url_rejected() {
        assert!(assert_endpoint_allowed("not a url").is_err());
        assert!(assert_endpoint_allowed("").is_err());
    }

    #[test]
    fn non_http_scheme_rejected() {
        let r = assert_endpoint_allowed("file:///etc/passwd");
        assert!(r.is_err());
        assert!(r.unwrap_err().contains("http(s)"));
    }

    #[test]
    fn origin_omits_default_port() {
        let u = Url::parse("https://api.example.com/v1").unwrap();
        assert_eq!(origin_of(&u), "https://api.example.com");
        let u2 = Url::parse("https://api.example.com:8443/v1").unwrap();
        assert_eq!(origin_of(&u2), "https://api.example.com:8443");
    }

    #[test]
    fn assert_endpoint_allowed_redacts_url_credentials_in_errors() {
        let err = assert_endpoint_allowed("http://alice:topsecretpw@169.254.169.254/v1").unwrap_err();
        assert!(
            !err.contains("topsecretpw"),
            "URL credentials must be redacted in SSRF errors; got: {err}"
        );
    }

    #[test]
    fn configured_cloud_primary_origin_is_permitted_while_unconfigured_and_metadata_stay_blocked() {
        let primary = Some("https://api.openai.com/v1");
        assert!(
            assert_endpoint_allowed_with_config("https://api.openai.com/v1/chat/completions", false, primary).is_ok(),
            "configured primary cloud endpoint origin must be allowed for helper prompts"
        );
        assert!(
            assert_endpoint_allowed_with_config("https://evil.example.com/v1", false, primary).is_err(),
            "arbitrary unconfigured public host must remain rejected"
        );
        assert!(
            assert_endpoint_allowed_with_config(
                "http://169.254.169.254/latest/meta-data",
                false,
                Some("http://169.254.169.254"),
            )
            .is_err(),
            "metadata address must remain blocked even if configured as primary base_url"
        );
    }
}
