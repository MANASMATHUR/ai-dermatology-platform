from __future__ import annotations

import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request

MAX_URL_LENGTH = 2048
MAX_RESPONSE_BYTES = 512_000
REQUEST_TIMEOUT_SECONDS = 8
MAX_REDIRECTS = 3
SAFE_USER_AGENT = "GlowUpProductAnalyzer/1.0"
METADATA_IP = ipaddress.ip_address("169.254.169.254")
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml")


class URLSafetyError(ValueError):
    """Raised when a URL is not safe for backend fetching."""


def validate_public_url(raw_url: str) -> urllib.parse.ParseResult:
    if len(raw_url) > MAX_URL_LENGTH:
        raise URLSafetyError("Product URL is too long.")
    parsed = urllib.parse.urlparse(raw_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise URLSafetyError("Only http and https product URLs are supported.")
    if parsed.username or parsed.password:
        raise URLSafetyError("Product URL must not include credentials.")
    if not parsed.hostname:
        raise URLSafetyError("Product URL host is missing.")
    _assert_public_hostname(parsed.hostname)
    return parsed


def parse_url_for_metadata(raw_url: str) -> urllib.parse.ParseResult:
    if len(raw_url) > MAX_URL_LENGTH:
        raise URLSafetyError("Product URL is too long.")
    parsed = urllib.parse.urlparse(raw_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise URLSafetyError("Only http and https product URLs are supported.")
    if parsed.username or parsed.password:
        raise URLSafetyError("Product URL must not include credentials.")
    if not parsed.hostname:
        raise URLSafetyError("Product URL host is missing.")
    host = parsed.hostname.rstrip(".").lower()
    if host in {"localhost", "metadata.google.internal"}:
        raise URLSafetyError("Only public product URLs are supported.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return parsed
    if (
        address == METADATA_IP
        or address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    ):
        raise URLSafetyError("Only public product URLs are supported.")
    return parsed


def fetch_public_html(raw_url: str) -> tuple[str, str, str]:
    parsed = validate_public_url(raw_url)
    redirect_handler = _LimitedRedirectHandler()
    opener = urllib.request.build_opener(redirect_handler)
    request = urllib.request.Request(
        parsed.geturl(),
        headers={"User-Agent": SAFE_USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
    )
    with opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        final_url = response.geturl()
        final_parsed = validate_public_url(final_url)
        content_type = response.headers.get("content-type", "").lower()
        if not any(allowed in content_type for allowed in ALLOWED_CONTENT_TYPES):
            raise URLSafetyError("Product URL did not return a supported HTML page.")
        raw = response.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raw = raw[:MAX_RESPONSE_BYTES]
    return raw.decode("utf-8", errors="ignore"), final_url, final_parsed.hostname or ""


def _assert_public_hostname(hostname: str) -> None:
    host = hostname.rstrip(".").lower()
    if host in {"localhost", "metadata.google.internal"}:
        raise URLSafetyError("Only public product URLs are supported.")
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise URLSafetyError("Product URL host could not be resolved.") from exc
        addresses = list({ipaddress.ip_address(info[4][0]) for info in infos})
    for address in addresses:
        if (
            address == METADATA_IP
            or address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_multicast
            or address.is_reserved
            or address.is_unspecified
        ):
            raise URLSafetyError("Only public product URLs are supported.")


class _LimitedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self) -> None:
        self.redirect_count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        self.redirect_count += 1
        if self.redirect_count > MAX_REDIRECTS:
            raise urllib.error.HTTPError(newurl, code, "Too many redirects", headers, fp)
        parsed = validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, parsed.geturl())
