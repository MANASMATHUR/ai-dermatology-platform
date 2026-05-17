import { URL } from "url";

const BLOCKED_HOSTS = new Set([
  "localhost",
  "127.0.0.1",
  "::1",
  "0.0.0.0",
  "[::1]",
  "metadata.google.internal",
  "169.254.169.254",
]);

const BLOCKED_SCHEMES = new Set([
  "file:",
  "ftp:",
  "gopher:",
  "data:",
  "javascript:",
  "vbscript:",
]);

const PRIVATE_IP_RANGES = [
  /^10\./,
  /^172\.(1[6-9]|2\d|3[01])\./,
  /^192\.168\./,
  /^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\./,
  /^169\.254\./,
  /^fc00:/i,
  /^fe80:/i,
];

export interface UrlValidationResult {
  valid: boolean;
  reason?: string;
  sanitizedUrl?: string;
}

export function validateProductUrl(rawUrl: string): UrlValidationResult {
  if (!rawUrl || typeof rawUrl !== "string") {
    return { valid: false, reason: "URL is required" };
  }

  if (rawUrl.length > 2048) {
    return { valid: false, reason: "URL is too long" };
  }

  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return { valid: false, reason: "Invalid URL format" };
  }

  if (!["http:", "https:"].includes(parsed.protocol)) {
    return { valid: false, reason: `Scheme "${parsed.protocol}" is not allowed` };
  }

  if (BLOCKED_SCHEMES.has(parsed.protocol)) {
    return { valid: false, reason: "URL scheme is not allowed" };
  }

  const hostname = parsed.hostname.toLowerCase();

  if (BLOCKED_HOSTS.has(hostname)) {
    return { valid: false, reason: "URL points to a blocked host" };
  }

  for (const pattern of PRIVATE_IP_RANGES) {
    if (pattern.test(hostname)) {
      return { valid: false, reason: "URL points to a private or reserved address" };
    }
  }

  if (parsed.username || parsed.password) {
    return { valid: false, reason: "URL must not contain credentials" };
  }

  const sanitized = `${parsed.protocol}//${parsed.host}${parsed.pathname}${parsed.search}`;
  return { valid: true, sanitizedUrl: sanitized };
}
