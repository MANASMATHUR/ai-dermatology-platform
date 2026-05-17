export interface UrlValidationResult {
  valid: boolean;
  reason?: string;
  sanitizedUrl?: string;
}

const BLOCKED_HOSTS = new Set([
  'localhost',
  '127.0.0.1',
  '::1',
  '0.0.0.0',
  '[::1]',
  '169.254.169.254',
  'metadata.google.internal',
  'metadata.google.internal.',
]);

const PRIVATE_RANGES = [
  /^10\./,
  /^172\.(1[6-9]|2\d|3[01])\./,
  /^192\.168\./,
  /^100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\./,
  /^169\.254\./,
  /^fc[0-9a-f][0-9a-f]:/i,
  /^fe80:/i,
];

const ALLOWED_SCHEMES = new Set(['http:', 'https:']);

export function validateProductUrl(rawUrl: string): UrlValidationResult {
  if (!rawUrl || typeof rawUrl !== 'string') {
    return { valid: false, reason: 'Please enter a product URL' };
  }

  const trimmed = rawUrl.trim();

  if (trimmed.length > 2048) {
    return { valid: false, reason: 'URL is too long' };
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { valid: false, reason: 'Please enter a valid URL (e.g. https://sephora.com/product/...)' };
  }

  if (!ALLOWED_SCHEMES.has(parsed.protocol)) {
    return { valid: false, reason: 'Only http:// and https:// URLs are supported' };
  }

  const hostname = parsed.hostname.toLowerCase().replace(/\.$/, '');

  if (BLOCKED_HOSTS.has(hostname)) {
    return { valid: false, reason: 'That URL is not a public product link' };
  }

  for (const pattern of PRIVATE_RANGES) {
    if (pattern.test(hostname)) {
      return { valid: false, reason: 'That URL is not a public product link' };
    }
  }

  if (parsed.username || parsed.password) {
    return { valid: false, reason: 'URL must not contain credentials' };
  }

  const sanitized = `${parsed.protocol}//${parsed.host}${parsed.pathname}${parsed.search}`;
  return { valid: true, sanitizedUrl: sanitized };
}
