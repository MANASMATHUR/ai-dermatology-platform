const SCRIPT_PATTERN = /<script[\s\S]*?>[\s\S]*?<\/script>/gi;
const HTML_TAG_PATTERN = /<[^>]+>/g;
const SQL_PATTERN = /('|"|;|--|\/\*|\*\/|xp_|UNION|SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|EXEC|EXECUTE)\s/gi;

export function sanitizeText(input: unknown): string {
  if (typeof input !== 'string') return '';
  return input
    .replace(SCRIPT_PATTERN, '')
    .replace(HTML_TAG_PATTERN, '')
    .trim()
    .slice(0, 2000);
}

export function sanitizeUrl(input: unknown): string {
  if (typeof input !== 'string') return '';
  const trimmed = input.trim();
  if (/^(javascript|data|vbscript|file):/i.test(trimmed)) return '';
  return trimmed.slice(0, 2048);
}

export function sanitizeSearchQuery(input: unknown): string {
  if (typeof input !== 'string') return '';
  return input
    .replace(HTML_TAG_PATTERN, '')
    .replace(SQL_PATTERN, ' ')
    .trim()
    .slice(0, 200);
}

export function sanitizeNote(input: unknown): string {
  if (typeof input !== 'string') return '';
  return input
    .replace(SCRIPT_PATTERN, '')
    .replace(/<[^>]+>/g, '')
    .trim()
    .slice(0, 1000);
}

export function escapeHtml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#x27;');
}

export function isValidEmail(email: string): boolean {
  return /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(email) && email.length <= 254;
}

export function isStrongPassword(password: string): { valid: boolean; score: number; feedback: string[] } {
  const feedback: string[] = [];
  let score = 0;

  if (password.length >= 8) score++;
  else feedback.push('At least 8 characters');

  if (password.length >= 12) score++;

  if (/[A-Z]/.test(password)) score++;
  else feedback.push('At least one uppercase letter');

  if (/[a-z]/.test(password)) score++;
  else feedback.push('At least one lowercase letter');

  if (/\d/.test(password)) score++;
  else feedback.push('At least one number');

  if (/[^A-Za-z0-9]/.test(password)) score++;
  else feedback.push('At least one special character');

  return { valid: score >= 4, score: Math.min(score, 5), feedback };
}
