const rawApiBaseUrl = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

const normalizeBaseUrl = (value: string): string => {
  try {
    const url = new URL(value);
    if (!['http:', 'https:'].includes(url.protocol)) {
      throw new Error('Unsupported API URL protocol');
    }
    return url.toString().replace(/\/$/, '');
  } catch {
    console.warn('Invalid VITE_API_BASE_URL. Falling back to http://127.0.0.1:8000.');
    return 'http://127.0.0.1:8000';
  }
};

export const API_BASE_URL = normalizeBaseUrl(rawApiBaseUrl);
export const ENABLE_MOCKS = import.meta.env.VITE_ENABLE_MOCKS === 'true';
export const APP_NAME = import.meta.env.VITE_APP_NAME || 'GlowUp';
