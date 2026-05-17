import { API_BASE_URL } from '@/lib/env';

export interface ApiError {
  ok: false;
  status: number;
  code: string;
  message: string;
  rejectionType?: string;
  reasonCodes?: string[];
  requestId?: string;
  details?: unknown;
}

export interface ApiSuccess<T> {
  ok: true;
  data: T;
  status: number;
}

export type ApiResult<T> = ApiSuccess<T> | ApiError;

export type AuthTokenProvider = () => string | null | undefined | Promise<string | null | undefined>;

let authTokenProvider: AuthTokenProvider | undefined;

export const setAuthTokenProvider = (provider?: AuthTokenProvider) => {
  authTokenProvider = provider;
};

export interface AnalyzeSkinResponse {
  id?: string;
  success?: boolean;
  scan_id?: string;
  request_id?: string;
  user_id?: string;
  status?: string;
  rejection_type?: string;
  rejection_reason?: string;
  reason_codes?: string[];
  reason?: string;
  message?: string;
  scan_report?: unknown;
  image_quality?: unknown;
  quality?: unknown;
  face?: unknown;
  summary?: unknown;
  [key: string]: unknown;
}

export interface LiveSkinScanFrame {
  step: string;
  file: Blob | File;
}

export interface AnalyzeProductLinkPayload {
  url: string;
  skin_profile?: object;
}

export interface AnalyzeProductIngredientsPayload {
  product_name?: string;
  brand?: string;
  ingredients_text: string;
  skin_profile?: object;
}

export interface SearchProductsPayload {
  query: string;
  skin_profile?: object;
  country?: string;
  max_results?: number;
}

export interface SaveShelfItemPayload {
  product: Record<string, unknown>;
  analysis: Record<string, unknown>;
  analysis_status: 'complete' | 'needs_ingredients' | 'pending';
  source: 'link' | 'search' | 'manual';
}

export interface RoutineItemPayload {
  product_id?: string;
  product: Record<string, unknown>;
  routine_slot: string;
  step_type: string;
  frequency: Record<string, unknown>;
  usage_instructions?: string;
  safety_notes?: string[];
}

export interface ReminderPayload {
  routine_item_id?: string;
  product_id?: string;
  title: string;
  message?: string;
  times: string[];
  days: string[];
  timezone: string;
  enabled: boolean;
}

export interface AssistantMessagePayload {
  message: string;
  skin_profile?: object;
  latest_scan?: object;
  latest_scan_id?: string | null;
  shelf_items?: unknown[];
  routine_items?: unknown[];
  product_context?: object;
  conversation?: Array<{ role: 'user' | 'assistant'; content: string }>;
}

export interface UserProfilePayload {
  [key: string]: unknown;
}

const DEFAULT_TIMEOUT_MS = 30000;
const BACKEND_UNREACHABLE_MESSAGE =
  'Cannot reach backend. Make sure FastAPI is running on http://127.0.0.1:8000 and CORS allows the frontend.';

const stringifyValue = (value: unknown): string | null => {
  if (typeof value === 'string' && value.trim()) return value.trim();
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);
  return null;
};

const asRecord = (value: unknown): Record<string, unknown> | null =>
  value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : null;

const uniqueStrings = (values: Array<string | null>): string[] => Array.from(new Set(values.filter(Boolean) as string[]));

const collectMessages = (value: unknown): string[] => {
  if (!value) return [];
  if (typeof value === 'string') return value.trim() ? [value.trim()] : [];
  if (Array.isArray(value)) return value.flatMap(collectMessages);
  if (typeof value === 'object') {
    const record = value as Record<string, unknown>;
    const direct = stringifyValue(record.message) || stringifyValue(record.reason) || stringifyValue(record.msg);
    return direct ? [direct] : [];
  }
  return [];
};

const collectReasonCodes = (value: unknown): string[] => {
  if (!value) return [];
  if (typeof value === 'string') return value.trim() ? [value.trim()] : [];
  if (Array.isArray(value)) {
    return value.flatMap((item) => {
      const direct = stringifyValue(item);
      if (direct) return [direct];
      const record = asRecord(item);
      if (!record) return [];
      return uniqueStrings([
        stringifyValue(record.code),
        stringifyValue(record.reason_code),
        stringifyValue(record.type),
        stringifyValue(record.msg),
      ]);
    });
  }
  const record = asRecord(value);
  if (!record) return [];
  return uniqueStrings([
    stringifyValue(record.reason_code),
    stringifyValue(record.code),
    stringifyValue(record.rejection_reason),
    stringifyValue(record.rejection_type),
  ]);
};

const nestedRecord = (record: Record<string, unknown>, key: string): Record<string, unknown> | null =>
  asRecord(record[key]);

const normalizeApiError = (payload: unknown, status: number, fallback: string): Omit<ApiError, 'ok' | 'status'> => {
  const record = asRecord(payload);
  if (!record) {
    return {
      code: 'request_failed',
      message: stringifyValue(payload) || fallback,
      details: payload,
    };
  }

  const detail = record.detail;
  const detailRecord = asRecord(detail);
  const imageQualityRecord = nestedRecord(record, 'image_quality') || nestedRecord(detailRecord || {}, 'image_quality');

  const rejectionType =
    stringifyValue(record.rejection_type) ||
    stringifyValue(detailRecord?.rejection_type) ||
    stringifyValue(record.rejection_reason) ||
    stringifyValue(detailRecord?.rejection_reason) ||
    stringifyValue(record.reason) ||
    stringifyValue(detailRecord?.reason);
  const reasonCodes = uniqueStrings([
    ...collectReasonCodes(record.reason_codes),
    ...collectReasonCodes(detailRecord?.reason_codes),
    ...collectReasonCodes(imageQualityRecord?.reason_codes),
    rejectionType,
  ]);
  const requestId = stringifyValue(record.request_id) || stringifyValue(detailRecord?.request_id);
  const message =
    stringifyValue(record.message) ||
    stringifyValue(detailRecord?.message) ||
    stringifyValue(record.error) ||
    stringifyValue(detailRecord?.error) ||
    stringifyValue(record.reason) ||
    stringifyValue(detailRecord?.reason) ||
    collectMessages(detail).join('; ') ||
    fallback;

  return {
    code: String(record.code || record.error_code || record.status || rejectionType || `http_${status}`),
    message,
    rejectionType: rejectionType || undefined,
    reasonCodes: reasonCodes.length ? reasonCodes : undefined,
    requestId: requestId || undefined,
    details: payload,
  };
};

const parseResponseBody = async (response: Response): Promise<unknown> => {
  const text = await response.text();
  if (!text) return null;
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    try {
      return JSON.parse(text);
    } catch {
      return null;
    }
  }
  return text.replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 500);
};

const request = async <T>(
  path: string,
  options: RequestInit = {},
  timeoutMs = DEFAULT_TIMEOUT_MS,
): Promise<ApiResult<T>> => {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const token = await authTokenProvider?.();
    const headers = new Headers(options.headers);
    if (!(options.body instanceof FormData) && !headers.has('content-type')) {
      headers.set('content-type', 'application/json');
    }
    if (token && !headers.has('authorization')) {
      headers.set('authorization', `Bearer ${token}`);
    }

    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
      signal: controller.signal,
    });
    const body = await parseResponseBody(response);

    if (!response.ok) {
      const parsed = normalizeApiError(body, response.status, `Request failed with status ${response.status}`);
      return { ok: false, status: response.status, ...parsed };
    }

    return { ok: true, status: response.status, data: body as T };
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') {
      return { ok: false, status: 0, code: 'timeout', message: 'The request timed out. Please try again.' };
    }
    if (error instanceof TypeError && error.message === 'Failed to fetch') {
      return {
        ok: false,
        status: 0,
        code: 'backend_unreachable',
        message: BACKEND_UNREACHABLE_MESSAGE,
      };
    }
    return {
      ok: false,
      status: 0,
      code: 'network_error',
      message: error instanceof Error ? error.message || BACKEND_UNREACHABLE_MESSAGE : BACKEND_UNREACHABLE_MESSAGE,
    };
  } finally {
    window.clearTimeout(timeout);
  }
};

export const healthCheck = async (): Promise<ApiResult<unknown>> => {
  const primary = await request<unknown>('/health', { method: 'GET' }, 8000);
  if (primary.ok || primary.status !== 404) return primary;
  return request<unknown>('/api/v1/health', { method: 'GET' }, 8000);
};

export const analyzeSkin = (image: File): Promise<ApiResult<AnalyzeSkinResponse>> => {
  const formData = new FormData();
  formData.append('image', image);
  return request<AnalyzeSkinResponse>('/api/v1/analyze/skin', { method: 'POST', body: formData }, 60000);
};

export const analyzeLiveSkinScan = (
  frames: LiveSkinScanFrame[],
  metadata?: object,
): Promise<ApiResult<AnalyzeSkinResponse>> => {
  const formData = new FormData();
  frames.forEach((frame, index) => {
    const filename = `${frame.step || `frame_${index + 1}`}.jpg`;
    formData.append('frames', frame.file, filename);
  });
  formData.append('steps', JSON.stringify(frames.map((frame) => frame.step)));
  if (metadata) {
    formData.append('metadata', JSON.stringify(metadata));
  }
  return request<AnalyzeSkinResponse>('/api/v1/analyze/skin/live-scan', { method: 'POST', body: formData }, 90000);
};

export const getScanReport = async (scanId: string): Promise<ApiResult<Record<string, unknown>>> => {
  const result = await request<Record<string, unknown>>(`/api/v1/scans/${encodeURIComponent(scanId)}`, { method: 'GET' });
  if (!result.ok && result.status === 404) {
    return {
      ok: false,
      status: 404,
      code: 'report_endpoint_unavailable',
      message: 'The scan report endpoint is not available yet.',
    };
  }
  return result;
};

export const analyzeProductLink = (payload: AnalyzeProductLinkPayload): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/products/analyze-link', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 45000);

export const analyzeProductIngredients = (
  payload: AnalyzeProductIngredientsPayload,
): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/products/analyze-ingredients', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 30000);

export const searchProducts = (payload: SearchProductsPayload): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/products/search', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 45000);

export const saveShelfItem = (payload: SaveShelfItemPayload): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/shelf/items', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 15000);

export const addRoutineItem = (payload: RoutineItemPayload): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/routine/items', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 15000);

export const createReminder = (payload: ReminderPayload): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/reminders', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 15000);

export const getShelfItems = (): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/shelf/items', { method: 'GET' }, 12000);

export const getRoutineItems = (): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/routine/items', { method: 'GET' }, 12000);

export const sendAssistantMessage = (payload: AssistantMessagePayload): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/assistant/chat', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 45000);

export const getUserProfile = (): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/users/me', { method: 'GET' });

export const updateUserProfile = (payload: UserProfilePayload): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/users/me', {
    method: 'PATCH',
    body: JSON.stringify(payload),
  });

export const createAuthSession = (idToken: string): Promise<ApiResult<Record<string, unknown>>> =>
  request<Record<string, unknown>>('/api/v1/auth/session', {
    method: 'POST',
    headers: {
      authorization: `Bearer ${idToken}`,
    },
  }, 15000);
