/**
 * lib/api.ts — Central API client for the AI Dermatology Platform frontend.
 *
 * Provides typed functions for all backend endpoints. All functions return
 * promises that resolve to the response data or throw structured ApiError.
 */

import type {
  ScanReport,
  ScanHistoryEntry,
  UploadResponse,
  ScanType,
  ProgressDataPoint,
  ProgressTrend,
  Recommendation,
} from '@/types/skin'
import type { User, LoginPayload, RegisterPayload, AuthTokens } from '@/types/user'

// ─── Configuration ────────────────────────────────────────────────────────────

const BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1'

// ─── Error Type ───────────────────────────────────────────────────────────────

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    public readonly code: string,
    message: string,
    public readonly details?: unknown,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

// ─── Core Fetch Wrapper ───────────────────────────────────────────────────────

async function apiFetch<T>(
  path: string,
  options: RequestInit & { params?: Record<string, string | number | boolean> } = {},
): Promise<T> {
  const { params, ...fetchOpts } = options

  let url = `${BASE_URL}${path}`
  if (params) {
    const qs = new URLSearchParams(
      Object.entries(params)
        .filter(([, v]) => v !== undefined && v !== null)
        .map(([k, v]) => [k, String(v)]),
    ).toString()
    if (qs) url += `?${qs}`
  }

  // Attach auth token
  const token =
    typeof window !== 'undefined'
      ? localStorage.getItem('access_token')
      : null

  const headers: Record<string, string> = {
    ...(fetchOpts.body && !(fetchOpts.body instanceof FormData)
      ? { 'Content-Type': 'application/json' }
      : {}),
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...(fetchOpts.headers as Record<string, string> || {}),
  }

  const res = await fetch(url, { ...fetchOpts, headers })

  if (!res.ok) {
    let errorBody: any = {}
    try {
      errorBody = await res.json()
    } catch {}
    throw new ApiError(
      res.status,
      errorBody.code ?? 'UNKNOWN_ERROR',
      errorBody.detail ?? errorBody.message ?? `HTTP ${res.status}`,
      errorBody,
    )
  }

  // 204 No Content
  if (res.status === 204) return undefined as unknown as T

  return res.json() as Promise<T>
}

// ─── Auth ─────────────────────────────────────────────────────────────────────

export const authApi = {
  login: (payload: LoginPayload) =>
    apiFetch<{ user: User; tokens: AuthTokens }>('/auth/login', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  register: (payload: RegisterPayload) =>
    apiFetch<{ user: User; tokens: AuthTokens }>('/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  logout: () =>
    apiFetch<void>('/auth/logout', { method: 'POST' }),

  refreshToken: (refresh_token: string) =>
    apiFetch<AuthTokens>('/auth/refresh', {
      method: 'POST',
      body: JSON.stringify({ refresh_token }),
    }),

  me: () => apiFetch<User>('/auth/me'),
}

// ─── Skin Scan / Analysis ─────────────────────────────────────────────────────

export const scanApi = {
  /**
   * Upload a skin image and trigger analysis.
   * Returns immediately with a scan_id that can be polled.
   */
  uploadImage: (file: File, scanType: ScanType = 'full_face') => {
    const form = new FormData()
    form.append('file', file)
    form.append('scan_type', scanType)
    return apiFetch<UploadResponse>('/analysis/upload', {
      method: 'POST',
      body: form,
    })
  },

  /**
   * Analyse an already-uploaded image by URL (e.g. from camera capture).
   */
  analyzeFromUrl: (imageUrl: string, scanType: ScanType = 'full_face') =>
    apiFetch<UploadResponse>('/analysis/analyze-url', {
      method: 'POST',
      body: JSON.stringify({ image_url: imageUrl, scan_type: scanType }),
    }),

  /**
   * Poll scan status / retrieve completed report.
   */
  getReport: (scanId: string) =>
    apiFetch<ScanReport>(`/analysis/reports/${scanId}`),

  /**
   * List all scan reports for the authenticated user.
   */
  listReports: (params?: { page?: number; limit?: number; scan_type?: ScanType }) =>
    apiFetch<{ reports: ScanHistoryEntry[]; total: number; page: number }>('/analysis/reports', {
      params: params as Record<string, string | number | boolean>,
    }),

  /**
   * Delete a scan report.
   */
  deleteReport: (scanId: string) =>
    apiFetch<void>(`/analysis/reports/${scanId}`, { method: 'DELETE' }),

  /**
   * Get AI recommendations for a completed scan.
   */
  getRecommendations: (scanId: string) =>
    apiFetch<Recommendation[]>(`/analysis/reports/${scanId}/recommendations`),

  /**
   * Compare two scan reports side by side.
   */
  compareReports: (scanId1: string, scanId2: string) =>
    apiFetch<{ report_a: ScanReport; report_b: ScanReport; diff: Record<string, number> }>(
      '/analysis/compare',
      { method: 'POST', body: JSON.stringify({ scan_id_a: scanId1, scan_id_b: scanId2 }) },
    ),
}

// ─── Progress / History ───────────────────────────────────────────────────────

export const progressApi = {
  getProgressTimeline: (params?: {
    metric?: string
    from_date?: string
    to_date?: string
    limit?: number
  }) =>
    apiFetch<ProgressDataPoint[]>('/progress/timeline', {
      params: params as Record<string, string | number | boolean>,
    }),

  getTrends: () => apiFetch<ProgressTrend[]>('/progress/trends'),

  getSkinJourney: () =>
    apiFetch<{ entries: ScanHistoryEntry[]; milestones: string[] }>('/skin-journey'),
}

// ─── Recommendations ──────────────────────────────────────────────────────────

export const recommendationsApi = {
  getPersonalized: () => apiFetch<Recommendation[]>('/recommendations'),
  getProductSuggestions: (scanId: string) =>
    apiFetch<Recommendation[]>(`/product-recommendations/${scanId}`),
}

// ─── User Profile ─────────────────────────────────────────────────────────────

export const profileApi = {
  getProfile: () => apiFetch<User>('/users/me'),
  updateProfile: (data: Partial<User>) =>
    apiFetch<User>('/users/me', { method: 'PATCH', body: JSON.stringify(data) }),
  uploadAvatar: (file: File) => {
    const form = new FormData()
    form.append('avatar', file)
    return apiFetch<{ avatar_url: string }>('/users/me/avatar', {
      method: 'POST',
      body: form,
    })
  },
}

// ─── Dashboard ────────────────────────────────────────────────────────────────

export const dashboardApi = {
  getSummary: () =>
    apiFetch<{
      latest_scan?: ScanHistoryEntry
      overall_score?: number
      scans_this_month: number
      streak_days: number
      next_recommended_scan?: string
      alerts: Array<{ id: string; type: string; message: string; created_at: string }>
    }>('/dashboard/summary'),

  getDailyPlan: () =>
    apiFetch<{
      routines: Array<{ id: string; time: string; steps: string[] }>
      reminders: string[]
    }>('/dashboard/daily-plan'),
}

// ─── Re-export everything as default ─────────────────────────────────────────

const api = {
  auth: authApi,
  scan: scanApi,
  progress: progressApi,
  recommendations: recommendationsApi,
  profile: profileApi,
  dashboard: dashboardApi,
}

export default api
