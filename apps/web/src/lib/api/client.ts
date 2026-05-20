/**
 * apps/web/src/lib/api/client.ts
 * Internal API client — thin wrapper used by feature-specific api modules.
 */

const BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1'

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

function getToken(): string | null {
  if (typeof window === 'undefined') return null
  return localStorage.getItem('access_token')
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit & {
    params?: Record<string, string | number | boolean | undefined>
  } = {},
): Promise<T> {
  const { params, ...fetchOpts } = options
  let url = `${BASE_URL}${path}`

  if (params) {
    const entries = Object.entries(params).filter(
      ([, v]) => v !== undefined && v !== null,
    ) as [string, string][]
    const qs = new URLSearchParams(entries.map(([k, v]) => [k, String(v)])).toString()
    if (qs) url += `?${qs}`
  }

  const token = getToken()
  const isFormData = fetchOpts.body instanceof FormData

  const headers: Record<string, string> = {
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...(!isFormData && fetchOpts.body
      ? { 'Content-Type': 'application/json' }
      : {}),
    ...(fetchOpts.headers as Record<string, string> || {}),
  }

  const res = await fetch(url, { ...fetchOpts, headers })

  if (!res.ok) {
    let body: any = {}
    try { body = await res.json() } catch {}
    throw new ApiError(
      res.status,
      body.code ?? 'API_ERROR',
      body.detail ?? body.message ?? `HTTP ${res.status}`,
      body,
    )
  }

  if (res.status === 204) return undefined as unknown as T
  return res.json() as Promise<T>
}

export default apiRequest
