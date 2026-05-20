// ─── User & Auth Types ────────────────────────────────────────────────────────

export interface User {
  id: string
  email: string
  full_name: string
  avatar_url?: string
  phone?: string
  role: 'patient' | 'doctor' | 'admin'
  created_at: string
  is_verified: boolean
  subscription_tier: 'free' | 'pro' | 'premium'
}

export interface AuthTokens {
  access_token: string
  refresh_token: string
  expires_at: number
}

export interface LoginPayload {
  email: string
  password: string
}

export interface RegisterPayload {
  email: string
  password: string
  full_name: string
  phone?: string
}

export interface AuthState {
  user: User | null
  tokens: AuthTokens | null
  isAuthenticated: boolean
  isLoading: boolean
}
