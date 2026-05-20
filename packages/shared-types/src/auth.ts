export interface TokenResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
}

export interface AuthState {
  user: any | null;
  accessToken: string | null;
  isAuthenticated: boolean;
}
