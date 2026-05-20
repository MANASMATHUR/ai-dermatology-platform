/**
 * Central API module — re-exports client + skin analysis endpoints.
 * Backend base: NEXT_PUBLIC_API_URL (default http://localhost:8000/api/v1)
 */

export { apiRequest, ApiError, default } from './api/client'
export { skinAnalysisApi } from './api/skinAnalysis'
