import apiRequest from './client'
import type {
  SkinAnalysisResponse,
  UploadResponse,
  ScanHistoryResponse,
  ScanHistoryEntry,
  ProgressTimelineResponse,
} from '@/types/skin'

export const skinAnalysisApi = {
  /**
   * POST /api/v1/analyze/skin
   * Multipart upload
   */
  uploadImage: (file: File, metadata?: Record<string, any>) => {
    const form = new FormData()
    form.append('image', file) // Backend expects 'image'
    if (metadata) {
      form.append('metadata', JSON.stringify(metadata))
    }
    return apiRequest<UploadResponse>('/analyze/skin', {
      method: 'POST',
      body: form,
    })
  },

  /**
   * GET /api/v1/history/report/{request_id}
   */
  getReport: (requestId: string) =>
    apiRequest<ScanHistoryEntry | SkinAnalysisResponse>(`/history/report/${requestId}`),

  /**
   * GET /api/v1/history/{user_id}/scans
   */
  listReports: (userId: string, skip = 0, limit = 20) =>
    apiRequest<ScanHistoryResponse>(`/history/${userId}/scans`, {
      params: { skip, limit },
    }),

  /**
   * GET /api/v1/history/{user_id}/progress
   */
  getHistoryProgress: (userId: string, limit = 30) =>
    apiRequest<ProgressTimelineResponse>(`/history/${userId}/progress`, {
      params: { limit },
    }),

  /**
   * DELETE /api/v1/history/report/{request_id}
   */
  deleteReport: (requestId: string) =>
    apiRequest<{ deleted: boolean; request_id: string }>(
      `/history/report/${requestId}`,
      { method: 'DELETE' },
    ),
}
