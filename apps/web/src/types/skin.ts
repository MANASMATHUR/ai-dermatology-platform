// ─── Pipeline Output Types (Accurate to SkinScanPipeline) ───────────────────

export interface SkinSummary {
  overall_skin_score: number
  primary_concerns: string[]
  confidence: number
  explanation: string
}

export interface AcneAnalysis {
  status: string
  score: number
  severity: string
  count: number
  lesions: Record<string, number>
  heatmap_path?: string
  confidence?: number
}

export interface PigmentationAnalysis {
  status: string
  score: number
  type: string
  confidence?: number
  heatmap_path?: string
}

export interface AgingAnalysis {
  status: string
  wrinkle_score: number
  estimated_age: number
  pores_score: number
  elasticity_score: number
  overlay_path?: string
}

export interface SkinAssets {
  skin_mask_url?: string
  acne_heatmap_url?: string
  pigmentation_heatmap_url?: string
  aging_overlay_url?: string
  original_image_url?: string
}

export interface SkinAnalysisReport {
  scan_id: string
  request_id: string
  status: 'success' | 'partial' | 'failed'
  quality: any
  face: any
  skin: any
  acne: AcneAnalysis
  pigmentation: PigmentationAnalysis
  aging: AgingAnalysis
  skin_tone: any
  summary: SkinSummary
  assets: SkinAssets
  disclaimer: string
  user_id?: string
  timings_ms: Record<string, number>
}

// ─── API Envelope Types ──────────────────────────────────────────────────────

export interface SkinAnalysisResponse {
  success: boolean
  request_id: string
  user_id: string
  scan_id: string
  message: string
  disclaimer: string
  scan_report: SkinAnalysisReport
  asset_urls: SkinAssets
  timings_ms?: Record<string, number>
}

export interface ScanHistoryResponse {
  user_id: string
  count: number
  skip: number
  limit: number
  reports: ScanHistoryEntry[]
}

export interface ProgressDataPoint {
  date: string
  overall_score: number
  acne_score?: number
  pigmentation_score?: number
}

export interface ProgressTimelineResponse {
  user_id: string
  count: number
  timeline: ProgressDataPoint[]
  disclaimer: string
}

export type ScanType = 'full_face' | 'forehead' | 'cheeks' | 'chin' | 'nose' | 'scalp'

export type RecommendationPriority = 'high' | 'medium' | 'low'

export interface Recommendation {
  id: string
  title: string
  category: string
  priority: RecommendationPriority
  when: string
  why: string
  safety_note: string
  avoid_if?: string[]
}

export interface SkinRoutine {
  morning: string[]
  night: string[]
  weekly: string[]
}

export interface UploadResponse extends SkinAnalysisResponse {
  recommendations?: Recommendation[]
  routine?: SkinRoutine
  recommendation_status?: string
  overall_score?: number
}

export interface ScanHistoryEntry {
  id?: string
  request_id: string
  metadata: { user_id: string; scan_id: string; scan_type?: string }
  success: boolean
  image_quality?: any
  scan_report: SkinAnalysisReport
  asset_urls: SkinAssets
  recommendations?: Recommendation[]
  routine?: SkinRoutine
  created_at?: number
}
