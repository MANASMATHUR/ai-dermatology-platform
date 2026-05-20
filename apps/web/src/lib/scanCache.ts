import type { ScanHistoryEntry, SkinAnalysisResponse } from '@/types/skin'

const USER_ID_KEY = 'glowup_user_id'
const SCANS_KEY = 'glowup_scan_cache'
const MAX_CACHED = 50

function readScans(): ScanHistoryEntry[] {
  if (typeof window === 'undefined') return []
  try {
    const raw = localStorage.getItem(SCANS_KEY)
    return raw ? (JSON.parse(raw) as ScanHistoryEntry[]) : []
  } catch {
    return []
  }
}

function writeScans(scans: ScanHistoryEntry[]) {
  localStorage.setItem(SCANS_KEY, JSON.stringify(scans.slice(0, MAX_CACHED)))
}

export function getStoredUserId(): string | null {
  if (typeof window === 'undefined') return null
  return localStorage.getItem(USER_ID_KEY)
}

export function setStoredUserId(userId: string) {
  localStorage.setItem(USER_ID_KEY, userId)
}

export function uploadResponseToHistoryEntry(
  res: SkinAnalysisResponse & {
    recommendations?: ScanHistoryEntry['recommendations']
    routine?: ScanHistoryEntry['routine']
  },
  scanType?: string,
): ScanHistoryEntry {
  const extended = res as SkinAnalysisResponse & {
    recommendations?: ScanHistoryEntry['recommendations']
    routine?: ScanHistoryEntry['routine']
  }
  return {
    request_id: res.request_id,
    metadata: {
      user_id: res.user_id,
      scan_id: res.scan_id,
      scan_type: scanType,
    },
    success: res.success,
    image_quality: res.scan_report?.quality,
    scan_report: res.scan_report,
    asset_urls: res.asset_urls ?? res.scan_report?.assets ?? {},
    recommendations: extended.recommendations,
    routine: extended.routine,
    created_at: Math.floor(Date.now() / 1000),
  }
}

export function cacheScanFromUpload(
  res: SkinAnalysisResponse & { recommendations?: ScanHistoryEntry['recommendations']; routine?: ScanHistoryEntry['routine'] },
  scanType?: string,
) {
  setStoredUserId(res.user_id)
  const entry = uploadResponseToHistoryEntry(res, scanType)
  const scans = readScans().filter((s) => s.request_id !== entry.request_id)
  writeScans([entry, ...scans])
  sessionStorage.setItem(`scan_report_${entry.request_id}`, JSON.stringify(entry))
}

export function getCachedScan(requestId: string): ScanHistoryEntry | null {
  if (typeof window === 'undefined') return null
  const session = sessionStorage.getItem(`scan_report_${requestId}`)
  if (session) {
    try {
      return JSON.parse(session) as ScanHistoryEntry
    } catch {
      /* fall through */
    }
  }
  return readScans().find((s) => s.request_id === requestId || s.metadata?.scan_id === requestId) ?? null
}

export function listCachedScans(): ScanHistoryEntry[] {
  return readScans()
}
