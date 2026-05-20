'use client'

import { useEffect, useState } from 'react'
import Link from 'next/link'
import { ArrowLeft, Loader2 } from 'lucide-react'
import { ProgressLineChart } from '@/components/charts/ProgressLineChart'
import { skinAnalysisApi } from '@/lib/api/skinAnalysis'
import { getStoredUserId, listCachedScans } from '@/lib/scanCache'
import type { ProgressDataPoint, ScanHistoryEntry } from '@/types/skin'

function trendFromScans(scans: ScanHistoryEntry[]): ProgressDataPoint[] {
  return [...scans]
    .reverse()
    .map((s) => ({
      date: new Date((s.created_at ?? 0) * 1000).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }),
      overall_score: Math.round(s.scan_report?.summary?.overall_skin_score ?? 0),
      acne_score: Math.round(s.scan_report?.acne?.score ?? 0),
      pigmentation_score: Math.round(s.scan_report?.pigmentation?.score ?? 0),
    }))
}

export default function ProgressPage() {
  const [trend, setTrend] = useState<ProgressDataPoint[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const userId = getStoredUserId() || 'me'
    skinAnalysisApi
      .getHistoryProgress(userId, 30)
      .then((res) => setTrend(res.timeline ?? []))
      .catch(() => setTrend(trendFromScans(listCachedScans().slice(0, 30))))
      .finally(() => setLoading(false))
  }, [])

  return (
    <div className="max-w-4xl mx-auto space-y-8 animate-fade-in">
      <Link href="/dashboard" className="btn-ghost inline-flex">
        <ArrowLeft size={16} />
        Back to Dashboard
      </Link>
      <div>
        <h1 className="text-3xl font-display font-800 text-white mb-2">Skin Progress</h1>
        <p className="text-sm" style={{ color: '#a78bca' }}>
          Longitudinal AI-estimated scores — not a medical diagnosis.
        </p>
      </div>
      <div className="rounded-2xl p-6 bg-surface-card border border-surface-border min-h-[280px]">
        {loading ? (
          <div className="flex items-center justify-center h-48 gap-2">
            <Loader2 className="animate-spin text-brand-400" />
            <span className="text-sm" style={{ color: '#6b5a8a' }}>Loading trend...</span>
          </div>
        ) : trend.length > 0 ? (
          <ProgressLineChart data={trend} showAllMetrics />
        ) : (
          <p className="text-sm text-center py-16" style={{ color: '#6b5a8a' }}>
            No progress data yet. <Link href="/ai-skin-scan" className="text-brand-400 hover:underline">Run a scan</Link>.
          </p>
        )}
      </div>
    </div>
  )
}
