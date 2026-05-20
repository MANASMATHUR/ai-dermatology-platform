'use client'

import { useEffect, useState } from 'react'
import Link from 'next/link'
import {
  ScanLine, CalendarDays, ArrowRight, AlertTriangle, CheckCircle2, Clock,
  Droplets, Zap, Activity, Loader2
} from 'lucide-react'
import { ProgressLineChart } from '@/components/charts/ProgressLineChart'
import { MetricBarChart } from '@/components/charts/MetricBarChart'
import { SkinScoreCard } from '@/components/skin/SkinScoreCard'
import { skinAnalysisApi } from '@/lib/api/skinAnalysis'
import { getStoredUserId, listCachedScans } from '@/lib/scanCache'
import type { ProgressDataPoint, ScanHistoryEntry } from '@/types/skin'

function scoreGrade(score: number): 'A' | 'B' | 'C' | 'D' | 'F' {
  if (score >= 90) return 'A'
  if (score >= 80) return 'B'
  if (score >= 70) return 'C'
  if (score >= 60) return 'D'
  return 'F'
}

function buildTrendFromScans(scans: ScanHistoryEntry[]): ProgressDataPoint[] {
  return [...scans]
    .reverse()
    .map((s) => ({
      date: new Date((s.created_at ?? 0) * 1000).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }),
      overall_score: Math.round(s.scan_report?.summary?.overall_skin_score ?? 0),
      acne_score: Math.round(s.scan_report?.acne?.score ?? 0),
      pigmentation_score: Math.round(s.scan_report?.pigmentation?.score ?? 0),
    }))
}

export default function DashboardPage() {
  const [loading, setLoading] = useState(true)
  const [latest, setLatest] = useState<ScanHistoryEntry | null>(null)
  const [trend, setTrend] = useState<ProgressDataPoint[]>([])
  const [recent, setRecent] = useState<ScanHistoryEntry[]>([])

  useEffect(() => {
    const userId = getStoredUserId() || 'me'
    const cached = listCachedScans()

    const applyScans = (scans: ScanHistoryEntry[]) => {
      const sorted = [...scans].sort((a, b) => (b.created_at ?? 0) - (a.created_at ?? 0))
      setLatest(sorted[0] ?? null)
      setRecent(sorted.slice(0, 4))
      setTrend(buildTrendFromScans(sorted.slice(0, 12)))
    }

    skinAnalysisApi
      .getHistoryProgress(userId, 12)
      .then((progress) => {
        if (progress.timeline?.length) {
          setTrend(progress.timeline)
        }
        return skinAnalysisApi.listReports(userId, 0, 8)
      })
      .then((res) => {
        const merged = [...res.reports]
        for (const entry of cached) {
          if (!merged.some((m) => m.request_id === entry.request_id)) merged.push(entry)
        }
        applyScans(merged)
      })
      .catch(() => applyScans(cached))
      .finally(() => setLoading(false))
  }, [])

  const overall = Math.round(latest?.scan_report?.summary?.overall_skin_score ?? 0)
  const acne = Math.round(latest?.scan_report?.acne?.score ?? 0)
  const pigment = Math.round(latest?.scan_report?.pigmentation?.score ?? 0)
  const aging = Math.round(latest?.scan_report?.aging?.wrinkle_score ?? 0)
  const topRecs = (latest?.recommendations ?? []).slice(0, 3)

  const alerts = [
    {
      id: '1',
      type: 'info',
      message: latest
        ? 'Your latest scan is ready — review recommendations below.'
        : 'Complete your first scan to unlock personalised insights.',
      icon: latest ? CheckCircle2 : Clock,
      color: latest ? '#22c55e' : '#38bdf8',
    },
  ]

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[50vh] gap-3">
        <Loader2 className="animate-spin text-brand-400" size={28} />
        <span style={{ color: '#a78bca' }}>Loading dashboard...</span>
      </div>
    )
  }

  return (
    <div className="space-y-8 animate-fade-in">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="font-display font-700 text-2xl text-white mb-1">Good morning 👋</h1>
          <p style={{ color: '#a78bca' }} className="text-sm">
            {latest
              ? 'Here is your latest AI-estimated skin overview.'
              : 'Start with a free scan to see your skin health dashboard.'}
          </p>
        </div>
        <div className="flex gap-3">
          <Link href="/ai-skin-scan" className="btn-primary">
            <ScanLine size={16} />
            New Scan
          </Link>
          <Link href="/skin-history" className="btn-secondary">
            <CalendarDays size={16} />
            History
          </Link>
        </div>
      </div>

      {alerts.map(({ id, message, icon: Icon, color }) => (
        <div
          key={id}
          className="flex items-center gap-3 rounded-xl px-4 py-3"
          style={{ background: `${color}10`, border: `1px solid ${color}25` }}
        >
          <Icon size={16} style={{ color }} className="shrink-0" />
          <p className="text-sm" style={{ color: '#c4b5d8' }}>{message}</p>
        </div>
      ))}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div
          className="lg:col-span-1 rounded-2xl p-6 flex flex-col items-center justify-center gap-4"
          style={{
            background: 'linear-gradient(135deg, rgba(193,68,243,0.12), rgba(167,33,217,0.06))',
            border: '1px solid rgba(193,68,243,0.25)',
            minHeight: '280px',
          }}
        >
          <SkinScoreCard score={overall} grade={scoreGrade(overall)} />
          <Link href="/ai-skin-scan" className="w-full text-center py-2.5 rounded-xl text-sm font-500 transition-all"
            style={{ background: 'rgba(193,68,243,0.15)', color: '#c144f3', border: '1px solid rgba(193,68,243,0.3)' }}>
            {latest ? 'Scan Again →' : 'Run First Scan →'}
          </Link>
        </div>

        <div className="lg:col-span-2 rounded-2xl p-6" style={{ background: 'rgba(26,16,48,0.6)', border: '1px solid rgba(45,31,80,0.6)' }}>
          <div className="flex items-center justify-between mb-6">
            <div>
              <h2 className="font-600 text-white">Progress</h2>
              <p className="text-sm mt-0.5" style={{ color: '#6b5a8a' }}>Overall skin score trend</p>
            </div>
            <Link href="/progress" className="btn-ghost text-xs" style={{ color: '#c144f3' }}>
              Full chart <ArrowRight size={12} />
            </Link>
          </div>
          {trend.length > 0 ? (
            <ProgressLineChart data={trend} showAllMetrics={trend.some((t) => t.acne_score != null)} />
          ) : (
            <p className="text-sm py-12 text-center" style={{ color: '#6b5a8a' }}>No trend data yet — complete a scan.</p>
          )}
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {[
          { label: 'Acne', value: acne, unit: '/100', color: '#f97316', icon: Activity },
          { label: 'Pigmentation', value: pigment, unit: '/100', color: '#e879f9', icon: Droplets },
          { label: 'Aging', value: aging, unit: '/100', color: '#38bdf8', icon: Zap },
          { label: 'Confidence', value: Math.round((latest?.scan_report?.summary?.confidence ?? 0) * 100), unit: '%', color: '#22c55e', icon: Droplets },
        ].map(({ label, value, unit, color, icon: Icon }) => (
          <div key={label} className="metric-card card-hover">
            <div className="flex items-start justify-between mb-3">
              <div className="w-9 h-9 rounded-lg flex items-center justify-center" style={{ background: color + '18' }}>
                <Icon size={18} style={{ color }} />
              </div>
            </div>
            <p className="text-2xl font-700 text-white">{value}<span className="text-sm font-400 ml-0.5" style={{ color: '#6b5a8a' }}>{unit}</span></p>
            <p className="text-xs mt-1" style={{ color: '#6b5a8a' }}>{label}</p>
          </div>
        ))}
      </div>

      {latest && (
        <div className="rounded-2xl p-6" style={{ background: 'rgba(26,16,48,0.6)', border: '1px solid rgba(45,31,80,0.6)' }}>
          <h2 className="font-600 text-white mb-4">Latest Scan Metrics</h2>
          <MetricBarChart data={[
            { label: 'Acne', value: acne, color: '#f97316' },
            { label: 'Pigment', value: pigment, color: '#e879f9' },
            { label: 'Aging', value: aging, color: '#38bdf8' },
            { label: 'Overall', value: overall, color: '#c144f3' },
          ]} />
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-2xl p-6" style={{ background: 'rgba(26,16,48,0.6)', border: '1px solid rgba(45,31,80,0.6)' }}>
          <div className="flex items-center justify-between mb-5">
            <h2 className="font-600 text-white">AI Recommendations</h2>
            {latest && (
              <Link href={`/ai-skin-scan/report/${latest.request_id}`} className="btn-ghost text-xs" style={{ color: '#c144f3' }}>
                Full report
              </Link>
            )}
          </div>
          {topRecs.length ? (
            <div className="space-y-3">
              {topRecs.map((rec) => (
                <div key={rec.id} className="flex gap-3 rounded-xl p-3" style={{ background: 'rgba(34,22,66,0.5)', border: '1px solid rgba(45,31,80,0.4)' }}>
                  <div className="flex-1">
                    <p className="text-xs font-600 capitalize" style={{ color: '#c144f3' }}>{rec.category.replace(/_/g, ' ')}</p>
                    <p className="text-sm font-500 text-white mt-0.5">{rec.title}</p>
                    <p className="text-xs mt-0.5 line-clamp-2" style={{ color: '#6b5a8a' }}>{rec.why}</p>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-sm" style={{ color: '#6b5a8a' }}>Run a scan to get personalised skincare guidance.</p>
          )}
        </div>

        <div className="rounded-2xl p-6" style={{ background: 'rgba(26,16,48,0.6)', border: '1px solid rgba(45,31,80,0.6)' }}>
          <div className="flex items-center gap-2 text-glow-400 mb-3">
            <AlertTriangle size={16} />
            <h2 className="font-600 text-white text-sm">Disclaimer</h2>
          </div>
          <p className="text-xs leading-relaxed" style={{ color: '#a78bca' }}>
            AI-estimated visual indicators only — not a medical diagnosis. Consult a dermatologist for medical concerns.
          </p>
        </div>
      </div>

      <div className="rounded-2xl p-6" style={{ background: 'rgba(26,16,48,0.6)', border: '1px solid rgba(45,31,80,0.6)' }}>
        <div className="flex items-center justify-between mb-5">
          <h2 className="font-600 text-white">Recent Scans</h2>
          <Link href="/skin-history" className="btn-ghost text-xs" style={{ color: '#c144f3' }}>
            View History <ArrowRight size={12} />
          </Link>
        </div>
        <div className="flex gap-4 overflow-x-auto pb-2">
          {recent.map((entry) => {
            const score = Math.round(entry.scan_report?.summary?.overall_skin_score ?? 0)
            const date = new Date((entry.created_at ?? 0) * 1000).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })
            return (
              <Link
                key={entry.request_id}
                href={`/ai-skin-scan/report/${entry.request_id}`}
                className="shrink-0 rounded-xl p-4 card-hover"
                style={{ background: 'rgba(34,22,66,0.5)', border: '1px solid rgba(45,31,80,0.5)', minWidth: '120px' }}
              >
                <p className="text-lg font-bold text-center gradient-text">{score}</p>
                <p className="text-xs font-600 text-center text-white mt-2">{date}</p>
              </Link>
            )
          })}
          <Link href="/ai-skin-scan" className="shrink-0 rounded-xl p-4 flex flex-col items-center justify-center gap-2 card-hover"
            style={{ background: 'rgba(193,68,243,0.06)', border: '1px dashed rgba(193,68,243,0.3)', minWidth: '120px' }}>
            <ScanLine size={20} style={{ color: '#c144f3' }} />
            <p className="text-xs font-600 text-center" style={{ color: '#c144f3' }}>New Scan</p>
          </Link>
        </div>
      </div>
    </div>
  )
}
