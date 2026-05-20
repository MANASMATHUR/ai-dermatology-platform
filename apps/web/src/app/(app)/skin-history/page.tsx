'use client'

import { useEffect, useState } from 'react'
import Link from 'next/link'
import {
  Calendar, Search, Filter, ArrowUpRight,
  TrendingUp, TrendingDown, Minus, MoreVertical, ScanLine
} from 'lucide-react'
import { skinAnalysisApi } from '@/lib/api/skinAnalysis'
import { getStoredUserId, listCachedScans } from '@/lib/scanCache'
import type { ScanHistoryEntry } from '@/types/skin'

export default function HistoryPage() {
  const [history, setHistory] = useState<ScanHistoryEntry[]>([])
  const [loading, setLoading] = useState(true)
  const [query, setQuery] = useState('')

  useEffect(() => {
    const userId = getStoredUserId() || 'me'
    const cached = listCachedScans()

    skinAnalysisApi
      .listReports(userId)
      .then((res) => {
        const merged = [...res.reports]
        for (const entry of cached) {
          if (!merged.some((m) => m.request_id === entry.request_id)) {
            merged.push(entry)
          }
        }
        merged.sort((a, b) => (b.created_at ?? 0) - (a.created_at ?? 0))
        setHistory(merged)
      })
      .catch(() => {
        setHistory(cached.sort((a, b) => (b.created_at ?? 0) - (a.created_at ?? 0)))
      })
      .finally(() => setLoading(false))
  }, [])

  const filtered = history.filter((entry) => {
    if (!query.trim()) return true
    const q = query.toLowerCase()
    const type = entry.metadata?.scan_type?.replace('_', ' ') ?? ''
    const id = entry.request_id.toLowerCase()
    return type.includes(q) || id.includes(q)
  })

  return (
    <div className="space-y-8 animate-fade-in">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-display font-800 text-white">Skin History</h1>
          <p style={{ color: '#a78bca' }} className="text-sm">Track your progress and revisit past analysis reports</p>
        </div>
        <div className="flex items-center gap-3">
           <div className="relative">
              <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-surface-border" />
              <input
                type="text"
                placeholder="Search scans..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                className="input-dark pl-9 pr-4 py-2 text-sm w-48"
              />
           </div>
           <button type="button" className="btn-secondary py-2 px-3" aria-label="Filter">
              <Filter size={14} />
           </button>
           <Link href="/ai-skin-scan" className="btn-primary py-2 px-4 text-sm">
              <ScanLine size={14} />
              New Scan
           </Link>
        </div>
      </div>

      {loading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
           {[1, 2, 3, 4, 5, 6].map((i) => <div key={i} className="h-[180px] skeleton" />)}
        </div>
      ) : filtered.length === 0 ? (
        <div className="text-center py-16 rounded-2xl border border-surface-border bg-surface-card">
          <p className="text-white font-600 mb-2">No scans yet</p>
          <p className="text-sm mb-6" style={{ color: '#6b5a8a' }}>Run your first AI skin scan to start tracking progress.</p>
          <Link href="/ai-skin-scan" className="btn-primary inline-flex">Start Scan</Link>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {filtered.map((entry, i) => {
             const overallScore = entry.scan_report?.summary?.overall_skin_score ?? 0
             const prevScore = i < filtered.length - 1
               ? (filtered[i + 1].scan_report?.summary?.overall_skin_score ?? 0)
               : overallScore
             const diff = Math.round(overallScore - prevScore)
             const entryId = entry.request_id
             const scanType = entry.metadata?.scan_type || 'full_face'
             const createdAt = entry.created_at ? entry.created_at * 1000 : Date.now()
             const imageUrl = entry.asset_urls?.original_image_url

             return (
                <Link
                  key={entryId}
                  href={`/ai-skin-scan/report/${entryId}`}
                  className="group relative rounded-2xl p-5 bg-surface-card border border-surface-border hover:border-brand-500/30 transition-all card-hover"
                >
                  <div className="flex items-start justify-between mb-4">
                     <div className="flex items-center gap-3">
                        <div className="w-12 h-12 rounded-xl bg-brand-500/10 flex items-center justify-center overflow-hidden">
                           {imageUrl ? (
                              <img src={imageUrl} className="w-full h-full object-cover" alt="Scan" />
                           ) : (
                              <Calendar className="text-brand-400" size={20} />
                           )}
                        </div>
                        <div>
                           <p className="text-xs font-bold uppercase tracking-wider" style={{ color: '#6b5a8a' }}>{scanType.replace('_', ' ')}</p>
                           <p className="text-sm font-600 text-white">{new Date(createdAt).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })}</p>
                        </div>
                     </div>
                     <span className="p-1 rounded-lg text-surface-border" aria-hidden>
                        <MoreVertical size={16} />
                     </span>
                  </div>

                  <div className="flex items-end justify-between mt-auto">
                     <div>
                        <p className="text-xs mb-1" style={{ color: '#6b5a8a' }}>Skin Score</p>
                        <div className="flex items-center gap-2">
                           <span className="text-2xl font-bold text-white">{Math.round(overallScore)}</span>
                           <div className={`flex items-center text-[10px] font-bold ${diff > 0 ? 'text-green-400' : diff < 0 ? 'text-red-400' : 'text-surface-border'}`}>
                              {diff > 0 ? <TrendingUp size={10} className="mr-0.5" /> : diff < 0 ? <TrendingDown size={10} className="mr-0.5" /> : <Minus size={10} className="mr-0.5" />}
                              {Math.abs(diff)}
                           </div>
                        </div>
                     </div>
                     <div className="flex items-center gap-1 text-[10px] font-600 text-brand-400 opacity-0 group-hover:opacity-100 transition-opacity">
                        View Report
                        <ArrowUpRight size={12} />
                     </div>
                  </div>
                </Link>
             )
          })}
        </div>
      )}
    </div>
  )
}
