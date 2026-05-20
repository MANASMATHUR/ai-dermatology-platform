'use client'

import { AlertCircle, CheckCircle2, TrendingDown, Info } from 'lucide-react'
import type { AcneAnalysis } from '@/types/skin'

interface Props {
  data: AcneAnalysis
  heatmapUrl?: string
}

const severityConfig: Record<string, any> = {
  clear:    { label: 'Clear', color: '#22c55e', bg: 'rgba(34,197,94,0.1)' },
  mild:     { label: 'Mild',  color: '#a3e635', bg: 'rgba(163,230,53,0.1)' },
  moderate: { label: 'Moderate', color: '#f97316', bg: 'rgba(249,115,22,0.1)' },
  severe:   { label: 'Severe', color: '#ef4444', bg: 'rgba(239,68,68,0.1)' },
}

export function AcneReportCard({ data, heatmapUrl }: Props) {
  const severityKey = data.severity?.toLowerCase() || 'clear'
  const cfg = severityConfig[severityKey] || severityConfig.clear

  return (
    <div
      className="rounded-2xl p-6 space-y-5"
      style={{
        background: 'rgba(26,16,48,0.6)',
        border: '1px solid rgba(45,31,80,0.6)',
      }}
    >
      <div className="flex items-start justify-between">
        <div>
          <h3 className="font-600 text-white flex items-center gap-2">
            <span
              className="w-2 h-2 rounded-full"
              style={{ background: cfg.color }}
            />
            Acne Analysis
          </h3>
          <p className="text-xs mt-1" style={{ color: '#6b5a8a' }}>
            {data.count || 0} lesions detected
          </p>
        </div>
        <span
          className="badge text-xs"
          style={{ background: cfg.bg, color: cfg.color, border: `1px solid ${cfg.color}30` }}
        >
          {cfg.label}
        </span>
      </div>

      <div>
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs" style={{ color: '#6b5a8a' }}>Severity Score</span>
          <span className="text-sm font-700" style={{ color: cfg.color }}>{Math.round(data.score)}/100</span>
        </div>
        <div className="progress-bar">
          <div className="progress-fill" style={{ width: `${data.score}%`, background: cfg.color }} />
        </div>
      </div>

      {data.lesions && (
        <div>
          <p className="text-xs font-600 mb-3" style={{ color: '#a78bca' }}>Lesion Breakdown</p>
          <div className="grid grid-cols-2 gap-2">
            {Object.entries(data.lesions).map(([type, count]) => (
              <div
                key={type}
                className="flex items-center justify-between rounded-lg px-3 py-2"
                style={{ background: 'rgba(34,22,66,0.5)' }}
              >
                <span className="text-xs capitalize" style={{ color: '#c4b5d8' }}>{type}</span>
                <span className="text-xs font-700 text-white">{count}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {heatmapUrl && (
        <div>
          <p className="text-xs font-600 mb-2" style={{ color: '#a78bca' }}>Acne Heatmap</p>
          <img
            src={heatmapUrl}
            alt="Acne heatmap"
            className="w-full rounded-xl object-cover"
            style={{ maxHeight: '180px' }}
          />
        </div>
      )}
    </div>
  )
}
