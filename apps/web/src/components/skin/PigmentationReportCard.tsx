'use client'

import { Info } from 'lucide-react'
import type { PigmentationAnalysis } from '@/types/skin'

interface Props {
  data: PigmentationAnalysis
  heatmapUrl?: string
}

export function PigmentationReportCard({ data, heatmapUrl }: Props) {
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
            <span className="w-2 h-2 rounded-full" style={{ background: '#e879f9' }} />
            Pigmentation
          </h3>
          <p className="text-xs mt-1" style={{ color: '#6b5a8a' }}>
            Uniformity and spot analysis
          </p>
        </div>
        <span className="badge badge-purple text-xs capitalize">
          {data.type || 'Normal'}
        </span>
      </div>

      <div>
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs" style={{ color: '#6b5a8a' }}>Uniformity Score</span>
          <span className="text-sm font-700 text-white">{Math.round(data.score)}/100</span>
        </div>
        <div className="progress-bar">
          <div className="progress-fill" style={{ width: `${data.score}%`, background: '#e879f9' }} />
        </div>
      </div>

      {heatmapUrl && (
        <div className="relative group">
           <p className="text-xs font-600 mb-2" style={{ color: '#a78bca' }}>Distribution Map</p>
           <img src={heatmapUrl} alt="Pigmentation heatmap" className="w-full rounded-xl" />
        </div>
      )}
    </div>
  )
}
