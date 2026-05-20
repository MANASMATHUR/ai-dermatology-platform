'use client'

import { Clock, Zap, Target } from 'lucide-react'
import type { AgingAnalysis } from '@/types/skin'

interface Props {
  data: AgingAnalysis
  overlayUrl?: string
}

export function AgingReportCard({ data, overlayUrl }: Props) {
  return (
    <div
      className="rounded-2xl p-6 space-y-6"
      style={{
        background: 'rgba(26,16,48,0.6)',
        border: '1px solid rgba(45,31,80,0.6)',
      }}
    >
      <div className="flex items-start justify-between">
        <div>
          <h3 className="font-600 text-white flex items-center gap-2">
            <span className="w-2 h-2 rounded-full" style={{ background: '#38bdf8' }} />
            Aging & Texture
          </h3>
          <p className="text-xs mt-1" style={{ color: '#6b5a8a' }}>
            Fine lines and texture analysis
          </p>
        </div>
        <div className="text-right">
          <p className="text-2xl font-bold gradient-text">{data.estimated_age || '--'}</p>
          <p className="text-[10px] uppercase font-bold" style={{ color: '#6b5a8a' }}>Est. Age</p>
        </div>
      </div>

      <div className="grid grid-cols-3 gap-3">
        {[
          { label: 'Wrinkles', value: data.wrinkle_score, icon: Clock, color: '#38bdf8' },
          { label: 'Elasticity', value: data.elasticity_score, icon: Zap, color: '#f97316' },
          { label: 'Pores', value: data.pores_score, icon: Target, color: '#a3e635' },
        ].map((item) => (
          <div key={item.label} className="text-center p-3 rounded-xl bg-surface-elevated/40 border border-surface-border">
             <item.icon size={14} style={{ color: item.color }} className="mx-auto mb-2" />
             <p className="text-sm font-bold text-white">{Math.round(item.value || 0)}</p>
             <p className="text-[10px]" style={{ color: '#6b5a8a' }}>{item.label}</p>
          </div>
        ))}
      </div>

      {overlayUrl && (
        <div className="relative group">
           <p className="text-xs font-600 mb-2" style={{ color: '#a78bca' }}>Texture Overlay</p>
           <img src={overlayUrl} alt="Aging overlay" className="w-full rounded-xl" />
        </div>
      )}
    </div>
  )
}
