'use client'

import { Sparkles, AlertTriangle } from 'lucide-react'
import type { Recommendation, SkinRoutine } from '@/types/skin'

const priorityStyle: Record<string, { bg: string; color: string }> = {
  high: { bg: 'rgba(239,68,68,0.15)', color: '#fca5a5' },
  medium: { bg: 'rgba(249,115,22,0.15)', color: '#fb923c' },
  low: { bg: 'rgba(34,197,94,0.15)', color: '#86efac' },
}

interface Props {
  recommendations?: Recommendation[]
  routine?: SkinRoutine
  status?: string
}

export function RecommendationsCard({ recommendations = [], routine, status }: Props) {
  const hasRoutine =
    routine &&
    (routine.morning?.length || routine.night?.length || routine.weekly?.length)

  if (!recommendations.length && !hasRoutine) {
    return (
      <div
        className="rounded-2xl p-6"
        style={{ background: 'rgba(26,16,48,0.6)', border: '1px solid rgba(45,31,80,0.6)' }}
      >
        <p className="text-sm" style={{ color: '#6b5a8a' }}>
          {status === 'not_generated'
            ? 'Recommendations were not generated for this scan. Try another photo with better lighting.'
            : 'No personalised recommendations for this scan yet.'}
        </p>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {recommendations.length > 0 && (
        <div
          className="rounded-2xl p-6"
          style={{ background: 'rgba(26,16,48,0.6)', border: '1px solid rgba(45,31,80,0.6)' }}
        >
          <div className="flex items-center gap-2 mb-5">
            <Sparkles size={18} className="text-brand-400" />
            <h3 className="font-600 text-white">AI Recommendations</h3>
          </div>
          <p className="text-xs mb-4" style={{ color: '#6b5a8a' }}>
            AI-estimated skincare guidance — not a medical diagnosis. Consult a dermatologist for medical concerns.
          </p>
          <div className="space-y-3">
            {recommendations.map((rec) => {
              const style = priorityStyle[rec.priority] ?? priorityStyle.medium
              return (
                <div
                  key={rec.id}
                  className="rounded-xl p-4"
                  style={{ background: 'rgba(34,22,66,0.5)', border: '1px solid rgba(45,31,80,0.4)' }}
                >
                  <div className="flex items-start justify-between gap-3 mb-2">
                    <div>
                      <p className="text-xs font-600 capitalize" style={{ color: '#c144f3' }}>
                        {rec.category.replace(/_/g, ' ')}
                      </p>
                      <p className="text-sm font-600 text-white mt-0.5">{rec.title}</p>
                    </div>
                    <span
                      className="badge text-[10px] shrink-0"
                      style={{ background: style.bg, color: style.color }}
                    >
                      {rec.priority}
                    </span>
                  </div>
                  <p className="text-xs leading-relaxed" style={{ color: '#a78bca' }}>{rec.why}</p>
                  {rec.safety_note && (
                    <p className="text-[11px] mt-2 flex items-start gap-1.5" style={{ color: '#6b5a8a' }}>
                      <AlertTriangle size={12} className="shrink-0 mt-0.5" />
                      {rec.safety_note}
                    </p>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {hasRoutine && (
        <div
          className="rounded-2xl p-6"
          style={{ background: 'rgba(26,16,48,0.6)', border: '1px solid rgba(45,31,80,0.6)' }}
        >
          <h3 className="font-600 text-white mb-4">Suggested Routine</h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {(['morning', 'night', 'weekly'] as const).map((slot) => {
              const steps = routine?.[slot] ?? []
              if (!steps.length) return null
              return (
                <div key={slot} className="rounded-xl p-4" style={{ background: 'rgba(34,22,66,0.5)' }}>
                  <p className="text-xs font-700 uppercase mb-3 capitalize" style={{ color: '#c144f3' }}>
                    {slot}
                  </p>
                  <ul className="space-y-2">
                    {steps.map((step, i) => (
                      <li key={i} className="text-xs" style={{ color: '#c4b5d8' }}>
                        {typeof step === 'string' ? step : step}
                      </li>
                    ))}
                  </ul>
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
