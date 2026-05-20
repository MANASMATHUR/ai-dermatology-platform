'use client'

import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis,
  ResponsiveContainer, Tooltip
} from 'recharts'

interface Props {
  data: Array<{ metric: string; value: number; fullMark?: number }>
}

export function SkinRadarChart({ data }: Props) {
  const formatted = data.map((d) => ({ ...d, fullMark: d.fullMark ?? 100 }))

  return (
    <ResponsiveContainer width="100%" height={220}>
      <RadarChart data={formatted} margin={{ top: 10, right: 20, bottom: 10, left: 20 }}>
        <PolarGrid stroke="rgba(45,31,80,0.6)" />
        <PolarAngleAxis
          dataKey="metric"
          tick={{ fill: '#6b5a8a', fontSize: 11 }}
        />
        <Tooltip
          contentStyle={{
            background: '#1a1030',
            border: '1px solid rgba(45,31,80,0.8)',
            borderRadius: '8px',
            color: '#f8f4ff',
            fontSize: '12px',
          }}
        />
        <Radar
          name="Skin Health"
          dataKey="value"
          stroke="#c144f3"
          fill="#c144f3"
          fillOpacity={0.2}
          dot={{ fill: '#c144f3', r: 3 }}
        />
      </RadarChart>
    </ResponsiveContainer>
  )
}
