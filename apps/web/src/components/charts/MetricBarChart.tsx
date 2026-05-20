'use client'

import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts'

export interface MetricBar {
  label: string
  value: number
  color?: string
}

interface Props {
  data: MetricBar[]
  maxValue?: number
}

export function MetricBarChart({ data, maxValue = 100 }: Props) {
  const formatted = data.map((d) => ({
    name: d.label,
    value: d.value,
    fill: d.color ?? '#c144f3',
  }))

  return (
    <ResponsiveContainer width="100%" height={160}>
      <BarChart data={formatted} margin={{ top: 4, right: 4, left: -24, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(45,31,80,0.5)" vertical={false} />
        <XAxis
          dataKey="name"
          tick={{ fill: '#6b5a8a', fontSize: 10 }}
          axisLine={false}
          tickLine={false}
        />
        <YAxis
          domain={[0, maxValue]}
          tick={{ fill: '#6b5a8a', fontSize: 10 }}
          axisLine={false}
          tickLine={false}
        />
        <Tooltip
          contentStyle={{
            background: '#1a1030',
            border: '1px solid rgba(45,31,80,0.8)',
            borderRadius: '8px',
            fontSize: '12px',
          }}
        />
        <Bar dataKey="value" radius={[6, 6, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  )
}
