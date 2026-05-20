'use client'

import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Area, AreaChart
} from 'recharts'

interface DataPoint {
  date: string
  overall_score: number
  acne_score?: number
  pigmentation_score?: number
}

interface Props {
  data: DataPoint[]
  showAllMetrics?: boolean
}

function CustomTooltip({ active, payload, label }: any) {
  if (!active || !payload?.length) return null
  return (
    <div className="chart-tooltip">
      <p className="text-xs font-600 mb-2" style={{ color: '#a78bca' }}>{label}</p>
      {payload.map((p: any) => (
        <div key={p.dataKey} className="flex items-center gap-2 text-xs">
          <span className="w-2 h-2 rounded-full" style={{ background: p.color }} />
          <span style={{ color: '#c4b5d8' }}>{p.name}:</span>
          <span className="font-600 text-white">{p.value}</span>
        </div>
      ))}
    </div>
  )
}

export function ProgressLineChart({ data, showAllMetrics = false }: Props) {
  return (
    <ResponsiveContainer width="100%" height={200}>
      <AreaChart data={data} margin={{ top: 5, right: 5, left: -20, bottom: 0 }}>
        <defs>
          <linearGradient id="scoreGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#c144f3" stopOpacity={0.3} />
            <stop offset="95%" stopColor="#c144f3" stopOpacity={0} />
          </linearGradient>
          <linearGradient id="acneGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#f97316" stopOpacity={0.2} />
            <stop offset="95%" stopColor="#f97316" stopOpacity={0} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(45,31,80,0.5)" vertical={false} />
        <XAxis
          dataKey="date"
          tick={{ fill: '#6b5a8a', fontSize: 11 }}
          axisLine={false}
          tickLine={false}
        />
        <YAxis
          domain={[0, 100]}
          tick={{ fill: '#6b5a8a', fontSize: 11 }}
          axisLine={false}
          tickLine={false}
        />
        <Tooltip content={<CustomTooltip />} />
        <Area
          type="monotone"
          dataKey="overall_score"
          name="Skin Score"
          stroke="#c144f3"
          strokeWidth={2.5}
          fill="url(#scoreGrad)"
          dot={{ fill: '#c144f3', r: 3, strokeWidth: 0 }}
          activeDot={{ r: 5, fill: '#c144f3', stroke: '#fff', strokeWidth: 2 }}
        />
        {showAllMetrics && (
          <>
            <Area
              type="monotone"
              dataKey="acne_score"
              name="Acne"
              stroke="#f97316"
              strokeWidth={2}
              fill="url(#acneGrad)"
              strokeDasharray="4 2"
              dot={false}
            />
            <Area
              type="monotone"
              dataKey="pigmentation_score"
              name="Pigmentation"
              stroke="#e879f9"
              strokeWidth={2}
              fill="none"
              strokeDasharray="4 2"
              dot={false}
            />
          </>
        )}
      </AreaChart>
    </ResponsiveContainer>
  )
}
