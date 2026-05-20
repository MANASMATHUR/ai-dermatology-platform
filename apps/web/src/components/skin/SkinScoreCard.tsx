'use client'

interface Props {
  score: number
  grade: string
  size?: 'sm' | 'md' | 'lg'
}

const gradeColor: Record<string, string> = {
  A: '#22c55e', B: '#a3e635', C: '#f97316', D: '#ef4444', F: '#dc2626',
}

export function SkinScoreCard({ score, grade, size = 'md' }: Props) {
  const radius = size === 'lg' ? 52 : size === 'sm' ? 36 : 44
  const stroke = size === 'lg' ? 8 : 6
  const circumference = 2 * Math.PI * radius
  const progress = (score / 100) * circumference
  const dim = (radius + stroke) * 2

  return (
    <div className="flex flex-col items-center gap-3">
      {/* Circular progress */}
      <div className="relative" style={{ width: dim, height: dim }}>
        <svg width={dim} height={dim} style={{ transform: 'rotate(-90deg)' }}>
          {/* Track */}
          <circle
            cx={dim / 2}
            cy={dim / 2}
            r={radius}
            fill="none"
            stroke="rgba(45,31,80,0.6)"
            strokeWidth={stroke}
          />
          {/* Progress */}
          <circle
            cx={dim / 2}
            cy={dim / 2}
            r={radius}
            fill="none"
            stroke="url(#scoreGradient)"
            strokeWidth={stroke}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={circumference - progress}
            style={{ transition: 'stroke-dashoffset 0.8s ease' }}
          />
          <defs>
            <linearGradient id="scoreGradient" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#c144f3" />
              <stop offset="100%" stopColor="#f97316" />
            </linearGradient>
          </defs>
        </svg>
        {/* Center text */}
        <div
          className="absolute inset-0 flex flex-col items-center justify-center"
          style={{ transform: 'rotate(0deg)' }}
        >
          <span
            className="font-display font-800 leading-none gradient-text"
            style={{ fontSize: size === 'lg' ? '2.5rem' : size === 'sm' ? '1.25rem' : '1.75rem' }}
          >
            {score}
          </span>
          <span
            className="text-xs font-500 mt-0.5"
            style={{ color: '#6b5a8a', fontSize: size === 'sm' ? '9px' : '11px' }}
          >
            /100
          </span>
        </div>
      </div>

      {/* Grade badge */}
      <div className="text-center">
        <span
          className="text-xs font-700 px-2 py-0.5 rounded-full"
          style={{
            background: (gradeColor[grade] ?? '#6b5a8a') + '20',
            color: gradeColor[grade] ?? '#6b5a8a',
            border: `1px solid ${gradeColor[grade] ?? '#6b5a8a'}40`,
          }}
        >
          Grade {grade}
        </span>
      </div>
    </div>
  )
}
