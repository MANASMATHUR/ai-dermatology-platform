'use client'

import { usePathname } from 'next/navigation'
import { Bell, Search, ScanLine, ChevronRight } from 'lucide-react'
import Link from 'next/link'

const breadcrumbMap: Record<string, string> = {
  dashboard: 'Dashboard',
  'ai-skin-scan': 'AI Skin Scan',
  upload: 'Upload',
  'live-scan': 'Live Scan',
  compare: 'Compare',
  'skin-history': 'History',
  progress: 'Progress',
  routines: 'Routines',
  recommendations: 'Recommendations',
  'product-analyzer': 'Products',
  profile: 'Profile',
  report: 'Report',
}

function Breadcrumbs() {
  const pathname = usePathname()
  const segments = pathname.split('/').filter(Boolean)

  return (
    <nav className="flex items-center gap-1 text-sm">
      {segments.map((seg, i) => {
        const href = '/' + segments.slice(0, i + 1).join('/')
        const label = breadcrumbMap[seg] ?? seg.replace(/-/g, ' ')
        const isLast = i === segments.length - 1

        return (
          <span key={href} className="flex items-center gap-1">
            {i > 0 && <ChevronRight size={12} style={{ color: '#4a3570' }} />}
            {isLast ? (
              <span className="font-600 text-white capitalize">{label}</span>
            ) : (
              <Link href={href} style={{ color: '#6b5a8a' }} className="hover:text-white transition-colors capitalize">
                {label}
              </Link>
            )}
          </span>
        )
      })}
    </nav>
  )
}

export default function Topbar() {
  return (
    <header
      className="fixed top-0 right-0 z-20 h-16 flex items-center justify-between px-6 gap-4"
      style={{
        left: '240px',
        background: 'rgba(15,10,30,0.85)',
        backdropFilter: 'blur(16px)',
        borderBottom: '1px solid rgba(45,31,80,0.6)',
      }}
    >
      {/* Breadcrumbs */}
      <Breadcrumbs />

      {/* Right actions */}
      <div className="flex items-center gap-3">
        {/* Search */}
        <div className="relative hidden md:block">
          <Search
            size={14}
            className="absolute left-3 top-1/2 -translate-y-1/2"
            style={{ color: '#6b5a8a' }}
          />
          <input
            type="text"
            placeholder="Search..."
            className="input-dark pl-9 pr-4 py-2 text-sm w-48 focus:w-64 transition-all"
            style={{ height: '36px' }}
          />
        </div>

        {/* Quick scan CTA */}
        <Link href="/ai-skin-scan" className="btn-primary py-2 px-3 text-xs hidden sm:inline-flex">
          <ScanLine size={14} />
          New Scan
        </Link>

        {/* Notifications */}
        <button className="relative btn-ghost p-2 rounded-lg" style={{ background: 'rgba(45,31,80,0.4)' }}>
          <Bell size={16} />
          <span
            className="absolute top-1.5 right-1.5 w-1.5 h-1.5 rounded-full"
            style={{ background: '#f97316' }}
          />
        </button>
      </div>
    </header>
  )
}
