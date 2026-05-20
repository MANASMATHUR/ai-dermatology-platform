'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'
import {
  LayoutDashboard,
  ScanLine,
  History,
  TrendingUp,
  ChevronRight,
  Bell,
  LogOut,
} from 'lucide-react'

const navGroups = [
  {
    label: 'Core',
    items: [
      { href: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
      { href: '/ai-skin-scan', label: 'AI Skin Scan', icon: ScanLine },
      { href: '/skin-history', label: 'History', icon: History },
      { href: '/progress', label: 'Progress', icon: TrendingUp },
    ],
  },
]

export default function Sidebar() {
  const pathname = usePathname()

  const isActive = (href: string) =>
    pathname === href || pathname.startsWith(href + '/')

  return (
    <aside
      className="fixed left-0 top-0 h-screen w-60 flex flex-col z-30"
      style={{
        background: 'rgba(15,10,30,0.95)',
        borderRight: '1px solid rgba(45,31,80,0.8)',
        backdropFilter: 'blur(20px)',
      }}
    >
      {/* Logo */}
      <div className="flex items-center gap-3 px-5 py-5 border-b border-surface-border">
        <div
          className="w-8 h-8 rounded-lg flex items-center justify-center text-sm font-bold"
          style={{ background: 'linear-gradient(135deg, #c144f3, #f97316)' }}
        >
          G
        </div>
        <div>
          <p className="font-display font-700 text-sm text-white leading-tight">GlowUp AI</p>
          <p className="text-xs" style={{ color: '#6b5a8a' }}>Skin Intelligence</p>
        </div>
      </div>

      {/* Nav */}
      <nav className="flex-1 overflow-y-auto py-4 px-3 space-y-6">
        {navGroups.map((group) => (
          <div key={group.label}>
            <p
              className="text-xs font-600 uppercase tracking-wider px-3 mb-2"
              style={{ color: '#4a3570' }}
            >
              {group.label}
            </p>
            <div className="space-y-0.5">
              {group.items.map(({ href, label, icon: Icon }) => {
                const active = isActive(href)
                return (
                  <Link
                    key={href}
                    href={href}
                    className={`nav-item ${active ? 'active' : ''}`}
                    style={active ? { borderLeft: 'none', paddingLeft: '12px' } : {}}
                  >
                    <Icon size={16} />
                    <span className="flex-1">{label}</span>
                    {active && <ChevronRight size={12} style={{ color: '#c144f3' }} />}
                  </Link>
                )
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Bottom */}
      <div className="p-3 border-t" style={{ borderColor: 'rgba(45,31,80,0.6)' }}>
        <div
          className="flex items-center gap-3 p-3 rounded-lg mb-2"
          style={{ background: 'rgba(193,68,243,0.08)' }}
        >
          <div
            className="w-8 h-8 rounded-full flex items-center justify-center text-xs font-bold text-white"
            style={{ background: 'linear-gradient(135deg, #c144f3, #a721d9)' }}
          >
            U
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-xs font-500 text-white truncate">User Name</p>
            <p className="text-xs" style={{ color: '#6b5a8a' }}>Pro Plan</p>
          </div>
          <button className="btn-ghost p-1">
            <Bell size={14} />
          </button>
        </div>
        <button
          className="btn-ghost w-full justify-start text-xs"
          style={{ color: '#6b5a8a' }}
        >
          <LogOut size={14} />
          Sign Out
        </button>
      </div>
    </aside>
  )
}
