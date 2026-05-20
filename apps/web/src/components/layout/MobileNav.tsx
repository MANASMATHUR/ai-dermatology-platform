'use client'

import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { LayoutDashboard, ScanLine, History, TrendingUp, UserCircle } from 'lucide-react'

const tabs = [
  { href: '/dashboard', label: 'Home', icon: LayoutDashboard },
  { href: '/ai-skin-scan', label: 'Scan', icon: ScanLine },
  { href: '/skin-history', label: 'History', icon: History },
  { href: '/progress', label: 'Progress', icon: TrendingUp },
  { href: '/dashboard', label: 'Profile', icon: UserCircle },
]

export default function MobileNav() {
  const pathname = usePathname()

  return (
    <>
      {/* Mobile header */}
      <header
        className="fixed top-0 left-0 right-0 z-30 h-14 flex items-center justify-between px-5"
        style={{
          background: 'rgba(15,10,30,0.9)',
          backdropFilter: 'blur(16px)',
          borderBottom: '1px solid rgba(45,31,80,0.6)',
        }}
      >
        <div className="flex items-center gap-2">
          <div
            className="w-7 h-7 rounded-lg flex items-center justify-center text-xs font-bold text-white"
            style={{ background: 'linear-gradient(135deg, #c144f3, #f97316)' }}
          >
            G
          </div>
          <span className="font-display font-600 text-sm text-white">GlowUp AI</span>
        </div>
        <Link href="/ai-skin-scan" className="btn-primary py-1.5 px-3 text-xs">
          <ScanLine size={12} />
          Scan
        </Link>
      </header>

      {/* Bottom tab bar */}
      <nav
        className="fixed bottom-0 left-0 right-0 z-30 flex"
        style={{
          background: 'rgba(15,10,30,0.95)',
          backdropFilter: 'blur(20px)',
          borderTop: '1px solid rgba(45,31,80,0.6)',
          paddingBottom: 'env(safe-area-inset-bottom)',
        }}
      >
        {tabs.map(({ href, label, icon: Icon }) => {
          const active = pathname === href || pathname.startsWith(href + '/')
          return (
            <Link
              key={href}
              href={href}
              className="flex-1 flex flex-col items-center justify-center py-3 gap-0.5"
              style={{ color: active ? '#c144f3' : '#6b5a8a' }}
            >
              <Icon size={20} />
              <span className="text-xs font-500">{label}</span>
              {active && (
                <span
                  className="absolute top-0 w-8 h-0.5 rounded-full"
                  style={{ background: '#c144f3' }}
                />
              )}
            </Link>
          )
        })}
      </nav>

      {/* Spacer for content */}
      <div className="h-14" />
    </>
  )
}
