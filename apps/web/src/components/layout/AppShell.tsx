'use client'

import Sidebar from './Sidebar'
import Topbar from './Topbar'
import MobileNav from './MobileNav'

interface AppShellProps {
  children: React.ReactNode
}

export default function AppShell({ children }: AppShellProps) {
  return (
    <div className="min-h-screen" style={{ background: '#0f0a1e' }}>
      {/* Desktop Sidebar */}
      <div className="hidden lg:block">
        <Sidebar />
      </div>

      {/* Mobile Nav */}
      <div className="lg:hidden">
        <MobileNav />
      </div>

      {/* Topbar */}
      <div className="hidden lg:block">
        <Topbar />
      </div>

      {/* Main content */}
      <main
        className="lg:ml-60 lg:mt-16 min-h-screen"
        style={{
          background:
            'radial-gradient(ellipse at 20% 0%, rgba(193,68,243,0.06) 0%, transparent 50%), #0f0a1e',
        }}
      >
        <div className="p-6 md:p-8">{children}</div>
      </main>
    </div>
  )
}
