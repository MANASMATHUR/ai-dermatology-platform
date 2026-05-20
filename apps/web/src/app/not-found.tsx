import Link from 'next/link'

export default function NotFound() {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center px-6 text-center" style={{ background: '#0f0a1e' }}>
      <h1 className="font-display font-800 text-4xl gradient-text mb-2">404</h1>
      <p className="text-white font-600 mb-2">Page not found</p>
      <p className="text-sm mb-8 max-w-sm" style={{ color: '#a78bca' }}>
        This page does not exist or was moved. Head back to your dashboard or start a new scan.
      </p>
      <div className="flex gap-3">
        <Link href="/dashboard" className="btn-secondary">Dashboard</Link>
        <Link href="/ai-skin-scan" className="btn-primary">AI Skin Scan</Link>
      </div>
    </div>
  )
}
