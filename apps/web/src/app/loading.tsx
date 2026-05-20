export default function Loading() {
  return (
    <div className="flex min-h-screen items-center justify-center" style={{ background: '#0f0a1e' }}>
      <div className="flex flex-col items-center gap-4">
        <div
          className="w-10 h-10 rounded-full border-2 border-brand-500/30 border-t-brand-400 animate-spin"
          aria-hidden
        />
        <p className="text-sm" style={{ color: '#6b5a8a' }}>Loading...</p>
      </div>
    </div>
  )
}
