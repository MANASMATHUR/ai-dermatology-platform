import AppShell from '@/components/layout/AppShell'
import type { Metadata } from 'next'

export const metadata: Metadata = {
  title: 'GlowUp AI',
  description: 'Your skin health dashboard — scans, history, and progress.',
}

export default function AppLayout({ children }: { children: React.ReactNode }) {
  return <AppShell>{children}</AppShell>
}
