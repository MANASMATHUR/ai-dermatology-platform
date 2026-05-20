import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: {
    default: 'GlowUp AI — AI-Powered Dermatology Platform',
    template: '%s | GlowUp AI',
  },
  description:
    'Advanced AI skin analysis platform. Detect acne, pigmentation, aging, and get personalised skincare recommendations powered by deep learning.',
  keywords: ['AI dermatology', 'skin analysis', 'acne detection', 'skincare', 'GlowUp'],
  authors: [{ name: 'GlowUp Tech' }],
  themeColor: '#0f0a1e',
  openGraph: {
    type: 'website',
    title: 'GlowUp AI — AI-Powered Dermatology Platform',
    description: 'Understand your skin like never before with AI-powered analysis.',
    siteName: 'GlowUp AI',
  },
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap"
          rel="stylesheet"
        />
      </head>
      <body className="bg-surface text-white antialiased">{children}</body>
    </html>
  )
}
