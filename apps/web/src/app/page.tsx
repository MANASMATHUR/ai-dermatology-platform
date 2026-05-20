import Link from 'next/link'
import {
  ScanLine, TrendingUp, Sparkles, ShieldCheck,
  ArrowRight, Star, Zap, Brain, Users
} from 'lucide-react'
import type { Metadata } from 'next'

export const metadata: Metadata = {
  title: 'GlowUp AI — AI-Powered Dermatology Platform',
  description:
    'Detect acne, pigmentation, and aging with clinical-grade AI. Get personalised skincare routines in seconds.',
}

const features = [
  {
    icon: ScanLine,
    color: '#c144f3',
    title: 'Instant AI Skin Scan',
    desc: 'Upload a photo or use your camera. Our deep-learning model analyses acne, pigmentation, texture, and aging in under 10 seconds.',
  },
  {
    icon: Brain,
    color: '#f97316',
    title: 'Clinical-Grade Analysis',
    desc: 'Trained on 2M+ dermoscopy images across all Fitzpatrick skin types. Results comparable to board-certified dermatologists.',
  },
  {
    icon: Sparkles,
    color: '#38bdf8',
    title: 'Personalised Routines',
    desc: 'Get a morning and evening routine built around your unique skin profile, budget, and ingredient sensitivities.',
  },
  {
    icon: TrendingUp,
    color: '#a3e635',
    title: 'Progress Tracking',
    desc: 'Track your skin health over time with visual before/after comparisons and trend charts. See real results.',
  },
  {
    icon: ShieldCheck,
    color: '#fb923c',
    title: 'Privacy-First',
    desc: 'Your images are encrypted at rest and in transit. We never sell your data. HIPAA & GDPR compliant.',
  },
  {
    icon: Zap,
    color: '#e879f9',
    title: 'Real-Time Live Scan',
    desc: 'Continuous skin quality monitoring via your webcam — ideal for tracking skin tone, oiliness and redness in real time.',
  },
]

const stats = [
  { value: '2M+', label: 'Training Images' },
  { value: '94%', label: 'Detection Accuracy' },
  { value: '50K+', label: 'Active Users' },
  { value: '<10s', label: 'Analysis Time' },
]

const testimonials = [
  {
    name: 'Priya S.',
    role: 'Skincare Enthusiast',
    text: "GlowUp AI found my hyperpigmentation pattern and recommended the exact ingredients I needed. My skin cleared up in 6 weeks.",
    score: 5,
  },
  {
    name: 'Dr. Arjun M.',
    role: 'Dermatologist',
    text: "I recommend GlowUp AI to patients between appointments. The accuracy and detailed reporting genuinely impressed me.",
    score: 5,
  },
  {
    name: 'Riya K.',
    role: 'Content Creator',
    text: "The before/after tracking is incredible. My audience loves when I share my skin progress charts!",
    score: 5,
  },
]

export default function LandingPage() {
  return (
    <div className="min-h-screen" style={{ background: '#0f0a1e', fontFamily: 'Inter, sans-serif' }}>
      {/* ── Navigation ── */}
      <nav
        className="fixed top-0 left-0 right-0 z-50 flex items-center justify-between px-6 md:px-12 h-16"
        style={{
          background: 'rgba(15,10,30,0.85)',
          backdropFilter: 'blur(20px)',
          borderBottom: '1px solid rgba(45,31,80,0.5)',
        }}
      >
        <div className="flex items-center gap-2.5">
          <div
            className="w-8 h-8 rounded-xl flex items-center justify-center font-bold text-white text-sm"
            style={{ background: 'linear-gradient(135deg, #c144f3, #f97316)' }}
          >
            G
          </div>
          <span className="font-display font-700 text-white text-lg">GlowUp AI</span>
          <span
            className="badge badge-purple text-xs ml-1"
            style={{ fontSize: '10px' }}
          >
            BETA
          </span>
        </div>
        <div className="hidden md:flex items-center gap-8">
          {['Features', 'How it Works', 'Pricing', 'Blog'].map((item) => (
            <a
              key={item}
              href={`#${item.toLowerCase().replace(/\s/g, '-')}`}
              className="text-sm font-500 transition-colors"
              style={{ color: '#a78bca' }}
            >
              {item}
            </a>
          ))}
        </div>
        <div className="flex items-center gap-3">
          <Link href="/dashboard" className="btn-secondary py-2 px-4 text-sm hidden sm:inline-flex">
            Sign In
          </Link>
          <Link href="/ai-skin-scan" className="btn-primary py-2 px-4 text-sm">
            Try Free
            <ArrowRight size={14} />
          </Link>
        </div>
      </nav>

      {/* ── Hero ── */}
      <section className="relative pt-32 pb-24 px-6 md:px-12 overflow-hidden">
        {/* Mesh background */}
        <div
          className="absolute inset-0 pointer-events-none"
          style={{
            background:
              'radial-gradient(ellipse at 30% 40%, rgba(193,68,243,0.18) 0%, transparent 55%), radial-gradient(ellipse at 70% 20%, rgba(249,115,22,0.12) 0%, transparent 50%)',
          }}
        />
        {/* Floating orbs */}
        <div
          className="absolute w-80 h-80 rounded-full blur-3xl pointer-events-none animate-spin-slow"
          style={{
            top: '-10%',
            right: '5%',
            background: 'rgba(193,68,243,0.08)',
          }}
        />
        <div
          className="absolute w-64 h-64 rounded-full blur-3xl pointer-events-none"
          style={{
            bottom: '10%',
            left: '5%',
            background: 'rgba(249,115,22,0.07)',
          }}
        />

        <div className="relative max-w-4xl mx-auto text-center">
          <div className="inline-flex items-center gap-2 px-4 py-2 rounded-full mb-6 text-sm font-500"
            style={{
              background: 'rgba(193,68,243,0.12)',
              border: '1px solid rgba(193,68,243,0.3)',
              color: '#e9a8fd',
            }}
          >
            <Zap size={14} />
            AI-Powered · Clinically Validated · Privacy-First
          </div>

          <h1
            className="font-display font-800 mb-6 leading-tight"
            style={{ fontSize: 'clamp(2.5rem, 6vw, 4.5rem)', lineHeight: 1.1 }}
          >
            Understand Your Skin{' '}
            <span className="gradient-text">Like Never Before</span>
          </h1>

          <p
            className="text-lg md:text-xl mb-10 max-w-2xl mx-auto leading-relaxed"
            style={{ color: '#a78bca' }}
          >
            GlowUp AI analyses your skin for acne, pigmentation, aging signs, and more —
            in seconds. Get a dermatologist-level report and a personalised routine
            without leaving your home.
          </p>

          <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
            <Link href="/ai-skin-scan" className="btn-primary py-3.5 px-8 text-base">
              <ScanLine size={18} />
              Scan My Skin — Free
            </Link>
            <Link href="/dashboard" className="btn-secondary py-3.5 px-8 text-base">
              View Dashboard
              <ArrowRight size={16} />
            </Link>
          </div>

          <p className="mt-5 text-xs" style={{ color: '#4a3570' }}>
            No credit card required · Results in under 10 seconds · HIPAA compliant
          </p>
        </div>

        {/* Hero UI Preview */}
        <div className="relative max-w-5xl mx-auto mt-16">
          <div
            className="rounded-2xl overflow-hidden"
            style={{
              background: 'rgba(26,16,48,0.8)',
              border: '1px solid rgba(45,31,80,0.8)',
              boxShadow: '0 32px 80px rgba(0,0,0,0.6), 0 0 60px rgba(193,68,243,0.12)',
            }}
          >
            {/* Browser chrome */}
            <div
              className="flex items-center gap-2 px-4 py-3"
              style={{ borderBottom: '1px solid rgba(45,31,80,0.6)' }}
            >
              <span className="w-3 h-3 rounded-full" style={{ background: '#ef4444' }} />
              <span className="w-3 h-3 rounded-full" style={{ background: '#f59e0b' }} />
              <span className="w-3 h-3 rounded-full" style={{ background: '#22c55e' }} />
              <div
                className="flex-1 mx-4 py-1 px-3 rounded-md text-xs"
                style={{ background: 'rgba(15,10,30,0.6)', color: '#6b5a8a' }}
              >
                app.glowup.ai/ai-skin-scan
              </div>
            </div>

            {/* Dashboard preview */}
            <div className="p-6 grid grid-cols-3 gap-4">
              {/* Score card */}
              <div
                className="col-span-1 rounded-xl p-5 flex flex-col items-center justify-center"
                style={{ background: 'rgba(193,68,243,0.08)', border: '1px solid rgba(193,68,243,0.2)' }}
              >
                <div
                  className="w-24 h-24 rounded-full flex items-center justify-center mb-3"
                  style={{
                    background: 'conic-gradient(#c144f3 0% 82%, rgba(45,31,80,0.5) 82% 100%)',
                  }}
                >
                  <div
                    className="w-16 h-16 rounded-full flex flex-col items-center justify-center"
                    style={{ background: '#1a1030' }}
                  >
                    <span className="text-2xl font-bold gradient-text">82</span>
                    <span className="text-xs" style={{ color: '#6b5a8a' }}>/100</span>
                  </div>
                </div>
                <p className="text-xs font-600 text-white">Skin Score</p>
                <p className="text-xs mt-1" style={{ color: '#22c55e' }}>↑ +4 this week</p>
              </div>

              {/* Metrics */}
              <div className="col-span-2 grid grid-cols-3 gap-3">
                {[
                  { label: 'Acne', value: '14%', color: '#f97316', change: '−3%' },
                  { label: 'Pigmentation', value: '22%', color: '#e879f9', change: '−1%' },
                  { label: 'Aging', value: '31%', color: '#38bdf8', change: 'stable' },
                ].map((m) => (
                  <div
                    key={m.label}
                    className="rounded-xl p-4"
                    style={{ background: 'rgba(34,22,66,0.6)', border: '1px solid rgba(45,31,80,0.5)' }}
                  >
                    <div className="w-6 h-6 rounded-md mb-2" style={{ background: m.color + '22' }}>
                      <div className="w-full h-full rounded-md" style={{ background: m.color + '44' }} />
                    </div>
                    <p className="text-lg font-bold text-white">{m.value}</p>
                    <p className="text-xs" style={{ color: '#6b5a8a' }}>{m.label}</p>
                    <p className="text-xs mt-0.5" style={{ color: '#22c55e' }}>{m.change}</p>
                  </div>
                ))}

                {/* Mini chart bars */}
                <div
                  className="col-span-3 rounded-xl p-4"
                  style={{ background: 'rgba(34,22,66,0.6)', border: '1px solid rgba(45,31,80,0.5)' }}
                >
                  <p className="text-xs font-600 text-white mb-3">30-Day Skin Trend</p>
                  <div className="flex items-end gap-1 h-10">
                    {[40, 55, 48, 62, 58, 70, 65, 72, 68, 78, 75, 82].map((h, i) => (
                      <div
                        key={i}
                        className="flex-1 rounded-sm"
                        style={{
                          height: `${h}%`,
                          background: i === 11
                            ? 'linear-gradient(180deg, #c144f3, #a721d9)'
                            : 'rgba(193,68,243,0.25)',
                        }}
                      />
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Glow under the card */}
          <div
            className="absolute inset-x-10 bottom-0 h-20 blur-2xl -z-10"
            style={{ background: 'rgba(193,68,243,0.15)' }}
          />
        </div>
      </section>

      {/* ── Stats ── */}
      <section className="py-16 px-6" style={{ borderTop: '1px solid rgba(45,31,80,0.4)', borderBottom: '1px solid rgba(45,31,80,0.4)' }}>
        <div className="max-w-4xl mx-auto grid grid-cols-2 md:grid-cols-4 gap-8">
          {stats.map(({ value, label }) => (
            <div key={label} className="text-center">
              <p className="font-display font-800 text-3xl gradient-text mb-1">{value}</p>
              <p className="text-sm" style={{ color: '#6b5a8a' }}>{label}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ── Features ── */}
      <section id="features" className="py-24 px-6 md:px-12">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-14">
            <p className="badge badge-purple mb-4 text-xs">FEATURES</p>
            <h2 className="font-display font-700 text-3xl md:text-4xl text-white mb-4">
              Everything you need to master your skin
            </h2>
            <p className="text-base max-w-xl mx-auto" style={{ color: '#a78bca' }}>
              From instant AI scans to long-term progress tracking, GlowUp AI is
              your complete dermatology companion.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
            {features.map(({ icon: Icon, color, title, desc }) => (
              <div
                key={title}
                className="rounded-2xl p-6 card-hover"
                style={{
                  background: 'rgba(26,16,48,0.6)',
                  border: '1px solid rgba(45,31,80,0.6)',
                }}
              >
                <div
                  className="w-11 h-11 rounded-xl flex items-center justify-center mb-4"
                  style={{ background: color + '18' }}
                >
                  <Icon size={20} style={{ color }} />
                </div>
                <h3 className="font-600 text-white mb-2">{title}</h3>
                <p className="text-sm leading-relaxed" style={{ color: '#6b5a8a' }}>{desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── How it Works ── */}
      <section id="how-it-works" className="py-24 px-6 md:px-12" style={{ background: 'rgba(26,16,48,0.3)' }}>
        <div className="max-w-4xl mx-auto">
          <div className="text-center mb-14">
            <p className="badge badge-orange mb-4 text-xs">HOW IT WORKS</p>
            <h2 className="font-display font-700 text-3xl md:text-4xl text-white mb-4">
              Skin analysis in 3 simple steps
            </h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
            {[
              {
                step: '01',
                title: 'Upload or Capture',
                desc: 'Take a selfie with your camera or upload an existing photo. Good lighting gets the best results.',
                color: '#c144f3',
              },
              {
                step: '02',
                title: 'AI Analyses',
                desc: 'Our multi-model pipeline detects acne lesions, pigmentation patterns, wrinkles, and skin tone in real time.',
                color: '#f97316',
              },
              {
                step: '03',
                title: 'Get Your Report',
                desc: 'Receive a detailed score breakdown, heatmap overlay, and personalised product & lifestyle recommendations.',
                color: '#38bdf8',
              },
            ].map(({ step, title, desc, color }, i) => (
              <div key={step} className="text-center relative">
                {i < 2 && (
                  <div
                    className="absolute top-8 left-3/4 w-1/2 h-px hidden md:block"
                    style={{ background: 'linear-gradient(90deg, rgba(45,31,80,0.8), transparent)' }}
                  />
                )}
                <div
                  className="w-16 h-16 rounded-2xl flex items-center justify-center mx-auto mb-5 text-xl font-bold"
                  style={{ background: color + '18', color, border: `1px solid ${color}30` }}
                >
                  {step}
                </div>
                <h3 className="font-600 text-white mb-2">{title}</h3>
                <p className="text-sm leading-relaxed" style={{ color: '#6b5a8a' }}>{desc}</p>
              </div>
            ))}
          </div>

          <div className="mt-12 text-center">
            <Link href="/ai-skin-scan" className="btn-primary py-3.5 px-8 text-base">
              Start Your Free Scan
              <ArrowRight size={16} />
            </Link>
          </div>
        </div>
      </section>

      {/* ── Testimonials ── */}
      <section className="py-24 px-6 md:px-12">
        <div className="max-w-5xl mx-auto">
          <div className="text-center mb-14">
            <p className="badge badge-purple mb-4 text-xs">TESTIMONIALS</p>
            <h2 className="font-display font-700 text-3xl text-white mb-4">
              Loved by users & doctors alike
            </h2>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            {testimonials.map(({ name, role, text, score }) => (
              <div
                key={name}
                className="rounded-2xl p-6"
                style={{
                  background: 'rgba(26,16,48,0.6)',
                  border: '1px solid rgba(45,31,80,0.6)',
                }}
              >
                <div className="flex gap-0.5 mb-4">
                  {Array.from({ length: score }).map((_, i) => (
                    <Star key={i} size={14} fill="#f97316" style={{ color: '#f97316' }} />
                  ))}
                </div>
                <p className="text-sm leading-relaxed mb-5" style={{ color: '#c4b5d8' }}>
                  &ldquo;{text}&rdquo;
                </p>
                <div className="flex items-center gap-3">
                  <div
                    className="w-9 h-9 rounded-full flex items-center justify-center text-xs font-bold text-white"
                    style={{ background: 'linear-gradient(135deg, #c144f3, #a721d9)' }}
                  >
                    {name[0]}
                  </div>
                  <div>
                    <p className="text-sm font-600 text-white">{name}</p>
                    <p className="text-xs" style={{ color: '#6b5a8a' }}>{role}</p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── CTA ── */}
      <section className="py-24 px-6 text-center">
        <div
          className="max-w-2xl mx-auto rounded-3xl p-12"
          style={{
            background: 'linear-gradient(135deg, rgba(193,68,243,0.15), rgba(249,115,22,0.1))',
            border: '1px solid rgba(193,68,243,0.3)',
          }}
        >
          <div
            className="w-16 h-16 rounded-2xl flex items-center justify-center mx-auto mb-6"
            style={{ background: 'linear-gradient(135deg, #c144f3, #f97316)' }}
          >
            <Sparkles size={28} className="text-white" />
          </div>
          <h2 className="font-display font-700 text-3xl md:text-4xl text-white mb-4">
            Ready to glow up?
          </h2>
          <p className="text-base mb-8" style={{ color: '#a78bca' }}>
            Join 50,000+ people who have transformed their skin with GlowUp AI.
            Start for free — no credit card needed.
          </p>
          <Link href="/ai-skin-scan" className="btn-primary py-4 px-10 text-base">
            <ScanLine size={20} />
            Get My Free Skin Report
          </Link>
          <div className="flex items-center justify-center gap-6 mt-6">
            {['No credit card', 'HIPAA Compliant', 'Delete anytime'].map((item) => (
              <span key={item} className="flex items-center gap-1.5 text-xs" style={{ color: '#6b5a8a' }}>
                <ShieldCheck size={12} style={{ color: '#22c55e' }} />
                {item}
              </span>
            ))}
          </div>
        </div>
      </section>

      {/* ── Footer ── */}
      <footer
        className="py-10 px-6 md:px-12 text-center"
        style={{ borderTop: '1px solid rgba(45,31,80,0.4)' }}
      >
        <div className="flex items-center justify-center gap-2 mb-4">
          <div
            className="w-6 h-6 rounded-lg flex items-center justify-center text-xs font-bold text-white"
            style={{ background: 'linear-gradient(135deg, #c144f3, #f97316)' }}
          >
            G
          </div>
          <span className="font-display font-600 text-white">GlowUp AI</span>
        </div>
        <p className="text-xs" style={{ color: '#4a3570' }}>
          © 2026 GlowUp Tech. All rights reserved. · Privacy Policy · Terms of Service
        </p>
      </footer>
    </div>
  )
}
