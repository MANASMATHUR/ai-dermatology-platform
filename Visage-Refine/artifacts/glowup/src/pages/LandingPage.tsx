import { Link } from 'wouter';
import PublicLayout from '@/layouts/PublicLayout';
import SEO from '@/components/SEO';
import ScoreRing from '@/components/ScoreRing';
import MetricBar from '@/components/MetricBar';
import { ArrowRight, Sparkles, Droplets, HeartPulse, ScanLine, FlaskConical, TrendingUp, ShieldCheck } from 'lucide-react';

const landingJsonLd = [
  {
    "@context": "https://schema.org",
    "@type": "FAQPage",
    "mainEntity": [
      {
        "@type": "Question",
        "name": "What is GlowUp?",
        "acceptedAnswer": {
          "@type": "Answer",
          "text": "GlowUp is an AI-powered skincare analysis platform that helps you understand your skin with AI-estimated visual indicators, find compatible products, and build personalized skincare routines. It is not a medical device and does not provide medical diagnoses."
        }
      },
      {
        "@type": "Question",
        "name": "How does the AI skin scan work?",
        "acceptedAnswer": {
          "@type": "Answer",
          "text": "You upload a photo of your face. Our AI estimates visual skin indicators such as hydration levels, acne activity, pigmentation, and texture using image analysis. Results are AI-estimated and not a substitute for a dermatologist evaluation."
        }
      },
      {
        "@type": "Question",
        "name": "What is the product ingredient checker?",
        "acceptedAnswer": {
          "@type": "Answer",
          "text": "Paste a product URL from Sephora, Ulta, COSRX, CeraVe, The Ordinary, or Paula's Choice, and GlowUp will analyze the ingredient list against your skin profile to estimate compatibility. This is AI-estimated guidance, not a medical recommendation."
        }
      },
      {
        "@type": "Question",
        "name": "Is GlowUp a medical service?",
        "acceptedAnswer": {
          "@type": "Answer",
          "text": "No. GlowUp provides AI-estimated skincare guidance based on visual image analysis and ingredient pattern matching. It is not a medical device, does not diagnose any condition, and is not a substitute for professional dermatological advice."
        }
      }
    ]
  },
  {
    "@context": "https://schema.org",
    "@type": "HowTo",
    "name": "How to use GlowUp AI Skincare Analysis",
    "description": "Get personalized AI-estimated skincare guidance in three steps. Not a medical diagnosis.",
    "step": [
      {
        "@type": "HowToStep",
        "name": "Upload your skin photo",
        "text": "Take a well-lit, forward-facing photo of your face and upload it to GlowUp for AI-estimated analysis."
      },
      {
        "@type": "HowToStep",
        "name": "Get your AI skin analysis",
        "text": "Receive AI-estimated scores for hydration, acne, pigmentation, and texture. Review your skin profile and personalized product compatibility."
      },
      {
        "@type": "HowToStep",
        "name": "Build your personalized routine",
        "text": "Get product matches tailored to your skin profile and a step-by-step morning and evening routine recommendation."
      }
    ]
  }
];

export default function LandingPage() {
  return (
    <PublicLayout>
      <SEO
        title="AI Skincare Analysis, Product Ingredient Checker & Personalized Routines"
        description="GlowUp uses AI-powered skin analysis to understand your skin type, find compatible products, and build personalized skincare routines. Analyze product ingredients instantly."
        canonical="/"
        keywords="AI skincare analysis, skin scan, product ingredient checker, skincare routine, acne product analyzer, personalized skincare, ingredient compatibility"
        jsonLd={landingJsonLd}
      />

      <section id="main-content" aria-label="Hero" className="relative pt-24 pb-32 overflow-hidden">
        <div className="container mx-auto px-6 md:px-12 grid lg:grid-cols-2 gap-16 items-center">
          <div className="relative z-10">
            <h1 className="font-serif text-5xl md:text-7xl leading-[1.1] text-foreground mb-6">
              Your skin,<br />finally understood.
            </h1>
            <p className="text-lg md:text-xl text-muted-foreground mb-10 max-w-lg leading-relaxed">
              AI-estimated skin analysis meets personalized daily rituals. Discover what your skin actually needs — with ingredient-level intelligence.
            </p>
            <div className="flex flex-col sm:flex-row items-center gap-4">
              <Link
                href="/onboarding"
                aria-label="Start your free skin profile"
                className="w-full sm:w-auto bg-primary text-primary-foreground px-8 py-4 rounded-full font-medium text-lg transition-all flex items-center justify-center gap-2 hover:opacity-90"
              >
                Start your skin profile
                <ArrowRight size={20} aria-hidden="true" />
              </Link>
              <Link href="/login" className="w-full sm:w-auto px-8 py-4 rounded-full font-medium text-lg border border-border hover:bg-muted/50 transition-colors text-center">
                Sign In
              </Link>
            </div>

            <div className="mt-16 flex items-center gap-8 text-sm font-medium text-muted-foreground">
              <div className="flex items-center gap-2">
                <ScanLine size={18} className="text-primary" aria-hidden="true" />
                AI Skin Scan
              </div>
              <div className="flex items-center gap-2">
                <FlaskConical size={18} className="text-primary" aria-hidden="true" />
                Ingredient Checker
              </div>
              <div className="flex items-center gap-2">
                <HeartPulse size={18} className="text-primary" aria-hidden="true" />
                Expert Network
              </div>
            </div>
          </div>

          <div className="relative" aria-hidden="true">
            <div className="absolute inset-0 bg-primary/5 rounded-[3rem] -rotate-3 scale-105"></div>
            <div className="relative bg-card border border-card-border p-8 rounded-[3rem] shadow-2xl z-10 transition-transform duration-700">
              <div className="flex justify-between items-center mb-8">
                <span className="text-sm font-medium text-muted-foreground">Last Analysis: Today</span>
                <span className="px-3 py-1 bg-green-100 text-green-800 rounded-full text-xs font-bold">Excellent</span>
              </div>
              <div className="flex justify-center mb-10">
                <ScoreRing score={87} size={200} strokeWidth={12} label="Skin Health" />
              </div>
              <div className="space-y-6">
                <MetricBar label="Hydration" value={92} status="Optimal" colorClass="bg-blue-500" />
                <MetricBar label="Clarity" value={85} status="Good" colorClass="bg-emerald-500" />
                <MetricBar label="Texture" value={78} status="Improving" colorClass="bg-amber-500" />
              </div>
            </div>
          </div>
        </div>
      </section>

      <section aria-label="Trust indicators" className="border-y border-border bg-muted/30 py-8">
        <div className="container mx-auto px-6 text-center text-sm font-medium text-muted-foreground tracking-wide uppercase">
          Trusted by 120,000+ users &bull; Analyzed 2.4M+ skin scans &bull; AI-estimated results — not a medical diagnosis
        </div>
      </section>

      <section id="how-it-works" aria-labelledby="how-it-works-heading" className="py-28 bg-background">
        <div className="container mx-auto px-6 md:px-12">
          <div className="text-center mb-20">
            <h2 id="how-it-works-heading" className="font-serif text-4xl md:text-5xl mb-4">How GlowUp works</h2>
            <p className="text-muted-foreground text-lg max-w-xl mx-auto">Three steps from upload to personalized skincare intelligence.</p>
          </div>
          <div className="grid md:grid-cols-3 gap-8">
            {[
              { icon: ScanLine, step: '01', title: 'Upload your skin photo', desc: 'Take a well-lit, forward-facing photo. Our AI analyzes your skin\'s visual indicators — not a medical exam.' },
              { icon: FlaskConical, step: '02', title: 'Get AI-estimated analysis', desc: 'Receive scores for hydration, acne activity, pigmentation, and texture. Understand your skin profile.' },
              { icon: TrendingUp, step: '03', title: 'Build your personalized routine', desc: 'Get ingredient-level product matches and a step-by-step morning and evening routine.' },
            ].map(({ icon: Icon, step, title, desc }) => (
              <div key={step} className="bg-card border border-card-border rounded-3xl p-8">
                <div className="w-12 h-12 bg-primary/10 rounded-2xl flex items-center justify-center mb-6">
                  <Icon size={22} className="text-primary" aria-hidden="true" />
                </div>
                <span className="text-xs font-bold tracking-widest text-muted-foreground/60 uppercase mb-3 block">{step}</span>
                <h3 className="font-serif text-xl mb-3">{title}</h3>
                <p className="text-muted-foreground text-sm leading-relaxed">{desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section id="science" aria-labelledby="science-heading" className="py-28 bg-muted/20">
        <div className="container mx-auto px-6 md:px-12">
          <div className="text-center mb-20">
            <h2 id="science-heading" className="font-serif text-4xl md:text-5xl mb-4">Product Ingredient Intelligence</h2>
            <p className="text-muted-foreground text-lg max-w-xl mx-auto">Paste any product URL to get an AI-estimated ingredient compatibility check against your skin profile.</p>
          </div>
          <div className="grid md:grid-cols-2 gap-8 max-w-4xl mx-auto">
            {[
              { icon: FlaskConical, title: 'Ingredient breakdown', desc: 'See every ingredient classified as beneficial, safe, caution, or avoid — based on AI-estimated cosmetic patterns.' },
              { icon: ShieldCheck, title: 'Skin profile matching', desc: 'Your skin type and concerns from onboarding inform every compatibility score. Results update as your profile grows.' },
              { icon: Sparkles, title: 'Routine conflict detection', desc: 'Check for known ingredient interactions — like retinol with AHA/BHA — across your active shelf products.' },
              { icon: Droplets, title: 'Hydration & barrier analysis', desc: 'Understand which ingredients support your moisture barrier and which may be disrupting it.' },
            ].map(({ icon: Icon, title, desc }) => (
              <div key={title} className="flex gap-5 bg-card border border-card-border rounded-3xl p-6">
                <div className="w-10 h-10 bg-primary/10 rounded-xl flex items-center justify-center shrink-0">
                  <Icon size={18} className="text-primary" aria-hidden="true" />
                </div>
                <div>
                  <h3 className="font-medium mb-1">{title}</h3>
                  <p className="text-sm text-muted-foreground leading-relaxed">{desc}</p>
                </div>
              </div>
            ))}
          </div>
          <div className="text-center mt-10">
            <Link href="/products/analyze" className="inline-flex items-center gap-2 bg-primary text-primary-foreground px-8 py-4 rounded-full font-medium hover:opacity-90 transition-opacity">
              Try the ingredient checker
              <ArrowRight size={18} aria-hidden="true" />
            </Link>
          </div>
        </div>
      </section>

      <section id="network" aria-labelledby="network-heading" className="py-28 bg-background">
        <div className="container mx-auto px-6 md:px-12">
          <div className="text-center mb-16">
            <h2 id="network-heading" className="font-serif text-4xl md:text-5xl mb-4">Dermatologist network</h2>
            <p className="text-muted-foreground text-lg max-w-xl mx-auto">Connect with board-certified dermatologists who can review your GlowUp skin report and give professional guidance.</p>
          </div>
          <div className="grid md:grid-cols-3 gap-6 max-w-3xl mx-auto">
            {[
              { name: 'Dr. Sarah Chen', cred: 'MD, FAAD', spec: 'Acne & Hyperpigmentation', avail: 'Tomorrow' },
              { name: 'Dr. Amara Osei', cred: 'DO, FAAD', spec: 'Anti-aging & Melasma', avail: 'Thursday' },
              { name: 'Dr. Priya Nair', cred: 'MD, PhD', spec: 'Eczema & Sensitive Skin', avail: 'Next week' },
            ].map(({ name, cred, spec, avail }) => (
              <div key={name} className="bg-card border border-card-border rounded-3xl p-6 text-center">
                <div className="w-16 h-16 bg-primary/10 rounded-full mx-auto mb-4 flex items-center justify-center">
                  <span className="font-serif text-primary text-xl" aria-hidden="true">{name.split(' ')[1][0]}</span>
                </div>
                <h3 className="font-medium mb-1">{name}</h3>
                <p className="text-xs text-muted-foreground mb-2">{cred} · {spec}</p>
                <p className="text-xs text-primary font-medium">Available {avail}</p>
              </div>
            ))}
          </div>
          <div className="text-center mt-10">
            <Link href="/dermatologists" className="inline-flex items-center gap-2 border border-border px-8 py-4 rounded-full font-medium hover:bg-muted/50 transition-colors">
              Browse all dermatologists
              <ArrowRight size={18} aria-hidden="true" />
            </Link>
          </div>
        </div>
      </section>

      <section aria-labelledby="faq-heading" className="py-28 bg-muted/20">
        <div className="container mx-auto px-6 md:px-12 max-w-3xl">
          <h2 id="faq-heading" className="font-serif text-4xl md:text-5xl mb-12 text-center">Frequently asked questions</h2>
          <dl className="space-y-6">
            {[
              { q: 'Is GlowUp a medical service?', a: 'No. GlowUp provides AI-estimated skincare guidance based on visual image analysis and ingredient pattern matching. It is not a medical device and does not diagnose any skin condition. Always consult a qualified dermatologist for medical advice.' },
              { q: 'How accurate is the AI skin scan?', a: 'The AI provides estimated visual indicators — it is not a clinical measurement. Accuracy varies by lighting conditions, photo angle, and skin tone. Results should be treated as a starting point for understanding your skin, not a medical assessment.' },
              { q: 'What product sites does the ingredient checker support?', a: 'The product URL analyzer works best with Sephora, Ulta, COSRX, CeraVe, The Ordinary, and Paula\'s Choice. Support for additional retailers is expanding.' },
              { q: 'Is my skin photo stored securely?', a: 'GlowUp treats skin photos with strict privacy controls. Photos are processed for analysis and are not sold or shared with third parties. You can delete your scan data at any time from your profile settings.' },
            ].map(({ q, a }) => (
              <div key={q} className="bg-card border border-card-border rounded-2xl p-6">
                <dt className="font-medium mb-2">{q}</dt>
                <dd className="text-sm text-muted-foreground leading-relaxed">{a}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>

      <section aria-label="Medical disclaimer" className="py-12 bg-amber-50 border-y border-amber-200">
        <div className="container mx-auto px-6 md:px-12 max-w-3xl text-center">
          <p className="text-sm text-amber-800 leading-relaxed">
            <strong>Important:</strong> GlowUp provides AI-estimated cosmetic skincare guidance only. It is not a medical device, does not diagnose skin conditions, and is not a substitute for professional dermatological advice. If you have a skin condition or medical concern, please consult a qualified healthcare provider.
          </p>
        </div>
      </section>

      <section aria-labelledby="cta-heading" className="py-28 bg-background text-center">
        <div className="container mx-auto px-6">
          <h2 id="cta-heading" className="font-serif text-5xl md:text-6xl mb-6">Start understanding your skin</h2>
          <p className="text-muted-foreground text-lg mb-10 max-w-lg mx-auto">Build your skin profile, analyze products, and get personalized routines — all in one place.</p>
          <Link href="/onboarding" className="inline-flex items-center gap-2 bg-primary text-primary-foreground px-10 py-5 rounded-full font-medium text-lg hover:opacity-90 transition-opacity">
            Create your free profile
            <ArrowRight size={20} aria-hidden="true" />
          </Link>
        </div>
      </section>

      <footer className="border-t border-border py-10">
        <div className="container mx-auto px-6 md:px-12 flex flex-col md:flex-row items-center justify-between gap-4 text-sm text-muted-foreground">
          <span className="font-serif text-foreground text-lg">GlowUp</span>
          <nav aria-label="Footer navigation" className="flex items-center gap-6">
            <Link href="/products" className="hover:text-foreground transition-colors">Discover Products</Link>
            <Link href="/products/analyze" className="hover:text-foreground transition-colors">Ingredient Checker</Link>
            <Link href="/ingredients" className="hover:text-foreground transition-colors">Ingredients</Link>
            <Link href="/dermatologists" className="hover:text-foreground transition-colors">Dermatologists</Link>
          </nav>
          <p className="text-xs text-center md:text-right max-w-xs">Not a medical device. AI-estimated guidance only. &copy; 2026 GlowUp.</p>
        </div>
      </footer>
    </PublicLayout>
  );
}
