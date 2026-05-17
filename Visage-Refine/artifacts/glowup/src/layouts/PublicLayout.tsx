import { Link } from 'wouter';

export default function PublicLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="min-h-[100dvh] w-full bg-background text-foreground flex flex-col selection:bg-primary/20">
      <header role="banner" className="py-6 px-6 md:px-12 flex items-center justify-between sticky top-0 bg-background/80 backdrop-blur-xl z-50 border-b border-border/40">
        <Link href="/" aria-label="GlowUp home" className="font-serif text-2xl tracking-tight text-primary hover:opacity-80 transition-opacity">
          GlowUp
        </Link>
        <nav aria-label="Main navigation" className="hidden md:flex items-center gap-8 text-sm font-medium">
          <a href="#how-it-works" className="text-muted-foreground hover:text-foreground transition-colors">How it works</a>
          <a href="#science" className="text-muted-foreground hover:text-foreground transition-colors">The Science</a>
          <a href="#network" className="text-muted-foreground hover:text-foreground transition-colors">Expert Network</a>
          <Link href="/products/analyze" className="text-muted-foreground hover:text-foreground transition-colors">Ingredient Checker</Link>
        </nav>
        <div className="flex items-center gap-4">
          <Link href="/login" className="hidden md:block text-sm font-medium hover:text-primary transition-colors">
            Log in
          </Link>
          <Link href="/signup" className="bg-primary text-primary-foreground px-5 py-2.5 rounded-full text-sm font-medium hover:opacity-90 transition-all">
            Get Started
          </Link>
        </div>
      </header>
      <main id="main-content" className="flex-1 flex flex-col" tabIndex={-1}>
        {children}
      </main>
    </div>
  );
}
