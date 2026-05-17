import { useMemo } from 'react';
import { Link } from 'wouter';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import EmptyState from '@/components/EmptyState';
import { useAppContext } from '@/contexts/AppContext';
import { mockConflictRules, mockProducts } from '@/lib/mockData';
import { AlertTriangle, ShieldCheck, Sun, Moon, ArrowRight, Info } from 'lucide-react';
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible';

export default function RouteConflictsPage() {
  const { shelf } = useAppContext();

  const usingProducts = shelf.filter(p => p.status === 'using');
  const morningProducts = usingProducts.filter(p => p.timeOfDay === 'morning' || p.timeOfDay === 'both');
  const eveningProducts = usingProducts.filter(p => p.timeOfDay === 'evening' || p.timeOfDay === 'both');

  const conflicts = useMemo(() => {
    const detected = [];
    const activeIngredients = new Set<string>();
    
    usingProducts.forEach(sp => {
      const fullProd = mockProducts.find(mp => mp.id === sp.productId);
      if (fullProd) {
        fullProd.ingredientIds.forEach(id => activeIngredients.add(id));
      }
    });

    for (const rule of mockConflictRules) {
      const matchingIngs = rule.ingredients.filter(id => activeIngredients.has(id));
      if (matchingIngs.length >= 2) {
        const involvedProducts = usingProducts.filter(sp => {
          const fullProd = mockProducts.find(mp => mp.id === sp.productId);
          return fullProd && fullProd.ingredientIds.some(id => matchingIngs.includes(id));
        });
        
        detected.push({ rule, products: involvedProducts });
      }
    }
    return detected;
  }, [usingProducts]);

  const hasMoisturizer = usingProducts.some(p => p.category === 'Moisturizer');
  const hasSunscreen = morningProducts.some(p => p.category === 'Sunscreen');

  if (shelf.length === 0) {
    return (
      <AppLayout>
        <div className="p-6 max-w-4xl mx-auto py-20">
          <EmptyState
            icon={AlertTriangle}
            title="No products to analyze"
            description="Add products to your shelf and set them as 'Currently Using' to check for chemical conflicts."
            actionLabel="Go to Shelf"
            onAction={() => window.location.href = '/shelf'}
          />
        </div>
      </AppLayout>
    );
  }

  return (
    <AppLayout>
      <SEO title="Routine Conflicts" noIndex={true} />
      <div className="p-4 md:p-8 max-w-4xl mx-auto min-h-full">
        <header className="mb-8">
          <h1 className="font-serif text-3xl md:text-5xl mb-3">Routine Conflicts</h1>
          <p className="text-muted-foreground max-w-xl">AI-estimated compatibility check based on your active shelf products.</p>
        </header>

        <div className="grid md:grid-cols-2 gap-6 mb-10">
          <div className="bg-card border border-card-border p-6 rounded-3xl">
            <h3 className="font-serif text-xl mb-4 flex items-center gap-2"><Sun size={20} className="text-amber-500" /> Morning Routine</h3>
            {morningProducts.length > 0 ? (
              <ul className="space-y-2">
                {morningProducts.map(p => <li key={p.id} className="text-sm font-medium bg-muted px-3 py-2 rounded-lg">{p.name}</li>)}
              </ul>
            ) : <p className="text-sm text-muted-foreground italic">No products set for morning.</p>}
          </div>
          <div className="bg-card border border-card-border p-6 rounded-3xl">
            <h3 className="font-serif text-xl mb-4 flex items-center gap-2"><Moon size={20} className="text-indigo-500" /> Evening Routine</h3>
            {eveningProducts.length > 0 ? (
              <ul className="space-y-2">
                {eveningProducts.map(p => <li key={p.id} className="text-sm font-medium bg-muted px-3 py-2 rounded-lg">{p.name}</li>)}
              </ul>
            ) : <p className="text-sm text-muted-foreground italic">No products set for evening.</p>}
          </div>
        </div>

        <h2 className="text-sm font-bold uppercase tracking-wider text-muted-foreground mb-4">Analysis Results</h2>

        {conflicts.length > 0 ? (
          <div className="space-y-4 mb-10">
            {conflicts.map((c, i) => (
              <div key={i} className={`p-6 rounded-3xl border ${c.rule.severity === 'warning' ? 'bg-red-50/50 border-red-200' : c.rule.severity === 'caution' ? 'bg-amber-50/50 border-amber-200' : 'bg-blue-50/50 border-blue-200'}`}>
                <div className="flex items-start gap-4">
                  <div className={`mt-1 shrink-0 ${c.rule.severity === 'warning' ? 'text-red-600' : c.rule.severity === 'caution' ? 'text-amber-600' : 'text-blue-600'}`}>
                    <AlertTriangle size={24} />
                  </div>
                  <div className="flex-1">
                    <div className="flex items-center gap-2 mb-1">
                      <span className={`text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded ${c.rule.severity === 'warning' ? 'bg-red-200 text-red-800' : c.rule.severity === 'caution' ? 'bg-amber-200 text-amber-800' : 'bg-blue-200 text-blue-800'}`}>
                        {c.rule.severity}
                      </span>
                    </div>
                    <h3 className="font-serif text-xl mb-2">{c.rule.title}</h3>
                    
                    <div className="flex flex-wrap gap-2 mb-4">
                      {c.products.map(p => <span key={p.id} className="text-xs bg-background/50 border border-border px-2 py-1 rounded-md">{p.name}</span>)}
                    </div>

                    <p className="text-sm leading-relaxed mb-4 opacity-90">{c.rule.explanation}</p>
                    
                    <div className="bg-background/60 p-4 rounded-xl text-sm font-medium">
                      <span className="block text-xs uppercase text-muted-foreground mb-1">Suggested Fix</span>
                      {c.rule.fix}
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="bg-green-50 border border-green-200 rounded-3xl p-8 text-center flex flex-col items-center mb-10">
            <div className="w-16 h-16 bg-green-100 rounded-full flex items-center justify-center text-green-600 mb-4">
              <ShieldCheck size={32} />
            </div>
            <h3 className="font-serif text-2xl mb-2 text-green-900">Your routine looks clear</h3>
            <p className="text-green-800/80 max-w-md">We didn't detect any known harsh chemical conflicts between your active products.</p>
          </div>
        )}

        <h2 className="text-sm font-bold uppercase tracking-wider text-muted-foreground mb-4">General Recommendations</h2>
        <div className="grid sm:grid-cols-2 gap-4 mb-8">
          {!hasSunscreen && (
            <div className="bg-card border border-card-border p-5 rounded-2xl flex gap-3">
              <Sun className="text-amber-500 shrink-0 mt-0.5" size={20} />
              <div>
                <h4 className="font-medium text-sm mb-1">Missing Morning SPF</h4>
                <p className="text-xs text-muted-foreground">Sunscreen is essential to protect skin and prevent premature aging. Add one to your morning routine.</p>
              </div>
            </div>
          )}
          {!hasMoisturizer && (
            <div className="bg-card border border-card-border p-5 rounded-2xl flex gap-3">
              <Info className="text-blue-500 shrink-0 mt-0.5" size={20} />
              <div>
                <h4 className="font-medium text-sm mb-1">No Moisturizer Detected</h4>
                <p className="text-xs text-muted-foreground">Even oily skin needs hydration to maintain a healthy barrier. Consider adding a lightweight moisturizer.</p>
              </div>
            </div>
          )}
          <div className="bg-card border border-card-border p-5 rounded-2xl flex gap-3">
            <Info className="text-primary shrink-0 mt-0.5" size={20} />
            <div>
              <h4 className="font-medium text-sm mb-1">Always Patch Test</h4>
              <p className="text-xs text-muted-foreground">When introducing new products, test on a small area of your neck first to avoid full-face reactions.</p>
            </div>
          </div>
        </div>

        <p className="text-xs text-center text-muted-foreground py-6 border-t border-border opacity-70">
          Conflict analysis is AI-estimated based on known cosmetic chemistry patterns. Consult a dermatologist for personalized guidance.
        </p>
      </div>
    </AppLayout>
  );
}
