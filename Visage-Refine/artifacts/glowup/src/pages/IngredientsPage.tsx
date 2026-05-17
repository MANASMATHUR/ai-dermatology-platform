import { useState, useMemo } from 'react';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import { mockIngredients, mockProducts, Ingredient } from '@/lib/mockData';
import { Search, FlaskRound, Info, AlertTriangle, LayoutGrid, List } from 'lucide-react';
import { Sheet, SheetContent, SheetHeader, SheetTitle, SheetDescription } from '@/components/ui/sheet';
import { ScrollArea } from '@/components/ui/scroll-area';

export default function IngredientsPage() {
  const [searchQuery, setSearchQuery] = useState('');
  const [activeCategory, setActiveCategory] = useState('All');
  const [viewMode, setViewMode] = useState<'grid' | 'list'>('grid');
  const [selectedIngredient, setSelectedIngredient] = useState<Ingredient | null>(null);

  const categories = ['All', ...Array.from(new Set(mockIngredients.map(i => i.category)))].sort();

  const filteredIngredients = useMemo(() => {
    return mockIngredients.filter(ing => {
      const matchesSearch = ing.name.toLowerCase().includes(searchQuery.toLowerCase()) || 
                            ing.inci.toLowerCase().includes(searchQuery.toLowerCase());
      const matchesCategory = activeCategory === 'All' || ing.category === activeCategory;
      return matchesSearch && matchesCategory;
    });
  }, [searchQuery, activeCategory]);

  const getRiskColor = (risk: string) => {
    if (risk === 'low') return 'bg-green-100 text-green-700';
    if (risk === 'medium') return 'bg-amber-100 text-amber-700';
    return 'bg-red-100 text-red-700';
  };

  const getBenefitBar = (level: string) => {
    const bars = level === 'high' ? 3 : level === 'medium' ? 2 : level === 'low' ? 1 : 0;
    return (
      <div className="flex gap-0.5">
        {[1, 2, 3].map(i => (
          <div key={i} className={`w-3 h-1.5 rounded-sm ${i <= bars ? 'bg-primary' : 'bg-muted'}`} />
        ))}
      </div>
    );
  };

  return (
    <AppLayout>
      <SEO
        title="Skincare Ingredient Encyclopedia — Benefits, Safety & Interactions"
        description="Explore 80+ skincare ingredients with detailed profiles: benefits, cautions, known interactions, and AI-estimated compatibility with your skin type. Not a medical reference."
        canonical="/ingredients"
        keywords="skincare ingredients guide, niacinamide benefits, retinol interactions, hyaluronic acid, AHA BHA guide, ingredient safety checker"
      />
      <div className="p-4 md:p-8 max-w-7xl mx-auto min-h-full">
        <header className="mb-8">
          <h1 className="font-serif text-3xl md:text-5xl mb-3 flex items-center gap-3">
            <FlaskRound className="text-primary" size={36} /> Ingredient Intelligence
          </h1>
          <p className="text-muted-foreground text-sm md:text-base max-w-2xl">
            Explore our comprehensive database of cosmetic ingredients, decoded for safety, efficacy, and clinical evidence.
          </p>
        </header>

        <div className="flex flex-col sm:flex-row gap-4 mb-6">
          <div className="relative flex-1">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" size={18} />
            <input 
              type="text" 
              value={searchQuery}
              onChange={e => setSearchQuery(e.target.value)}
              placeholder="Search by common name or INCI..."
              className="w-full pl-10 pr-4 py-3 bg-card border border-card-border rounded-xl text-sm focus:outline-none focus:border-primary/50"
            />
          </div>
          <div className="flex items-center bg-card border border-card-border rounded-xl p-1 shrink-0">
            <button onClick={() => setViewMode('grid')} className={`p-2 rounded-lg ${viewMode === 'grid' ? 'bg-muted text-foreground' : 'text-muted-foreground'}`}>
              <LayoutGrid size={18} />
            </button>
            <button onClick={() => setViewMode('list')} className={`p-2 rounded-lg ${viewMode === 'list' ? 'bg-muted text-foreground' : 'text-muted-foreground'}`}>
              <List size={18} />
            </button>
          </div>
        </div>

        <div className="flex gap-2 overflow-x-auto pb-4 mb-4 hide-scrollbar">
          {categories.map(cat => (
            <button
              key={cat}
              onClick={() => setActiveCategory(cat)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-colors ${activeCategory === cat ? 'bg-primary/10 text-primary' : 'bg-muted text-muted-foreground hover:bg-muted/80'}`}
            >
              {cat}
            </button>
          ))}
        </div>

        {viewMode === 'grid' ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
            {filteredIngredients.map(ing => (
              <button 
                key={ing.id} 
                onClick={() => setSelectedIngredient(ing)}
                className="bg-card border border-card-border p-5 rounded-2xl text-left hover:border-primary/40 transition-colors flex flex-col h-full"
              >
                <div className="flex justify-between items-start mb-3">
                  <span className="text-[10px] uppercase tracking-wider font-bold text-muted-foreground bg-muted px-2 py-1 rounded-md">{ing.category}</span>
                  <div className={`w-2 h-2 rounded-full ${ing.riskLevel === 'low' ? 'bg-green-500' : ing.riskLevel === 'medium' ? 'bg-amber-500' : 'bg-red-500'}`} />
                </div>
                <h3 className="font-medium text-base mb-1 leading-tight">{ing.name}</h3>
                <p className="text-[10px] italic text-muted-foreground mb-4 line-clamp-1">{ing.inci}</p>
                <p className="text-xs text-muted-foreground line-clamp-2 mb-4 flex-1">{ing.description}</p>
                <div className="flex items-center justify-between mt-auto pt-3 border-t border-border w-full">
                  <span className="text-[10px] text-muted-foreground font-medium">Efficacy</span>
                  {getBenefitBar(ing.benefitLevel)}
                </div>
              </button>
            ))}
          </div>
        ) : (
          <div className="bg-card border border-card-border rounded-2xl overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="bg-muted/50 text-xs uppercase text-muted-foreground">
                  <tr>
                    <th className="px-6 py-4 font-medium">Ingredient</th>
                    <th className="px-6 py-4 font-medium">Category</th>
                    <th className="px-6 py-4 font-medium">Risk</th>
                    <th className="px-6 py-4 font-medium">Efficacy</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {filteredIngredients.map(ing => (
                    <tr key={ing.id} onClick={() => setSelectedIngredient(ing)} className="hover:bg-muted/30 cursor-pointer transition-colors">
                      <td className="px-6 py-4">
                        <div className="font-medium">{ing.name}</div>
                        <div className="text-[10px] text-muted-foreground italic">{ing.inci}</div>
                      </td>
                      <td className="px-6 py-4"><span className="text-xs bg-muted px-2 py-1 rounded-md">{ing.category}</span></td>
                      <td className="px-6 py-4"><span className={`text-[10px] uppercase font-bold px-2 py-1 rounded-md ${getRiskColor(ing.riskLevel)}`}>{ing.riskLevel}</span></td>
                      <td className="px-6 py-4">{getBenefitBar(ing.benefitLevel)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        <Sheet open={!!selectedIngredient} onOpenChange={(open) => !open && setSelectedIngredient(null)}>
          <SheetContent side="right" className="w-full sm:max-w-md p-0 flex flex-col">
            {selectedIngredient && (
              <>
                <SheetHeader className="p-6 pb-4 border-b border-border bg-card">
                  <div className="flex gap-2 mb-3">
                    <span className="text-[10px] font-bold uppercase tracking-wider bg-secondary/30 text-secondary-foreground px-2.5 py-1 rounded-md">{selectedIngredient.category}</span>
                    <span className={`text-[10px] font-bold uppercase tracking-wider px-2.5 py-1 rounded-md ${getRiskColor(selectedIngredient.riskLevel)}`}>{selectedIngredient.riskLevel} Risk</span>
                  </div>
                  <SheetTitle className="font-serif text-3xl leading-tight">{selectedIngredient.name}</SheetTitle>
                  <SheetDescription className="italic text-sm">{selectedIngredient.inci}</SheetDescription>
                </SheetHeader>
                
                <ScrollArea className="flex-1 p-6">
                  <div className="space-y-8">
                    {selectedIngredient.pregnancyWarning && (
                      <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 flex gap-3 text-amber-800 text-sm">
                        <AlertTriangle size={18} className="shrink-0 mt-0.5" />
                        <div>
                          <strong className="block mb-1">Pregnancy Warning</strong>
                          Not recommended for use during pregnancy or nursing. Consult your doctor.
                        </div>
                      </div>
                    )}

                    <div>
                      <p className="text-sm leading-relaxed text-muted-foreground">
                        {selectedIngredient.description}
                      </p>
                    </div>

                    <div className="grid grid-cols-2 gap-4">
                      <div className="bg-muted p-4 rounded-xl">
                        <span className="block text-[10px] uppercase tracking-wider text-muted-foreground font-bold mb-1">Benefit Level</span>
                        <div className="flex items-center gap-2">
                          <span className="font-medium text-sm capitalize">{selectedIngredient.benefitLevel}</span>
                          {getBenefitBar(selectedIngredient.benefitLevel)}
                        </div>
                      </div>
                      <div className="bg-muted p-4 rounded-xl">
                        <span className="block text-[10px] uppercase tracking-wider text-muted-foreground font-bold mb-1">Comedogenic</span>
                        <div className="flex gap-1 mt-1.5">
                          {[1, 2, 3, 4, 5].map(i => (
                            <div key={i} className={`w-2 h-2 rounded-full ${i <= selectedIngredient.comedogenicRating ? 'bg-amber-500' : 'bg-border'}`} />
                          ))}
                        </div>
                      </div>
                    </div>

                    <div>
                      <h4 className="font-medium text-sm mb-3">Skin Profile</h4>
                      <div className="space-y-4">
                        <div>
                          <span className="text-xs text-muted-foreground mb-1.5 block">Helps with</span>
                          <div className="flex flex-wrap gap-1.5">
                            {selectedIngredient.concerns.length > 0 ? selectedIngredient.concerns.map(c => (
                              <span key={c} className="text-xs bg-green-50 text-green-700 px-2 py-1 rounded-md">{c}</span>
                            )) : <span className="text-xs text-muted-foreground">N/A</span>}
                          </div>
                        </div>
                        <div>
                          <span className="text-xs text-muted-foreground mb-1.5 block">Suitable for</span>
                          <div className="flex flex-wrap gap-1.5">
                            {selectedIngredient.suitableSkinTypes.map(s => (
                              <span key={s} className="text-xs border border-border px-2 py-1 rounded-md">{s}</span>
                            ))}
                          </div>
                        </div>
                      </div>
                    </div>

                    <div>
                      <h4 className="font-medium text-sm mb-3">Formulation Flags</h4>
                      <div className="space-y-2 border border-border rounded-xl divide-y divide-border">
                        <div className="flex justify-between items-center p-3 text-sm">
                          <span className="text-muted-foreground">Fragrance Component</span>
                          <span className={`font-medium ${selectedIngredient.isFragrance ? 'text-red-500' : 'text-green-600'}`}>{selectedIngredient.isFragrance ? 'Yes' : 'No'}</span>
                        </div>
                        <div className="flex justify-between items-center p-3 text-sm">
                          <span className="text-muted-foreground">Alcohol</span>
                          <span className={`font-medium ${selectedIngredient.isAlcohol ? 'text-red-500' : 'text-green-600'}`}>{selectedIngredient.isAlcohol ? 'Yes' : 'No'}</span>
                        </div>
                        <div className="flex justify-between items-center p-3 text-sm">
                          <span className="text-muted-foreground">Paraben</span>
                          <span className={`font-medium ${selectedIngredient.isParaben ? 'text-red-500' : 'text-green-600'}`}>{selectedIngredient.isParaben ? 'Yes' : 'No'}</span>
                        </div>
                        <div className="flex justify-between items-center p-3 text-sm">
                          <span className="text-muted-foreground">Common Irritant</span>
                          <span className={`font-medium ${selectedIngredient.possibleIrritant ? 'text-amber-500' : 'text-green-600'}`}>{selectedIngredient.possibleIrritant ? 'Yes' : 'No'}</span>
                        </div>
                      </div>
                    </div>

                    {selectedIngredient.conflictsWith.length > 0 && (
                      <div>
                        <h4 className="font-medium text-sm text-red-600 mb-3 flex items-center gap-1.5"><AlertTriangle size={16} /> Known Conflicts</h4>
                        <div className="space-y-2">
                          {selectedIngredient.conflictsWith.map(conflictId => {
                            const conflictIng = mockIngredients.find(i => i.id === conflictId);
                            return conflictIng ? (
                              <div key={conflictId} className="bg-red-50 p-3 rounded-lg text-sm text-red-900 font-medium">
                                Do not mix with {conflictIng.name}
                              </div>
                            ) : null;
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                </ScrollArea>
              </>
            )}
          </SheetContent>
        </Sheet>
      </div>
    </AppLayout>
  );
}
