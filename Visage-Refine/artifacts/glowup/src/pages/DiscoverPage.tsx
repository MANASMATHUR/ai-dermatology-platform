import { useState, useEffect } from 'react';
import { Link } from 'wouter';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import { Search, SlidersHorizontal, Heart, Sparkles, X } from 'lucide-react';
import { mockProducts, Product } from '@/lib/mockData';
import SkeletonCard from '@/components/SkeletonCard';
import IngredientTag from '@/components/IngredientTag';
import { useAppContext } from '@/contexts/AppContext';
import { useToast } from '@/hooks/use-toast';
import { Sheet, SheetContent, SheetHeader, SheetTitle, SheetDescription, SheetFooter } from '@/components/ui/sheet';
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog';
import { ScrollArea } from '@/components/ui/scroll-area';

const CATEGORIES = ['All', 'Cleanser', 'Toner', 'Serum', 'Moisturizer', 'Sunscreen', 'Exfoliant', 'Mask'];
const SORTS = ['Best match', 'Lowest price', 'Highest price', 'Highest rating'];

export default function DiscoverPage() {
  const [loading, setLoading] = useState(true);
  const [searchQuery, setSearchQuery] = useState('');
  const [activeCategory, setActiveCategory] = useState('All');
  const [activeSort, setActiveSort] = useState('Best match');
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [selectedProduct, setSelectedProduct] = useState<Product | null>(null);
  
  const { savedProducts, toggleSavedProduct, addToShelf } = useAppContext();
  const { toast } = useToast();

  useEffect(() => {
    const timer = setTimeout(() => setLoading(false), 800);
    return () => clearTimeout(timer);
  }, []);

  const filteredProducts = mockProducts
    .filter(p => activeCategory === 'All' || p.category === activeCategory)
    .filter(p => p.name.toLowerCase().includes(searchQuery.toLowerCase()) || p.brand.toLowerCase().includes(searchQuery.toLowerCase()))
    .sort((a, b) => {
      if (activeSort === 'Best match') return b.matchScore - a.matchScore;
      if (activeSort === 'Highest rating') return b.rating - a.rating;
      
      const priceA = parseFloat(a.price.replace('$', ''));
      const priceB = parseFloat(b.price.replace('$', ''));
      if (activeSort === 'Lowest price') return priceA - priceB;
      if (activeSort === 'Highest price') return priceB - priceA;
      return 0;
    });

  const ProductCardComponent = ({ product }: { product: Product }) => {
    const isSaved = savedProducts.some(p => p.id === product.id);
    
    return (
      <div 
        className="bg-card border border-card-border rounded-2xl overflow-hidden group hover:border-primary/50 transition-colors cursor-pointer flex flex-col h-full"
        onClick={() => setSelectedProduct(product)}
      >
        <div className="relative aspect-[4/3] bg-muted p-4 flex items-center justify-center">
          <img src={product.image} alt={product.name} className="max-w-full max-h-full object-contain mix-blend-multiply group-hover:scale-105 transition-transform duration-500" />
          <button 
            onClick={(e) => { e.stopPropagation(); toggleSavedProduct(product); }}
            className={`absolute top-3 right-3 w-8 h-8 rounded-full flex items-center justify-center backdrop-blur-md transition-colors ${isSaved ? 'bg-primary/20 text-primary' : 'bg-background/50 text-muted-foreground hover:bg-background/80 hover:text-foreground'}`}
          >
            <Heart size={16} fill={isSaved ? 'currentColor' : 'none'} />
          </button>
          <div className={`absolute bottom-3 left-3 px-2 py-1 rounded-md text-[10px] font-bold tracking-wider uppercase backdrop-blur-md ${product.matchScore >= 90 ? 'bg-green-100/90 text-green-800' : product.matchScore >= 75 ? 'bg-blue-100/90 text-blue-800' : 'bg-amber-100/90 text-amber-800'}`}>
            {product.matchScore}% Match
          </div>
        </div>
        <div className="p-4 flex flex-col flex-1">
          <p className="text-xs font-bold text-muted-foreground uppercase tracking-wider mb-1">{product.brand}</p>
          <h3 className="font-medium text-sm leading-snug mb-2 line-clamp-2 flex-1">{product.name}</h3>
          
          <div className="flex flex-wrap gap-1 mb-4">
            <span className="text-[10px] bg-muted px-1.5 py-0.5 rounded text-muted-foreground">{product.category}</span>
            {product.keyIngredients.slice(0, 1).map(ing => (
              <span key={ing} className="text-[10px] bg-secondary/30 text-secondary-foreground px-1.5 py-0.5 rounded truncate max-w-[120px]">{ing}</span>
            ))}
          </div>

          <div className="flex items-center justify-between mt-auto pt-3 border-t border-border">
            <span className="font-medium">{product.price}</span>
            <div className="flex items-center gap-1 text-xs text-muted-foreground">
              <Sparkles size={12} className="text-amber-400" fill="currentColor" /> {product.rating}
            </div>
          </div>
        </div>
      </div>
    );
  };

  return (
    <AppLayout>
      <SEO
        title="Discover Skincare Products — Curated Picks & AI Compatibility"
        description="Browse and filter skincare products curated for your skin type. Cleansers, serums, moisturizers, SPF and more — matched to your skin profile with AI-estimated compatibility scores."
        canonical="/products"
        keywords="best skincare products, serums for acne, moisturizers for sensitive skin, SPF recommendations, skincare product finder"
      />
      <div className="p-4 md:p-8 max-w-7xl mx-auto min-h-full">
        <header className="mb-6 md:mb-10">
          <h1 className="font-serif text-3xl md:text-5xl mb-3">Discover Products</h1>
          <p className="text-muted-foreground text-sm md:text-base max-w-xl">Find formulations perfectly suited for your skin profile, filtered by safety and compatibility.</p>
        </header>

        <div className="bg-card border border-card-border p-2 rounded-2xl shadow-sm flex items-center mb-6">
          <Search className="text-muted-foreground ml-3 shrink-0" size={20} />
          <input 
            type="text" 
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search products, brands, or ingredients..."
            className="flex-1 bg-transparent border-none px-3 py-3 focus:outline-none min-w-0"
          />
          <button 
            onClick={() => setFiltersOpen(true)}
            className="bg-muted text-foreground px-4 py-2 rounded-xl font-medium text-sm hover:bg-muted/80 transition-colors flex items-center gap-2 shrink-0"
          >
            <SlidersHorizontal size={16} /> <span className="hidden sm:inline">Filters</span>
          </button>
        </div>

        <div className="flex flex-col sm:flex-row gap-4 justify-between items-start sm:items-center mb-6">
          <div className="flex gap-2 overflow-x-auto w-full sm:w-auto pb-2 sm:pb-0 hide-scrollbar shrink-0">
            {CATEGORIES.map(cat => (
              <button
                key={cat}
                onClick={() => setActiveCategory(cat)}
                className={`px-4 py-1.5 rounded-full text-sm font-medium whitespace-nowrap transition-colors ${activeCategory === cat ? 'bg-primary text-primary-foreground' : 'bg-card border border-border text-muted-foreground hover:border-primary/50'}`}
              >
                {cat}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2 shrink-0 text-sm">
            <span className="text-muted-foreground">Sort by:</span>
            <select 
              value={activeSort} 
              onChange={(e) => setActiveSort(e.target.value)}
              className="bg-transparent font-medium focus:outline-none cursor-pointer"
            >
              {SORTS.map(s => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>
        </div>

        <p className="text-sm text-muted-foreground mb-4">Showing {filteredProducts.length} products</p>

        <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-4 gap-4 md:gap-6">
          {loading ? (
            Array.from({ length: 8 }).map((_, i) => <SkeletonCard key={i} />)
          ) : filteredProducts.length > 0 ? (
            filteredProducts.map(product => (
              <ProductCardComponent key={product.id} product={product} />
            ))
          ) : (
            <div className="col-span-full py-20 text-center bg-card border border-dashed border-border rounded-3xl">
              <Search size={32} className="text-muted-foreground mx-auto mb-4" />
              <h3 className="font-medium text-lg mb-1">No products found</h3>
              <p className="text-sm text-muted-foreground">Try adjusting your search terms or filters.</p>
            </div>
          )}
        </div>

        {/* Filters Drawer */}
        <Sheet open={filtersOpen} onOpenChange={setFiltersOpen}>
          <SheetContent side="right" className="w-full sm:max-w-md p-0 flex flex-col">
            <SheetHeader className="p-6 border-b border-border">
              <SheetTitle>Filters</SheetTitle>
            </SheetHeader>
            <ScrollArea className="flex-1 p-6">
              <div className="space-y-8">
                <div>
                  <h4 className="text-sm font-medium mb-3">Price Range</h4>
                  <div className="flex flex-wrap gap-2">
                    {['Budget', 'Mid', 'Premium', 'Luxury'].map(p => (
                      <button key={p} className="px-3 py-1.5 border border-border rounded-lg text-sm hover:border-primary/50">{p}</button>
                    ))}
                  </div>
                </div>
                <div>
                  <h4 className="text-sm font-medium mb-3">Skin Concerns</h4>
                  <div className="flex flex-wrap gap-2">
                    {['Acne', 'Pigmentation', 'Aging', 'Hydration', 'Sensitivity', 'Pores'].map(c => (
                      <button key={c} className="px-3 py-1.5 border border-border rounded-lg text-sm hover:border-primary/50">{c}</button>
                    ))}
                  </div>
                </div>
                <div>
                  <h4 className="text-sm font-medium mb-3">Ingredient Preferences</h4>
                  <div className="space-y-3">
                    {['Fragrance-free', 'Alcohol-free', 'Paraben-free', 'Sulfate-free'].map(i => (
                      <label key={i} className="flex items-center gap-3 cursor-pointer">
                        <input type="checkbox" className="rounded border-border text-primary focus:ring-primary w-4 h-4" />
                        <span className="text-sm">{i}</span>
                      </label>
                    ))}
                  </div>
                </div>
              </div>
            </ScrollArea>
            <div className="p-6 border-t border-border flex gap-3">
              <button onClick={() => setFiltersOpen(false)} className="flex-1 py-3 bg-muted text-foreground rounded-xl font-medium hover:bg-muted/80">Clear All</button>
              <button onClick={() => setFiltersOpen(false)} className="flex-1 py-3 bg-primary text-primary-foreground rounded-xl font-medium hover:opacity-90">Apply Filters</button>
            </div>
          </SheetContent>
        </Sheet>

        {/* Product Detail Modal */}
        <Dialog open={!!selectedProduct} onOpenChange={(open) => !open && setSelectedProduct(null)}>
          <DialogContent className="max-w-2xl p-0 overflow-hidden rounded-3xl">
            {selectedProduct && (
              <div className="flex flex-col md:flex-row h-full max-h-[85vh]">
                <div className="w-full md:w-2/5 bg-muted p-6 flex items-center justify-center relative shrink-0">
                  <img src={selectedProduct.image} alt={selectedProduct.name} className="max-w-full max-h-48 md:max-h-full object-contain mix-blend-multiply" />
                  <div className={`absolute top-4 left-4 px-3 py-1 rounded-full text-xs font-bold tracking-wider uppercase ${selectedProduct.matchScore >= 90 ? 'bg-green-100 text-green-800' : 'bg-blue-100 text-blue-800'}`}>
                    {selectedProduct.matchScore}% Match
                  </div>
                </div>
                <ScrollArea className="w-full md:w-3/5 p-6 md:p-8">
                  <div className="mb-6">
                    <p className="text-xs font-bold text-muted-foreground uppercase tracking-wider mb-1">{selectedProduct.brand}</p>
                    <h2 className="font-serif text-2xl md:text-3xl leading-tight mb-2">{selectedProduct.name}</h2>
                    <div className="flex items-center gap-3 text-muted-foreground mb-4">
                      <span className="font-medium text-foreground">{selectedProduct.price}</span>
                      <span className="text-sm">•</span>
                      <span className="text-sm flex items-center gap-1"><Sparkles size={14} className="text-amber-400" fill="currentColor"/> {selectedProduct.rating} ({selectedProduct.reviewCount})</span>
                    </div>
                    <p className="text-sm text-muted-foreground leading-relaxed">{selectedProduct.description}</p>
                  </div>

                  <div className="space-y-6 mb-8">
                    <div>
                      <h4 className="text-xs font-medium uppercase tracking-wider text-muted-foreground mb-2">Key Ingredients</h4>
                      <div className="flex flex-wrap gap-2">
                        {selectedProduct.keyIngredients.map(ing => <IngredientTag key={ing} name={ing} status="beneficial" />)}
                      </div>
                    </div>
                    <div>
                      <h4 className="text-xs font-medium uppercase tracking-wider text-muted-foreground mb-2">Targets</h4>
                      <div className="flex flex-wrap gap-1">
                        {selectedProduct.concerns.map(c => <span key={c} className="text-xs bg-secondary/30 text-secondary-foreground px-2 py-1 rounded-md">{c}</span>)}
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-col gap-3">
                    <Link href={`/products/analyze?id=${selectedProduct.id}`} className="w-full py-3.5 bg-primary text-primary-foreground rounded-xl font-medium flex items-center justify-center hover:opacity-90">
                      Analyze Formulation
                    </Link>
                    <button 
                      onClick={() => {
                        addToShelf({
                          id: Date.now().toString(),
                          productId: selectedProduct.id,
                          name: selectedProduct.name,
                          brand: selectedProduct.brand,
                          category: selectedProduct.category,
                          price: selectedProduct.price,
                          status: 'saved',
                          purchaseDate: new Date().toISOString().split('T')[0],
                          expiryDate: '',
                          usageFrequency: 'daily',
                          timeOfDay: 'none',
                          causedIrritation: false,
                          helpedSkin: null,
                          notes: '',
                          matchScore: selectedProduct.matchScore,
                          ingredients: selectedProduct.ingredientIds,
                        });
                        toast({ title: "Saved", description: "Added to your shelf." });
                        setSelectedProduct(null);
                      }}
                      className="w-full py-3.5 bg-muted text-foreground rounded-xl font-medium flex items-center justify-center hover:bg-muted/80"
                    >
                      Save to Shelf
                    </button>
                  </div>
                </ScrollArea>
              </div>
            )}
          </DialogContent>
        </Dialog>
      </div>
    </AppLayout>
  );
}
