import { useState } from 'react';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import EmptyState from '@/components/EmptyState';
import { useAppContext } from '@/contexts/AppContext';
import { ShelfProduct } from '@/lib/mockData';
import { Archive, Plus, Pencil, Trash2, Calendar, AlertTriangle, Sun, Moon, Droplets } from 'lucide-react';
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs';
import { useToast } from '@/hooks/use-toast';

export default function ShelfPage() {
  const { shelf, removeFromShelf } = useAppContext();
  const { toast } = useToast();
  const [activeTab, setActiveTab] = useState('All');
  const [activeStatus, setActiveStatus] = useState<'all' | 'using' | 'stopped' | 'saved'>('all');
  const [modalOpen, setModalOpen] = useState(false);

  const categories = ['All', 'Cleanser', 'Toner', 'Serum', 'Moisturizer', 'Sunscreen', 'Other'];

  const stats = {
    using: shelf.filter(p => p.status === 'using').length,
    saved: shelf.filter(p => p.status === 'saved').length,
    stopped: shelf.filter(p => p.status === 'stopped').length,
    conflicts: 0 // Mock computed later
  };

  const filteredShelf = shelf
    .filter(p => activeTab === 'All' || p.category === activeTab)
    .filter(p => activeStatus === 'all' || p.status === activeStatus);

  const ProductList = ({ status, products }: { status: string, products: ShelfProduct[] }) => {
    if (products.length === 0) return null;
    return (
      <div className="mb-10">
        <h3 className="font-serif text-xl mb-4 flex items-center gap-2 capitalize">
          {status.replace('-', ' ')} <span className="text-sm font-sans text-muted-foreground font-normal">({products.length})</span>
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {products.map(product => (
            <div key={product.id} className="bg-card border border-card-border rounded-2xl p-5 flex flex-col hover:border-primary/30 transition-colors">
              <div className="flex justify-between items-start mb-3">
                <div>
                  <p className="text-[10px] font-bold text-muted-foreground uppercase tracking-wider mb-0.5">{product.brand}</p>
                  <h4 className="font-medium text-sm leading-tight">{product.name}</h4>
                </div>
                <div className="flex gap-1">
                  <button className="text-muted-foreground hover:text-primary p-1 transition-colors"><Pencil size={14}/></button>
                  <button onClick={() => { removeFromShelf(product.id); toast({ title: "Removed" }); }} className="text-muted-foreground hover:text-red-500 p-1 transition-colors"><Trash2 size={14}/></button>
                </div>
              </div>
              
              <div className="flex flex-wrap gap-1.5 mb-4">
                <span className="text-[10px] bg-secondary/30 text-secondary-foreground px-2 py-0.5 rounded-md">{product.category}</span>
                {product.analysis_status && <span className="text-[10px] bg-muted text-muted-foreground px-2 py-0.5 rounded-md">{product.analysis_status.replace('_', ' ')}</span>}
                {product.verdict && <span className="text-[10px] bg-primary/10 text-primary px-2 py-0.5 rounded-md">{product.verdict.replace(/_/g, ' ')}</span>}
                {product.timeOfDay === 'morning' && <span className="text-[10px] bg-amber-100 text-amber-700 px-2 py-0.5 rounded-md flex items-center gap-1"><Sun size={10}/> AM</span>}
                {product.timeOfDay === 'evening' && <span className="text-[10px] bg-indigo-100 text-indigo-700 px-2 py-0.5 rounded-md flex items-center gap-1"><Moon size={10}/> PM</span>}
                {product.timeOfDay === 'both' && <span className="text-[10px] bg-primary/10 text-primary px-2 py-0.5 rounded-md">AM & PM</span>}
              </div>

              <div className="mt-auto space-y-2 text-xs text-muted-foreground">
                {product.matchScore !== null && product.matchScore !== undefined && (
                  <div className="flex justify-between items-center pb-2 border-b border-border">
                    <span>Match score</span>
                    <span className="font-medium text-foreground">{product.matchScore}</span>
                  </div>
                )}
                {product.analysis_status === 'needs_ingredients' && (
                  <div className="flex items-start gap-2 rounded-lg bg-amber-50 p-2 text-amber-700">
                    <AlertTriangle size={13} className="mt-0.5 shrink-0" />
                    <span>Analysis pending ingredients.</span>
                  </div>
                )}
                {product.expiryDate && (
                  <div className="flex justify-between items-center pb-2 border-b border-border">
                    <span className="flex items-center gap-1"><Calendar size={12}/> Expires</span>
                    <span className="font-medium text-foreground">{product.expiryDate}</span>
                  </div>
                )}
                {product.notes && <p className="italic line-clamp-2 mt-2">"{product.notes}"</p>}
                <button
                  type="button"
                  onClick={() => toast({ title: 'Add to routine', description: 'Open Product Intelligence to choose timing and reminder details.' })}
                  className="mt-2 w-full rounded-lg border border-border px-3 py-2 text-xs font-medium text-foreground hover:bg-muted inline-flex items-center justify-center gap-1"
                >
                  <Droplets size={13} /> Add to Routine
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>
    );
  };

  return (
    <AppLayout>
      <SEO title="My Shelf" noIndex={true} />
      <div className="p-4 md:p-8 max-w-7xl mx-auto min-h-full">
        <header className="flex flex-col sm:flex-row justify-between items-start sm:items-end gap-4 mb-8">
          <div>
            <h1 className="font-serif text-3xl md:text-5xl mb-2">My Shelf</h1>
            <p className="text-muted-foreground text-sm md:text-base">Manage your active routine, graveyard, and wishlist.</p>
          </div>
          <button onClick={() => setModalOpen(true)} className="bg-primary text-primary-foreground px-5 py-2.5 rounded-xl font-medium flex items-center gap-2 shrink-0 text-sm hover:opacity-90">
            <Plus size={16} /> Add Product
          </button>
        </header>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-8">
          <div className="bg-card border border-card-border p-4 rounded-2xl flex flex-col items-center justify-center text-center">
            <span className="text-3xl font-serif text-primary mb-1">{stats.using}</span>
            <span className="text-xs uppercase tracking-wider text-muted-foreground font-medium">Currently Using</span>
          </div>
          <div className="bg-card border border-card-border p-4 rounded-2xl flex flex-col items-center justify-center text-center">
            <span className="text-3xl font-serif mb-1">{stats.saved}</span>
            <span className="text-xs uppercase tracking-wider text-muted-foreground font-medium">Saved</span>
          </div>
          <div className="bg-card border border-card-border p-4 rounded-2xl flex flex-col items-center justify-center text-center">
            <span className="text-3xl font-serif mb-1">{stats.stopped}</span>
            <span className="text-xs uppercase tracking-wider text-muted-foreground font-medium">Stopped</span>
          </div>
          <div className="bg-amber-50 border border-amber-200 p-4 rounded-2xl flex flex-col items-center justify-center text-center">
            <span className="text-3xl font-serif text-amber-600 mb-1">{stats.conflicts}</span>
            <span className="text-xs uppercase tracking-wider text-amber-700 font-medium">Conflicts</span>
          </div>
        </div>

        {shelf.length === 0 ? (
          <EmptyState 
            icon={Archive}
            title="Your shelf is empty"
            description="Start building your digital skincare inventory by adding products you own, want, or have tried."
            actionLabel="Add Product"
            onAction={() => setModalOpen(true)}
          />
        ) : (
          <>
            <Tabs defaultValue="all" className="mb-6">
              <TabsList className="bg-transparent border-b border-border w-full justify-start h-auto p-0 rounded-none hide-scrollbar overflow-x-auto">
                {['all', 'using', 'saved', 'stopped'].map(status => (
                  <TabsTrigger 
                    key={status} 
                    value={status} 
                    onClick={() => setActiveStatus(status as any)}
                    className="capitalize rounded-none border-b-2 border-transparent data-[state=active]:border-primary data-[state=active]:bg-transparent px-4 py-3"
                  >
                    {status}
                  </TabsTrigger>
                ))}
              </TabsList>
            </Tabs>

            <div className="flex gap-2 overflow-x-auto pb-4 mb-4 hide-scrollbar">
              {categories.map(cat => (
                <button
                  key={cat}
                  onClick={() => setActiveTab(cat)}
                  className={`px-4 py-1.5 rounded-full text-xs font-medium whitespace-nowrap transition-colors ${activeTab === cat ? 'bg-primary/10 text-primary' : 'bg-muted text-muted-foreground hover:bg-muted/80'}`}
                >
                  {cat}
                </button>
              ))}
            </div>

            {activeStatus === 'all' ? (
              <>
                <ProductList status="Currently Using" products={filteredShelf.filter(p => p.status === 'using')} />
                <ProductList status="Saved for Later" products={filteredShelf.filter(p => p.status === 'saved')} />
                <ProductList status="Stopped/Graveyard" products={filteredShelf.filter(p => p.status === 'stopped')} />
              </>
            ) : (
              <ProductList status={activeStatus} products={filteredShelf} />
            )}
          </>
        )}

        <Dialog open={modalOpen} onOpenChange={setModalOpen}>
          <DialogContent className="sm:max-w-lg rounded-3xl p-6">
            <DialogHeader className="mb-4">
              <DialogTitle className="font-serif text-2xl">Add to Shelf</DialogTitle>
            </DialogHeader>
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <label className="text-xs font-medium text-muted-foreground">Brand</label>
                  <input type="text" className="w-full bg-muted border-none rounded-xl px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-primary/20" placeholder="e.g. CeraVe" />
                </div>
                <div className="space-y-2">
                  <label className="text-xs font-medium text-muted-foreground">Product Name</label>
                  <input type="text" className="w-full bg-muted border-none rounded-xl px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-primary/20" placeholder="e.g. Hydrating Cleanser" />
                </div>
              </div>
              <div className="grid grid-cols-2 gap-4">
                <div className="space-y-2">
                  <label className="text-xs font-medium text-muted-foreground">Category</label>
                  <select className="w-full bg-muted border-none rounded-xl px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-primary/20">
                    {categories.slice(1).map(c => <option key={c}>{c}</option>)}
                  </select>
                </div>
                <div className="space-y-2">
                  <label className="text-xs font-medium text-muted-foreground">Status</label>
                  <select className="w-full bg-muted border-none rounded-xl px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-primary/20">
                    <option value="using">Currently Using</option>
                    <option value="saved">Saved / Wishlist</option>
                    <option value="stopped">Stopped</option>
                  </select>
                </div>
              </div>
              <button 
                onClick={() => { setModalOpen(false); toast({ title: "Product added to shelf" }); }}
                className="w-full bg-primary text-primary-foreground py-3 rounded-xl font-medium mt-4 hover:opacity-90"
              >
                Save Product
              </button>
            </div>
          </DialogContent>
        </Dialog>
      </div>
    </AppLayout>
  );
}
