import React from 'react';
import { Product } from '@/lib/mockData';
import { Bookmark, BookmarkCheck } from 'lucide-react';
import { useAppContext } from '@/contexts/AppContext';

interface ProductCardProps {
  product: Product;
}

export default function ProductCard({ product }: ProductCardProps) {
  const { savedProducts, toggleSavedProduct } = useAppContext();
  const isSaved = savedProducts.some(p => p.id === product.id);

  return (
    <div className="group bg-card border border-card-border rounded-2xl overflow-hidden hover-elevate transition-all flex flex-col h-full">
      <div className="relative aspect-square bg-muted p-6 flex items-center justify-center">
        <div className="absolute top-3 left-3 bg-background/80 backdrop-blur text-xs font-medium px-2 py-1 rounded-full text-primary border border-primary/10">
          {product.matchScore}% Match
        </div>
        <button 
          onClick={() => toggleSavedProduct(product)}
          className="absolute top-3 right-3 p-2 rounded-full bg-background/80 backdrop-blur hover:bg-background transition-colors text-foreground"
        >
          {isSaved ? <BookmarkCheck size={18} className="text-primary" /> : <Bookmark size={18} />}
        </button>
        <img 
          src={product.image} 
          alt={product.name} 
          className="w-full h-full object-cover rounded-xl shadow-md mix-blend-multiply"
        />
      </div>
      <div className="p-4 flex flex-col flex-1">
        <span className="text-xs text-muted-foreground uppercase tracking-wider mb-1">{product.brand}</span>
        <h3 className="font-medium text-sm leading-tight mb-2 flex-1">{product.name}</h3>
        
        <div className="flex flex-wrap gap-1 mb-3">
          {product.ingredients.slice(0, 2).map(ing => (
            <span key={ing} className="text-[10px] bg-secondary/10 text-secondary-foreground px-2 py-0.5 rounded-full border border-secondary/20">
              {ing}
            </span>
          ))}
        </div>
        
        <div className="flex items-center justify-between mt-auto pt-3 border-t border-border">
          <span className="text-sm font-medium">{product.price}</span>
          <span className="text-xs text-muted-foreground">{product.category}</span>
        </div>
      </div>
    </div>
  );
}
