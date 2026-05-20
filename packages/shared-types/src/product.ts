export interface Product {
  id: string;
  name: string;
  brand: string;
  category: string;
  image_url?: string;
  price?: number;
  currency?: string;
  ingredients: string[];
  skin_types: string[];
  rating?: number;
}

export interface IngredientInfo {
  name: string;
  rating: 'good' | 'average' | 'poor' | 'unknown';
  benefits: string[];
  risks: string[];
  description: string;
}
