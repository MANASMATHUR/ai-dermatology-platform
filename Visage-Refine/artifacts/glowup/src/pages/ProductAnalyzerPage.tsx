import { useState, useEffect } from 'react';
import { Link } from 'wouter';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import { validateProductUrl } from '@/lib/ssrf';
import ScoreRing from '@/components/ScoreRing';
import { useAppContext } from '@/contexts/AppContext';
import { useToast } from '@/hooks/use-toast';
import { Search, Loader2, ArrowRight, ShieldAlert, Sparkles, Plus, AlertTriangle, Droplets, FlaskConical, Beaker, CheckCircle2, ClipboardList, Globe2, Clock, CalendarPlus } from 'lucide-react';
import { mockAnalyzedProduct, mockProducts, Product } from '@/lib/mockData';
import { Sheet, SheetContent, SheetHeader, SheetTitle, SheetDescription } from '@/components/ui/sheet';
import { addRoutineItem, analyzeProductIngredients, analyzeProductLink, createReminder, saveShelfItem, searchProducts } from '@/lib/api';
import { ENABLE_MOCKS } from '@/lib/env';
import { appendStoredItem } from '@/lib/store';

interface ProductAnalysisResult {
  id: string;
  name: string | null;
  brand: string | null;
  image?: string;
  matchScore: number | null;
  scoreLabel: string;
  verdict: string;
  skinMatch?: Record<string, unknown>;
  scoreBreakdown?: Record<string, number>;
  topReasonsGood: string[];
  topReasonsBad: string[];
  whoShouldAvoid: string[];
  bestFor: string[];
  confidence: number | null;
  category: string;
  price: string;
  size: string;
  ingredients: string[];
  goodIngredients: string[];
  riskyIngredients: string[];
  comedogenicFlags: string[];
  irritationFlags: string[];
  routineFit: string;
  explanation: string;
  status?: string;
  ingredientExtractionStatus?: string;
  searchStatus?: string;
  ingredientSource: {
    type: string | null;
    url: string | null;
    domain: string | null;
    confidence: number | null;
    matchedQuery: string | null;
  };
  requiresManualIngredients: boolean;
  sourceUrl?: string;
  sourceDomain?: string;
  raw?: Record<string, unknown>;
  skinTypes: string[];
  concerns: string[];
}

type CompleteProductAnalysis = ProductAnalysisResult & {
  matchScore: number;
  ingredients: [string, ...string[]];
};

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === 'object' && !Array.isArray(value);

const toStringArray = (value: unknown): string[] => {
  if (!Array.isArray(value)) return [];
  return value.flatMap(item => typeof item === 'string' ? [item] : isRecord(item) ? [String(item.name || item.ingredient || item.label || '')].filter(Boolean) : []);
};

const toNullableString = (value: unknown): string | null => {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : null;
};

const toNullableScore = (value: unknown): number | null => {
  if (value === null || value === undefined || value === '') return null;
  const numeric = Number(value);
  return Number.isFinite(numeric) ? Math.max(0, Math.min(100, numeric)) : null;
};

const cleanProductTitle = (title: string): string => {
  const normalized = title
    .replace(/^\s*Amazon\.[^:]+:\s*/i, '')
    .replace(/^\s*Buy\s+/i, '')
    .replace(/\s+/g, ' ')
    .trim();
  const dashCleaned = normalized.length > 90
    ? normalized.replace(/\s+[-–—]\s+[^-–—]{28,}$/i, '')
    : normalized;
  const cleaned = dashCleaned
    .replace(/\s+[-–—|:]\s+(Amazon|Buy|Official|Online).*$/i, '')
    .replace(/\s+(for|with)\s+(dry|oily|sensitive|normal|combination|all)\s+skin.*$/i, '')
    .trim();
  return cleaned.length > 90 ? `${cleaned.slice(0, 87).trim()}...` : cleaned;
};

const normalizeProductAnalysis = (raw: Record<string, unknown>): ProductAnalysisResult => {
  const product = isRecord(raw.product) ? raw.product : raw;
  const flags = isRecord(raw.flags) ? raw.flags : {};
  const ingredientSource = isRecord(raw.ingredient_source) ? raw.ingredient_source : {};
  const score = toNullableScore(raw.match_score ?? raw.matchScore ?? raw.score);
  const ingredients = toStringArray(raw.ingredients || product.ingredients);
  const status = typeof raw.status === 'string'
    ? raw.status
    : ingredients.length > 0 && score !== null
      ? 'success'
      : undefined;
  return {
    id: String(product.id || raw.id || Date.now()),
    name: toNullableString(product.name || raw.product_name) ? cleanProductTitle(String(product.name || raw.product_name)) : null,
    brand: toNullableString(product.brand || raw.brand),
    image: typeof product.image === 'string' ? product.image : typeof product.image_url === 'string' ? product.image_url : undefined,
    matchScore: score,
    scoreLabel: String(raw.score_label || (score === null ? 'Unknown' : '')),
    verdict: String(raw.verdict || ''),
    skinMatch: isRecord(raw.skin_match) ? raw.skin_match : undefined,
    scoreBreakdown: isRecord(raw.score_breakdown) ? Object.fromEntries(Object.entries(raw.score_breakdown).filter(([, value]) => typeof value === 'number')) as Record<string, number> : undefined,
    topReasonsGood: toStringArray(raw.top_reasons_good),
    topReasonsBad: toStringArray(raw.top_reasons_bad),
    whoShouldAvoid: toStringArray(raw.who_should_avoid),
    bestFor: toStringArray(raw.best_for),
    confidence: toNullableScore(raw.confidence),
    category: String(product.category || raw.category || 'Skincare'),
    price: String(product.price || ''),
    size: String(product.size || ''),
    ingredients,
    goodIngredients: toStringArray(raw.beneficial_ingredients || raw.good_ingredients || raw.good_for),
    riskyIngredients: toStringArray(raw.risky_ingredients || raw.caution_ingredients || raw.caution_flags || raw.avoid_reasons),
    comedogenicFlags: toStringArray(raw.comedogenic_flags || flags.comedogenic),
    irritationFlags: toStringArray(raw.irritation_flags || flags.irritation),
    routineFit: String(raw.routine_fit || raw.routineFit || ''),
    explanation: String(raw.explanation || raw.summary || ''),
    status,
    ingredientExtractionStatus: typeof raw.ingredient_extraction_status === 'string' ? raw.ingredient_extraction_status : undefined,
    searchStatus: typeof raw.search_status === 'string' ? raw.search_status : undefined,
    ingredientSource: {
      type: toNullableString(ingredientSource.type),
      url: toNullableString(ingredientSource.url),
      domain: toNullableString(ingredientSource.domain),
      confidence: toNullableScore(ingredientSource.confidence),
      matchedQuery: toNullableString(ingredientSource.matched_query),
    },
    requiresManualIngredients: raw.requires_manual_ingredients === true || raw.status === 'needs_manual_ingredients' || raw.ingredient_extraction_status === 'manual_required',
    sourceUrl: typeof product.source_url === 'string' ? product.source_url : typeof raw.source_url === 'string' ? raw.source_url : undefined,
    sourceDomain: typeof product.source_domain === 'string' ? product.source_domain : typeof raw.source_domain === 'string' ? raw.source_domain : undefined,
    raw,
    skinTypes: toStringArray(product.skin_types || raw.skin_types || raw.suitable_skin_types),
    concerns: toStringArray(product.concerns || raw.concerns || raw.targets),
  };
};

const normalizeMockProduct = (product: Product): ProductAnalysisResult => ({
  id: product.id,
  name: product.name,
  brand: product.brand,
  image: product.image,
  matchScore: product.matchScore,
  scoreLabel: 'Excellent',
  verdict: 'Excellent Match',
  topReasonsGood: [],
  topReasonsBad: [],
  whoShouldAvoid: [],
  bestFor: [],
  confidence: 1,
  category: product.category,
  price: product.price,
  size: product.size,
  ingredients: product.ingredients,
  goodIngredients: product.keyIngredients,
  riskyIngredients: [],
  comedogenicFlags: [],
  irritationFlags: [],
  routineFit: 'Fits well with the sample routine.',
  explanation: product.description,
  status: 'success',
  ingredientSource: { type: 'mock', url: null, domain: null, confidence: 1, matchedQuery: null },
  requiresManualIngredients: false,
  sourceDomain: undefined,
  raw: {},
  skinTypes: product.skinTypes,
  concerns: product.concerns,
});

const isCompleteAnalysis = (value: ProductAnalysisResult): value is CompleteProductAnalysis =>
  value.ingredients.length > 0 &&
  value.matchScore !== null &&
  (value.status === 'success' || value.status === 'partial_with_ingredients');

const needsManualIngredients = (value: ProductAnalysisResult): boolean =>
  value.status === 'needs_manual_ingredients' ||
  value.ingredientExtractionStatus === 'manual_required' ||
  value.requiresManualIngredients ||
  (value.ingredients.length === 0 && value.matchScore === null);

const hasDisplayValue = (value: string): boolean => {
  const normalized = value.trim().toLowerCase();
  return Boolean(normalized) && !['unknown', 'not returned', 'not enough data'].includes(normalized);
};

export default function ProductAnalyzerPage() {
  const [url, setUrl] = useState('');
  const [state, setState] = useState<'idle' | 'loading' | 'search_results' | 'success' | 'needs_manual_ingredients' | 'error'>('idle');
  const [loadingStage, setLoadingStage] = useState(0);
  const [selectedIngredient, setSelectedIngredient] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<ProductAnalysisResult | null>(null);
  const [searchResults, setSearchResults] = useState<ProductAnalysisResult[]>([]);
  const [expandedIngredients, setExpandedIngredients] = useState<Record<string, boolean>>({});
  const [error, setError] = useState<string | null>(null);
  const [manualIngredients, setManualIngredients] = useState('');
  const [manualLoading, setManualLoading] = useState(false);
  const [routineTarget, setRoutineTarget] = useState<ProductAnalysisResult | null>(null);
  const [reminderTarget, setReminderTarget] = useState<ProductAnalysisResult | null>(null);
  const [routineSlot, setRoutineSlot] = useState('night');
  const [stepType, setStepType] = useState('moisturizer');
  const [routineTime, setRoutineTime] = useState('21:00');
  
  const { profile, latestScan, latestScanId, recentlyAnalyzed, addRecentlyAnalyzed, addToShelf } = useAppContext();
  const { toast } = useToast();

  useEffect(() => {
    const prefill = window.sessionStorage.getItem('glowup_product_analyzer_prefill');
    if (prefill) {
      setUrl(prefill);
      window.sessionStorage.removeItem('glowup_product_analyzer_prefill');
    }
  }, []);

  const loadingMessages = [
    "Reading product page or searching product",
    "Detecting product name",
    "Finding ingredient list online",
    "Checking ingredients against your skin profile",
    "Building match score"
  ];

  const analyze = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = url.trim();
    if (!trimmed) return;
    if (/^https?:\/\//i.test(trimmed)) {
      const result = validateProductUrl(trimmed);
      if (!result.valid) {
        toast({ title: 'Invalid URL', description: result.reason, variant: 'destructive' });
        return;
      }
      setUrl(result.sanitizedUrl ?? trimmed);
      void startAnalysis(result.sanitizedUrl ?? trimmed, 'link');
    } else {
      void startAnalysis(trimmed, 'search');
    }
  };

  const startAnalysis = async (target: string, mode: 'link' | 'search' = 'link') => {
    setState('loading');
    setError(null);
    setLoadingStage(0);
    setSearchResults([]);

    const stageTimer = window.setInterval(() => {
      setLoadingStage(stage => Math.min(stage + 1, loadingMessages.length - 1));
    }, 700);

    if (ENABLE_MOCKS) {
      await new Promise(r => setTimeout(r, 1500));
      const mockResult = normalizeMockProduct(mockAnalyzedProduct);
      setAnalysis(mockResult);
      addRecentlyAnalyzed(mockAnalyzedProduct);
      setState('success');
      window.clearInterval(stageTimer);
      return;
    }

    const result = mode === 'link'
      ? await analyzeProductLink({ url: target, skin_profile: { ...profile, latest_scan: latestScan, latest_scan_id: latestScanId } })
      : await searchProducts({ query: target, skin_profile: { ...profile, latest_scan: latestScan, latest_scan_id: latestScanId }, country: 'IN', max_results: 5 });
    window.clearInterval(stageTimer);
    if (!result.ok) {
      setError(
        result.status === 404
          ? 'Product analyzer backend endpoint is not available. Make sure POST /api/v1/products/analyze-link is registered.'
          : result.message,
      );
      setState('error');
      return;
    }
    if (mode === 'search') {
      const rawResults = isRecord(result.data) && Array.isArray(result.data.results) ? result.data.results : [];
      const normalizedResults = rawResults.filter(isRecord).map(normalizeProductAnalysis).slice(0, 3);
      setSearchResults(normalizedResults);
      if (normalizedResults.length === 1) {
        setAnalysis(normalizedResults[0]);
        setState(isCompleteAnalysis(normalizedResults[0]) && !needsManualIngredients(normalizedResults[0]) ? 'success' : 'needs_manual_ingredients');
      } else if (normalizedResults.length > 1) {
        setState('search_results');
      } else {
        const pending = normalizeProductAnalysis({
          status: 'needs_manual_ingredients',
          product: { name: target },
          search_status: isRecord(result.data) && typeof result.data.search_status === 'string' ? result.data.search_status : 'searched_not_found',
          ingredient_extraction_status: 'manual_required',
          ingredient_source: { type: 'not_found', url: null, domain: null, confidence: 0, matched_query: null },
          ingredients: [],
          match_score: null,
          score_label: 'Unknown',
          verdict: 'unknown',
          explanation: isRecord(result.data) && typeof result.data.explanation === 'string' ? result.data.explanation : 'Ingredient list was not found online.',
        });
        setAnalysis(pending);
        setState('needs_manual_ingredients');
      }
      return;
    }

    const normalized = normalizeProductAnalysis(result.data);
    setAnalysis(prev => prev ? {
      ...normalized,
      sourceUrl: normalized.sourceUrl || prev.sourceUrl,
      sourceDomain: normalized.sourceDomain || prev.sourceDomain,
      name: normalized.name || prev.name,
      brand: normalized.brand || prev.brand,
    } : normalized);
    setState(isCompleteAnalysis(normalized) && !needsManualIngredients(normalized) ? 'success' : 'needs_manual_ingredients');
  };

  const analyzeManualIngredients = async () => {
    const ingredients = manualIngredients.trim();
    if (!ingredients) {
      toast({ title: 'Ingredient list required', description: 'Paste the product ingredient list first.', variant: 'destructive' });
      return;
    }
    setManualLoading(true);
    setError(null);
    const result = await analyzeProductIngredients({
      product_name: analysis?.name ?? undefined,
      brand: analysis?.brand ?? undefined,
      ingredients_text: ingredients,
      skin_profile: { ...profile, latest_scan: latestScan, latest_scan_id: latestScanId },
    });
    setManualLoading(false);
    if (!result.ok) {
      setError(result.message);
      return;
    }
    const normalized = normalizeProductAnalysis(result.data);
    setAnalysis(prev => prev ? {
      ...normalized,
      sourceUrl: normalized.sourceUrl || prev.sourceUrl,
      sourceDomain: normalized.sourceDomain || prev.sourceDomain,
      name: normalized.name || prev.name,
      brand: normalized.brand || prev.brand,
    } : normalized);
    setState(isCompleteAnalysis(normalized) && !needsManualIngredients(normalized) ? 'success' : 'needs_manual_ingredients');
  };

  const shelfPayload = (item: ProductAnalysisResult) => ({
    id: Date.now().toString(),
    productId: item.id,
    name: item.name || 'Product name unavailable',
    brand: item.brand || '',
    category: item.category,
    price: item.price,
    status: 'saved' as const,
    purchaseDate: new Date().toISOString().split('T')[0],
    expiryDate: '',
    usageFrequency: 'daily' as const,
    timeOfDay: 'both' as const,
    causedIrritation: false,
    helpedSkin: null,
    notes: '',
    matchScore: item.matchScore,
    ingredients: item.ingredients,
    analysis_status: isCompleteAnalysis(item) ? 'complete' as const : 'needs_ingredients' as const,
    source_url: item.sourceUrl || item.ingredientSource.url,
    source_domain: item.sourceDomain || item.ingredientSource.domain,
    verdict: isCompleteAnalysis(item) ? item.verdict : 'unknown',
    score_label: item.scoreLabel,
    score_breakdown: item.scoreBreakdown,
    skin_match: item.skinMatch,
    top_reasons_good: item.topReasonsGood,
    top_reasons_bad: item.topReasonsBad,
    personalized_from: latestScan || latestScanId ? 'scan' : item.ingredients.length ? 'profile' : 'ingredients_only',
  });

  const handleSaveToShelf = async (target: ProductAnalysisResult | null = analysis) => {
    if (!target) return;
    const localProduct = shelfPayload(target);
    const result = await saveShelfItem({
      product: {
        product_name: target.name,
        brand: target.brand,
        source_url: target.sourceUrl || target.ingredientSource.url,
        source_domain: target.sourceDomain || target.ingredientSource.domain,
        image_url: target.image,
      },
      analysis: target.raw || {},
      analysis_status: isCompleteAnalysis(target) ? 'complete' : 'needs_ingredients',
      source: target.ingredientSource.type === 'manual' ? 'manual' : target.sourceUrl ? 'link' : 'search',
    });
    if (!result.ok) {
      appendStoredItem('glowup_backend_shelf_fallback', {
        ...localProduct,
        product_name: localProduct.name,
        saved_at: new Date().toISOString(),
      });
    }
    addToShelf(localProduct);
    toast({ title: "Saved to shelf", description: `${target.name || 'Product'} has been added to your shelf.` });
  };

  const alternatives = ENABLE_MOCKS && analysis ? mockProducts.filter(p => p.category === analysis.category && p.id !== analysis.id).slice(0, 2) : [];
  const ingredientSourceLabel = (status?: string, type?: string | null) => {
    if (status === 'from_pasted_page' || type === 'pasted_page') return 'Ingredients found from pasted link';
    if (status === 'from_online_search' || type === 'online_search') return 'Ingredients found from online search';
    if (status === 'manual' || type === 'manual') return 'Ingredients provided manually';
    return 'Ingredient list analyzed';
  };
  const searchStatusLabel = (status?: string) => {
    if (status === 'not_configured') return 'not configured';
    if (status === 'searched_found') return 'found';
    if (status === 'searched_not_found') return 'searched, not found';
    if (status === 'not_needed') return 'not needed';
    if (status === 'failed') return 'failed';
    return 'unknown';
  };
  const ingredientSourceTypeLabel = (type?: string | null) => {
    if (type === 'pasted_page') return 'pasted page';
    if (type === 'online_search') return 'online search';
    if (type === 'manual') return 'manual';
    if (type === 'not_found') return 'not found';
    return 'unknown';
  };
  const directVerdictText = (item: ProductAnalysisResult) => {
    if (item.matchScore === null) return 'Needs ingredients to score';
    if (item.verdict === 'excellent_match') return 'Excellent match for your skin';
    if (item.verdict === 'good_match') return 'Good match for your skin';
    if (item.verdict === 'mixed_match') return 'Mixed match — useful but has some concerns';
    if (item.verdict === 'risky_match') return 'Risky for your skin';
    if (item.verdict === 'bad_match') return 'Bad match for your skin';
    return item.scoreLabel ? `${item.scoreLabel} match` : item.verdict.replace(/_/g, ' ');
  };
  const scoreColor = (score: number | null) => {
    if (score === null) return '#94a3b8';
    if (score >= 90) return '#16a34a';
    if (score >= 75) return '#2563eb';
    if (score >= 55) return '#d97706';
    if (score >= 35) return '#ea580c';
    return '#dc2626';
  };
  const suggestedSlot = (fit: string) => {
    if (fit.includes('morning')) return 'morning';
    if (fit.includes('weekly')) return 'weekly';
    if (fit.includes('night')) return 'night';
    return 'as_needed';
  };

  const handleAddToRoutine = async () => {
    if (!routineTarget) return;
    const payload = {
      product: {
        name: routineTarget.name,
        brand: routineTarget.brand,
        source_url: routineTarget.sourceUrl || routineTarget.ingredientSource.url,
        source_domain: routineTarget.sourceDomain || routineTarget.ingredientSource.domain,
        match_score: routineTarget.matchScore,
        verdict: routineTarget.verdict,
      },
      routine_slot: routineSlot || suggestedSlot(routineTarget.routineFit),
      step_type: stepType,
      frequency: { type: 'daily', days: ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'], times: [routineTime] },
      usage_instructions: routineTarget.routineFit || 'Use as directed on the product label.',
      safety_notes: routineTarget.riskyIngredients,
    };
    const result = await addRoutineItem(payload);
    if (!result.ok) {
      appendStoredItem('glowup_routine_items_fallback', { id: Date.now().toString(), ...payload, created_at: new Date().toISOString() });
    }
    toast({ title: 'Added to routine', description: `${routineTarget.name || 'Product'} was added to your routine.` });
    setReminderTarget(routineTarget);
    setRoutineTarget(null);
  };

  const handleSetReminder = async () => {
    if (!reminderTarget) return;
    if ('Notification' in window && Notification.permission === 'default') {
      try {
        await Notification.requestPermission();
      } catch {
        // Browser notification permission is optional; persisted reminders still work.
      }
    }
    const payload = {
      title: `Use ${reminderTarget.name || 'skincare product'}`,
      message: `Time to use ${reminderTarget.name || 'your skincare product'}.`,
      times: [routineTime],
      days: ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'],
      timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC',
      enabled: true,
    };
    const result = await createReminder(payload);
    if (!result.ok) {
      appendStoredItem('glowup_reminders_fallback', { id: Date.now().toString(), ...payload, created_at: new Date().toISOString() });
    }
    toast({ title: 'Reminder saved', description: 'Reminder is saved in GlowUp. Browser notifications depend on browser permission.' });
    setReminderTarget(null);
  };

  return (
    <AppLayout>
      <SEO
        title="Product Ingredient Analyzer — Check Skincare Compatibility"
        description="Paste a product URL from Sephora, Ulta, The Ordinary, CeraVe or COSRX to get an AI-estimated ingredient compatibility check against your skin profile."
        canonical="/products/analyze"
        keywords="skincare ingredient checker, product compatibility, ingredient analyzer, safe skincare products, skincare URL analyzer"
      />
      <div className="p-6 md:p-10 max-w-5xl mx-auto">
        {(state === 'idle' || state === 'error') && (
          <div className="animate-in fade-in duration-500 py-8 space-y-10">
            <section className="relative overflow-hidden rounded-3xl border border-card-border bg-card p-6 md:p-10 shadow-sm">
              <div className="absolute inset-x-0 top-0 h-1 bg-gradient-to-r from-primary/60 via-secondary/60 to-primary/20" />
              <div className="grid gap-8 lg:grid-cols-[1.05fr_0.95fr] lg:items-center">
                <div>
                  <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-primary/15 bg-primary/10 px-3 py-1 text-xs font-medium text-primary">
                    <Sparkles size={14} />
                    Product Intelligence
                  </div>
                  <h1 className="font-serif text-3xl md:text-5xl leading-tight mb-4">Product Intelligence</h1>
                  <p className="text-muted-foreground max-w-xl leading-relaxed">
                    Paste a product link or search by product name. GlowUp checks ingredients against your skin profile.
                  </p>
                </div>

                <form onSubmit={analyze} className="rounded-2xl border border-card-border bg-background/70 p-3 shadow-sm">
                  <div className="flex flex-col gap-3">
                    <div className="flex items-center rounded-xl border border-border bg-card px-3">
                      <Search className="text-muted-foreground shrink-0" size={22} />
                      <input
                        type="text"
                        value={url}
                        onChange={e => setUrl(e.target.value)}
                        placeholder="Paste product link or type product name, e.g. Biodance Bio-Collagen Mask"
                        className="flex-1 bg-transparent border-none px-3 py-4 text-base focus:outline-none w-full min-w-0"
                        required
                      />
                    </div>
                    <button
                      type="submit"
                      disabled={!url}
                      className="bg-primary text-primary-foreground px-5 py-3.5 rounded-xl font-medium hover:opacity-90 transition-opacity disabled:opacity-50 flex items-center justify-center gap-2"
                      data-testid="analyze-btn"
                    >
                      Analyze Product <ArrowRight size={18} />
                    </button>
                  </div>
                  <div className="mt-4 border-t border-border pt-4">
                    <details className="group">
                      <summary className="flex cursor-pointer list-none items-center justify-between text-sm font-medium text-muted-foreground hover:text-foreground">
                        <span className="inline-flex items-center gap-2"><ClipboardList size={16} /> Analyze from ingredients instead</span>
                        <span className="text-lg leading-none group-open:rotate-45 transition-transform">+</span>
                      </summary>
                      <div className="mt-3 space-y-3">
                        <textarea
                          value={manualIngredients}
                          onChange={event => setManualIngredients(event.target.value)}
                          placeholder="Example: Water, Glycerin, Niacinamide, Panthenol, Fragrance..."
                          className="w-full min-h-28 rounded-xl border border-border bg-card p-3 text-sm focus:outline-none focus:ring-2 focus:ring-primary/30"
                        />
                        <button
                          type="button"
                          onClick={analyzeManualIngredients}
                          disabled={!manualIngredients.trim() || manualLoading}
                          className="bg-secondary text-secondary-foreground px-4 py-2.5 rounded-xl text-sm font-medium disabled:opacity-50 inline-flex items-center gap-2"
                        >
                          {manualLoading && <Loader2 size={14} className="animate-spin" />}
                          Analyze Ingredients
                        </button>
                      </div>
                    </details>
                  </div>
                </form>
              </div>

              <div className="mt-8 flex flex-wrap gap-2">
                {['Sephora', 'Ulta', 'COSRX', 'CeraVe', 'The Ordinary', "Paula's Choice"].map(source => (
                  <span key={source} className="rounded-full border border-border bg-background/70 px-3 py-1 text-xs text-muted-foreground">
                    {source}
                  </span>
                ))}
                <Link href="/products" className="rounded-full border border-primary/20 bg-primary/10 px-3 py-1 text-xs font-medium text-primary">
                  Search product database
                </Link>
              </div>
            </section>

            {recentlyAnalyzed.length > 0 && (
              <div className="max-w-3xl mx-auto">
                <h3 className="text-sm font-medium uppercase tracking-wider text-muted-foreground mb-4">Recently Analyzed</h3>
                <div className="flex gap-4 overflow-x-auto pb-4 hide-scrollbar">
                  {recentlyAnalyzed.map(product => (
                    <button 
                      key={product.id}
                      onClick={() => {
                        setUrl('https://example.com/product');
                        void startAnalysis('https://example.com/product', 'link');
                      }}
                      className="flex items-center gap-4 bg-card border border-card-border p-3 rounded-2xl min-w-[280px] text-left hover:border-primary/30 transition-colors"
                    >
                      <div className="w-12 h-12 rounded-xl overflow-hidden shrink-0 bg-muted">
                        <img src={product.image} alt={product.name} className="w-full h-full object-cover mix-blend-multiply" />
                      </div>
                      <div className="flex-1 min-w-0">
                        <p className="text-xs font-bold text-muted-foreground truncate">{product.brand}</p>
                        <p className="text-sm font-medium truncate">{product.name}</p>
                      </div>
                      <div className={`shrink-0 w-8 h-8 rounded-full flex items-center justify-center text-xs font-bold ${product.matchScore >= 90 ? 'bg-green-100 text-green-700' : product.matchScore >= 75 ? 'bg-blue-100 text-blue-700' : 'bg-amber-100 text-amber-700'}`}>
                        {product.matchScore}
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {error && state === 'error' && (
              <div className="max-w-2xl mx-auto mt-6 rounded-xl border border-destructive/30 bg-destructive/10 p-4 text-sm text-destructive flex items-start gap-2">
                <ShieldAlert size={16} className="mt-0.5 shrink-0" />
                <span>{error}</span>
              </div>
            )}
          </div>
        )}

        {state === 'loading' && (
          <div className="py-20 animate-in zoom-in duration-300">
            <div className="mx-auto max-w-2xl rounded-3xl border border-card-border bg-card p-6 md:p-8 shadow-sm">
              <div className="mb-8 flex items-center gap-4">
                <div className="relative flex h-16 w-16 items-center justify-center rounded-2xl bg-primary/10 text-primary">
                  <Loader2 className="absolute animate-spin" size={34} />
                  <FlaskConical size={20} className="opacity-60" />
                </div>
                <div>
                  <h3 className="font-serif text-2xl">Searching ingredients</h3>
                  <p className="text-sm text-muted-foreground">Checking product and ingredient sources before generating a compatibility report.</p>
                </div>
              </div>
              <div className="space-y-3">
                {loadingMessages.map((msg, idx) => (
                  <div key={msg} className={`rounded-2xl border p-4 transition-all duration-300 ${idx === loadingStage ? 'border-primary/30 bg-primary/5 shadow-sm' : idx < loadingStage ? 'border-green-200 bg-green-50/70' : 'border-border bg-background/60'}`}>
                    <div className={`flex items-center gap-3 text-sm ${idx === loadingStage ? 'text-foreground font-medium' : idx < loadingStage ? 'text-green-700' : 'text-muted-foreground'}`}>
                      {idx < loadingStage ? <CheckCircle2 size={17} className="text-green-500" /> : idx === loadingStage ? <Loader2 size={17} className="animate-spin text-primary" /> : <div className="h-4 w-4 rounded-full border-2 border-current opacity-30" />}
                      <span>{msg}</span>
                    </div>
                    <div className="mt-3 h-2 overflow-hidden rounded-full bg-muted">
                      <div className={`h-full rounded-full transition-all duration-700 ${idx <= loadingStage ? 'w-full bg-primary/60' : 'w-0 bg-primary/60'}`} />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {state === 'search_results' && searchResults.length > 0 && (
          <div className="animate-in fade-in slide-in-from-bottom-8 duration-700 space-y-6">
            <button
              onClick={() => { setState('idle'); setUrl(''); setError(null); setAnalysis(null); setSearchResults([]); }}
              className="text-sm font-medium text-muted-foreground hover:text-foreground transition-colors flex items-center gap-1"
            >
              ← Search another product
            </button>
            <div>
              <h2 className="font-serif text-3xl">Product matches</h2>
              <p className="mt-2 text-sm text-muted-foreground">Choose a result to view the full ingredient analysis.</p>
            </div>
            <div className="grid gap-4 md:grid-cols-2">
              {searchResults.slice(0, 3).map(result => {
                const showAllIngredients = expandedIngredients[result.id] === true;
                const visibleIngredients = showAllIngredients ? result.ingredients : result.ingredients.slice(0, 12);
                return (
                <article key={result.id} className="rounded-2xl border border-card-border bg-card p-5 shadow-sm">
                  <div className="flex gap-4">
                    <div className="flex h-16 w-16 shrink-0 items-center justify-center rounded-xl bg-muted overflow-hidden">
                      {result.image ? <img src={result.image} alt={result.name || 'Product'} className="h-full w-full object-cover" /> : <FlaskConical size={24} className="text-muted-foreground" />}
                    </div>
                    <div className="min-w-0 flex-1">
                      <p className="text-xs font-bold uppercase tracking-wide text-muted-foreground">{result.brand || 'Brand unavailable'}</p>
                      <h3 className="mt-1 font-medium leading-snug line-clamp-2">{result.name || 'Product name unavailable'}</h3>
                      <p className="mt-1 text-xs text-muted-foreground line-clamp-1">{result.sourceDomain || result.ingredientSource.domain || 'Source unavailable'}</p>
                    </div>
                    {result.matchScore !== null && (
                      <div className="shrink-0 text-right">
                        <div className="text-lg font-bold text-primary">{result.matchScore}</div>
                        <div className="text-[10px] uppercase text-muted-foreground">match</div>
                      </div>
                    )}
                  </div>
                  <div className="mt-4 flex flex-wrap gap-2 text-xs">
                    <span className="rounded-full bg-primary/10 px-2 py-1 font-medium text-primary">{directVerdictText(result)}</span>
                    <span className="rounded-full bg-muted px-2 py-1 text-muted-foreground">Ingredient source: {ingredientSourceTypeLabel(result.ingredientSource.type)}</span>
                  </div>
                  {(result.goodIngredients.length > 0 || result.riskyIngredients.length > 0) && (
                    <div className="mt-4 grid gap-3 text-xs sm:grid-cols-2">
                      {result.goodIngredients.length > 0 && (
                        <div>
                          <p className="mb-2 font-medium text-green-700">Beneficial</p>
                          <div className="flex flex-wrap gap-1">
                            {result.goodIngredients.slice(0, 5).map(ingredient => <span key={ingredient} className="rounded-md bg-green-50 px-2 py-1 text-green-800">{ingredient}</span>)}
                          </div>
                        </div>
                      )}
                      {result.riskyIngredients.length > 0 && (
                        <div>
                          <p className="mb-2 font-medium text-amber-700">Caution</p>
                          <div className="flex flex-wrap gap-1">
                            {result.riskyIngredients.slice(0, 5).map(flag => <span key={flag} className="rounded-md bg-amber-50 px-2 py-1 text-amber-800">{flag}</span>)}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                  {(result.topReasonsGood.length > 0 || result.topReasonsBad.length > 0) && (
                    <div className="mt-4 grid gap-2 text-xs">
                      {result.topReasonsGood.slice(0, 2).map(reason => <p key={reason} className="rounded-lg bg-green-50 p-2 text-green-800">{reason}</p>)}
                      {result.topReasonsBad.slice(0, 2).map(reason => <p key={reason} className="rounded-lg bg-red-50 p-2 text-red-800">{reason}</p>)}
                    </div>
                  )}
                  {result.ingredients.length > 0 && (
                    <details className="mt-4 rounded-xl border border-border bg-background/60 p-3">
                      <summary className="cursor-pointer list-none text-xs font-medium text-foreground" onClick={event => {
                        event.preventDefault();
                        setExpandedIngredients(prev => ({ ...prev, [result.id]: !prev[result.id] }));
                      }}>
                        {showAllIngredients ? 'Hide ingredients' : `View ingredients (${Math.min(result.ingredients.length, 12)} of ${result.ingredients.length})`}
                      </summary>
                      {showAllIngredients && (
                        <div className="mt-3 flex flex-wrap gap-1.5">
                          {visibleIngredients.map(ingredient => <span key={ingredient} className="rounded-md bg-muted px-2 py-1 text-xs text-muted-foreground">{ingredient}</span>)}
                        </div>
                      )}
                    </details>
                  )}
                  <div className="mt-4 flex flex-col gap-2 sm:flex-row">
                    <button type="button" onClick={() => { setAnalysis(result); setState(isCompleteAnalysis(result) ? 'success' : 'needs_manual_ingredients'); }} className="flex-1 rounded-xl bg-primary px-4 py-2.5 text-sm font-medium text-primary-foreground">
                      View Analysis
                    </button>
                    <button type="button" onClick={() => void handleSaveToShelf(result)} className="flex-1 rounded-xl bg-secondary px-4 py-2.5 text-sm font-medium text-secondary-foreground">
                      Save to Shelf
                    </button>
                    <button type="button" onClick={() => setRoutineTarget(result)} className="flex-1 rounded-xl border border-border px-4 py-2.5 text-sm font-medium">
                      Add to Routine
                    </button>
                  </div>
                </article>
                );
              })}
            </div>
          </div>
        )}

        {state === 'needs_manual_ingredients' && analysis && (
          <div className="animate-in fade-in slide-in-from-bottom-8 duration-700 space-y-6">
            <button
              onClick={() => { setState('idle'); setUrl(''); setError(null); setAnalysis(null); }}
              className="text-sm font-medium text-muted-foreground hover:text-foreground transition-colors flex items-center gap-1"
            >
              ← Analyze another product
            </button>

            <div className="grid gap-6 lg:grid-cols-[0.9fr_1.1fr]">
              <section className="rounded-3xl border border-card-border bg-card p-6 shadow-sm">
                <div className="mb-5 flex items-center justify-between gap-3">
                  <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-primary/10 text-primary">
                    <FlaskConical size={24} />
                  </div>
                  <span className="rounded-full border border-amber-200 bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-800">
                    Ingredients not found online
                  </span>
                </div>
                <p className="mb-2 text-xs font-bold uppercase tracking-wider text-muted-foreground">{analysis.brand || 'Product'}</p>
                <h2 className="font-serif text-2xl leading-tight line-clamp-2">
                  {analysis.name || 'Product name unavailable'}
                </h2>
                <div className="mt-6 space-y-4 rounded-2xl border border-border bg-background/70 p-4 text-sm">
                  {analysis.brand && (
                    <div className="flex items-start justify-between gap-4">
                      <span className="text-muted-foreground">Brand</span>
                      <span className="font-medium text-right">{analysis.brand}</span>
                    </div>
                  )}
                  {analysis.name && (
                    <div className="flex items-start justify-between gap-4">
                      <span className="text-muted-foreground">Product name</span>
                      <span className="font-medium text-right line-clamp-2">{analysis.name}</span>
                    </div>
                  )}
                  {(analysis.sourceDomain || analysis.ingredientSource.domain || analysis.sourceUrl || url) && (
                    <div className="flex items-start justify-between gap-4">
                      <span className="text-muted-foreground">Source</span>
                      <span className="font-medium text-right line-clamp-1">{analysis.sourceDomain || analysis.ingredientSource.domain || (() => {
                        try {
                          return new URL(analysis.sourceUrl || url).hostname.replace(/^www\./, '');
                        } catch {
                          return null;
                        }
                      })()}</span>
                    </div>
                  )}
                </div>
                <p className="mt-5 text-sm leading-relaxed text-muted-foreground">
                  {analysis.searchStatus === 'not_configured'
                    ? 'Online ingredient search is not configured yet.'
                    : analysis.searchStatus === 'failed'
                      ? 'Ingredient search could not be completed safely. The product is saved with analysis pending.'
                      : 'We searched online but could not reliably confirm ingredients.'}
                </p>
                <div className="mt-3 rounded-xl border border-border bg-background/60 px-3 py-2 text-xs text-muted-foreground">
                  Search status: {searchStatusLabel(analysis.searchStatus)}
                  <span className="mx-2">·</span>
                  Ingredient source: {ingredientSourceTypeLabel(analysis.ingredientSource.type)}
                </div>
                <button
                  type="button"
                  onClick={() => void handleSaveToShelf()}
                  className="mt-5 w-full bg-primary text-primary-foreground px-5 py-3 rounded-xl text-sm font-medium inline-flex items-center justify-center gap-2 hover:opacity-90 transition-opacity"
                >
                  <Plus size={17} /> Save Product to Shelf
                </button>
                <button
                  type="button"
                  onClick={() => setRoutineTarget(analysis)}
                  className="mt-3 w-full border border-border px-5 py-3 rounded-xl text-sm font-medium inline-flex items-center justify-center gap-2 hover:bg-muted transition-colors"
                >
                  <Droplets size={17} /> Add to Routine as Pending
                </button>
              </section>

              <section className="rounded-3xl border border-card-border bg-card p-6 shadow-sm">
                <div className="mb-5">
                  <h2 className="font-serif text-2xl">Optional: complete with ingredients</h2>
                  <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                    Paste ingredients manually only if you want to complete the analysis now.
                  </p>
                </div>
                <textarea
                  value={manualIngredients}
                  onChange={event => setManualIngredients(event.target.value)}
                  placeholder="Example: Water, Glycerin, Niacinamide, Panthenol, Fragrance..."
                  className="w-full min-h-44 rounded-2xl border border-border bg-background p-4 text-sm focus:outline-none focus:ring-2 focus:ring-primary/30"
                />
                {error && (
                  <div className="mt-3 rounded-xl border border-destructive/30 bg-destructive/10 p-3 text-sm text-destructive flex items-start gap-2">
                    <ShieldAlert size={16} className="mt-0.5 shrink-0" />
                    <span>{error}</span>
                  </div>
                )}
                <div className="mt-4 flex flex-col sm:flex-row sm:items-center gap-3">
                <button
                  type="button"
                  onClick={analyzeManualIngredients}
                  disabled={!manualIngredients.trim() || manualLoading}
                  className="bg-primary text-primary-foreground px-5 py-3 rounded-xl text-sm font-medium disabled:opacity-50 inline-flex items-center justify-center gap-2"
                >
                  {manualLoading && <Loader2 size={14} className="animate-spin" />}
                  Analyze Ingredients
                </button>
                <details className="group flex-1 rounded-xl border border-border bg-background px-4 py-3">
                  <summary className="cursor-pointer list-none text-sm font-medium text-foreground">
                    Where do I find ingredients?
                  </summary>
                  <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
                    Look for a section called Ingredients, Full Ingredients, INCI, or Product Details on the brand page, package, or retailer listing.
                  </p>
                </details>
              </div>
              </section>
            </div>

            <section className="rounded-2xl border border-card-border bg-muted/40 p-5">
              <div className="flex items-start gap-3">
                <Globe2 size={20} className="mt-0.5 text-primary" />
                <div>
                  <h3 className="font-medium">Why we need this</h3>
                  <p className="mt-1 text-sm leading-relaxed text-muted-foreground">
                    Product names alone are not enough. Ingredient lists help detect hydration support, fragrance, comedogenic flags, and routine fit.
                  </p>
                </div>
              </div>
            </section>
          </div>
        )}

        {state === 'success' && analysis && isCompleteAnalysis(analysis) && (
          <div className="animate-in fade-in slide-in-from-bottom-8 duration-700 space-y-6">
            <button 
              onClick={() => { setState('idle'); setUrl(''); setError(null); }}
              className="text-sm font-medium text-muted-foreground hover:text-foreground transition-colors flex items-center gap-1 mb-2"
            >
              ← Analyze another product
            </button>

            <div className="grid gap-3 md:grid-cols-3">
              {analysis.name && (
                <div className="rounded-2xl border border-card-border bg-card p-4">
                  <span className="text-xs uppercase tracking-wide text-muted-foreground">Product name</span>
                  <p className="mt-1 text-sm font-medium">{analysis.name}</p>
                </div>
              )}
              {analysis.brand && (
                <div className="rounded-2xl border border-card-border bg-card p-4">
                  <span className="text-xs uppercase tracking-wide text-muted-foreground">Brand</span>
                  <p className="mt-1 text-sm font-medium">{analysis.brand}</p>
                </div>
              )}
              <div className="rounded-2xl border border-card-border bg-card p-4">
                <span className="text-xs uppercase tracking-wide text-muted-foreground">Ingredient source</span>
                <p className="mt-1 text-sm font-medium">
                  {ingredientSourceLabel(analysis.ingredientExtractionStatus, analysis.ingredientSource.type)}
                </p>
                {(analysis.ingredientSource.domain || analysis.ingredientSource.confidence !== null) && (
                  <p className="mt-1 text-xs text-muted-foreground">
                    {analysis.ingredientSource.domain && <span>{analysis.ingredientSource.domain}</span>}
                    {analysis.ingredientSource.domain && analysis.ingredientSource.confidence !== null && <span> · </span>}
                    {analysis.ingredientSource.confidence !== null && <span>{Math.round(analysis.ingredientSource.confidence * 100)}% confidence</span>}
                  </p>
                )}
                {analysis.ingredientSource.url && (
                  <a href={analysis.ingredientSource.url} target="_blank" rel="noreferrer" className="mt-2 inline-block text-xs text-primary underline underline-offset-4">
                    Open source
                  </a>
                )}
                <p className="mt-2 text-xs text-muted-foreground">
                  Search status: {searchStatusLabel(analysis.searchStatus)}
                  <span className="mx-2">·</span>
                  Ingredient source: {ingredientSourceTypeLabel(analysis.ingredientSource.type)}
                </p>
              </div>
            </div>

            <div className="flex flex-col lg:flex-row gap-8">
              {/* Left Column */}
              <div className="w-full lg:w-[40%] space-y-6">
                <div className="bg-card border border-card-border rounded-3xl p-6 relative overflow-hidden group">
                  <div className="absolute inset-0 bg-gradient-to-br from-primary/5 to-transparent opacity-50"></div>
                  <div className="relative z-10">
                    <div className="w-full aspect-square bg-white rounded-2xl overflow-hidden mb-6 flex items-center justify-center p-4">
                      {analysis.image ? (
                        <img src={analysis.image} alt={analysis.name || 'Analyzed product'} className="max-w-full max-h-full object-contain mix-blend-multiply transition-transform duration-700 group-hover:scale-105" />
                      ) : (
                        <FlaskConical size={64} className="text-muted-foreground" />
                      )}
                    </div>
                    
                    <div className="mb-4">
                      <div className="flex items-center gap-2 mb-2">
                        {analysis.brand && <span className="text-xs font-bold tracking-wider uppercase text-muted-foreground">{analysis.brand}</span>}
                        <span className="px-2 py-0.5 bg-secondary text-secondary-foreground text-[10px] font-bold uppercase tracking-wide rounded-full">{analysis.category}</span>
                      </div>
                      <h2 className="font-serif text-2xl md:text-3xl leading-tight mb-2">
                        {analysis.name || 'Product name unavailable'}
                      </h2>
                      <div className="flex items-center gap-3 text-muted-foreground">
                        {analysis.price && <span className="font-medium text-foreground">{analysis.price}</span>}
                        {analysis.size && <span className="text-sm">{analysis.size}</span>}
                      </div>
                    </div>

                    <div className="flex flex-col gap-3">
                      <button 
                        onClick={() => void handleSaveToShelf()}
                        className="w-full bg-primary text-primary-foreground px-6 py-3.5 rounded-xl font-medium flex items-center justify-center gap-2 hover:opacity-90 transition-opacity"
                      >
                        <Plus size={18} /> Save to Shelf
                      </button>
                      <button type="button" onClick={() => setRoutineTarget(analysis)} className="w-full bg-secondary text-secondary-foreground px-6 py-3.5 rounded-xl font-medium flex items-center justify-center gap-2 hover:bg-secondary/80 transition-colors">
                        <Droplets size={18} /> Add to Routine
                      </button>
                      <button type="button" onClick={() => setReminderTarget(analysis)} className="w-full border border-border px-6 py-3.5 rounded-xl font-medium flex items-center justify-center gap-2 hover:bg-muted transition-colors">
                        <Clock size={18} /> Set Reminder
                      </button>
                    </div>
                  </div>
                </div>

                {(analysis.skinTypes.length > 0 || analysis.concerns.length > 0 || analysis.comedogenicFlags.length > 0 || analysis.irritationFlags.length > 0) && (
                <div className="bg-card border border-card-border rounded-3xl p-6">
                  <h3 className="font-medium mb-4">Product Details</h3>
                  <div className="space-y-4">
                    {analysis.skinTypes.length > 0 && (
                    <div>
                      <span className="text-xs text-muted-foreground block mb-1">Suitable Skin Types</span>
                      <div className="flex flex-wrap gap-1">
                        {analysis.skinTypes.map(st => <span key={st} className="text-sm bg-muted px-2 py-1 rounded-md">{st}</span>)}
                      </div>
                    </div>
                    )}
                    {analysis.concerns.length > 0 && (
                    <div>
                      <span className="text-xs text-muted-foreground block mb-1">Targets</span>
                      <div className="flex flex-wrap gap-1">
                        {analysis.concerns.map(c => <span key={c} className="text-sm bg-muted px-2 py-1 rounded-md">{c}</span>)}
                      </div>
                    </div>
                    )}
                    
                    {(analysis.comedogenicFlags.length > 0 || analysis.irritationFlags.length > 0) && (
                    <div className="flex flex-wrap gap-2 pt-2 border-t border-border">
                      {analysis.comedogenicFlags.map(flag => <span key={flag} className="inline-flex items-center gap-1 text-xs font-medium text-amber-700 bg-amber-100 px-2 py-1 rounded-full"><AlertTriangle size={12} /> {flag}</span>)}
                      {analysis.irritationFlags.map(flag => <span key={flag} className="inline-flex items-center gap-1 text-xs font-medium text-amber-700 bg-amber-100 px-2 py-1 rounded-full"><AlertTriangle size={12} /> {flag}</span>)}
                    </div>
                    )}
                  </div>
                </div>
                )}
              </div>

              {/* Right Column */}
              <div className="w-full lg:w-[60%] space-y-6">
                <div className="bg-card border border-card-border rounded-3xl p-6 md:p-8 flex flex-col sm:flex-row items-center gap-6 sm:gap-10">
                  <ScoreRing score={analysis.matchScore} size={140} strokeWidth={10} color={scoreColor(analysis.matchScore)} label={analysis.scoreLabel} />
                  <div>
                    <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-primary/10 text-primary text-sm font-bold mb-3">
                      <Sparkles size={14} /> {directVerdictText(analysis)}
                    </div>
                    <p className="mb-3 text-xs text-muted-foreground">
                      {latestScan || latestScanId ? 'Personalized using your latest scan' : 'Personalized using your skin profile'}
                    </p>
                    {hasDisplayValue(analysis.explanation) && (
                      <p className="text-muted-foreground mb-4 text-sm leading-relaxed">
                        {analysis.explanation}
                      </p>
                    )}
                    <ul className="space-y-2">
                      {hasDisplayValue(analysis.routineFit) && <li className="flex items-start gap-2 text-sm">
                        <CheckCircle2 size={16} className="text-green-500 shrink-0 mt-0.5" />
                        <span>{analysis.routineFit}</span>
                      </li>}
                    </ul>
                  </div>
                </div>

                {(analysis.topReasonsGood.length > 0 || analysis.topReasonsBad.length > 0 || analysis.bestFor.length > 0 || analysis.whoShouldAvoid.length > 0) && (
                  <div className="grid gap-4 md:grid-cols-2">
                    {analysis.topReasonsGood.length > 0 && (
                      <div className="bg-card border border-card-border rounded-2xl p-5">
                        <h3 className="font-medium mb-3 text-green-700">Good for your skin</h3>
                        <div className="space-y-2 text-sm text-muted-foreground">
                          {analysis.topReasonsGood.map(reason => <p key={reason}>{reason}</p>)}
                        </div>
                      </div>
                    )}
                    {analysis.topReasonsBad.length > 0 && (
                      <div className="bg-card border border-card-border rounded-2xl p-5">
                        <h3 className="font-medium mb-3 text-red-700">Bad for your skin</h3>
                        <div className="space-y-2 text-sm text-muted-foreground">
                          {analysis.topReasonsBad.map(reason => <p key={reason}>{reason}</p>)}
                        </div>
                      </div>
                    )}
                    {analysis.bestFor.length > 0 && (
                      <div className="bg-card border border-card-border rounded-2xl p-5">
                        <h3 className="font-medium mb-3">Best for</h3>
                        <div className="flex flex-wrap gap-2">
                          {analysis.bestFor.map(item => <span key={item} className="rounded-md bg-muted px-2 py-1 text-sm">{item}</span>)}
                        </div>
                      </div>
                    )}
                    {analysis.whoShouldAvoid.length > 0 && (
                      <div className="bg-card border border-card-border rounded-2xl p-5">
                        <h3 className="font-medium mb-3">Avoid if</h3>
                        <div className="flex flex-wrap gap-2">
                          {analysis.whoShouldAvoid.map(item => <span key={item} className="rounded-md bg-red-50 px-2 py-1 text-sm text-red-800">{item}</span>)}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {analysis.scoreBreakdown && (
                  <details className="bg-card border border-card-border rounded-2xl p-5">
                    <summary className="cursor-pointer list-none font-medium">Why this score?</summary>
                    <div className="mt-4 grid gap-2 text-sm sm:grid-cols-2">
                      {Object.entries(analysis.scoreBreakdown).map(([key, value]) => (
                        <div key={key} className="flex justify-between rounded-lg bg-muted/50 px-3 py-2">
                          <span className="capitalize text-muted-foreground">{key.replace(/_/g, ' ')}</span>
                          <span className="font-medium">{value}</span>
                        </div>
                      ))}
                    </div>
                  </details>
                )}

                <div className="bg-card border border-card-border rounded-3xl p-6 md:p-8">
                  <h3 className="font-medium text-lg mb-6 flex items-center gap-2"><Beaker size={20} className="text-primary" /> Ingredient Breakdown</h3>
                  
                  <div className="space-y-6">
                    {analysis.goodIngredients.length > 0 && (
                    <div>
                      <h4 className="text-sm font-medium text-green-700 mb-3 flex items-center gap-2"><CheckCircle2 size={16} /> Beneficial (Active)</h4>
                      <div className="space-y-2">
                        {analysis.goodIngredients.map(ing => (
                          <button key={ing} onClick={() => setSelectedIngredient(ing)} className="w-full flex items-center justify-between p-3 rounded-xl bg-green-50 hover:bg-green-100 transition-colors text-left group">
                            <span className="font-medium text-sm text-green-900 group-hover:underline">{ing}</span>
                            <span className="text-xs text-green-700 bg-green-200/50 px-2 py-1 rounded-md">Good fit</span>
                          </button>
                        ))}
                      </div>
                    </div>
                    )}

                    {analysis.ingredients.filter(i => !analysis.goodIngredients.includes(i) && !analysis.riskyIngredients.includes(i)).length > 0 && (
                    <div>
                      <h4 className="text-sm font-medium text-blue-700 mb-3 flex items-center gap-2"><CheckCircle2 size={16} /> Safe / Structural</h4>
                      <div className="flex flex-wrap gap-2">
                        {analysis.ingredients.filter(i => !analysis.goodIngredients.includes(i) && !analysis.riskyIngredients.includes(i)).map(ing => (
                          <button key={ing} onClick={() => setSelectedIngredient(ing)} className="px-3 py-1.5 rounded-lg bg-blue-50 hover:bg-blue-100 text-sm text-blue-800 transition-colors">
                            {ing}
                          </button>
                        ))}
                      </div>
                    </div>
                    )}

                    {[...analysis.riskyIngredients, ...analysis.comedogenicFlags, ...analysis.irritationFlags].length > 0 && (
                    <div className="p-4 rounded-xl border border-dashed border-amber-200 bg-amber-50">
                      <h4 className="text-sm font-medium text-amber-800 mb-1 flex items-center gap-2"><AlertTriangle size={16} /> Caution & Avoid</h4>
                      <p className="text-sm text-amber-700/80">
                        {[...analysis.riskyIngredients, ...analysis.comedogenicFlags, ...analysis.irritationFlags].join(', ')}
                      </p>
                    </div>
                    )}
                  </div>
                </div>

                {alternatives.length > 0 && (
                  <div>
                    <h3 className="font-serif text-xl mb-4">Alternatives to consider</h3>
                    <div className="grid sm:grid-cols-2 gap-4">
                      {alternatives.map(alt => (
                        <Link key={alt.id} href={`/products/analyze?id=${alt.id}`} className="flex items-center gap-4 bg-card border border-card-border p-3 rounded-2xl hover:border-primary/50 transition-colors group">
                          <div className="w-16 h-16 rounded-xl overflow-hidden shrink-0 bg-muted">
                            <img src={alt.image} alt={alt.name} className="w-full h-full object-cover mix-blend-multiply group-hover:scale-105 transition-transform" />
                          </div>
                          <div className="flex-1 min-w-0">
                            <p className="text-xs font-bold text-muted-foreground truncate">{alt.brand}</p>
                            <p className="text-sm font-medium truncate mb-1">{alt.name}</p>
                            <div className="flex items-center gap-2 text-xs">
                              <span className={`font-bold ${alt.matchScore >= 90 ? 'text-green-600' : 'text-blue-600'}`}>{alt.matchScore}% Match</span>
                              <span className="text-muted-foreground">• {alt.price}</span>
                            </div>
                          </div>
                        </Link>
                      ))}
                    </div>
                  </div>
                )}
                
                <p className="text-xs text-muted-foreground text-center pt-4 opacity-70">
                  Ingredient-based skincare fit estimate. Not medical advice.
                </p>
              </div>
            </div>
          </div>
        )}

        {routineTarget && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4">
            <div className="w-full max-w-lg rounded-2xl border border-card-border bg-card p-6 shadow-xl">
              <div className="mb-5 flex items-start justify-between gap-4">
                <div>
                  <h2 className="font-serif text-2xl">Add to Routine</h2>
                  <p className="mt-1 text-sm text-muted-foreground">{routineTarget.name || 'Product name unavailable'}</p>
                </div>
                <button type="button" onClick={() => setRoutineTarget(null)} className="text-sm text-muted-foreground hover:text-foreground">Close</button>
              </div>
              <div className="grid gap-4 sm:grid-cols-2">
                <label className="text-sm">
                  <span className="mb-1 block text-muted-foreground">Routine slot</span>
                  <select value={routineSlot} onChange={event => setRoutineSlot(event.target.value)} className="w-full rounded-xl border border-border bg-background px-3 py-2">
                    <option value="morning">Morning</option>
                    <option value="night">Night</option>
                    <option value="weekly">Weekly</option>
                    <option value="as_needed">As needed</option>
                  </select>
                </label>
                <label className="text-sm">
                  <span className="mb-1 block text-muted-foreground">Step type</span>
                  <select value={stepType} onChange={event => setStepType(event.target.value)} className="w-full rounded-xl border border-border bg-background px-3 py-2">
                    {['cleanser', 'toner', 'serum', 'moisturizer', 'sunscreen', 'mask', 'treatment', 'other'].map(value => <option key={value} value={value}>{value}</option>)}
                  </select>
                </label>
                <label className="text-sm sm:col-span-2">
                  <span className="mb-1 block text-muted-foreground">Time</span>
                  <input type="time" value={routineTime} onChange={event => setRoutineTime(event.target.value)} className="w-full rounded-xl border border-border bg-background px-3 py-2" />
                </label>
              </div>
              <div className="mt-6 flex flex-col gap-2 sm:flex-row">
                <button type="button" onClick={() => void handleAddToRoutine()} className="flex-1 rounded-xl bg-primary px-4 py-3 text-sm font-medium text-primary-foreground">
                  <CalendarPlus size={16} className="mr-2 inline" /> Add to Routine
                </button>
                <button type="button" onClick={() => setRoutineTarget(null)} className="flex-1 rounded-xl border border-border px-4 py-3 text-sm font-medium">Cancel</button>
              </div>
            </div>
          </div>
        )}

        {reminderTarget && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4">
            <div className="w-full max-w-md rounded-2xl border border-card-border bg-card p-6 shadow-xl">
              <div className="mb-5 flex items-start justify-between gap-4">
                <div>
                  <h2 className="font-serif text-2xl">Set Reminder</h2>
                  <p className="mt-1 text-sm text-muted-foreground">{reminderTarget.name || 'Product name unavailable'}</p>
                </div>
                <button type="button" onClick={() => setReminderTarget(null)} className="text-sm text-muted-foreground hover:text-foreground">Close</button>
              </div>
              <label className="text-sm">
                <span className="mb-1 block text-muted-foreground">Reminder time</span>
                <input type="time" value={routineTime} onChange={event => setRoutineTime(event.target.value)} className="w-full rounded-xl border border-border bg-background px-3 py-2" />
              </label>
              <p className="mt-3 text-xs text-muted-foreground">
                Reminders are stored in GlowUp. Browser notifications work only if this browser grants notification permission.
              </p>
              <div className="mt-6 flex flex-col gap-2 sm:flex-row">
                <button type="button" onClick={() => void handleSetReminder()} className="flex-1 rounded-xl bg-primary px-4 py-3 text-sm font-medium text-primary-foreground">
                  <Clock size={16} className="mr-2 inline" /> Save Reminder
                </button>
                <button type="button" onClick={() => setReminderTarget(null)} className="flex-1 rounded-xl border border-border px-4 py-3 text-sm font-medium">Cancel</button>
              </div>
            </div>
          </div>
        )}

        <Sheet open={!!selectedIngredient} onOpenChange={(open) => !open && setSelectedIngredient(null)}>
          <SheetContent side="right" className="w-full sm:max-w-md overflow-y-auto">
            <SheetHeader className="mb-6">
              <SheetTitle className="font-serif text-2xl">{selectedIngredient}</SheetTitle>
              <SheetDescription className="italic">Ingredient from the analyzed product list</SheetDescription>
            </SheetHeader>
            
            <div className="space-y-6">
              <div className="flex gap-2">
                {analysis?.goodIngredients.includes(selectedIngredient || '') && (
                  <span className="bg-green-100 text-green-800 px-2.5 py-1 rounded-md text-xs font-bold uppercase tracking-wider">Beneficial match</span>
                )}
                {analysis && [...analysis.riskyIngredients, ...analysis.comedogenicFlags, ...analysis.irritationFlags].includes(selectedIngredient || '') && (
                  <span className="bg-amber-100 text-amber-800 px-2.5 py-1 rounded-md text-xs font-bold uppercase tracking-wider">Use with caution</span>
                )}
              </div>
              
              <div>
                <p className="text-sm leading-relaxed text-muted-foreground">
                  This ingredient was returned by the backend analysis. The compatibility flags are AI-estimated suitability signals only, not a medical diagnosis.
                </p>
              </div>

              {analysis && analysis.concerns.length > 0 && (
              <div>
                <h4 className="font-medium mb-3 text-sm">Suitable For</h4>
                <div className="flex flex-wrap gap-2">
                  {analysis.concerns.map(concern => (
                    <span key={concern} className="text-xs bg-muted px-2 py-1 rounded-md">{concern}</span>
                  ))}
                </div>
              </div>
              )}

              <div>
                <h4 className="font-medium mb-3 text-sm">Ingredient Flags</h4>
                <div className="space-y-2">
                  <div className="flex justify-between items-center text-sm border-b border-border pb-2">
                    <span className="text-muted-foreground">Comedogenic flag</span>
                    <span className="font-medium">{analysis?.comedogenicFlags.includes(selectedIngredient || '') ? 'Yes' : 'No'}</span>
                  </div>
                  <div className="flex justify-between items-center text-sm border-b border-border pb-2">
                    <span className="text-muted-foreground">Irritation flag</span>
                    <span className="font-medium">{analysis?.irritationFlags.includes(selectedIngredient || '') ? 'Yes' : 'No'}</span>
                  </div>
                  {analysis && hasDisplayValue(analysis.verdict) && (
                    <div className="flex justify-between items-center text-sm border-b border-border pb-2">
                      <span className="text-muted-foreground">Backend verdict</span>
                      <span className="font-medium capitalize">{analysis.verdict.replace(/_/g, ' ')}</span>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </SheetContent>
        </Sheet>
      </div>
    </AppLayout>
  );
}
