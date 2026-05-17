import React, { createContext, useContext, useState, useEffect, ReactNode } from 'react';
import { getStoredItem, setStoredItem } from '@/lib/store';
import { Product, ShelfProduct, mockChatHistory, mockShelfProducts } from '@/lib/mockData';
import { ENABLE_MOCKS } from '@/lib/env';
import { normalizeScanReport, numericScore } from '@/lib/scanReportAdapter';

interface UserProfile {
  name: string;
  age: string;
  gender: string;
  skinType: string;
  concerns: string[];
  climate: string;
  budget: string;
  avoidIngredients: string[];
  isComplete: boolean;
}

const defaultProfile: UserProfile = {
  name: '',
  age: '',
  gender: '',
  skinType: '',
  concerns: [],
  climate: '',
  budget: '',
  avoidIngredients: [],
  isComplete: false,
};

interface ScanReport {
  id: string;
  date: string;
  score: number;
  acneScore: number;
  pigmentationScore: number;
  hydrationScore: number;
  agingScore: number;
}

interface RoutineStepData {
  id: string;
  timeOfDay: 'Morning' | 'Evening';
  stepNumber: number;
  productName: string;
  instruction: string;
  estimatedMinutes: number;
  completed: boolean;
}

interface SafeUserDisplayInfo {
  uid: string;
  name: string;
  email: string;
  photoURL: string;
}

interface AppContextType {
  user: SafeUserDisplayInfo | null;
  setUser: (user: SafeUserDisplayInfo | null) => void;
  profile: UserProfile;
  skinProfile: UserProfile;
  updateProfile: (updates: Partial<UserProfile>) => void;
  scans: ScanReport[];
  addScan: (scan: ScanReport) => void;
  latestScan: unknown | null;
  latestScanId: string | null;
  setLatestScan: (scan: unknown | null) => void;
  setLatestScanId: (scanId: string | null) => void;
  setLatestScanResult: (scan: unknown) => void;
  clearLatestScan: () => void;
  authStatus: 'unknown' | 'authenticated' | 'anonymous';
  appLoading: boolean;
  appError: string | null;
  setAppError: (error: string | null) => void;
  routine: RoutineStepData[];
  toggleRoutineStep: (id: string) => void;
  savedProducts: Product[];
  toggleSavedProduct: (product: Product) => void;
  chatHistory: { id: string; role: 'user' | 'ai'; content: string; timestamp: string }[];
  addChatMessage: (msg: { role: 'user' | 'ai'; content: string }) => void;
  isLoggedIn: boolean;
  login: () => void;
  logout: () => void;
  shelf: ShelfProduct[];
  addToShelf: (product: ShelfProduct) => void;
  updateShelfProduct: (id: string, updates: Partial<ShelfProduct>) => void;
  removeFromShelf: (id: string) => void;
  recentlyAnalyzed: Product[];
  addRecentlyAnalyzed: (product: Product) => void;
}

const AppContext = createContext<AppContextType | undefined>(undefined);

const readSessionUser = (): SafeUserDisplayInfo | null => {
  try {
    const value = window.sessionStorage.getItem('glowup_user');
    return value ? JSON.parse(value) as SafeUserDisplayInfo : null;
  } catch {
    return null;
  }
};

const writeSessionUser = (user: SafeUserDisplayInfo | null) => {
  try {
    if (user) {
      window.sessionStorage.setItem('glowup_user', JSON.stringify(user));
    } else {
      window.sessionStorage.removeItem('glowup_user');
    }
  } catch (error) {
    console.warn('Error writing session user:', error);
  }
};

const getStoredScanReport = (): unknown | null => {
  try {
    const sessionValue = window.sessionStorage.getItem('glowup_latest_scan_report');
    if (sessionValue) return JSON.parse(sessionValue);
  } catch {
    // Fall through to localStorage for older sessions.
  }
  return getStoredItem('glowup_latest_scan_report', null);
};

const setStoredScanReport = (scan: unknown | null) => {
  try {
    if (scan === null || scan === undefined) {
      window.sessionStorage.removeItem('glowup_latest_scan_report');
    } else {
      window.sessionStorage.setItem('glowup_latest_scan_report', JSON.stringify(scan));
    }
  } catch (error) {
    console.warn('Error writing latest scan report:', error);
  }
  setStoredItem('glowup_latest_scan_report', scan);
};

export const AppProvider = ({ children }: { children: ReactNode }) => {
  const [user, setUserState] = useState<SafeUserDisplayInfo | null>(() => readSessionUser());
  const [profile, setProfileState] = useState<UserProfile>(() => getStoredItem('glowup_profile', defaultProfile));
  const [scans, setScans] = useState<ScanReport[]>(() => getStoredItem('glowup_scans', []));
  const [latestScan, setLatestScanState] = useState<unknown | null>(() => getStoredScanReport());
  const [latestScanId, setLatestScanId] = useState<string | null>(() => getStoredItem('glowup_latest_scan_id', null));
  const [authStatus, setAuthStatus] = useState<'unknown' | 'authenticated' | 'anonymous'>(() => readSessionUser() ? 'authenticated' : 'anonymous');
  const [appLoading] = useState(false);
  const [appError, setAppError] = useState<string | null>(null);
  const [routine, setRoutine] = useState<RoutineStepData[]>(() => getStoredItem('glowup_routine', [
    { id: 'r1', timeOfDay: 'Morning', stepNumber: 1, productName: 'CeraVe Hydrating Cleanser', instruction: 'Massage onto wet skin for 60 seconds', estimatedMinutes: 2, completed: false },
    { id: 'r2', timeOfDay: 'Morning', stepNumber: 2, productName: 'COSRX Snail Mucin', instruction: 'Apply to damp skin', estimatedMinutes: 1, completed: false },
    { id: 'r3', timeOfDay: 'Evening', stepNumber: 1, productName: 'Double Cleanse', instruction: 'Oil cleanser followed by water-based', estimatedMinutes: 3, completed: false },
  ]));
  const [savedProducts, setSavedProducts] = useState<Product[]>(() => getStoredItem('glowup_saved_products', []));
  const [chatHistory, setChatHistory] = useState<{ id: string; role: 'user' | 'ai'; content: string; timestamp: string }[]>(() => getStoredItem('glowup_chat', ENABLE_MOCKS ? mockChatHistory : []));
  const [isLoggedIn, setIsLoggedIn] = useState<boolean>(() => Boolean(readSessionUser()));
  
  const [shelf, setShelf] = useState<ShelfProduct[]>(() => getStoredItem('glowup_shelf', ENABLE_MOCKS ? mockShelfProducts : []));
  const [recentlyAnalyzed, setRecentlyAnalyzed] = useState<Product[]>(() => getStoredItem('glowup_recent_analyzed', []));

  useEffect(() => setStoredItem('glowup_profile', profile), [profile]);
  useEffect(() => setStoredItem('glowup_scans', scans), [scans]);
  useEffect(() => setStoredScanReport(latestScan), [latestScan]);
  useEffect(() => setStoredItem('glowup_latest_scan_id', latestScanId), [latestScanId]);
  useEffect(() => setStoredItem('glowup_routine', routine), [routine]);
  useEffect(() => setStoredItem('glowup_saved_products', savedProducts), [savedProducts]);
  useEffect(() => setStoredItem('glowup_chat', chatHistory), [chatHistory]);
  useEffect(() => setStoredItem('glowup_shelf', shelf), [shelf]);
  useEffect(() => setStoredItem('glowup_recent_analyzed', recentlyAnalyzed), [recentlyAnalyzed]);

  const setLatestScan = (scan: unknown | null) => {
    setLatestScanState(scan);
  };

  const setUser = (nextUser: SafeUserDisplayInfo | null) => {
    setUserState(nextUser);
    writeSessionUser(nextUser);
    setIsLoggedIn(Boolean(nextUser));
    setAuthStatus(nextUser ? 'authenticated' : 'anonymous');
  };

  const updateProfile = (updates: Partial<UserProfile>) => setProfileState(prev => ({ ...prev, ...updates }));
  const addScan = (scan: ScanReport) => setScans(prev => [scan, ...prev]);
  const setLatestScanResult = (scan: unknown) => {
    const normalized = normalizeScanReport(scan);
    setLatestScan(scan);
    setLatestScanId(normalized.scanId);
    setScans(prev => [{
      id: normalized.scanId || Date.now().toString(),
      date: normalized.generatedAt,
      score: numericScore(normalized.imageQuality.score) ?? 0,
      acneScore: numericScore(normalized.acne.score) ?? 0,
      pigmentationScore: numericScore(normalized.pigmentation.score) ?? 0,
      hydrationScore: 0,
      agingScore: numericScore(normalized.aging.score) ?? 0,
    }, ...prev]);
  };
  const clearLatestScan = () => {
    setLatestScan(null);
    setLatestScanId(null);
  };
  const toggleRoutineStep = (id: string) => setRoutine(prev => prev.map(step => step.id === id ? { ...step, completed: !step.completed } : step));
  const toggleSavedProduct = (product: Product) => setSavedProducts(prev => {
    const exists = prev.find(p => p.id === product.id);
    if (exists) return prev.filter(p => p.id !== product.id);
    return [...prev, product];
  });
  const addChatMessage = (msg: { role: 'user' | 'ai'; content: string }) => {
    const newMsg = { id: Date.now().toString(), timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }), ...msg };
    setChatHistory(prev => [...prev, newMsg]);
  };
  const login = () => {
    setIsLoggedIn(true);
    setAuthStatus('authenticated');
  };
  const logout = () => {
    setUser(null);
  };

  const addToShelf = (product: ShelfProduct) => setShelf(prev => [...prev, product]);
  const updateShelfProduct = (id: string, updates: Partial<ShelfProduct>) => setShelf(prev => prev.map(p => p.id === id ? { ...p, ...updates } : p));
  const removeFromShelf = (id: string) => setShelf(prev => prev.filter(p => p.id !== id));
  
  const addRecentlyAnalyzed = (product: Product) => {
    setRecentlyAnalyzed(prev => {
      const filtered = prev.filter(p => p.id !== product.id);
      return [product, ...filtered].slice(0, 5);
    });
  };

  return (
    <AppContext.Provider value={{ user, setUser, profile, skinProfile: profile, updateProfile, scans, addScan, latestScan, latestScanId, setLatestScan, setLatestScanId, setLatestScanResult, clearLatestScan, authStatus, appLoading, appError, setAppError, routine, toggleRoutineStep, savedProducts, toggleSavedProduct, chatHistory, addChatMessage, isLoggedIn, login, logout, shelf, addToShelf, updateShelfProduct, removeFromShelf, recentlyAnalyzed, addRecentlyAnalyzed }}>
      {children}
    </AppContext.Provider>
  );
};

export const useAppContext = () => {
  const context = useContext(AppContext);
  if (context === undefined) throw new Error('useAppContext must be used within an AppProvider');
  return context;
};
