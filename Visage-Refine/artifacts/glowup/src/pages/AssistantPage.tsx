import React, { useEffect, useMemo, useRef, useState } from 'react';
import AppLayout from '@/layouts/AppLayout';
import SEO from '@/components/SEO';
import ChatBubble from '@/components/ChatBubble';
import { useAppContext } from '@/contexts/AppContext';
import { AlertTriangle, Loader2, RefreshCcw, Send, Sparkles, Trash2 } from 'lucide-react';
import { getRoutineItems, getShelfItems, sendAssistantMessage } from '@/lib/api';
import { getStoredItem } from '@/lib/store';
import { normalizeScanReport, numericScore } from '@/lib/scanReportAdapter';
import { useLocation } from 'wouter';

const CHAT_KEY = 'glowup_assistant_session_chat';

const SUGGESTED_PROMPTS = [
  'Rate my current routine',
  'Which shelf product should I use tonight?',
  'What should I avoid for my skin?',
  'Help with acne and pigmentation',
  'Build a morning routine',
  'Build a night routine',
];

type UiMessage = {
  id: string;
  role: 'user' | 'ai';
  content: string;
  timestamp: string;
  actions?: AssistantAction[];
  warnings?: string[];
  questions?: string[];
};

type AssistantAction = {
  type?: string;
  label?: string;
  path?: string;
  query?: string;
  payload?: Record<string, unknown>;
};

const readSessionMessages = (): UiMessage[] => {
  try {
    const raw = window.sessionStorage.getItem(CHAT_KEY);
    return raw ? JSON.parse(raw) as UiMessage[] : [];
  } catch {
    return [];
  }
};

const readSessionScan = (): unknown | null => {
  try {
    const raw = window.sessionStorage.getItem('glowup_latest_scan_report');
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
};

const asArray = (value: unknown): unknown[] => {
  if (Array.isArray(value)) return value;
  if (value && typeof value === 'object') {
    const record = value as Record<string, unknown>;
    if (Array.isArray(record.items)) return record.items;
    if (Array.isArray(record.results)) return record.results;
  }
  return [];
};

const asAssistantActions = (value: unknown): AssistantAction[] =>
  asArray(value).flatMap((item) => {
    if (item && typeof item === 'object') return [item as AssistantAction];
    if (typeof item === 'string' && item.trim()) return [{ type: 'note', label: item.trim() }];
    return [];
  });

const nowTime = () => new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

export default function AssistantPage() {
  const [, setLocation] = useLocation();
  const { profile, latestScan, latestScanId, shelf, routine } = useAppContext();
  const [messages, setMessages] = useState<UiMessage[]>(() => readSessionMessages());
  const [input, setInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [shelfItems, setShelfItems] = useState<unknown[]>(() => [
    ...getStoredItem<unknown[]>('glowup_backend_shelf_fallback', []),
    ...getStoredItem<unknown[]>('glowup_shelf', []),
  ]);
  const [routineItems, setRoutineItems] = useState<unknown[]>(() => [
    ...getStoredItem<unknown[]>('glowup_routine_items_fallback', []),
    ...getStoredItem<unknown[]>('glowup_routine', []),
  ]);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const latestScanContext = latestScan || readSessionScan();
  const normalizedScan = useMemo(() => latestScanContext ? normalizeScanReport(latestScanContext) : null, [latestScanContext]);

  useEffect(() => {
    window.sessionStorage.setItem(CHAT_KEY, JSON.stringify(messages));
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isTyping]);

  useEffect(() => {
    let mounted = true;
    void getShelfItems().then((result) => {
      if (!mounted) return;
      if (result.ok) {
        const items = asArray(result.data.items || result.data);
        if (items.length) setShelfItems(items);
      }
    });
    void getRoutineItems().then((result) => {
      if (!mounted) return;
      if (result.ok) {
        const items = asArray(result.data.items || result.data);
        if (items.length) setRoutineItems(items);
      }
    });
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    setShelfItems((items) => items.length ? items : shelf);
  }, [shelf]);

  useEffect(() => {
    setRoutineItems((items) => items.length ? items : routine);
  }, [routine]);

  const addMessage = (message: Omit<UiMessage, 'id' | 'timestamp'>) => {
    setMessages((prev) => [...prev, { ...message, id: `${Date.now()}-${Math.random()}`, timestamp: nowTime() }]);
  };

  const handleSend = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || isTyping) return;

    addMessage({ role: 'user', content: trimmed });
    setInput('');
    setIsTyping(true);
    setError(null);

    const conversation = messages.slice(-10).map((msg) => ({
      role: msg.role === 'ai' ? 'assistant' as const : 'user' as const,
      content: msg.content,
    }));

    const result = await sendAssistantMessage({
      message: trimmed,
      skin_profile: {
        skin_type: profile.skinType || 'unknown',
        concerns: profile.concerns || [],
        climate: profile.climate || 'unknown',
        sensitivity: 'unknown',
      },
      latest_scan: (latestScanContext && typeof latestScanContext === 'object' ? latestScanContext as object : {}),
      latest_scan_id: latestScanId,
      shelf_items: shelfItems,
      routine_items: routineItems,
      product_context: {},
      conversation,
    });

    if (result.ok) {
      const answer = typeof result.data.answer === 'string' ? result.data.answer : 'I could not read the assistant response from the backend.';
      addMessage({
        role: 'ai',
        content: answer,
        actions: asAssistantActions(result.data.suggested_actions),
        warnings: [...asArray(result.data.routine_warnings), ...asArray(result.data.product_warnings)].map(String),
        questions: asArray(result.data.follow_up_questions).map(String),
      });
    } else {
      const message = result.status === 404
        ? 'Assistant backend endpoint is not available.'
        : result.message;
      setError(message);
      addMessage({ role: 'ai', content: `${message} Skincare guidance only. Not medical advice.` });
    }
    setIsTyping(false);
  };

  const clearChat = () => {
    setMessages([]);
    window.sessionStorage.removeItem(CHAT_KEY);
    setError(null);
  };

  const handleAction = (assistantAction: AssistantAction) => {
    const path = assistantAction.path || (assistantAction.type === 'start_scan' ? '/scan' : null);
    if (assistantAction.type === 'product_search') {
      if (assistantAction.query) {
        window.sessionStorage.setItem('glowup_product_analyzer_prefill', assistantAction.query);
      }
      setLocation(path || '/product-analyzer');
      return;
    }
    if (path) {
      setLocation(path);
    }
  };

  const scanScores = normalizedScan ? [
    ['Acne', normalizedScan.acne.score],
    ['Pigmentation', normalizedScan.pigmentation.score],
    ['Oiliness', normalizedScan.oiliness.score],
    ['Dryness', normalizedScan.dryness.score],
    ['Redness', normalizedScan.redness.score],
  ] : [];

  return (
    <AppLayout>
      <SEO title="AI Skin Assistant" noIndex={true} />
      <div className="flex min-h-[calc(100vh-64px)] w-full max-w-6xl mx-auto flex-col md:flex-row">
        <aside className="md:w-80 border-b md:border-b-0 md:border-r border-border bg-sidebar/50 p-5 shrink-0">
          <div className="flex items-center gap-3 mb-5">
            <div className="w-12 h-12 bg-primary/20 rounded-full flex items-center justify-center">
              <Sparkles size={22} className="text-primary" />
            </div>
            <div>
              <h2 className="font-serif text-2xl">GlowUp AI</h2>
              <p className="text-xs text-muted-foreground">Context-aware skincare guidance</p>
            </div>
          </div>

          <div className="space-y-4">
            <div className="bg-card border border-card-border p-4 rounded-2xl">
              <h3 className="text-xs font-bold uppercase tracking-wider text-muted-foreground mb-3">Skin profile</h3>
              <div className="space-y-2 text-sm">
                <div className="flex justify-between gap-3"><span className="text-muted-foreground">Type</span><span>{profile.skinType || 'Unknown'}</span></div>
                <div className="flex justify-between gap-3"><span className="text-muted-foreground">Climate</span><span>{profile.climate || 'Unknown'}</span></div>
                <div className="flex flex-wrap gap-2 pt-2">
                  {profile.concerns.length ? profile.concerns.map((concern) => (
                    <span key={concern} className="text-xs bg-muted px-2 py-1 rounded-full">{concern}</span>
                  )) : <span className="text-xs text-muted-foreground">No concerns set</span>}
                </div>
              </div>
            </div>

            <div className="bg-card border border-card-border p-4 rounded-2xl">
              <h3 className="text-xs font-bold uppercase tracking-wider text-muted-foreground mb-3">Latest scan</h3>
              {normalizedScan ? (
                <div className="space-y-2 text-sm">
                  <div className="flex justify-between"><span className="text-muted-foreground">Overall</span><span>{numericScore(normalizedScan.overall.score) ?? 'N/A'}</span></div>
                  {scanScores.map(([label, value]) => (
                    <div key={label as string} className="flex justify-between"><span className="text-muted-foreground">{label}</span><span>{numericScore(value) ?? 'N/A'}</span></div>
                  ))}
                </div>
              ) : <p className="text-sm text-muted-foreground">No scan report in context yet.</p>}
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="bg-card border border-card-border p-4 rounded-2xl">
                <p className="text-xs text-muted-foreground">Shelf</p>
                <p className="text-2xl font-semibold">{shelfItems.length}</p>
              </div>
              <div className="bg-card border border-card-border p-4 rounded-2xl">
                <p className="text-xs text-muted-foreground">Routine</p>
                <p className="text-2xl font-semibold">{routineItems.length}</p>
              </div>
            </div>

            <button onClick={clearChat} className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-border px-4 py-2 text-sm hover:bg-muted">
              <Trash2 size={15} /> Clear chat
            </button>
          </div>
        </aside>

        <main className="flex-1 flex flex-col min-h-[calc(100vh-64px)] relative">
          <div className="flex-1 overflow-y-auto p-4 md:p-6 pb-36">
            {messages.length === 0 && (
              <div className="mb-8">
                <p className="text-sm font-medium text-muted-foreground mb-3 px-2">Suggested questions</p>
                <div className="flex flex-wrap gap-2">
                  {SUGGESTED_PROMPTS.map((prompt) => (
                    <button key={prompt} onClick={() => void handleSend(prompt)} className="bg-card border border-border hover:border-primary/50 px-4 py-2 rounded-full text-sm transition-colors text-left">
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="space-y-2">
              {messages.map((msg) => (
                <ChatBubble key={msg.id} role={msg.role} content={msg.content} timestamp={msg.timestamp}>
                  {(msg.actions?.length || msg.warnings?.length || msg.questions?.length) ? (
                    <div className="space-y-3 text-xs">
                      {msg.warnings?.length ? <div><p className="font-medium text-amber-700 dark:text-amber-300">Warnings</p><ul className="mt-1 list-disc pl-4">{msg.warnings.map((item) => <li key={item}>{item}</li>)}</ul></div> : null}
                      {msg.actions?.length ? (
                        <div>
                          <p className="font-medium">Suggested actions</p>
                          <div className="mt-2 flex flex-wrap gap-2">
                            {msg.actions.map((item, index) => (
                              <button
                                key={`${item.label || 'action'}-${index}`}
                                type="button"
                                onClick={() => handleAction(item)}
                                className="rounded-full border border-border bg-background px-3 py-1.5 text-xs font-medium hover:bg-muted"
                              >
                                {item.label || 'Open'}
                              </button>
                            ))}
                          </div>
                        </div>
                      ) : null}
                      {msg.questions?.length ? <div><p className="font-medium">Follow-up</p><ul className="mt-1 list-disc pl-4">{msg.questions.map((item) => <li key={item}>{item}</li>)}</ul></div> : null}
                    </div>
                  ) : null}
                </ChatBubble>
              ))}

              {isTyping && (
                <ChatBubble role="ai" content="">
                  <div className="flex items-center gap-2 text-sm text-muted-foreground">
                    <Loader2 size={16} className="animate-spin" /> Thinking through your scan and routine...
                  </div>
                </ChatBubble>
              )}
              {error && (
                <div className="rounded-xl border border-destructive/30 bg-destructive/10 p-3 text-sm text-destructive flex gap-2">
                  <AlertTriangle size={16} className="shrink-0 mt-0.5" /> {error}
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
          </div>

          <div className="absolute bottom-0 left-0 right-0 p-4 bg-gradient-to-t from-background via-background to-transparent">
            <div className="max-w-3xl mx-auto">
              <form onSubmit={(e) => { e.preventDefault(); void handleSend(input); }} className="bg-card border border-border shadow-lg rounded-[2rem] p-2 flex items-center gap-2">
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Ask about your scan, routine, shelf, or ingredients..."
                  disabled={isTyping}
                  className="flex-1 bg-transparent border-none px-4 py-3 focus:outline-none text-foreground placeholder:text-muted-foreground"
                />
                <button type="button" onClick={() => void handleSend(input)} disabled={!input.trim() || isTyping} className="bg-primary text-primary-foreground p-3 rounded-full shrink-0 disabled:opacity-50 hover:opacity-90">
                  {isTyping ? <RefreshCcw size={18} className="animate-spin" /> : <Send size={18} />}
                </button>
              </form>
              <p className="text-center text-[10px] text-muted-foreground mt-2">Skincare guidance only. Not medical advice.</p>
            </div>
          </div>
        </main>
      </div>
    </AppLayout>
  );
}
